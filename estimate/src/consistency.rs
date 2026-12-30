//! Consistency statistics: whether a filter's errors match the uncertainty it reports.
//!
//! A consistent filter is neither overconfident nor underconfident: its errors are as large as its
//! covariance says. Two statistics measure this. The NIS compares a measurement with its
//! prediction, needs no truth, and comes with every Gaussian update
//! ([`GaussianReport::nis`](crate::gaussian::GaussianReport::nis)). The NEES compares the estimate
//! with the true state, so it needs a simulation or a reference:
//!
//! ```math
//! e = x \boxminus \hat x, \qquad \text{NEES} = e^\top P^{-1} e
//! ```
//!
//! Both are compared with a $\chi^2$ distribution, the NEES with $n$ degrees of freedom and the NIS
//! with $m$, whatever the state means and whatever its units. That is their exact distribution for a
//! linear Gaussian filter with the right model, and an approximation for any other:
//!
//! - [`nees`] — the NEES of a whole state, and [`projected_nees`] of part of one
//! - [`chi_squared_quantile`] — the value one sample stays below, for a gate or a one-sided check
//! - [`chi_squared_tail`] — the probability of a sample above a value, the other way round
//! - [`chi_squared_bounds`] — where the average of many samples should lie
//! - [`RunningMean`] — that average, from a sum and a count
//!
//! # When the bounds hold
//!
//! [`chi_squared_bounds`] has exactly the probability it is given if every sample is
//! $\chi^2$-distributed and the samples are **independent**.
//!
//! Each sample is $\chi^2$-distributed if the models are linear and the true ones, the true initial
//! state is Gaussian with the mean and covariance of the initial belief, the noise is Gaussian, white
//! and independent between process, sensors and initial state, every measurement is fused, without a
//! gate, and no sample is left out for its value. The right mean and covariance alone are not enough:
//! if the initial state is $-1$ or $+1$ with equal chances, its first NEES is always 1. Then:
//!
//! - The NIS over the steps of one run: independent.
//! - The NEES at one step over many independent runs: independent.
//! - The NEES over the steps of one run: **not** independent. The error at one step carries over to
//!   the next, so the average spreads wider than the bounds, and even a consistent filter falls
//!   outside them more often than the stated probability.
//!
//! Otherwise the bounds are a diagnostic and not a confidence interval. An EKF, UKF or EnKF, a state on
//! a curved manifold or a nonlinear model makes the distribution approximate: close when the errors are
//! small compared with the curvature, and not otherwise. Coloured noise, a bias, or smoothed or repeated
//! readings correlate the NIS from step to step, so its average spreads wider. The NIS of only the
//! readings that passed a gate is cut off at the threshold, so its average is too low: count the
//! rejected ones too. Even then a rejection, and any recovery from it, changes the predictions that
//! follow. And an average inside the bounds does not prove that a filter is consistent,
//! because two mistakes can cancel.
//!
//! # Cost
//!
//! Compute a quantile once, when setting up, and keep it: it solves an equation by iteration, at
//! hundreds of times the cost of the comparison it is for. The other functions are cheap enough for
//! every step.
//!
//! # Examples
//!
//! The battery in a hand-held instrument: is the noise modelled for its voltage reading right? The
//! average NIS over a run says so without knowing the true charge.
//!
//! ```
//! use estimate::FilterError;
//! use estimate::consistency::{RunningMean, chi_squared_bounds};
//! use estimate::covariance::Dense;
//! use estimate::filter::Update;
//! use estimate::gaussian::Kf;
//! use estimate::model::LinearMeasurement;
//! use estimate::nalgebra::{Matrix1, Vector1};
//!
//! // Open-circuit voltage, in volts: 3.0 when empty and 4.2 when full. The model claims a
//! // standard deviation of 1 mV, but these readings scatter by about 20 mV.
//! let voltmeter = LinearMeasurement::new(Matrix1::new(1.2), Matrix1::new(1e-6))?;
//! let mut filter = Kf::new(Vector1::new(0.5), Dense::new(Matrix1::new(0.01))?)?;
//! let mut average = RunningMean::new();
//! for voltage in [3.62, 3.58, 3.61, 3.59, 3.63, 3.60, 3.57, 3.61] {
//!     let report = filter.update(&voltmeter, &Vector1::new(voltage - 3.0))?;
//!     average.update(report.nis())?;
//! }
//!
//! // One degree of freedom per reading. The average is far above its bounds: overconfident.
//! let (_, upper) = chi_squared_bounds(average.count(), 1, 0.95)?;
//! assert!(average.mean().is_some_and(|nis| nis > upper));
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, DimName, OMatrix, OVector, RealField};

use crate::FilterError;
use crate::covariance::{squared_mahalanobis, symmetrize};
use crate::manifold::{Manifold, Tangent};
use crate::model::{StateMatrix, check_finite};

/// The normalized estimation error squared (NEES) of one estimate.
///
/// ```math
/// e = x \boxminus \hat x, \qquad \text{NEES} = e^\top P^{-1} e
/// ```
///
/// The error is taken in the tangent space at the estimate, where $P$ lives. The result has no
/// units: rescaling a component of the state, with its rows and columns of $P$, does not change it.
///
/// # Arguments
///
/// * `estimate` - The estimate $\hat x$.
/// * `covariance` - Its covariance $P$, in the tangent space at $\hat x$, $n \times n$. It is
///   symmetrized, as [`Dense::new`](crate::covariance::Dense::new) does.
/// * `truth` - The true state $x$.
///
/// # Returns
///
/// The NEES, to compare with $\chi^2_n$: its distribution under the conditions in the
/// [module docs](self#when-the-bounds-hold).
///
/// # Errors
///
/// [`FilterError::NonFinite`] if the error, $P$ or the result holds a NaN or $\pm\infty$, and
/// [`FilterError::NotPositiveDefinite`] if $P$ has no Cholesky factor.
///
/// # Examples
///
/// A tracked target, 1 m out along an axis with a standard deviation of 2 m:
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::nees;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// let (estimate, truth) = (Vector2::new(1.0, 0.0), Vector2::new(0.0, 0.0));
/// assert_eq!(nees(&estimate, &(Matrix2::identity() * 4.0), &truth)?, 0.25);
/// # Ok::<(), FilterError>(())
/// ```
pub fn nees<X>(estimate: &X, covariance: &StateMatrix<X>, truth: &X) -> Result<X::Scalar, FilterError>
where
    X: Manifold,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let error: Tangent<X> = truth.boxminus(estimate);
    normalized_square(&error, covariance)
}

/// The NEES of part of a state: the part a projection $J$ picks out.
///
/// ```math
/// e = x \boxminus \hat x, \qquad
/// \text{NEES}_J = (J e)^\top \left(J P J^\top\right)^{-1} (J e)
/// ```
///
/// The rows of $J$ are directions in the tangent space at the estimate, and the caller chooses
/// them: rows of the identity pick components, and any other row picks a combination. Two parts
/// of one state are correlated through $P$, so their NEES do not add up to the whole one.
///
/// # Arguments
///
/// * `projection` - The projection $J$, $k \times n$, with linearly independent rows.
/// * `estimate` - The estimate $\hat x$.
/// * `covariance` - Its covariance $P$, in the tangent space at $\hat x$, $n \times n$. It is
///   symmetrized, as [`Dense::new`](crate::covariance::Dense::new) does.
/// * `truth` - The true state $x$.
///
/// # Returns
///
/// The NEES of the part, to compare with $\chi^2_k$: its distribution under the conditions in the
/// [module docs](self#when-the-bounds-hold).
///
/// # Errors
///
/// [`FilterError::NonFinite`] if the error, $J$, $P$ or the result holds a NaN or $\pm\infty$, and
/// [`FilterError::NotPositiveDefinite`] if $J P J^\top$ has no Cholesky factor, as when the rows of
/// $J$ are linearly dependent.
///
/// # Examples
///
/// The position of a target tracked in position and velocity:
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::projected_nees;
/// use estimate::nalgebra::{Matrix1x2, Matrix2, Vector2};
///
/// let (estimate, truth) = (Vector2::new(3.0, 1.0), Vector2::new(1.0, 7.0));
/// let covariance = Matrix2::new(4.0, 0.5, 0.5, 1.0);
/// let position = Matrix1x2::new(1.0, 0.0);
/// // 2 m out, with a variance of 4 m²; the velocity's error does not count.
/// assert_eq!(projected_nees(&position, &estimate, &covariance, &truth)?, 1.0);
/// # Ok::<(), FilterError>(())
/// ```
pub fn projected_nees<X, K>(
    projection: &OMatrix<X::Scalar, K, X::Dim>,
    estimate: &X,
    covariance: &StateMatrix<X>,
    truth: &X,
) -> Result<X::Scalar, FilterError>
where
    X: Manifold,
    K: DimName,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<X::Dim, X::Dim>
        + Allocator<K>
        + Allocator<K, K>
        + Allocator<K, X::Dim>
        + Allocator<X::Dim, K>,
{
    let error: Tangent<X> = truth.boxminus(estimate);
    // Checked before projecting: a projection with no rows would drop a NaN.
    check_finite(projection.iter().chain(error.iter()).chain(covariance.iter()))?;
    let projected_covariance = projection * covariance * projection.transpose();
    normalized_square(&(projection * error), &projected_covariance)
}

/// The $p$-quantile of $\chi^2_k$: the value a $\chi^2_k$ sample stays below with probability $p$.
///
/// With $P(a, y)$ the regularized lower incomplete gamma function, it is the $q$ that solves
///
/// ```math
/// P\!\left(\tfrac{k}{2}, \tfrac{q}{2}\right) = p, \qquad
/// P(a, y) = \frac{y^a e^{-y}}{\Gamma(a + 1)} \sum_{j=0}^{\infty} \frac{y^j}{(a + 1) \cdots (a + j)}
/// ```
///
/// The NIS of a measurement of dimension $m$ is below $\chi^2_m(p)$ with probability $p$ in a linear
/// Gaussian filter with the right model and no gate, so this is the threshold for a gate that passes a
/// good measurement with that probability. In any other filter, and after a gate's first rejection, the
/// probability is approximate; see the [module docs](self#when-the-bounds-hold).
///
/// Found by Newton's method, on $1 - P$ if $p$ is above 1/2. Use it for setup, not for every step.
///
/// # Accuracy
///
/// The relative error is below $10^{-12}$ in `f64` and $10^{-5}$ in `f32`, for every $p$ in $(0, 1)$
/// and every $k$, unless the quantile is subnormal; checked against mpmath. That is for the $p$
/// passed in: next to 1, floats are far apart compared with $1 - p$. The `f32` nearest to 0.999 999
/// is $9.5 \cdot 10^{-7}$ from 1, not $10^{-6}$. Compute such a quantile in `f64` and round it.
///
/// # Arguments
///
/// * `probability` - The probability $p$, in $(0, 1)$.
/// * `dof` - The degrees of freedom $k$, at least 1.
///
/// # Returns
///
/// $\chi^2_k(p)$.
///
/// # Errors
///
/// [`FilterError::InvalidArgument`] if $p$ is outside $(0, 1)$ or not a number, or if $k = 0$.
/// [`FilterError::NotConverged`] if the quantile is too small for the scalar, which takes a tiny $p$
/// and a small $k$: for $k = 1$, a $p$ below about $10^{-19}$ in `f32` and $10^{-154}$ in `f64`.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::chi_squared_quantile;
///
/// // A gate on a one-dimensional measurement that passes 99% of the good ones.
/// assert!((chi_squared_quantile(0.99, 1)? - 6.6349_f64).abs() < 1e-4);
/// assert_eq!(chi_squared_quantile(1.0, 1), Err(FilterError::InvalidArgument));
/// # Ok::<(), FilterError>(())
/// ```
pub fn chi_squared_quantile<T: RealField>(probability: T, dof: u32) -> Result<T, FilterError> {
    let inside = T::zero() < probability && probability < T::one();
    if dof == 0 || !inside {
        return Err(FilterError::InvalidArgument);
    }
    if probability <= nalgebra::convert(0.5) {
        tail_quantile(Tail::Lower, &probability, dof)
    } else {
        // Exact: a float in [1/2, 1] subtracts from 1 without rounding.
        tail_quantile(Tail::Upper, &(T::one() - probability), dof)
    }
}

/// Two-sided $\chi^2$ bounds on the average of $N$ independent samples.
///
/// The sum of $N$ independent $\chi^2_k$ samples is $\chi^2_{N k}$, so the average lies between
///
/// ```math
/// \frac{1}{N} \chi^2_{N k}\!\left(\frac{1 - p}{2}\right)
/// \quad \text{and} \quad
/// \frac{1}{N} \chi^2_{N k}\!\left(\frac{1 + p}{2}\right)
/// ```
///
/// with probability $p$. An average above the upper bound suggests that the filter is overconfident,
/// and one below the lower bound that it is underconfident. For a linear Gaussian filter with the
/// right model the probability is exact for the NIS over steps and for the NEES over runs, but not for
/// the NEES over the steps of one run. For any other filter it is approximate; see the
/// [module docs](self#when-the-bounds-hold).
///
/// Costs two [`chi_squared_quantile`]s. Use it for setup, not for every step.
///
/// # Arguments
///
/// * `samples` - The number of samples averaged, $N$, at least 1.
/// * `dof` - The degrees of freedom of each sample, $k$, at least 1: $n$ for the NEES, $m$ for the
///   NIS.
/// * `probability` - The probability $p$ that the average of such samples is inside, in $(0, 1)$.
///
/// # Returns
///
/// `(lower, upper)` for the average.
///
/// # Errors
///
/// [`FilterError::InvalidArgument`] if $p$ is outside $(0, 1)$ or not a number, if $N$ or $k$ is
/// zero, or if $N k$ overflows a `u32`. [`FilterError::NotConverged`] as for
/// [`chi_squared_quantile`].
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::chi_squared_bounds;
///
/// // 50 runs of a 2-state filter: the average NEES lies in [1.48, 2.59] 95% of the time.
/// let (lower, upper): (f64, f64) = chi_squared_bounds(50, 2, 0.95)?;
/// assert!((lower - 1.484).abs() < 1e-3 && (upper - 2.591).abs() < 1e-3);
/// # Ok::<(), FilterError>(())
/// ```
pub fn chi_squared_bounds<T: RealField>(samples: u32, dof: u32, probability: T) -> Result<(T, T), FilterError> {
    let inside = T::zero() < probability && probability < T::one();
    let total_dof = samples.checked_mul(dof).ok_or(FilterError::InvalidArgument)?;
    if total_dof == 0 || !inside {
        return Err(FilterError::InvalidArgument);
    }
    let count = T::from_u32(samples).ok_or(FilterError::NonFinite)?;
    // Each tail is used as it is: (1 + p) / 2 would round to 1 for the last p before 1.
    let tail = (T::one() - probability) / nalgebra::convert(2.0);
    let lower = tail_quantile(Tail::Lower, &tail, total_dof)?;
    // For a tiny p both are the median, each rounded its own way.
    let upper = tail_quantile(Tail::Upper, &tail, total_dof)?.max(lower.clone());
    Ok((lower / count.clone(), upper / count))
}

/// The mean of a stream of values, kept as a sum and a count.
///
/// ```math
/// \bar\epsilon = \frac{1}{N} \sum_{i=1}^{N} \epsilon_i
/// ```
///
/// For an average NIS or NEES to compare with [`chi_squared_bounds`], without storing the samples.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::RunningMean;
///
/// let mut average = RunningMean::new();
/// assert_eq!(average.mean(), None);
/// for nis in [0.5, 1.0, 3.0] {
///     average.update(nis)?;
/// }
/// assert_eq!((average.mean(), average.count()), (Some(1.5), 3));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunningMean<T> {
    /// $\sum_i \epsilon_i$.
    sum: T,
    /// $N$.
    count: u32,
}

impl<T: RealField> RunningMean<T> {
    /// A mean of nothing yet.
    ///
    /// # Returns
    ///
    /// The empty mean.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::consistency::RunningMean;
    ///
    /// assert_eq!(RunningMean::<f32>::new().count(), 0);
    /// ```
    pub fn new() -> Self {
        Self {
            sum: T::zero(),
            count: 0,
        }
    }

    /// Adds one value.
    ///
    /// # Arguments
    ///
    /// * `value` - The value $\epsilon_i$, such as one update's NIS.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the value is counted.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the value or the new sum is a NaN or $\pm\infty$, and
    /// [`FilterError::BufferFull`] after $2^{32} - 1$ values. On error the mean is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::consistency::RunningMean;
    ///
    /// let mut average = RunningMean::new();
    /// average.update(2.0)?;
    /// // A bad value is refused, not averaged in.
    /// assert_eq!(average.update(f64::NAN), Err(FilterError::NonFinite));
    /// assert_eq!(average.mean(), Some(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update(&mut self, value: T) -> Result<(), FilterError> {
        let count = self.count.checked_add(1).ok_or(FilterError::BufferFull)?;
        let sum = self.sum.clone() + value;
        if !sum.is_finite() {
            return Err(FilterError::NonFinite);
        }
        *self = Self { sum, count };
        Ok(())
    }

    /// The mean of the values so far.
    ///
    /// # Returns
    ///
    /// $\bar\epsilon$, or `None` before the first value.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::consistency::RunningMean;
    ///
    /// let mut average = RunningMean::new();
    /// average.update(1.0)?;
    /// average.update(2.0)?;
    /// assert_eq!(average.mean(), Some(1.5));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn mean(&self) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        T::from_u32(self.count).map(|count| self.sum.clone() / count)
    }

    /// The number of values so far, $N$.
    ///
    /// # Returns
    ///
    /// The count, for the `samples` of [`chi_squared_bounds`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::consistency::RunningMean;
    ///
    /// let mut average = RunningMean::new();
    /// average.update(1.0)?;
    /// assert_eq!(average.count(), 1);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn count(&self) -> u32 {
        self.count
    }

    /// Forgets every value.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::consistency::RunningMean;
    ///
    /// let mut average = RunningMean::new();
    /// average.update(1.0)?;
    /// average.reset();
    /// assert_eq!(average, RunningMean::new());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

impl<T: RealField> Default for RunningMean<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// $e^\top \Sigma^{-1} e$, with $\Sigma$ symmetrized.
fn normalized_square<T: RealField, D: DimName>(
    error: &OVector<T, D>,
    covariance: &OMatrix<T, D, D>,
) -> Result<T, FilterError>
where
    DefaultAllocator: Allocator<D> + Allocator<D, D>,
{
    check_finite(error.iter().chain(covariance.iter()))?;
    let cholesky = Cholesky::new(symmetrize(covariance)).ok_or(FilterError::NotPositiveDefinite)?;
    squared_mahalanobis(error, &cholesky).ok_or(FilterError::NonFinite)
}

/// The value that a $\chi^2_k$ sample is above with the given probability. For a small one, `1 - p` would round it away.
pub(crate) fn chi_squared_upper_quantile<T: RealField>(tail_probability: &T, dof: u32) -> Result<T, FilterError> {
    let inside = T::zero() < *tail_probability && *tail_probability < T::one();
    if dof == 0 || !inside {
        return Err(FilterError::InvalidArgument);
    }
    if *tail_probability <= nalgebra::convert(0.5) {
        tail_quantile(Tail::Upper, tail_probability, dof)
    } else {
        tail_quantile(Tail::Lower, &(T::one() - tail_probability.clone()), dof)
    }
}

/// The probability that a $\chi^2_k$ sample is above a value.
///
/// It is the p-value of a NIS, a NEES or another sum of squares:
///
/// ```math
/// \Pr\!\left[ \chi^2_k > q \right] = Q\!\left( \tfrac{k}{2}, \tfrac{q}{2} \right)
/// ```
///
/// It is the inverse of [`chi_squared_quantile`], which gives the value for a probability.
///
/// # Arguments
///
/// * `value` - The value $q$, not negative.
/// * `dof` - The degrees of freedom $k$, at least 1.
///
/// # Returns
///
/// The probability, in $[0, 1]$.
///
/// # Errors
///
/// [`FilterError::InvalidArgument`] if $q$ is negative or not a number, or if $k = 0$.
/// [`FilterError::NotConverged`] if the continued fraction doesn't converge.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::{chi_squared_quantile, chi_squared_tail};
///
/// // One reading in a hundred has a NIS above the 99% quantile.
/// let threshold: f64 = chi_squared_quantile(0.99, 3)?;
/// assert!((chi_squared_tail(threshold, 3)? - 0.01).abs() < 1e-12);
/// assert_eq!(chi_squared_tail(0.0, 3)?, 1.0);
/// assert_eq!(chi_squared_tail(-1.0, 3), Err(FilterError::InvalidArgument));
/// # Ok::<(), FilterError>(())
/// ```
pub fn chi_squared_tail<T: RealField>(value: T, dof: u32) -> Result<T, FilterError> {
    if dof == 0
        || value
            .partial_cmp(&T::zero())
            .is_none_or(|order| order == core::cmp::Ordering::Less)
    {
        return Err(FilterError::InvalidArgument);
    }
    let two: T = nalgebra::convert(2.0);
    let shape = T::from_u32(dof).ok_or(FilterError::NonFinite)? / two.clone();
    let (_, above, _) = tails_and_density(&(value / two), &shape)?;
    Ok(above)
}

/// $P(a, y)$, the probability of a gamma sample with the shape $a$ below $y$, and $g(y) = y^a e^{-y} / \Gamma(a)$.
pub(crate) fn lower_tail_and_density<T: RealField>(half_value: &T, shape: &T) -> Result<(T, T), FilterError> {
    let (below, _, density) = tails_and_density(half_value, shape)?;
    Ok((below, density))
}

/// $P(a, y)$, $Q(a, y) = 1 - P(a, y)$ and $g(y) = y^a e^{-y} / \Gamma(a)$.
///
/// The smaller of the two tails is computed, and the other is one less it. So a tail far below the rounding of one, such
/// as $Q(1, 50) = e^{-50}$, keeps its digits.
fn tails_and_density<T: RealField>(half_value: &T, shape: &T) -> Result<(T, T, T), FilterError> {
    if *half_value <= T::zero() {
        return Ok((T::zero(), T::one(), T::zero()));
    }
    if !half_value.is_finite() {
        return Ok((T::one(), T::zero(), T::zero()));
    }
    let density = log_gamma_density(half_value, shape, &stirling_correction(shape)).exp();
    let unit = |tail: T| tail.clamp(T::zero(), T::one());
    if half_value <= shape {
        let below = unit(density.clone() * tail_fraction(Tail::Lower, half_value, shape)?);
        Ok((below.clone(), T::one() - below, density))
    } else {
        let above = unit(density.clone() * tail_fraction(Tail::Upper, half_value, shape)?);
        Ok((unit(T::one() - above.clone()), above, density))
    }
}

/// The probability that a noncentral $\chi^2_k(\lambda)$ sample is below a value.
///
/// A Poisson mixture of central ones, whose shapes go up by one from term to term:
///
/// ```math
/// \Pr\!\left[ \chi^2_k(\lambda) \le q \right]
///     = \sum_{j \ge 0} e^{-\lambda/2} \frac{(\lambda/2)^j}{j!}\, P\!\left( \tfrac{k}{2} + j, \tfrac{q}{2} \right),
/// \qquad P(a + 1, y) = P(a, y) - \frac{g_a(y)}{a}
/// ```
///
/// The sum starts at the largest weight, $j = \lfloor \lambda / 2 \rfloor$, and goes up and down from there: the first
/// weight $e^{-\lambda/2}$ underflows for a large $\lambda$, in `f32` from 207 on, and every weight after it would be zero
/// with it. Each way stops when the terms that are left can't change the sum, or after [`MAX_TERMS`]. The absolute error
/// is a few rounding errors, so a probability far below $10^{-12}$ in `f64` has few right digits.
pub(crate) fn noncentral_lower_tail<T: RealField>(value: &T, dof: u32, noncentrality: &T) -> Result<T, FilterError> {
    let two: T = nalgebra::convert(2.0);
    let half_value = value.clone() / two.clone();
    if half_value <= T::zero() {
        return Ok(T::zero());
    }
    let mean = noncentrality.clone() / two.clone();
    let mode = mean.clone().floor();
    let weight = if mode >= T::one() {
        // e^{-m} m^j / j! is g(m) / j of the shape j.
        log_gamma_density(&mean, &mode, &stirling_correction(&mode)).exp() / mode.clone()
    } else {
        (-mean.clone()).exp()
    };
    let shape = T::from_u32(dof).ok_or(FilterError::NonFinite)? / two + mode.clone();
    let (below, density) = lower_tail_and_density(&half_value, &shape)?;
    let start = MixtureTerm {
        weight,
        index: mode,
        below,
        density,
        shape,
    };
    let upper = sum_upward(start.clone(), &half_value, &mean)?;
    Ok(sum_downward(start, &half_value, &mean, upper)?.min(T::one()))
}

/// A term of the Poisson mixture in [`noncentral_lower_tail`].
#[derive(Clone)]
struct MixtureTerm<T> {
    /// $e^{-\lambda/2} (\lambda/2)^j / j!$.
    weight: T,
    /// $j$.
    index: T,
    /// $P(a, y)$ with the shape $a = k/2 + j$.
    below: T,
    /// $g_a(y)$.
    density: T,
    /// $a$.
    shape: T,
}

/// The terms from `term` on, with $P(a + 1, y) = P(a, y) - g_a(y) / a$.
fn sum_upward<T: RealField>(mut term: MixtureTerm<T>, half_value: &T, mean: &T) -> Result<T, FilterError> {
    let mut sum = T::zero();
    for _ in 0..MAX_TERMS {
        sum += term.weight.clone() * term.below.clone();
        term.below = (term.below - term.density.clone() / term.shape.clone()).max(T::zero());
        term.density *= half_value.clone() / term.shape.clone();
        term.shape += T::one();
        term.index += T::one();
        term.weight *= mean.clone() / term.index.clone();
        // Past the mean of the Poisson weights, the terms only fall.
        if term.index > *mean && term.weight.clone() * term.below.clone() <= T::default_epsilon() * sum.clone() {
            return Ok(sum);
        }
    }
    Err(FilterError::NotConverged)
}

/// `sum` and the terms before `term`, with the same relation the other way: it adds, so it loses nothing.
fn sum_downward<T: RealField>(
    mut term: MixtureTerm<T>,
    half_value: &T,
    mean: &T,
    mut sum: T,
) -> Result<T, FilterError> {
    for _ in 0..MAX_TERMS {
        if term.index < T::one() {
            return Ok(sum);
        }
        term.weight *= term.index.clone() / mean.clone();
        term.index -= T::one();
        term.shape -= T::one();
        term.density *= term.shape.clone() / half_value.clone();
        term.below = (term.below + term.density.clone() / term.shape.clone()).min(T::one());
        let next = term.weight.clone() * term.below.clone();
        sum += next.clone();
        if next <= T::default_epsilon() * sum.clone() {
            return Ok(sum);
        }
    }
    Err(FilterError::NotConverged)
}

/// Terms of the sum in [`noncentral_lower_tail`]. It needs about $\lambda/2 + 10 \sqrt{\lambda/2}$.
const MAX_TERMS: u32 = 4000;

/// Newton steps in [`tail_quantile`], which takes about 5.
const MAX_STEPS: u32 = 50;

/// Levels of the continued fraction in [`tail_fraction`]. In `f64` it needs up to about
/// $12 \sqrt[3]{k}$, and up to 200 for a small $k$.
const MAX_LEVELS: u32 = 100_000;

/// From this shape $a$, [`stirling_correction`] uses Stirling's series.
const STIRLING_SHAPE: f64 = 16.0;

/// One side of a $\chi^2$ distribution.
#[derive(Clone, Copy, Debug)]
enum Tail {
    /// The probability $P(a, y)$ of a sample below the value.
    Lower,
    /// The probability $Q(a, y) = 1 - P(a, y)$ of a sample above the value.
    Upper,
}

/// The value with a probability $p \le 1/2$ in the given tail of $\chi^2_k$.
///
/// Working with the smaller tail keeps its relative precision, which $1 - p$ would round away.
///
/// With $a = k/2$, $y = q/2$ and $T$ either $P$ or $Q$, solves $\ln T(y) = \ln p$ by Newton's
/// method in $\ln y$, with the sign $+$ for $P$ and $-$ for $Q$:
///
/// ```math
/// y \leftarrow y\, e^{\pm s}, \qquad s = F(y) \big(\ln p - \ln T(y)\big), \qquad
/// F(y) = \frac{T(y)}{g(y)}, \qquad g(y) = \lvert y\, T'(y) \rvert = \frac{y^a e^{-y}}{\Gamma(a)}
/// ```
///
/// $\ln P$ and $\ln Q$ are concave in $\ln y$. Starting further out in the tail than the solution,
/// every step $s$ is therefore positive and none passes it, so the solution is reached once $s$ is
/// within rounding of zero, or negative. With $t = -\ln p$, the starts are
///
/// ```math
/// \max\!\Big(a - \sqrt{2 a t},\ \big(p\, \Gamma(a + 1)\big)^{1/a}\Big) \quad \text{and} \quad
/// a + \sqrt{2 a t} + t,
/// ```
///
/// from Laurent and Massart (2000, lemma 1) and from $P(a, y) \le y^a / \Gamma(a + 1)$.
fn tail_quantile<T: RealField>(tail: Tail, probability: &T, dof: u32) -> Result<T, FilterError> {
    let two: T = nalgebra::convert(2.0);
    let shape = T::from_u32(dof).ok_or(FilterError::NonFinite)? / two.clone();
    let correction = stirling_correction(&shape);
    let log_probability = probability.clone().ln();
    let spread = (-two.clone() * shape.clone() * log_probability.clone()).sqrt();
    let mut half_value = match tail {
        Tail::Lower => {
            let log_root = (T::two_pi() * shape.clone()).ln() / two.clone();
            let exponent = (log_probability.clone() + log_root + correction.clone()) / shape.clone() - T::one();
            (shape.clone() - spread).max(shape.clone() * exponent.exp())
        }
        Tail::Upper => shape.clone() + spread - log_probability.clone(),
    };
    for _ in 0..MAX_STEPS {
        if half_value <= T::zero() || !half_value.is_finite() {
            break; // The quantile is too small for the scalar.
        }
        let log_density = log_gamma_density(&half_value, &shape, &correction);
        let fraction = match tail {
            // P + Q = 1. Between the median and the mean, Q's own fraction converges slowly.
            Tail::Upper if half_value < shape => {
                (-log_density.clone()).exp() - tail_fraction(Tail::Lower, &half_value, &shape)?
            }
            _ => tail_fraction(tail, &half_value, &shape)?,
        };
        let log_tail = log_density + fraction.clone().ln();
        let step = fraction * (log_probability.clone() - log_tail);
        if !step.is_finite() {
            break;
        }
        let ratio = step.clone().exp();
        let next = match tail {
            // The median is below the mean, but may round past it.
            Tail::Lower => (half_value.clone() * ratio).min(shape.clone()),
            Tail::Upper => half_value.clone() / ratio,
        };
        if step <= T::default_epsilon() || next == half_value {
            return Ok(half_value * two);
        }
        half_value = next;
    }
    Err(FilterError::NotConverged)
}

/// $F = T / g$, the tail probability over $g(y) = y^a e^{-y} / \Gamma(a)$, as a continued fraction.
///
/// ```math
/// \frac{P(a, y)}{g(y)} = \cfrac{1}{a - y + \cfrac{1 y}{a - y + 1 + \cfrac{2 y}{a - y + 2 + \cdots}}},
/// \qquad
/// \frac{Q(a, y)}{g(y)} = \cfrac{1}{y - a + 1 + \cfrac{1 (a - 1)}{y - a + 3 + \cfrac{2 (a - 2)}{y - a + 5 + \cdots}}}
/// ```
///
/// $P$ is for $y \le a$, below the mean, and $Q$ for $y \ge a$, above it. There each converges fast,
/// without cancellation, and through $y - a$, which is exact near the mean. In `f32` a series in
/// $a + j$ would stop advancing at $2^{24}$.
///
/// Evaluated by the modified Lentz method from the second level down, since the first denominator
/// can be zero.
fn tail_fraction<T: RealField>(tail: Tail, half_value: &T, shape: &T) -> Result<T, FilterError> {
    let deviation = half_value.clone() - shape.clone();
    // The numerator and the denominator of level j.
    let level = |index: T| match tail {
        Tail::Lower => (index.clone() * half_value.clone(), index - deviation.clone()),
        Tail::Upper => (
            index.clone() * (shape.clone() - index.clone()),
            deviation.clone() + index.clone() + index + T::one(),
        ),
    };
    let mut index = T::one();
    let (first_numerator, mut below) = level(index.clone());
    // Ratios of successive numerators, and of successive denominators inverted, of the convergents.
    let (mut numerator_ratio, mut inverse_ratio) = (below.clone(), T::zero());
    for _ in 0..MAX_LEVELS {
        index += T::one();
        let (numerator, denominator) = level(index.clone());
        inverse_ratio = T::one() / (denominator.clone() + numerator.clone() * inverse_ratio);
        numerator_ratio = denominator + numerator / numerator_ratio;
        let change = numerator_ratio.clone() * inverse_ratio.clone();
        below *= change.clone();
        if (change - T::one()).abs() <= T::default_epsilon() {
            let (_, first_denominator) = level(T::zero());
            return Ok(T::one() / (first_denominator + first_numerator / below));
        }
    }
    Err(FilterError::NotConverged)
}

/// $\ln g(y)$ for $g(y) = y^a e^{-y} / \Gamma(a)$, given $\delta(a)$ from [`stirling_correction`].
///
/// Written so that the large terms $a \ln y$, $y$ and $\ln \Gamma$ cancel on paper rather than in
/// rounding, which matters in `f32`, and as a logarithm, which does not underflow:
///
/// ```math
/// \ln g(y) = a \ln\frac{y}{a} - (y - a) + \frac{1}{2} \ln\frac{a}{2 \pi} - \delta(a), \qquad
/// \ln\frac{y}{a} = -\ln\!\Big(1 + \frac{a - y}{y}\Big)
/// ```
fn log_gamma_density<T: RealField>(half_value: &T, shape: &T, correction: &T) -> T {
    let deviation = half_value.clone() - shape.clone();
    let log_ratio = -(-deviation.clone() / half_value.clone()).ln_1p();
    let log_scale = (shape.clone() / T::two_pi()).ln() / nalgebra::convert(2.0);
    shape.clone() * log_ratio - deviation + log_scale - correction.clone()
}

/// $\delta(a)$, what Stirling's formula leaves out of $\ln \Gamma(a + 1)$.
///
/// ```math
/// \ln \Gamma(a + 1) = a \ln a - a + \tfrac{1}{2} \ln(2 \pi a) + \delta(a), \qquad
/// \delta(a) = \frac{1}{12 a} - \frac{1}{360 a^3} + \frac{1}{1260 a^5} - \frac{1}{1680 a^7}
///     + \frac{1}{1188 a^9} - \cdots
/// ```
///
/// The series is for a large $a$. A small one steps up to it with
/// $\Gamma(a + 2) = (a + 1) \Gamma(a + 1)$:
///
/// ```math
/// \delta(a) = \delta(a + 1) + \big(a + \tfrac{1}{2}\big) \ln\!\big(1 + \tfrac{1}{a}\big) - 1
/// ```
fn stirling_correction<T: RealField>(shape: &T) -> T {
    let half: T = nalgebra::convert(0.5);
    let threshold: T = nalgebra::convert(STIRLING_SHAPE);
    let (mut shape, mut steps) = (shape.clone(), T::zero());
    while shape < threshold {
        steps += (shape.clone() + half.clone()) * (T::one() / shape.clone()).ln_1p() - T::one();
        shape += T::one();
    }
    let inverse = T::one() / shape;
    let inverse_square = inverse.clone() * inverse.clone();
    // The series, by Horner's rule in 1/a².
    let series = [1.0 / 1188.0, -1.0 / 1680.0, 1.0 / 1260.0, -1.0 / 360.0, 1.0 / 12.0]
        .into_iter()
        .fold(T::zero(), |sum, coefficient| {
            sum * inverse_square.clone() + nalgebra::convert(coefficient)
        });
    steps + series * inverse
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;
    use core::f64::consts::PI;

    use nalgebra::{
        Matrix1, Matrix2, Matrix2x3, Matrix3, OMatrix, RealField, SMatrix, U0, U2, U3, Vector1, Vector2, Vector3,
    };
    use proptest::prelude::*;

    use super::{
        FilterError, Manifold, RunningMean, chi_squared_bounds, chi_squared_quantile, log_gamma_density, nees,
        projected_nees, stirling_correction,
    };
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gaussian::Kf;
    use crate::manifold::so2::So2;
    use crate::manifold::so3::{Right, So3};
    use crate::model::{LinearMeasurement, LinearProcess};

    /// `(probability, dof, quantile)`, from `scipy.stats.chi2.ppf`; 1, 2, 3, 10 and 100 degrees of
    /// freedom agree with the printed tables.
    const TABLE: [(f64, u32, f64); 24] = [
        (0.025, 1, 0.000_982_069_117_175_255_5),
        (0.975, 1, 5.023_886_187_314_888),
        (0.99, 1, 6.634_896_601_021_214_5),
        (0.025, 2, 0.050_635_615_968_579_75),
        (0.975, 2, 7.377_758_908_227_871),
        (0.99, 2, 9.210_340_371_976_18),
        (0.025, 3, 0.215_795_282_623_897_85),
        (0.975, 3, 9.348_403_604_496_148),
        (0.99, 3, 11.344_866_730_144_373),
        (0.001, 19, 5.406_816_017_601_797),
        (0.025, 19, 8.906_516_481_987_971),
        (0.99, 19, 36.190_869_129_270_04),
        (0.001, 20, 5.921_040_745_487_52),
        (0.025, 20, 9.590_777_392_264_867),
        (0.99, 20, 37.566_234_786_625_07),
        (0.025, 100, 74.221_927_474_923_73),
        (0.975, 100, 129.561_197_185_836_6),
        (0.99, 100, 135.806_723_171_026_76),
        (0.001, 1000, 867.479_082_607_277),
        (0.025, 1000, 914.257_153_799_259),
        (0.99, 1000, 1_106.968_994_352_217_4),
        (0.001, 10_000, 9_568.668_495_093_969),
        (0.025, 10_000, 9_724.718_377_389_798),
        (0.99, 10_000, 10_331.933_577_929_449),
    ];

    /// Quantiles far out in both tails, and at the median. Each row is `(dof, below, above)`: the
    /// quantiles with a probability of $2^{-100}$, $2^{-24}$ and $2^{-1}$ below them, and of
    /// $2^{-2}$, $2^{-24}$ and $2^{-53}$ above them. Powers of two are exact in `f32` and `f64`, as is
    /// one minus the last three.
    ///
    /// Computed with mpmath at 60 digits, as the root of its regularized incomplete gamma function
    /// (of the power series, from 33 540 000 degrees of freedom), and rounded to `f64`.
    /// `scipy.stats.chi2` agrees, except for a relative $10^{-6}$ in the far lower tail of the last
    /// two rows. There the Cornish-Fisher expansion agrees with mpmath.
    const TAILS: [(u32, [f64; 3], [f64; 3]); 10] = [
        (
            1,
            [
                9.775_089_540_052_804e-61,
                5.580_589_596_813_821e-15,
                0.454_936_423_119_572_8,
            ],
            [1.323_303_696_931_466, 29.376_217_616_381_933, 68.763_252_211_668_42],
        ),
        (
            2,
            [
                1.577_721_810_442_023_6e-30,
                1.192_092_931_034_950_6e-7,
                1.386_294_361_119_890_6,
            ],
            [2.772_588_722_239_781, 33.271_064_666_877_37, 73.473_601_139_354_2],
        ),
        (
            3,
            [
                2.064_371_008_046_643e-20,
                3.689_584_005_448_79e-5,
                2.365_973_884_375_338,
            ],
            [4.108_344_935_632_317, 36.468_681_286_648_07, 77.396_315_490_620_88],
        ),
        (
            19,
            [
                0.005_884_553_078_838_359,
                1.626_895_426_502_568_4,
                18.337_652_896_756_474,
            ],
            [22.717_806_744_199_855, 71.130_834_067_272_47, 119.997_894_873_333_79],
        ),
        (
            20,
            [0.008_848_731_536_853_007, 1.867_517_337_455_627, 19.337_429_229_428_263],
            [23.827_692_043_030_858, 72.952_179_794_522_56, 122.208_780_338_104_48],
        ),
        (
            31,
            [0.151_785_983_138_140_87, 5.305_481_322_583_144, 30.335_942_458_198_12],
            [35.887_075_862_806_01, 91.940_099_638_086_96, 145.076_942_756_213_04],
        ),
        (
            32,
            [0.179_649_344_401_055_57, 5.677_791_913_198_726_4, 31.335_859_088_634_5],
            [36.972_982_126_683_12, 93.592_362_588_532_61, 147.052_221_641_227_73],
        ),
        (
            1000,
            [569.824_101_879_305_7, 780.946_665_952_014_1, 999.333_412_403_381],
            [1_029.789_814_088_861, 1_255.073_460_481_581_2, 1_412.570_545_810_797_3],
        ),
        (
            33_540_000,
            [33_446_026.123_108_868, 33_496_653.134_002_54, 33_539_999.333_333_336],
            [33_545_523.868_208_963, 33_583_382.911_185_175, 33_607_282.326_751_68],
        ),
        (
            u32::MAX,
            [
                4_293_902_973.233_104_7,
                4_294_476_589.787_870_4,
                4_294_967_294.333_333_5,
            ],
            [4_295_029_807.628_206, 4_295_458_036.257_318_5, 4_295_728_214.673_672],
        ),
    ];

    /// The probabilities of [`TAILS`], in increasing order.
    fn tail_probabilities<T: RealField>() -> ([T; 3], [T; 3]) {
        let power = |exponent: i32| -> T { nalgebra::convert(2.0_f64.powi(exponent)) };
        (
            [-100, -24, -1].map(power),
            [-2, -24, -53].map(|exponent| T::one() - power(exponent)),
        )
    }

    /// A heading with a position beside it: a composite manifold, $SO(2) \times \mathbb{R}^2$.
    #[derive(Clone, Debug)]
    struct HeadingAndPosition<T: RealField> {
        heading: So2<T>,
        position: Vector2<T>,
    }

    impl<T: RealField + Copy> Manifold for HeadingAndPosition<T> {
        type Scalar = T;
        type Dim = U3;
        fn boxplus(&self, delta: &Vector3<T>) -> Self {
            Self {
                heading: self.heading.boxplus(&Vector1::new(delta.x)),
                position: self.position + delta.fixed_rows::<2>(1),
            }
        }
        fn boxminus(&self, base: &Self) -> Vector3<T> {
            let turn = self.heading.boxminus(&base.heading).x;
            let offset = self.position - base.position;
            Vector3::new(turn, offset.x, offset.y)
        }
    }

    /// A full covariance, so that every entry of $P$ matters.
    fn covariance<T: RealField + Copy>() -> Matrix3<T> {
        Matrix3::new(0.5, 0.1, -0.2, 0.1, 0.8, 0.3, -0.2, 0.3, 1.1).map(nalgebra::convert)
    }

    /// $\lvert a - b \rvert$ in `f64`.
    fn difference<T: RealField + Copy>(left: T, right: f64) -> f64 {
        nalgebra::try_convert::<T, f64>(left).map_or(f64::NAN, |left| (left - right).abs())
    }

    /// The NEES at a known tangent error, on any 3-dimensional manifold: moving the estimate by
    /// $e$ must give $e^\top P^{-1} e$, computed here with an explicit inverse.
    fn check_nees_at_known_error<X>(estimate: &X, tolerance: f64)
    where
        X: Manifold<Dim = U3>,
        X::Scalar: RealField + Copy,
    {
        let error = Vector3::new(0.3, -0.2, 0.4);
        let truth = estimate.boxplus(&error.map(nalgebra::convert));
        let inverse = covariance::<f64>().try_inverse().unwrap();
        let expected = (error.transpose() * inverse * error).x;
        let value = nees(estimate, &covariance(), &truth).unwrap();
        assert!(difference(value, expected) < tolerance, "{value} vs {expected}");

        // Two combinations of components, so J is not just a selection.
        let projection = Matrix2x3::new(1.0, 0.0, 0.0, 0.0, 1.0, -2.0);
        let part = projection * error;
        let part_covariance: Matrix2<f64> = projection * covariance::<f64>() * projection.transpose();
        let expected = (part.transpose() * part_covariance.try_inverse().unwrap() * part).x;
        let value = projected_nees::<X, U2>(&projection.map(nalgebra::convert), estimate, &covariance(), &truth);
        assert!(difference(value.unwrap(), expected) < tolerance);
    }

    fn check_every_manifold<T: RealField + Copy>(tolerance: f64) {
        let number = |value: f64| -> T { nalgebra::convert(value) };
        let vector = Vector3::new(number(1.0), number(-2.0), number(0.5));
        check_nees_at_known_error(&vector, tolerance);
        check_nees_at_known_error(&So3::<T, Right>::identity().boxplus(&vector), tolerance);
        // The heading is just short of π, so the error crosses the wrap.
        let composite = HeadingAndPosition {
            heading: So2::from_radians(number(3.0)),
            position: Vector2::new(number(5.0), number(-7.0)),
        };
        check_nees_at_known_error(&composite, tolerance);
    }

    #[test]
    fn nees_is_the_normalized_tangent_error_on_every_manifold() {
        check_every_manifold::<f64>(1e-12);
        check_every_manifold::<f32>(1e-4);
    }

    /// NEES takes the short way round a wrapped heading.
    #[test]
    fn nees_error_is_in_the_tangent_space_at_the_estimate() {
        let (estimate, truth) = (So2::from_radians(3.0), So2::from_radians(-3.0));
        let value = nees(&estimate, &Matrix1::new(1.0), &truth).unwrap();
        assert!((value - (2.0 * PI - 6.0).powi(2)).abs() < 1e-12);
    }

    proptest! {
        /// $x \to D x$, $P \to D P D^\top$: a change of units leaves the NEES alone.
        #[test]
        fn nees_does_not_depend_on_units(
            error in prop::array::uniform3(-3.0..3.0_f64),
            exponents in prop::array::uniform3(-6.0..6.0_f64),
        ) {
            let units = Matrix3::from_diagonal(&Vector3::from(exponents).map(|exponent| 10.0_f64.powf(exponent)));
            let (estimate, truth) = (Vector3::new(1.0, -2.0, 0.5), Vector3::from(error));
            let original = nees(&estimate, &covariance(), &truth).unwrap();
            let rescaled_covariance = units * covariance() * units.transpose();
            let rescaled = nees(&(units * estimate), &rescaled_covariance, &(units * truth)).unwrap();
            prop_assert!((original - rescaled).abs() <= 1e-9 * original.max(1.0));
        }

        /// A quantile grows with the probability.
        #[test]
        fn quantile_is_monotonic(probability in 0.001..0.99_f64, dof in 1..200_u32) {
            let lower = chi_squared_quantile(probability, dof).unwrap();
            let upper = chi_squared_quantile(probability + 0.005, dof).unwrap();
            prop_assert!(0.0 < lower && lower < upper);
        }
    }

    #[test]
    fn nees_reports_a_bad_covariance() {
        let (estimate, truth) = (Vector2::new(0.0, 0.0), Vector2::new(1.0, 1.0));
        let value = |covariance| nees(&estimate, &covariance, &truth);
        assert_eq!(
            value(Matrix2::new(1.0, 2.0, 2.0, 1.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(
            value(Matrix2::new(f64::NAN, 0.0, 0.0, 1.0)),
            Err(FilterError::NonFinite)
        );
        let unknown = Vector2::new(f64::INFINITY, 0.0);
        assert_eq!(
            nees(&estimate, &Matrix2::identity(), &unknown),
            Err(FilterError::NonFinite)
        );
        // A projection that asks for the same direction twice.
        let twice = Matrix2::new(1.0, 0.0, 1.0, 0.0);
        let value = projected_nees(&twice, &estimate, &Matrix2::identity(), &truth);
        assert_eq!(value, Err(FilterError::NotPositiveDefinite));
    }

    /// $P^{-1} e$ overflows here, but the NEES does not: it is $e^2 / P$, near the largest float.
    #[test]
    fn nees_is_finite_where_the_weighted_error_overflows() {
        let double = nees(&Vector1::new(0.0), &Matrix1::new(1e-315_f64), &Vector1::new(1e-4)).unwrap();
        assert!((double / 1e307 - 1.0).abs() < 1e-6, "{double}");
        let single = nees(&Vector1::new(0.0), &Matrix1::new(1e-42_f32), &Vector1::new(0.01)).unwrap();
        assert!((single / 1e38 - 1.0).abs() < 1e-2, "{single}");
        let projected = projected_nees(
            &Matrix1::new(1.0),
            &Vector1::new(0.0),
            &Matrix1::new(1e-315_f64),
            &Vector1::new(1e-4),
        );
        assert_eq!(projected, Ok(double));

        // The NEES itself is past the largest float.
        let beyond = nees(&Vector1::new(0.0), &Matrix1::new(1e-315_f64), &Vector1::new(1.0));
        assert_eq!(beyond, Err(FilterError::NonFinite));
    }

    /// Both triangles of $P$ count, as in [`Dense::new`].
    #[test]
    fn nees_symmetrizes_the_covariance() {
        let (estimate, truth) = (Vector2::new(0.0, 0.0), Vector2::new(1.0, -2.0));
        let lopsided = Matrix2::new(2.0, 0.5, 0.0, 1.0);
        let expected = nees(&estimate, &Dense::new(lopsided).unwrap().dense(), &truth).unwrap();
        for covariance in [lopsided, lopsided.transpose()] {
            assert_eq!(nees(&estimate, &covariance, &truth), Ok(expected));
            let projected = projected_nees(&Matrix2::identity(), &estimate, &covariance, &truth);
            assert_eq!(projected, Ok(expected));
        }
    }

    /// With no rows in $J$ there is no error to measure, but bad inputs are still reported.
    #[test]
    fn projected_nees_checks_its_inputs_when_the_projection_is_empty() {
        let empty = OMatrix::<f64, U0, U2>::zeros();
        let zero = Vector2::new(0.0, 0.0);
        let value = |estimate: Vector2<f64>, covariance: Matrix2<f64>, truth: Vector2<f64>| {
            projected_nees(&empty, &estimate, &covariance, &truth)
        };
        assert_eq!(value(zero, Matrix2::identity(), zero), Ok(0.0));
        for bad in [f64::NAN, f64::INFINITY] {
            let point = Vector2::new(bad, 0.0);
            let covariance = Matrix2::new(1.0, bad, 0.0, 1.0);
            assert_eq!(value(point, Matrix2::identity(), zero), Err(FilterError::NonFinite));
            assert_eq!(value(zero, Matrix2::identity(), point), Err(FilterError::NonFinite));
            assert_eq!(value(zero, covariance, zero), Err(FilterError::NonFinite));
        }
    }

    /// Against mpmath, 30 digits.
    #[test]
    fn tails_match_references() {
        for (value, dof, expected) in [
            (3.0, 2, 0.223_130_160_148_429_83),
            (0.5, 5, 0.992_123_293_232_629_6),
            (30.0, 10, 0.000_856_641_210_775_300_4),
        ] {
            let tail: f64 = super::chi_squared_tail(value, dof).unwrap();
            assert!(
                (tail - expected).abs() < 1e-13 * expected.max(1e-3),
                "{value} {dof}: {tail}"
            );
        }
        // Far below the rounding of one, where one less the lower tail is zero.
        for (value, dof, expected) in [
            (100.0, 2, 1.928_749_847_963_917_8e-22),
            (200.0, 5, 2.840_622_898_641_531_7e-41),
            (1000.0, 3, 1.799_420_876_531_447_7e-216),
        ] {
            let tail: f64 = super::chi_squared_tail(value, dof).unwrap();
            assert!((tail - expected).abs() < 1e-11 * expected, "{value} {dof}: {tail}");
        }
        assert_eq!(super::chi_squared_tail(f64::INFINITY, 3), Ok(0.0));
        assert_eq!(super::chi_squared_tail(f64::NAN, 3), Err(FilterError::InvalidArgument));
        assert_eq!(super::chi_squared_tail(1.0, 0), Err(FilterError::InvalidArgument));
    }

    /// Against the series summed by mpmath, 30 digits.
    #[test]
    fn noncentral_tails_match_references() {
        for (value, dof, noncentrality, expected) in [
            (3.0, 1, 2.0, 0.623_868_949_278_209_7),
            (11.34, 3, 15.0, 0.215_954_517_670_850_8),
            (40.0, 12, 30.0, 0.464_549_539_181_039_26),
            (9.21, 2, 0.5, 0.976_622_138_205_539_4),
        ] {
            let below: f64 = super::noncentral_lower_tail(&value, dof, &noncentrality).unwrap();
            assert!(
                (below - expected).abs() < 1e-12,
                "{value} {dof} {noncentrality}: {below}"
            );
        }
        // With a noncentrality whose first Poisson weight is tiny, or zero in `f32`.
        for (value, dof, noncentrality, expected) in [
            (400.0, 1, 470.0, 0.046_528_936_798_737),
            (1500.0, 3, 1600.0, 0.097_561_002_890_973_3),
            (2000.0, 6, 1800.0, 0.987_375_142_313_544_8),
            (30.0, 2, 200.0, 1.393_783_311_891_022_7e-18),
        ] {
            let below: f64 = super::noncentral_lower_tail(&value, dof, &noncentrality).unwrap();
            assert!(
                (below - expected).abs() < 1e-11 * expected.max(1e-3),
                "{value} {dof} {noncentrality}: {below}"
            );
        }
        for (value, dof, noncentrality, expected) in [
            (400.0_f32, 1, 470.0_f32, 0.046_528_94_f32),
            (1500.0, 3, 1600.0, 0.097_561),
            (2000.0, 6, 1800.0, 0.987_375_1),
        ] {
            let below = super::noncentral_lower_tail(&value, dof, &noncentrality).unwrap();
            assert!(
                (below - expected).abs() < 2e-4,
                "{value} {dof} {noncentrality}: {below}"
            );
        }
        // Without a noncentrality it is the central one.
        let central: f64 = super::noncentral_lower_tail(&7.0, 4, &0.0).unwrap();
        assert!((central - (1.0 - super::chi_squared_tail(7.0, 4).unwrap())).abs() < 1e-14);
    }

    #[test]
    fn quantiles_match_tables() {
        for (probability, dof, expected) in TABLE {
            let double = chi_squared_quantile(probability, dof).unwrap();
            assert!(
                (double - expected).abs() < 1e-9 * expected,
                "f64 {probability} {dof}: {double}"
            );
            let single: f32 = chi_squared_quantile(nalgebra::convert(probability), dof).unwrap();
            assert!(
                difference(single, expected) < 1e-4 * expected,
                "f32 {probability} {dof}: {single}"
            );
        }
    }

    /// With two degrees of freedom the quantile has a closed form, $-2 \ln(1 - p)$.
    #[test]
    fn quantile_with_two_degrees_of_freedom_is_exponential() {
        for probability in [1e-6, 0.01, 0.3, 0.9, 0.999, 1.0 - 1e-9] {
            let expected = -2.0 * f64::ln_1p(-probability);
            let quantile = chi_squared_quantile(probability, 2).unwrap();
            assert!(
                (quantile - expected).abs() < 1e-6 * expected,
                "{probability}: {quantile}"
            );
        }
    }

    #[test]
    fn invalid_probability_or_dof_is_an_error() {
        for probability in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert_eq!(chi_squared_quantile(probability, 1), Err(FilterError::InvalidArgument));
            assert_eq!(chi_squared_bounds(1, 1, probability), Err(FilterError::InvalidArgument));
        }
        assert_eq!(chi_squared_quantile(0.5, 0), Err(FilterError::InvalidArgument));
        assert_eq!(chi_squared_bounds(0, 1, 0.5), Err(FilterError::InvalidArgument));
        assert_eq!(chi_squared_bounds(1, 0, 0.5), Err(FilterError::InvalidArgument));
        assert_eq!(chi_squared_bounds(u32::MAX, 2, 0.5), Err(FilterError::InvalidArgument));
    }

    /// The last `f32` before 1 either has a quantile or says that it has none; it never hangs or
    /// returns a value that is not finite.
    #[test]
    fn probability_next_to_one_is_finite_or_an_error() {
        for dof in [1, 2, 19, 20, 1000] {
            let quantile = chi_squared_quantile(1.0 - f32::EPSILON / 2.0, dof);
            assert!(quantile.map_or_else(|error| error == FilterError::NotConverged, f32::is_finite));
        }
    }

    /// Tiny probabilities, probabilities next to 1, and from one degree of freedom to the most a `u32`
    /// holds.
    #[test]
    fn quantiles_far_out_in_the_tails_match_references() {
        fn check<T: RealField + Copy>(tolerance: f64, smallest: f64) {
            let (below, above) = tail_probabilities::<T>();
            for (dof, expected_below, expected_above) in TAILS {
                let lower = below.into_iter().zip(expected_below);
                let upper = above.into_iter().zip(expected_above);
                for (probability, expected) in lower.chain(upper) {
                    let quantile = chi_squared_quantile(probability, dof);
                    if probability == T::one() {
                        assert_eq!(quantile, Err(FilterError::InvalidArgument)); // 1 - 2⁻⁵³ in f32.
                    } else if expected < smallest {
                        assert_eq!(quantile, Err(FilterError::NotConverged)); // Underflow.
                    } else {
                        let error = quantile.map_or(f64::NAN, |quantile| difference(quantile, expected));
                        assert!(
                            error < tolerance * expected,
                            "{probability} {dof}: {quantile:?} vs {expected}"
                        );
                    }
                }
            }
        }
        check::<f64>(1e-13, f64::MIN_POSITIVE);
        check::<f32>(1e-5, f64::from(f32::MIN_POSITIVE));
    }

    /// $\chi^2_1(p) \to \pi p^2 / 2$ and $\chi^2_2(p) \to 2 p$ as $p \to 0$.
    #[test]
    fn a_tiny_probability_has_an_accurate_quantile_or_none() {
        for probability in [1e-30, 1e-35, 1e-70, 1e-150] {
            let quantile = chi_squared_quantile(probability, 1).unwrap();
            let expected = PI / 2.0 * probability * probability;
            assert!((quantile / expected - 1.0).abs() < 1e-12, "{probability}: {quantile}");
            let quantile = chi_squared_quantile(probability, 2).unwrap();
            assert!(
                (quantile / (2.0 * probability) - 1.0).abs() < 1e-12,
                "{probability}: {quantile}"
            );
        }
        // Too small for the scalar: about 10⁻⁴⁰⁰, and 10⁻⁶⁰ in f32.
        assert_eq!(chi_squared_quantile(1e-200, 1), Err(FilterError::NotConverged));
        assert_eq!(chi_squared_quantile(1e-30_f32, 1), Err(FilterError::NotConverged));
        assert_eq!(
            chi_squared_quantile(f64::from_bits(1), 1),
            Err(FilterError::NotConverged)
        );
    }

    /// In `f32`, adding 1 to $k/2$ stops advancing at $2^{24}$; the quantile must not depend on it.
    #[test]
    fn single_precision_has_quantiles_for_every_dof() {
        // mpmath, for the f32 nearest to 0.99.
        let quantile = chi_squared_quantile(0.99_f32, 33_540_000).unwrap();
        assert!(difference(quantile, 33_559_056.287_117) <= 4.0, "{quantile}");
        // From 2¹⁰ to beyond 2³¹, against f64. For the last two, f32 rounds the median past the mean.
        let sweep = (8..30).flat_map(|shift| [4_u32, 5, 6, 7].map(|scale| (scale << shift) + 1));
        for dof in sweep.chain([29_527_082, 51_367_421]) {
            for probability in [0.01_f32, 0.3, 0.499_999, 0.5, 0.500_001, 0.7, 0.99] {
                let single = chi_squared_quantile(probability, dof).unwrap();
                let double = chi_squared_quantile(f64::from(probability), dof).unwrap();
                assert!(
                    difference(single, double) < 5e-7 * double,
                    "{probability} {dof}: {single} vs {double}"
                );
            }
        }
    }

    /// A quantile grows with the probability and with the degrees of freedom, also
    /// across the median, where the tail to solve for changes, and wherever Stirling's series
    /// takes over.
    #[test]
    fn quantiles_increase_over_a_grid() {
        fn check<T: RealField + Copy>(smallest_above: i32) {
            let power = |exponent: i32| -> T { nalgebra::convert(2.0_f64.powi(exponent)) };
            let below = (-50..-5).map(power);
            let middle = (2..63).map(|step| nalgebra::convert::<f64, T>(f64::from(step) / 64.0));
            let above = (smallest_above..-5).rev().map(|exponent| T::one() - power(exponent));
            let probabilities = || below.clone().chain(middle.clone()).chain(above.clone());
            let few = 1..=100_u32;
            // Neighbors, further apart where f32 cannot tell them from each other.
            let many = [
                300,
                301,
                3_000,
                3_001,
                30_000,
                30_001,
                300_000,
                300_001,
                1 << 24,
                1 << 25,
                1 << 31,
            ];
            let mut previous_dof = [T::zero(); 160];
            for dof in few.chain(many) {
                let mut previous = T::zero();
                for (probability, fewer) in probabilities().zip(previous_dof.iter_mut()) {
                    let quantile = chi_squared_quantile(probability, dof).unwrap();
                    assert!(
                        quantile > previous,
                        "{probability} {dof}: {quantile} is not above {previous}"
                    );
                    assert!(
                        quantile > *fewer,
                        "{probability} {dof}: {quantile} is not above {fewer}"
                    );
                    previous = quantile;
                    *fewer = quantile;
                }
            }
        }
        check::<f64>(-53);
        check::<f32>(-24);
    }

    /// The 20-dof quantile was once below the 19-dof one, from a Stirling series cut too short.
    #[test]
    fn quantiles_next_to_one_do_not_drop_between_19_and_20_dof() {
        // mpmath, for the f64 nearest to 1 - 10⁻¹⁵.
        let quantile = |dof| chi_squared_quantile(1.0 - 1e-15, dof).unwrap();
        let (fewer, more): (f64, f64) = (quantile(19), quantile(20));
        assert!((fewer - 114.876_025_828_348_1).abs() < 1e-11, "{fewer}");
        assert!((more - 117.053_086_320_903_25).abs() < 1e-11, "{more}");
    }

    /// $e^{-y}$ underflows in `f32` from $y = 104$, where a small $k$ still has a tail to resolve.
    #[test]
    fn single_precision_next_to_one_does_not_underflow() {
        for dof in 1..=40 {
            for gap in [f32::EPSILON / 2.0, f32::EPSILON, 4.0 * f32::EPSILON] {
                let single = chi_squared_quantile(1.0 - gap, dof).unwrap();
                let double = chi_squared_quantile(1.0 - f64::from(gap), dof).unwrap();
                assert!(
                    difference(single, double) < 1e-5 * double,
                    "{gap} {dof}: {single} vs {double}"
                );
            }
        }
        let far = log_gamma_density(&105.0_f32, &5.0, &stirling_correction(&5.0));
        // ln(105⁵ e⁻¹⁰⁵ / 4!)
        assert!(
            (far - (5.0 * 105.0_f32.ln() - 105.0 - 24.0_f32.ln())).abs() < 1e-4,
            "{far}"
        );
    }

    /// $(1 + p)/2$ rounds to 1 for the last $p$ before 1, but both tails exist.
    #[test]
    fn bounds_exist_for_every_probability_inside_zero_and_one() {
        // mpmath, for ten samples of one degree of freedom.
        let (lower, upper) = chi_squared_bounds(10, 1, 1.0 - f64::EPSILON / 2.0).unwrap();
        assert!((lower / 0.000_292_312_967_248_359_5 - 1.0).abs() < 1e-13, "{lower}");
        assert!((upper / 9.995_998_923_289_72 - 1.0).abs() < 1e-13, "{upper}");
        let (lower, upper) = chi_squared_bounds(10, 1, 1.0 - f32::EPSILON / 2.0).unwrap();
        assert!(difference(lower / 0.016_507_628, 1.0) < 1e-5, "{lower}");
        assert!(difference(upper / 5.513_473, 1.0) < 1e-5, "{upper}");
        // At the other end the interval shrinks to the median, and its ends keep their order.
        for dof in [1, 2, 14, 23, 151, 3_372_051] {
            for probability in [1e-20, 1e-12, 1e-7] {
                let (lower, upper) = chi_squared_bounds(1, dof, probability).unwrap();
                assert!(
                    lower <= upper && upper < lower * (1.0 + 1e-6),
                    "f64 {probability} {dof}"
                );
                let (lower, upper): (f32, f32) = chi_squared_bounds(1, dof, nalgebra::convert(probability)).unwrap();
                assert!(
                    lower <= upper && upper < lower * (1.0 + 1e-5),
                    "f32 {probability} {dof}"
                );
            }
        }
    }

    #[test]
    fn bounds_match_tables() {
        // χ²₁₀₀(0.025) = 74.2219 and χ²₁₀₀(0.975) = 129.5612, over 50 samples of 2.
        let (lower, upper) = chi_squared_bounds(50, 2, 0.95).unwrap();
        assert!((lower - 74.221_927_474_923_72 / 50.0_f64).abs() < 1e-9);
        assert!((upper - 129.561_197_188_835_9 / 50.0_f64).abs() < 1e-9);
    }

    #[test]
    fn running_mean_refuses_bad_values_and_a_full_count() {
        let mut average = RunningMean::<f64>::default();
        assert_eq!((average.mean(), average.count()), (None, 0));
        average.update(1.0).unwrap();
        average.update(4.0).unwrap();
        assert_eq!(average.update(f64::INFINITY), Err(FilterError::NonFinite));
        assert_eq!((average.mean(), average.count()), (Some(2.5), 2));
        average.reset();
        assert_eq!(average.mean(), None);

        let mut full = RunningMean {
            sum: 1.0,
            count: u32::MAX,
        };
        let before = full;
        assert_eq!(full.update(1.0), Err(FilterError::BufferFull));
        assert_eq!(full, before);
    }

    /// Average NEES at the last step over 400 runs, and average NIS over every step of them, for a
    /// Kalman filter that claims `claimed` times the measurement variance there really is.
    fn random_walk_averages(claimed: f64) -> (RunningMean<f64>, RunningMean<f64>) {
        use rand_pcg::Pcg64Mcg;

        use crate::model::standard_normal;

        let (process_variance, sensor_variance) = (0.1_f64, 1.0_f64);
        let walk = LinearProcess::new(
            Matrix1::new(1.0),
            SMatrix::<f64, 1, 1>::zeros(),
            Matrix1::new(process_variance),
        )
        .unwrap();
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(claimed * sensor_variance)).unwrap();
        let mut rng = Pcg64Mcg::new(11);
        let mut noise = |variance: f64| standard_normal::<f64, _>(&mut rng) * variance.sqrt();
        let (mut nees_average, mut nis_average) = (RunningMean::new(), RunningMean::new());
        for _ in 0..400 {
            let mut truth = noise(1.0);
            let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0)).unwrap()).unwrap();
            for _ in 0..30 {
                truth += noise(process_variance);
                filter.predict(&walk, &Vector1::zeros()).unwrap();
                let reading = Vector1::new(truth + noise(sensor_variance));
                nis_average
                    .update(filter.update(&sensor, &reading).unwrap().nis())
                    .unwrap();
            }
            // One NEES per run, so the samples are independent.
            let belief = filter.belief();
            let value = nees(belief.mean(), &belief.covariance().dense(), &Vector1::new(truth)).unwrap();
            nees_average.update(value).unwrap();
        }
        (nees_average, nis_average)
    }

    /// Where an average falls: `Less` below its 99.9% bounds, `Equal` inside, `Greater` above.
    fn side(average: &RunningMean<f64>) -> Ordering {
        let (lower, upper) = chi_squared_bounds(average.count(), 1, 0.999).unwrap();
        let mean = average.mean().unwrap();
        if mean < lower {
            Ordering::Less
        } else if mean > upper {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    #[test]
    fn bounds_separate_consistent_filters_from_the_others() {
        for (claimed, expected) in [(1.0, Ordering::Equal), (0.25, Ordering::Greater), (4.0, Ordering::Less)] {
            let (nees_average, nis_average) = random_walk_averages(claimed);
            assert_eq!(
                side(&nees_average),
                expected,
                "NEES, claiming {claimed} times the variance"
            );
            assert_eq!(
                side(&nis_average),
                expected,
                "NIS, claiming {claimed} times the variance"
            );
        }
    }
}
