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
//! For a consistent filter both are $\chi^2$-distributed, the NEES with $n$ degrees of freedom and
//! the NIS with $m$, whatever the state means and whatever its units:
//!
//! - [`nees`] — the NEES of a whole state, and [`projected_nees`] of part of one
//! - [`chi_squared_quantile`] — the value one sample stays below, for a gate or a one-sided check
//! - [`chi_squared_bounds`] — where the average of many samples should lie
//! - [`RunningMean`] — that average, from a sum and a count
//!
//! # When the bounds hold
//!
//! [`chi_squared_bounds`] assumes **independent** samples:
//!
//! - The NIS over the steps of one run: independent for a consistent filter.
//! - The NEES at one step over many independent runs: independent.
//! - The NEES over the steps of one run: **not** independent. The error at one step carries over to
//!   the next, so the average spreads wider than the bounds, and even a consistent filter falls
//!   outside them more often than the stated probability.
//!
//! # Cost
//!
//! Compute a quantile once, when setting up, and keep it: it is a bisection over a series, hundreds
//! of times the cost of the comparison it is for. The other functions are cheap enough for every step.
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
/// The NEES, $\chi^2_n$-distributed for a consistent filter.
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
/// The NEES of the part, $\chi^2_k$-distributed for a consistent filter.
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
/// The NIS of a consistent filter's measurement of dimension $m$ is below $\chi^2_m(p)$ with
/// probability $p$, so this is the threshold for a gate that passes that share of good
/// measurements.
///
/// Found by bisection over the series. Use it for setup, not for every step.
///
/// # Accuracy
///
/// Checked against SciPy for $p$ from 0.001 to 0.999: the relative error is below $10^{-9}$ in
/// `f64` and $10^{-4}$ in `f32`. Nearer to 1, an `f32` cannot resolve the tail, and the error grows
/// to several percent and more, so compute such a quantile in `f64` and round the result.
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
/// [`FilterError::NotConverged`] if $p$ is too close to 1 for the scalar to tell them apart, or if
/// $k$ is too large for it: beyond about $10^7$ in `f32` and $10^8$ in `f64`.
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
    let two: T = nalgebra::convert(2.0);
    let is_below_quantile = move |value: &T| {
        let cdf = chi_squared_cdf(value, dof)?;
        if cdf.is_finite() {
            Ok(cdf < probability)
        } else {
            Err(FilterError::NotConverged) // The bracket ran past what the scalar can represent.
        }
    };
    let mut lower = T::zero();
    let mut upper = quantile_upper_bound(&is_below_quantile, dof)?;
    for _ in 0..MAX_BISECTIONS {
        let middle = lower.clone() + (upper.clone() - lower.clone()) / two.clone();
        if middle <= lower || middle >= upper {
            break; // No scalar is left between the two.
        }
        if is_below_quantile(&middle)? {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Ok(upper)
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
/// with probability $p$. An average above the upper bound means the filter is overconfident, and
/// one below the lower bound that it is underconfident. The bounds hold for the NIS over steps and
/// for the NEES over runs, but not for the NEES over the steps of one run; see the
/// [module docs](self#when-the-bounds-hold).
///
/// Costs two [`chi_squared_quantile`]s. Use it for setup, not for every step.
///
/// # Arguments
///
/// * `samples` - The number of samples averaged, $N$, at least 1.
/// * `dof` - The degrees of freedom of each sample, $k$, at least 1: $n$ for the NEES, $m$ for the
///   NIS.
/// * `probability` - The probability $p$ that a consistent filter's average is inside, in $(0, 1)$.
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
    if probability <= T::zero() {
        return Err(FilterError::InvalidArgument); // Or the two tails would swap places.
    }
    let total_dof = samples.checked_mul(dof).ok_or(FilterError::InvalidArgument)?;
    let count = T::from_u32(samples).ok_or(FilterError::NonFinite)?;
    let tail = (T::one() - probability) / nalgebra::convert(2.0);
    let lower = chi_squared_quantile(tail.clone(), total_dof)?;
    let upper = chi_squared_quantile(T::one() - tail, total_dof)?;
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

/// Halvings of the bracket in [`chi_squared_quantile`]; it usually runs out of scalars first.
const MAX_BISECTIONS: u32 = 200;

/// Doublings of the first step in [`quantile_upper_bound`], out to 128 standard deviations.
const MAX_DOUBLINGS: u32 = 8;

/// Terms of the series in [`incomplete_gamma_series`]. It needs about $\sqrt{k}$ times ten.
const MAX_TERMS: u32 = 200_000;

/// From this many degrees of freedom, [`chi_squared_cdf`] uses Stirling's series.
const STIRLING_DOF: u32 = 20;

/// A value that is not below the quantile of $\chi^2_k$ that `is_below_quantile` tests for.
///
/// Steps up from the mean, $k$, by a standard deviation, $\sqrt{2k}$, doubling the step until the
/// test fails.
fn quantile_upper_bound<T: RealField>(
    is_below_quantile: &impl Fn(&T) -> Result<bool, FilterError>,
    dof: u32,
) -> Result<T, FilterError> {
    let two: T = nalgebra::convert(2.0);
    let mean = T::from_u32(dof).ok_or(FilterError::NonFinite)?;
    let mut step = (two.clone() * mean.clone()).sqrt();
    for _ in 0..MAX_DOUBLINGS {
        let candidate = mean.clone() + step.clone();
        if !is_below_quantile(&candidate)? {
            return Ok(candidate);
        }
        step *= two.clone();
    }
    Err(FilterError::NotConverged)
}

/// The probability that a $\chi^2_k$ sample is below $q > 0$.
///
/// ```math
/// P\!\left(\tfrac{k}{2}, \tfrac{q}{2}\right) = \frac{y^a e^{-y}}{\Gamma(a + 1)}
///     \sum_{j=0}^{\infty} \frac{y^j}{(a + 1) \cdots (a + j)}, \qquad a = \tfrac{k}{2},\ y = \tfrac{q}{2}
/// ```
fn chi_squared_cdf<T: RealField>(value: &T, dof: u32) -> Result<T, FilterError> {
    let half: T = nalgebra::convert(0.5);
    let shape = T::from_u32(dof).ok_or(FilterError::NonFinite)? * half.clone();
    let half_value = value.clone() * half;
    let density = if dof < STIRLING_DOF {
        gamma_density_by_product(&half_value, dof)
    } else {
        gamma_density_by_stirling(&half_value, &shape)
    };
    Ok(density * incomplete_gamma_series(&half_value, &shape)?)
}

/// $\sum_{j=0}^{\infty} y^j / \big((a + 1) \cdots (a + j)\big)$, all of whose terms are positive.
fn incomplete_gamma_series<T: RealField>(half_value: &T, shape: &T) -> Result<T, FilterError> {
    let (mut term, mut sum) = (T::one(), T::one());
    let mut denominator = shape.clone();
    for _ in 0..MAX_TERMS {
        denominator += T::one();
        term *= half_value.clone() / denominator.clone();
        sum += term.clone();
        if term <= sum.clone() * T::default_epsilon() {
            return Ok(sum);
        }
    }
    Err(FilterError::NotConverged)
}

/// $y^a e^{-y} / \Gamma(a + 1)$ for $a = k/2$, from $\Gamma(a + 1) = a \Gamma(a)$.
///
/// ```math
/// \frac{y^0 e^{-y}}{\Gamma(1)} = e^{-y}, \qquad
/// \frac{y^{1/2} e^{-y}}{\Gamma(3/2)} = 2 \sqrt{y / \pi}\, e^{-y}
/// ```
fn gamma_density_by_product<T: RealField>(half_value: &T, dof: u32) -> T {
    let decay = (-half_value.clone()).exp();
    let (mut density, mut shape) = if dof.is_multiple_of(2) {
        (decay, T::zero())
    } else {
        let two: T = nalgebra::convert(2.0);
        let root = (half_value.clone() / T::pi()).sqrt();
        (two * root * decay, nalgebra::convert(0.5))
    };
    for _ in 0..dof / 2 {
        shape += T::one();
        density *= half_value.clone() / shape.clone();
    }
    density
}

/// $y^a e^{-y} / \Gamma(a + 1)$ for a large $a$, by Stirling's series.
///
/// Written with $\mu = (y - a) / a$, so that the large terms $a \ln y$, $y$ and $\ln \Gamma$ cancel
/// on paper rather than in rounding, which matters in `f32`:
///
/// ```math
/// \frac{y^a e^{-y}}{\Gamma(a + 1)}
///     = \frac{1}{\sqrt{2 \pi a}} \exp\!\big({-a} (\mu - \ln(1 + \mu)) - \delta(a)\big), \qquad
/// \delta(a) = \frac{1}{12 a} - \frac{1}{360 a^3} + \frac{1}{1260 a^5} - \frac{1}{1680 a^7} + \cdots
/// ```
fn gamma_density_by_stirling<T: RealField>(half_value: &T, shape: &T) -> T {
    let deviation = (half_value.clone() - shape.clone()) / shape.clone();
    let exponent = shape.clone() * (deviation.clone() - deviation.ln_1p());
    let inverse = T::one() / shape.clone();
    let inverse_square = inverse.clone() * inverse.clone();
    // δ(a), by Horner's rule in 1/a².
    let correction = [-1.0 / 1680.0, 1.0 / 1260.0, -1.0 / 360.0, 1.0 / 12.0]
        .into_iter()
        .fold(T::zero(), |sum, coefficient| {
            sum * inverse_square.clone() + nalgebra::convert(coefficient)
        })
        * inverse;
    (-exponent - correction).exp() / (T::two_pi() * shape.clone()).sqrt()
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;
    use core::f64::consts::PI;

    use nalgebra::{
        Matrix1, Matrix2, Matrix2x3, Matrix3, OMatrix, RealField, SMatrix, U0, U2, U3, Vector1, Vector2, Vector3,
    };
    use proptest::prelude::*;

    use super::{FilterError, Manifold, RunningMean, chi_squared_bounds, chi_squared_quantile, nees, projected_nees};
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
