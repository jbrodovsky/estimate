//! Ensemble filters: the ensemble Kalman filter (EnKF).
//!
//! An EnKF represents a Gaussian belief by $N$ ensemble members $x^i$ and computes the Kalman
//! update from ensemble statistics, so it never forms or factors an $n \times n$ covariance. It is
//! the standard method when the state is large (a discretized field, a chaotic system, an
//! epidemic model with many compartments) and $N \ll n$ members are affordable where $n^2$
//! entries are not.
//!
//! ```math
//! \begin{aligned}
//! \text{predict:}\quad & x^{i-} \sim p(\cdot \mid x^i, u) \quad \text{(via SampleProcess)} \\
//! \text{anomalies:}\quad & a^i = x^{i-} \boxminus \bar x^-, \qquad \zeta^i = h(x^{i-}) \boxminus \bar z \\
//! \text{statistics:}\quad & P_{xz} = \tfrac{1}{N-1} \textstyle\sum_i a^i (\zeta^i)^\top, \qquad
//!   S = \tfrac{1}{N-1} \textstyle\sum_i \zeta^i (\zeta^i)^\top + R, \qquad K = P_{xz} S^{-1} \\
//! \text{perturbed observations:}\quad & x^i = x^{i-} \boxplus K \left( (z \boxminus h(x^{i-})) + v^i \right),
//!   \qquad v^i \sim \mathcal{N}(0, R)
//! \end{aligned}
//! ```
//!
//! $\bar x^-$ and $\bar z$ are manifold means ([`weighted_mean`]), so the members can live on any
//! [`Manifold`]. The [`Analysis`] scheme picks the update: perturbed observations (stochastic) or
//! the serial ensemble adjustment Kalman filter (deterministic).
//!
//! - **Storage** follows the particle filter's: any `S: AsRef<[X]> + AsMut<[X]> + Clone`, a
//!   fixed-size array ([`EnsembleArray`]) without an allocator, or a caller's own `Vec<X>`. The
//!   update never allocates: $P_{xz}$ ($n \times m$) and $S$ ($m \times m$) are built by rank-one updates.
//! - **Cost** per update is $O(N n m + m^3)$ plus $O(N)$ evaluations of $h$ per mean iteration
//!   (perturbed observations) or per observed component (adjustment); $h$ is re-evaluated rather
//!   than cached, so nothing is allocated.
//! - **Inflation.** A small ensemble underestimates its own spread and then ignores measurements.
//!   Multiplicative inflation $x^i \leftarrow \bar x \boxplus \gamma (x^i \boxminus \bar x)$,
//!   $\gamma \ge 1$, is applied after every predict.
//! - **Randomness.** The filter owns its random number generator, as the particle filter does.
//!
//! # Examples
//!
//! A random walk observed directly, with 100 members in a fixed-size array:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::ensemble::{EnsembleArray, EnsembleKalmanFilter};
//! use estimate::filter::{Estimate, Predict, Update};
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, Vector1};
//! use rand_pcg::Pcg64Mcg;
//!
//! // x' = x + w, w ~ N(0, 0.1); z = x + v, v ~ N(0, 0.5).
//! let motion = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.1))?;
//! let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?;
//!
//! // Start spread over [-2, 2).
//! let members: EnsembleArray<Vector1<f64>, 100> =
//!     core::array::from_fn(|index| Vector1::new(-2.0 + 0.04 * index as f64));
//! let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))?;
//! for measurement in [0.9, 1.1, 1.0, 0.95] {
//!     filter.predict(&motion, &Vector1::new(0.0))?;
//!     filter.update(&sensor, &Vector1::new(measurement))?;
//! }
//! assert!((filter.estimate()?.x - 1.0).abs() < 0.3);
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, DimName, OMatrix, OVector, RealField};
use rand_core::Rng;

use crate::FilterError;
use crate::covariance::{Gain, ObservedDirections, check_inflation, symmetrize};
use crate::filter::{Estimate, Filter, InflateObserved, Predict, Update};
use crate::gaussian::GaussianReport;
use crate::manifold::{Manifold, MeanOptions, Tangent, weighted_mean};
use crate::model::{GaussianMeasurement, SampleProcess, semidefinite_cholesky, standard_normal};

/// Ensemble members in a fixed-size array: no allocator needed.
///
/// # Examples
///
/// ```
/// use estimate::ensemble::EnsembleArray;
/// use estimate::nalgebra::Vector2;
///
/// let members: EnsembleArray<Vector2<f64>, 3> = [Vector2::zeros(), Vector2::x(), Vector2::y()];
/// assert_eq!(members.len(), 3);
/// ```
pub type EnsembleArray<X, const N: usize> = [X; N];

/// How an [`EnsembleKalmanFilter`] turns the ensemble statistics into updated members.
///
/// Both share the predict step, the storage and the reported $\log p(z_k \mid z_{1:k-1})$.
///
/// # Examples
///
/// ```
/// use estimate::ensemble::Analysis;
///
/// assert_eq!(Analysis::default(), Analysis::PerturbedObservations);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Analysis {
    /// The stochastic EnKF: each member moves toward its own perturbed copy of the measurement.
    ///
    /// $x^i \boxplus K ((z \boxminus h(x^i)) + v^i)$ with $v^i \sim \mathcal{N}(0, R)$.
    /// Simple, and correct in distribution, but the perturbations add sampling noise. On a rotation
    /// group, $z \boxminus h(x^i)$ turns the way the ensemble mean's innovation $z \boxminus \bar z$
    /// does, even where that is not the shortest way for a single member.
    #[default]
    PerturbedObservations,
    /// The ensemble adjustment Kalman filter (EAKF), deterministic and serial.
    ///
    /// The measurement is whitened with $R = L L^\top$ about the mean prediction $\bar z$, then each
    /// component $y = (L^{-1} (h(x) \boxminus \bar z))_j$ (observed value
    /// $d = (L^{-1} (z \boxminus \bar z))_j$, variance $1$) is assimilated in turn. The observed
    /// ensemble is shifted and shrunk to the exact scalar posterior,
    ///
    /// ```math
    /// \sigma_a^2 = \frac{\sigma^2}{\sigma^2 + 1}, \qquad
    /// \bar y_a = \frac{\bar y + \sigma^2 d}{\sigma^2 + 1}, \qquad
    /// \Delta y^i = \bar y_a + \frac{\sigma_a}{\sigma} (y^i - \bar y) - y^i,
    /// ```
    ///
    /// and each member moves by regression, $x^i \boxplus \frac{\operatorname{cov}(x, y)}{\sigma^2}
    /// \Delta y^i$, computed without the division by $\sigma^2$. No perturbations, so less sampling
    /// noise at small $N$; the variant used in epidemic forecasting. A correlated $R$ is handled by
    /// the whitening, but a singular one is [`FilterError::NotPositiveDefinite`]. An ensemble so
    /// wide next to the noise that $\sigma^2$ overflows is [`FilterError::NonFinite`].
    Adjustment,
}

/// The ensemble Kalman filter.
///
/// See the [module docs](self) for the equations and the [`Analysis`] schemes. Its
/// [`Belief`](Filter::Belief) is the member storage `S`, and its [`Estimate`] is the members'
/// manifold mean. [`Predict`] needs only [`SampleProcess`] and [`Update`] only
/// [`GaussianMeasurement`]: no Jacobians.
///
/// On `Err` the members are unchanged, but the random number generator may have advanced.
///
/// # Examples
///
/// An ensemble in a `Vec` with the adjustment update and some inflation:
///
/// ```
/// use estimate::FilterError;
/// use estimate::ensemble::{Analysis, EnsembleKalmanFilter};
/// use estimate::filter::{Estimate, Predict, Update, UpdateReport};
/// use estimate::model::{LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{Matrix1x2, Matrix1, Matrix2, Matrix2x1, Vector1, Vector2};
/// use rand_pcg::Pcg64Mcg;
///
/// // Constant velocity, position measured.
/// let motion = LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), Matrix2x1::zeros(), Matrix2::identity() * 0.01)?;
/// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;
///
/// let members: Vec<_> = (0..40).map(|index| Vector2::new(f64::from(index % 5) - 2.0, f64::from(index % 3) - 1.0)).collect();
/// let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(7))?
///     .with_analysis(Analysis::Adjustment)
///     .with_inflation(1.02)?;
/// let mut log_evidence = 0.0;
/// for (step, position) in [1.0, 2.1, 2.9, 4.0, 5.1].into_iter().enumerate() {
///     filter.predict(&motion, &Vector1::zeros())?;
///     log_evidence += filter.update(&sensor, &Vector1::new(position))?.log_marginal_likelihood();
/// }
/// let estimate = filter.estimate()?;
/// assert!((estimate.x - 5.0).abs() < 0.5 && (estimate.y - 1.0).abs() < 0.5);
/// assert!(log_evidence.is_finite());
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnsembleKalmanFilter<X: Manifold, S, R>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    members: S,
    rng: R,
    analysis: Analysis,
    inflation: X::Scalar,
    mean_options: MeanOptions<X::Scalar>,
}

impl<T, X, S, R> EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[X]> + AsMut<[X]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// An ensemble Kalman filter from initial members and a random number generator.
    ///
    /// The analysis is [`Analysis::PerturbedObservations`], with no inflation and the default
    /// [`MeanOptions`].
    ///
    /// # Arguments
    ///
    /// * `members` - At least two members, samples of the initial belief.
    /// * `rng` - The random number generator, owned by the filter.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] with fewer than two members (the sample covariance needs
    /// $N - 1 > 0$), and [`FilterError::NonFinite`] for a NaN or infinite member.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::ensemble::EnsembleKalmanFilter;
    /// use estimate::nalgebra::Vector1;
    /// use rand_pcg::Pcg64Mcg;
    ///
    /// assert!(EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0)).is_ok());
    /// assert_eq!(
    ///     EnsembleKalmanFilter::new([Vector1::new(0.0)], Pcg64Mcg::new(0)).err(),
    ///     Some(FilterError::Degenerate)
    /// );
    /// ```
    pub fn new(members: S, rng: R) -> Result<Self, FilterError> {
        let slice = members.as_ref();
        if slice.len() < 2 {
            return Err(FilterError::Degenerate);
        }
        for member in slice {
            check_state(member)?;
        }
        Ok(Self {
            members,
            rng,
            analysis: Analysis::default(),
            inflation: T::one(),
            mean_options: MeanOptions::default(),
        })
    }

    /// The same filter with another analysis scheme.
    ///
    /// # Arguments
    ///
    /// * `analysis` - How updates move the members.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::ensemble::{Analysis, EnsembleKalmanFilter};
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?
    ///     .with_analysis(Analysis::Adjustment);
    /// assert_eq!(filter.analysis(), Analysis::Adjustment);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub const fn with_analysis(mut self, analysis: Analysis) -> Self {
        self.analysis = analysis;
        self
    }

    /// The same filter with multiplicative inflation $\gamma$ after every predict.
    ///
    /// ```math
    /// x^i \leftarrow \bar x \boxplus \gamma \left( x^i \boxminus \bar x \right)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `inflation` - $\gamma \ge 1$; $1$ turns inflation off.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] unless $\gamma$ is finite and at least 1.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::EnsembleKalmanFilter;
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.clone().with_inflation(1.05)?.inflation(), 1.05);
    /// assert_eq!(filter.with_inflation(0.9).unwrap_err(), FilterError::InvalidArgument);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_inflation(mut self, inflation: T) -> Result<Self, FilterError> {
        if inflation.is_finite() && inflation >= T::one() {
            self.inflation = inflation;
            Ok(self)
        } else {
            Err(FilterError::InvalidArgument)
        }
    }

    /// The same filter with other settings for the manifold means.
    ///
    /// # Arguments
    ///
    /// * `mean_options` - Tolerance and iteration bound for [`weighted_mean`].
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::EnsembleKalmanFilter;
    /// use estimate::manifold::MeanOptions;
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let options = MeanOptions::new(1e-12, 50)?;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?
    ///     .with_mean_options(options);
    /// assert_eq!(filter.mean_options().max_iterations(), 50);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_mean_options(mut self, mean_options: MeanOptions<T>) -> Self {
        self.mean_options = mean_options;
        self
    }

    /// The ensemble members.
    ///
    /// # Returns
    ///
    /// The members, as a slice.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::EnsembleKalmanFilter;
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.members().len(), 2);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn members(&self) -> &[X] {
        self.members.as_ref()
    }

    /// The analysis scheme.
    ///
    /// # Returns
    ///
    /// How updates move the members.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::{Analysis, EnsembleKalmanFilter};
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.analysis(), Analysis::PerturbedObservations);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn analysis(&self) -> Analysis {
        self.analysis
    }

    /// The inflation factor $\gamma$.
    ///
    /// # Returns
    ///
    /// $\gamma \ge 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::EnsembleKalmanFilter;
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.inflation(), 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn inflation(&self) -> T {
        self.inflation.clone()
    }

    /// The settings for the manifold means.
    ///
    /// # Returns
    ///
    /// The [`MeanOptions`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::EnsembleKalmanFilter;
    /// # use estimate::nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.mean_options().max_iterations(), 20);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn mean_options(&self) -> &MeanOptions<T> {
        &self.mean_options
    }

    /// The members' sample covariance about their manifold mean.
    ///
    /// ```math
    /// P = \frac{1}{N - 1} \sum_i (x^i \boxminus \bar x)(x^i \boxminus \bar x)^\top
    /// ```
    ///
    /// The filter never needs this $n \times n$ matrix; it is here for diagnostics and tests.
    ///
    /// # Returns
    ///
    /// $P$, in the tangent space at $\bar x$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotConverged`] if the manifold mean does not converge, and
    /// [`FilterError::NonFinite`] if the mean or an entry of $P$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::ensemble::EnsembleKalmanFilter;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(-1.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.covariance()?, Matrix1::new(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn covariance(&self) -> Result<OMatrix<T, X::Dim, X::Dim>, FilterError>
    where
        DefaultAllocator: Allocator<X::Dim, X::Dim>,
    {
        let members = self.members.as_ref();
        let mean = members_mean(members, &self.mean_options)?;
        let sample_weight = unbiased_weight::<T>(members.len())?;
        let mut covariance = OMatrix::<T, X::Dim, X::Dim>::zeros();
        for member in members {
            let anomaly = member.boxminus(&mean);
            covariance.ger(sample_weight.clone(), &anomaly, &anomaly, T::one());
        }
        if !covariance.iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        Ok(covariance)
    }
}

/// What the ensemble predicts about a measurement, before its noise.
struct PredictedMoments<X: Manifold, Z: Manifold<Scalar = X::Scalar>>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<Z::Dim> + Allocator<Z::Dim, Z::Dim> + Allocator<X::Dim, Z::Dim>,
{
    /// $\bar x$.
    prior_mean: X,
    /// $\bar z$.
    predicted_mean: Z,
    /// $P_{xz} = \sum_i a_i \zeta_i^\top / (N - 1)$.
    cross_covariance: OMatrix<X::Scalar, X::Dim, Z::Dim>,
    /// $\sum_i \zeta_i \zeta_i^\top / (N - 1)$, which is $S - R$.
    predicted_covariance: OMatrix<X::Scalar, Z::Dim, Z::Dim>,
}

impl<T, X, S, R> EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[X]>,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// The mean and covariances of the members' predicted measurements.
    fn predicted_moments<H>(&self, model: &H) -> Result<PredictedMoments<X, H::Z>, FilterError>
    where
        H: GaussianMeasurement<X>,
        DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
            + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
    {
        let members = self.members.as_ref();
        let sample_weight = unbiased_weight::<T>(members.len())?;
        let member_weight = T::one() / count_as_scalar(members.len())?;
        let prior_mean = members_mean(members, &self.mean_options)?;
        let first_prediction = model.observe(&prior_mean);
        let predictions = members
            .iter()
            .map(|member| (model.observe(member), member_weight.clone()));
        let predicted_mean = weighted_mean(&first_prediction, &predictions, &self.mean_options)?;
        let mut cross_covariance = OMatrix::<T, X::Dim, <H::Z as Manifold>::Dim>::zeros();
        let mut predicted_covariance = OMatrix::<T, <H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>::zeros();
        for member in members {
            let anomaly = member.boxminus(&prior_mean);
            let measurement_anomaly = model.observe(member).boxminus(&predicted_mean);
            cross_covariance.ger(sample_weight.clone(), &anomaly, &measurement_anomaly, T::one());
            predicted_covariance.ger(
                sample_weight.clone(),
                &measurement_anomaly,
                &measurement_anomaly,
                T::one(),
            );
        }
        Ok(PredictedMoments {
            prior_mean,
            predicted_mean,
            cross_covariance,
            predicted_covariance,
        })
    }
}

impl<T, X, S, R> Filter for EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim>,
{
    type State = X;
    type Belief = S;

    fn belief(&self) -> &S {
        &self.members
    }
}

impl<T, X, S, R> Estimate for EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[X]>,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// The members' manifold mean.
    fn estimate(&self) -> Result<X, FilterError> {
        members_mean(self.members.as_ref(), &self.mean_options)
    }
}

impl<T, X, S, R, P> Predict<P> for EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[X]> + AsMut<[X]> + Clone,
    R: Rng,
    P: SampleProcess<X>,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// xᵢ ~ p(· | xᵢ, u) for every member, then x̄ ⊞ γ (xᵢ ⊟ x̄).
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let mut moved = self.members.clone();
        for member in moved.as_mut() {
            let next = model.sample(member, input, &mut self.rng)?;
            check_state(&next)?;
            *member = next;
        }
        if self.inflation > T::one() {
            let mean = members_mean(moved.as_ref(), &self.mean_options)?;
            for member in moved.as_mut() {
                let inflated = mean.boxplus(&(member.boxminus(&mean) * self.inflation.clone()));
                check_state(&inflated)?;
                *member = inflated;
            }
        }
        self.members = moved;
        Ok(())
    }
}

impl<T, X, S, R, H> Update<H> for EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[X]> + AsMut<[X]> + Clone,
    R: Rng,
    H: GaussianMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>
        + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
{
    type Report = GaussianReport<T, <H::Z as Manifold>::Dim>;

    /// P_xz, S from the anomalies; log p(z) from N(z̄, S); then the [`Analysis`] update.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<Self::Report, FilterError> {
        let moments = self.predicted_moments(model)?;
        let measurement_noise = model.measurement_noise(&moments.prior_mean);
        if !measurement_noise.iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        // Both analyses factor R from its lower triangle, but the gain sees all of it.
        let measurement_noise = symmetrize(&measurement_noise);
        let innovation_covariance = moments.predicted_covariance + &measurement_noise;
        let gain = Gain::from_cross_covariance(&moments.cross_covariance, innovation_covariance)?;
        let report = GaussianReport::new(&gain, measurement.boxminus(&moments.predicted_mean))?;

        let mut updated = self.members.clone();
        match self.analysis {
            Analysis::PerturbedObservations => {
                let noise_root = semidefinite_cholesky(&measurement_noise)?;
                for member in updated.as_mut() {
                    let perturbation =
                        OVector::<T, <H::Z as Manifold>::Dim>::from_fn(|_, _| standard_normal(&mut self.rng));
                    let residual = residual_beside_mean(
                        measurement,
                        &model.observe(member),
                        &moments.predicted_mean,
                        report.innovation(),
                    ) + &noise_root * perturbation;
                    let next = member.boxplus(&(gain.kalman_gain() * residual));
                    check_state(&next)?;
                    *member = next;
                }
            }
            Analysis::Adjustment => {
                adjust(
                    updated.as_mut(),
                    model,
                    &moments.predicted_mean,
                    report.innovation(),
                    &measurement_noise,
                    &self.mean_options,
                )?;
            }
        }
        self.members = updated;
        Ok(report)
    }
}

impl<T, X, S, R, H> InflateObserved<H> for EnsembleKalmanFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[X]> + AsMut<[X]> + Clone,
    R: Rng,
    H: GaussianMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>
        + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
{
    /// aᵢ ← aᵢ + (√α − 1) G M⁺ ζᵢ, which gives the members the inflated covariance exactly.
    fn inflate_observed(&mut self, model: &H, factor: T) -> Result<(), FilterError> {
        check_inflation(&factor)?;
        let moments = self.predicted_moments(model)?;
        let observed = ObservedDirections::new(&moments.predicted_covariance)?;
        let whitened_cross = observed.whiten(moments.cross_covariance.transpose())?;
        let growth = factor.sqrt() - T::one();
        let mut inflated = self.members.clone();
        for member in inflated.as_mut() {
            let measurement_anomaly = model.observe(member).boxminus(&moments.predicted_mean);
            let whitened = observed.whiten(measurement_anomaly)?;
            let anomaly = member.boxminus(&moments.prior_mean) + whitened_cross.tr_mul(&whitened) * growth.clone();
            let next = moments.prior_mean.boxplus(&anomaly);
            check_state(&next)?;
            *member = next;
        }
        self.members = inflated;
        Ok(())
    }
}

/// $z \boxminus h(x^i)$, turning the same way as the innovation $z \boxminus \bar z$.
///
/// When $z$ is nearly a half turn from $\bar z$, the shortest way from some members' predictions to
/// $z$ goes round the other side, which would tear the ensemble apart. So the residual is taken from
/// a point $m$ halfway between $h(x^i)$ and $z$, on the side where $\bar z$ is:
///
/// ```math
/// \begin{aligned}
/// m &= \bar z \boxplus \tfrac{1}{2} \left( (h(x^i) \boxminus \bar z) + (z \boxminus \bar z) \right), \\
/// m &\leftarrow m \boxplus \tfrac{1}{2} \left( (h(x^i) \boxminus m) + (z \boxminus m) \right), \\
/// r^i &= (z \boxminus m) - (h(x^i) \boxminus m)
/// \end{aligned}
/// ```
///
/// On a vector space $r^i = z - h(x^i)$ for any $m$. On a rotation group the tangent vector along a
/// geodesic is the same at all of its points, so $r^i$ is $z \boxminus h(x^i)$ while that is the
/// shortest way, and goes on growing past the half turn. The second line, a step of the mean of the
/// two points, takes $m$ onto the geodesic where rotations do not commute.
fn residual_beside_mean<Z: Manifold>(
    measurement: &Z,
    prediction: &Z,
    predicted_mean: &Z,
    innovation: &Tangent<Z>,
) -> Tangent<Z>
where
    DefaultAllocator: Allocator<Z::Dim>,
{
    let half: Z::Scalar = nalgebra::convert(0.5);
    let midpoint = predicted_mean.boxplus(&((prediction.boxminus(predicted_mean) + innovation) * half.clone()));
    let midpoint = midpoint.boxplus(&((prediction.boxminus(&midpoint) + measurement.boxminus(&midpoint)) * half));
    measurement.boxminus(&midpoint) - prediction.boxminus(&midpoint)
}

/// The serial EAKF analysis, one whitened measurement component at a time.
///
/// With $y^i$, $d$ and $\sigma^2$ as in [`Analysis::Adjustment`], and
/// $\sigma_a / \sigma = 1 / \sqrt{\sigma^2 + 1}$, the observed increment has a factor $\sigma^2$,
///
/// ```math
/// \Delta y^i = \sigma^2 \left( \frac{d - \bar y}{\sigma^2 + 1}
///   - \frac{y^i - \bar y}{\sqrt{\sigma^2 + 1} \left( \sqrt{\sigma^2 + 1} + 1 \right)} \right),
/// ```
///
/// which cancels the regression's division by it:
///
/// ```math
/// x^i \leftarrow x^i \boxplus \operatorname{cov}(x, y) \left( \frac{d - \bar y}{\sigma^2 + 1}
///   - \frac{y^i - \bar y}{\sqrt{\sigma^2 + 1} \left( \sqrt{\sigma^2 + 1} + 1 \right)} \right)
/// ```
///
/// So $\sigma^2$ may be as small as it likes, zero included. Each component evaluates $h$ on the
/// members as the ones before it left them. All of them keep the prior $\bar z$ as the base point,
/// because the whitened components are independent in one tangent space, not across several.
fn adjust<T, X, H>(
    members: &mut [X],
    model: &H,
    predicted_mean: &H::Z,
    innovation: &Tangent<H::Z>,
    measurement_noise: &OMatrix<T, <H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
    mean_options: &MeanOptions<T>,
) -> Result<(), FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    H: GaussianMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>,
{
    let lower = Cholesky::new(measurement_noise.clone())
        .ok_or(FilterError::NotPositiveDefinite)?
        .l();
    let sample_weight = unbiased_weight::<T>(members.len())?;
    let member_weight = T::one() / count_as_scalar(members.len())?;
    // (L⁻¹ δ)_component, which has unit noise.
    let whitened = |offset: &Tangent<H::Z>, component: usize| -> Result<T, FilterError> {
        lower
            .solve_lower_triangular(offset)
            .and_then(|whitened| whitened.get(component).cloned())
            .filter(T::is_finite)
            .ok_or(FilterError::NonFinite)
    };
    // y = (L⁻¹ (h(x) ⊟ z̄))_component.
    let observed = |state: &X, component: usize| whitened(&model.observe(state).boxminus(predicted_mean), component);
    for component in 0..<H::Z as Manifold>::Dim::DIM {
        let mut observed_mean = T::zero();
        for member in members.iter() {
            observed_mean += observed(member, component)? * member_weight.clone();
        }
        let state_mean = members_mean(members, mean_options)?;
        let mut observed_variance = T::zero();
        let mut covariance: Tangent<X> = state_mean.boxminus(&state_mean);
        for member in members.iter() {
            let deviation = observed(member, component)? - observed_mean.clone();
            covariance += member.boxminus(&state_mean) * deviation.clone();
            observed_variance += deviation.clone() * deviation;
        }
        observed_variance *= sample_weight.clone();
        covariance *= sample_weight.clone();
        // An infinite σ² would shrink every increment to zero, and pass for an update.
        if !observed_variance.is_finite() || !covariance.iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        let denominator = observed_variance + T::one();
        let root = denominator.clone().sqrt();
        let shift = (whitened(innovation, component)? - observed_mean.clone()) / denominator;
        // 1 / (√(σ² + 1) (√(σ² + 1) + 1)), without a product that could overflow.
        let shrink = T::one() / root.clone() / (root + T::one());
        for member in members.iter_mut() {
            let deviation = observed(member, component)? - observed_mean.clone();
            let increment = shift.clone() - shrink.clone() * deviation;
            let next = member.boxplus(&(&covariance * increment));
            check_state(&next)?;
            *member = next;
        }
    }
    Ok(())
}

/// The members' manifold mean, with equal weights.
fn members_mean<T, X>(members: &[X], options: &MeanOptions<T>) -> Result<X, FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim>,
{
    let start = members.first().ok_or(FilterError::Degenerate)?;
    let weight = T::one() / count_as_scalar(members.len())?;
    Ok(weighted_mean(
        start,
        &members.iter().map(|member| (member, weight.clone())),
        options,
    )?)
}

/// $1 / (N - 1)$.
fn unbiased_weight<T: RealField>(count: usize) -> Result<T, FilterError> {
    if count < 2 {
        return Err(FilterError::Degenerate);
    }
    Ok(T::one() / count_as_scalar(count.saturating_sub(1))?)
}

/// A member count as a scalar.
fn count_as_scalar<T: RealField>(count: usize) -> Result<T, FilterError> {
    T::from_usize(count).ok_or(FilterError::NonFinite)
}

/// A member must be finite.
fn check_state<T: RealField, X: Manifold<Scalar = T>>(state: &X) -> Result<(), FilterError>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    if state.boxminus(state).iter().all(T::is_finite) {
        Ok(())
    } else {
        Err(FilterError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::allocator::Allocator;
    use nalgebra::{
        DefaultAllocator, Matrix1, Matrix1x2, Matrix2, Matrix2x1, Matrix3, OMatrix, SMatrix, SVector, Vector1, Vector2,
        Vector3,
    };
    use rand_pcg::Pcg64Mcg;

    use super::{Analysis, EnsembleKalmanFilter, residual_beside_mean};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, InflateObserved, Predict, Update, UpdateReport};
    use crate::gaussian::Kf;
    use crate::manifold::Manifold;
    use crate::manifold::so2::So2;
    use crate::manifold::so3::{Right, So3};
    use crate::model::{
        GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel,
        standard_normal,
    };
    use crate::test_models::Whole;

    /// Samples of N(mean, covariance).
    fn samples<const N: usize>(
        mean: &SVector<f64, N>,
        covariance: &SMatrix<f64, N, N>,
        count: usize,
        rng: &mut Pcg64Mcg,
    ) -> std::vec::Vec<SVector<f64, N>> {
        let root = covariance.cholesky().unwrap().l();
        (0..count)
            .map(|_| mean + root * SVector::<f64, N>::from_fn(|_, _| standard_normal(rng)))
            .collect()
    }

    fn constant_velocity() -> LinearProcess<f64, nalgebra::U2, nalgebra::U1> {
        LinearProcess::new(
            Matrix2::new(1.0, 1.0, 0.0, 1.0),
            Matrix2x1::new(0.5, 1.0),
            Matrix2::new(1.0 / 3.0, 0.5, 0.5, 1.0) * 0.1,
        )
        .unwrap()
    }

    fn position_sensor() -> LinearMeasurement<f64, nalgebra::U1, nalgebra::U2> {
        LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5)).unwrap()
    }

    /// Mean and covariance distance from the KF after a few steps, and the log-likelihood gap.
    fn distance_from_kalman(count: usize, analysis: Analysis, seed: u128) -> (f64, f64) {
        let (motion, sensor) = (constant_velocity(), position_sensor());
        let (mean, covariance) = (Vector2::new(0.0, 1.0), Matrix2::new(2.0, 0.3, 0.3, 1.0));
        let mut rng = Pcg64Mcg::new(seed);
        let members = samples(&mean, &covariance, count, &mut rng);
        let mut ensemble = EnsembleKalmanFilter::new(members, rng).unwrap().with_analysis(analysis);
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let (mut evidence_gap, mut distance) = (0.0, 0.0);
        for (acceleration, position) in [(0.1, 1.2), (0.0, 2.3), (-0.2, 3.1), (0.3, 4.4)] {
            ensemble.predict(&motion, &Vector1::new(acceleration)).unwrap();
            kalman.predict(&motion, &Vector1::new(acceleration)).unwrap();
            let report = ensemble.update(&sensor, &Vector1::new(position)).unwrap();
            let expected = kalman.update(&sensor, &Vector1::new(position)).unwrap();
            evidence_gap += (report.log_marginal_likelihood() - expected.log_marginal_likelihood()).abs();
            distance += (ensemble.estimate().unwrap() - kalman.belief().mean()).norm()
                + (ensemble.covariance().unwrap() - kalman.belief().covariance().dense()).norm();
        }
        (distance, evidence_gap)
    }

    #[test]
    fn converges_to_the_kalman_filter() {
        for analysis in [Analysis::PerturbedObservations, Analysis::Adjustment] {
            let errors: std::vec::Vec<(f64, f64)> = [50, 500, 5000]
                .into_iter()
                .map(|count| {
                    // Averaged over seeds, so one lucky small ensemble cannot win.
                    (1..=4_u128).fold((0.0, 0.0), |(distance, gap), seed| {
                        let (more_distance, more_gap) = distance_from_kalman(count, analysis, seed);
                        (distance + more_distance / 4.0, gap + more_gap / 4.0)
                    })
                })
                .collect();
            std::println!("{analysis:?}: {errors:?}");
            for pair in errors.windows(2) {
                let (larger, smaller) = (pair.first().unwrap(), pair.last().unwrap());
                assert!(smaller.0 < larger.0, "{analysis:?}: {errors:?}");
                assert!(smaller.1 < larger.1, "{analysis:?}: {errors:?}");
            }
            let (distance, gap) = errors.last().copied().unwrap();
            assert!(distance < 0.1 && gap < 0.05, "{analysis:?}: {errors:?}");
        }
    }

    const LORENZ_DIM: usize = 40;
    type LorenzState = SVector<f64, LORENZ_DIM>;
    const LORENZ_STEP: f64 = 0.05;

    /// Lorenz-96 with forcing 8, one RK4 step of 0.05 per predict.
    struct Lorenz96;

    impl Lorenz96 {
        fn derivative(state: &LorenzState) -> LorenzState {
            // x_{i+offset}, cyclic; offsets are taken mod n, so −1 is n − 1.
            let at = |index: usize, offset: usize| state[index.wrapping_add(offset).wrapping_rem(LORENZ_DIM)];
            LorenzState::from_fn(|index, _| {
                (at(index, 1) - at(index, LORENZ_DIM.wrapping_sub(2))) * at(index, LORENZ_DIM.wrapping_sub(1))
                    - at(index, 0)
                    + 8.0
            })
        }
    }

    impl ProcessModel<LorenzState> for Lorenz96 {
        type Input = ();
    }

    impl GaussianProcess<LorenzState> for Lorenz96 {
        fn transition(&self, state: &LorenzState, _input: &()) -> LorenzState {
            let first = Self::derivative(state);
            let second = Self::derivative(&(state + first * (LORENZ_STEP / 2.0)));
            let third = Self::derivative(&(state + second * (LORENZ_STEP / 2.0)));
            let fourth = Self::derivative(&(state + third * LORENZ_STEP));
            state + (first + second * 2.0 + third * 2.0 + fourth) * (LORENZ_STEP / 6.0)
        }
        fn process_noise(&self, _state: &LorenzState, _input: &()) -> SMatrix<f64, LORENZ_DIM, LORENZ_DIM> {
            SMatrix::identity() * 1e-4
        }
    }

    /// Every other variable, with unit noise.
    struct EveryOther;

    impl MeasurementModel<LorenzState> for EveryOther {
        type Z = SVector<f64, 20>;
    }

    impl GaussianMeasurement<LorenzState> for EveryOther {
        fn observe(&self, state: &LorenzState) -> SVector<f64, 20> {
            SVector::from_fn(|index, _| state[index.wrapping_mul(2)])
        }
        fn measurement_noise(&self, _state: &LorenzState) -> SMatrix<f64, 20, 20> {
            SMatrix::identity()
        }
    }

    /// With N < n = 40 and inflation, both analyses track Lorenz-96 below the observation noise:
    /// the EAKF with N = 20; the stochastic EnKF, noisier at small N, with N = 30.
    #[test]
    fn tracks_lorenz_96_with_fewer_members_than_dimensions() {
        let mut rng = Pcg64Mcg::new(96);
        let mut truth = LorenzState::from_fn(|index, _| if index == 0 { 8.01 } else { 8.0 });
        for _ in 0..1000 {
            truth = Lorenz96.transition(&truth, &());
        }
        for (analysis, count, inflation, seed) in [
            (Analysis::Adjustment, 20, 1.05, 5),
            (Analysis::Adjustment, 20, 1.05, 6),
            (Analysis::PerturbedObservations, 30, 1.1, 5),
            (Analysis::PerturbedObservations, 30, 1.1, 6),
        ] {
            let climatology = SMatrix::<f64, LORENZ_DIM, LORENZ_DIM>::identity() * 4.0;
            let members = samples(&truth, &climatology, count, &mut rng);
            let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(seed))
                .unwrap()
                .with_analysis(analysis)
                .with_inflation(inflation)
                .unwrap();
            let mut truth = truth;
            let (mut squared_error, mut scored) = (0.0, 0.0);
            for step in 0..400 {
                truth = Lorenz96.transition(&truth, &());
                filter.predict(&Lorenz96, &()).unwrap();
                let noise = SVector::<f64, 20>::from_fn(|_, _| standard_normal(&mut rng));
                filter
                    .update(&EveryOther, &(EveryOther.observe(&truth) + noise))
                    .unwrap();
                if step >= 200 {
                    squared_error += (filter.estimate().unwrap() - truth).norm_squared() / 40.0;
                    scored += 1.0;
                }
            }
            let rmse = (squared_error / scored).sqrt();
            std::println!("{analysis:?} N={count} γ={inflation} seed={seed}: Lorenz-96 RMSE {rmse}");
            assert!(rmse < 1.0, "{analysis:?}: RMSE {rmse}");
        }
    }

    type Attitude = So3<f64, Right>;

    /// The attitude stays put, up to a small random rotation.
    struct Hold;

    impl ProcessModel<Attitude> for Hold {
        type Input = ();
    }

    impl GaussianProcess<Attitude> for Hold {
        fn transition(&self, state: &Attitude, _input: &()) -> Attitude {
            *state
        }
        fn process_noise(&self, _state: &Attitude, _input: &()) -> Matrix3<f64> {
            Matrix3::identity() * 1e-4
        }
    }

    /// A known world-frame unit vector seen in the body frame.
    struct VectorSensor(Vector3<f64>);

    impl MeasurementModel<Attitude> for VectorSensor {
        type Z = Vector3<f64>;
    }

    impl GaussianMeasurement<Attitude> for VectorSensor {
        fn observe(&self, state: &Attitude) -> Vector3<f64> {
            state.unit_quaternion().inverse() * self.0
        }
        fn measurement_noise(&self, _state: &Attitude) -> Matrix3<f64> {
            Matrix3::identity() * 0.05_f64.powi(2)
        }
    }

    /// Members are attitudes: anomalies and the mean live on SO(3).
    #[test]
    fn estimates_attitude_on_so3() {
        let truth = Attitude::from_rotation_vector(&Vector3::new(0.3, -0.2, 2.9));
        let sensors = [
            VectorSensor(Vector3::new(0.0, 0.0, 1.0)),
            VectorSensor(Vector3::new(1.0, 0.0, 0.0)),
        ];
        for analysis in [Analysis::PerturbedObservations, Analysis::Adjustment] {
            let mut rng = Pcg64Mcg::new(3);
            // Centred 0.4 rad off, near the ±π boundary of the rotation vector.
            let start = truth.boxplus(&Vector3::new(0.3, -0.2, 0.2));
            let members: std::vec::Vec<Attitude> = (0..200)
                .map(|_| start.boxplus(&Vector3::from_fn(|_, _| 0.3 * standard_normal::<f64, _>(&mut rng))))
                .collect();
            let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(9))
                .unwrap()
                .with_analysis(analysis);
            for _ in 0..20 {
                filter.predict(&Hold, &()).unwrap();
                for sensor in &sensors {
                    let noise = Vector3::from_fn(|_, _| 0.05 * standard_normal::<f64, _>(&mut rng));
                    filter.update(sensor, &(sensor.observe(&truth) + noise)).unwrap();
                }
            }
            let error = truth.boxminus(&filter.estimate().unwrap()).norm();
            assert!(error < 0.05, "{analysis:?}: error {error} rad");
        }
    }

    /// h(x) = 1 with R = 0: S = 0.
    struct Constant;

    impl MeasurementModel<Vector1<f64>> for Constant {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector1<f64>> for Constant {
        fn observe(&self, _state: &Vector1<f64>) -> Vector1<f64> {
            Vector1::new(1.0)
        }
        fn measurement_noise(&self, _state: &Vector1<f64>) -> Matrix1<f64> {
            Matrix1::new(0.0)
        }
    }

    #[test]
    fn failures_leave_the_members_unchanged() {
        for analysis in [Analysis::PerturbedObservations, Analysis::Adjustment] {
            let members = [Vector1::new(0.0), Vector1::new(1.0), Vector1::new(2.0)];
            let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(0))
                .unwrap()
                .with_analysis(analysis);
            let before = filter.members().to_vec();
            assert_eq!(
                filter.update(&Constant, &Vector1::new(1.0)).err(),
                Some(FilterError::NotPositiveDefinite)
            );
            assert_eq!(filter.members(), before.as_slice());
        }
        // Construction checks.
        assert_eq!(
            EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(f64::NAN)], Pcg64Mcg::new(0)).err(),
            Some(FilterError::NonFinite)
        );
        let empty: [Vector1<f64>; 0] = [];
        assert_eq!(
            EnsembleKalmanFilter::new(empty, Pcg64Mcg::new(0)).err(),
            Some(FilterError::Degenerate)
        );
    }

    /// With a deterministic process, inflation scales the spread by γ² per predict.
    #[test]
    fn inflation_scales_the_spread() {
        let still = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.0)).unwrap();
        let members = [Vector1::new(-1.0), Vector1::new(0.0), Vector1::new(4.0)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(0))
            .unwrap()
            .with_inflation(2.0)
            .unwrap();
        let before = filter.covariance().unwrap();
        filter.predict(&still, &Vector1::new(0.0)).unwrap();
        assert!((filter.covariance().unwrap() - before * 4.0).norm() < 1e-12);
        assert!((filter.estimate().unwrap() - Vector1::new(1.0)).norm() < 1e-12);
        assert_eq!(filter.belief().len(), 3);
        assert_eq!(
            filter.clone().with_inflation(f64::NAN).unwrap_err(),
            FilterError::InvalidArgument
        );
    }

    /// Every pair of components of a nonlinear measurement, with correlated noise.
    struct Curved;

    impl MeasurementModel<Vector2<f64>> for Curved {
        type Z = Vector2<f64>;
    }

    impl GaussianMeasurement<Vector2<f64>> for Curved {
        fn observe(&self, state: &Vector2<f64>) -> Vector2<f64> {
            Vector2::new(state.x + 0.2 * state.y * state.y, state.x * state.y)
        }
        fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix2<f64> {
            Matrix2::new(0.5, 0.2, 0.2, 0.3)
        }
    }

    /// The EAKF as textbooks write it: the scalar posterior first, then a regression that divides
    /// by the observed variance.
    fn textbook_adjustment(members: &mut [Vector2<f64>], measurement: &Vector2<f64>) {
        let count = members.iter().map(|_| 1.0).sum::<f64>();
        let noise_root = Curved.measurement_noise(&Vector2::zeros()).cholesky().unwrap().l();
        for component in 0..2 {
            let observed: std::vec::Vec<f64> = members
                .iter()
                .map(|member| {
                    let residual = Curved.observe(member) - measurement;
                    noise_root.solve_lower_triangular(&residual).unwrap()[component]
                })
                .collect();
            let observed_mean = observed.iter().sum::<f64>() / count;
            let state_mean = members.iter().sum::<Vector2<f64>>() / count;
            let (mut variance, mut covariance) = (0.0, Vector2::zeros());
            for (member, value) in members.iter().zip(&observed) {
                variance += (value - observed_mean).powi(2) / (count - 1.0);
                covariance += (member - state_mean) * (value - observed_mean) / (count - 1.0);
            }
            let posterior_variance = variance / (variance + 1.0);
            let posterior_mean = observed_mean / (variance + 1.0);
            for (member, value) in members.iter_mut().zip(&observed) {
                let moved = posterior_mean + (posterior_variance / variance).sqrt() * (value - observed_mean);
                *member += covariance / variance * (moved - value);
            }
        }
    }

    /// The second component must see the members that the first has moved.
    #[test]
    fn adjustment_matches_the_textbook_equations() {
        let mut rng = Pcg64Mcg::new(21);
        let covariance = Matrix2::new(1.0, 0.3, 0.3, 0.5);
        for (index, measurement) in [Vector2::new(1.5, 0.4), Vector2::new(-2.0, 3.0), Vector2::new(0.0, 0.0)]
            .iter()
            .enumerate()
        {
            let members = samples(&Vector2::new(1.0, -0.5), &covariance, 12, &mut rng);
            let mut expected = members.clone();
            textbook_adjustment(&mut expected, measurement);
            let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(0))
                .unwrap()
                .with_analysis(Analysis::Adjustment);
            filter.update(&Curved, measurement).unwrap();
            for (member, expected) in filter.members().iter().zip(&expected) {
                assert!(
                    (member - expected).norm() < 1e-12,
                    "case {index}: {member} vs {expected}"
                );
            }
        }
    }

    /// On a linear problem the EAKF turns the sample moments into the Kalman posterior exactly.
    #[test]
    fn adjustment_gives_the_exact_kalman_posterior() {
        let mut rng = Pcg64Mcg::new(8);
        let sensor =
            LinearMeasurement::new(Matrix2::new(1.0, 0.5, -0.3, 2.0), Matrix2::new(0.5, 0.2, 0.2, 0.3)).unwrap();
        let members = samples(
            &Vector2::new(1.0, -0.5),
            &Matrix2::new(1.0, 0.3, 0.3, 0.5),
            10,
            &mut rng,
        );
        let mut filter = EnsembleKalmanFilter::new(members, rng)
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        let sample_covariance = Dense::new(filter.covariance().unwrap()).unwrap();
        let mut kalman = Kf::new(filter.estimate().unwrap(), sample_covariance).unwrap();
        let measurement = Vector2::new(2.5, -3.0);
        filter.update(&sensor, &measurement).unwrap();
        kalman.update(&sensor, &measurement).unwrap();
        assert!((filter.estimate().unwrap() - kalman.belief().mean()).norm() < 1e-12);
        let difference = filter.covariance().unwrap() - kalman.belief().covariance().dense();
        assert!(difference.norm() < 1e-12, "{difference}");
    }

    /// $R$ given by one triangle, or with rounding error, counts as its symmetric part.
    #[test]
    fn asymmetric_measurement_noise_is_symmetrized() {
        let noise = Matrix2::new(2.0, 0.5, 0.0, 1.0);
        let symmetric = Matrix2::new(2.0, 0.25, 0.25, 1.0);
        let mut rng = Pcg64Mcg::new(13);
        let members = samples(&Vector2::zeros(), &Matrix2::new(1.0, 0.3, 0.3, 0.5), 8, &mut rng);
        for analysis in [Analysis::Adjustment, Analysis::PerturbedObservations] {
            let updated = |measurement_noise: Matrix2<f64>| {
                let sensor = LinearMeasurement::new(Matrix2::identity(), measurement_noise).unwrap();
                let mut filter = EnsembleKalmanFilter::new(members.clone(), Pcg64Mcg::new(2))
                    .unwrap()
                    .with_analysis(analysis);
                filter.update(&sensor, &Vector2::new(1.0, -2.0)).unwrap();
                filter.members().to_vec()
            };
            let expected = updated(symmetric);
            for (name, given) in [("R", noise), ("Rᵀ", noise.transpose())] {
                for (member, expected) in updated(given).iter().zip(&expected) {
                    assert!(
                        (member - expected).norm() < 1e-12,
                        "{analysis:?}, {name}: {member} vs {expected}"
                    );
                }
            }
        }
    }

    /// The observed variance, in units of the noise, is past the largest float.
    #[test]
    fn adjustment_overflow_is_an_error() {
        let sensor = LinearMeasurement::new(Matrix1::new(1.0_f64), Matrix1::new(1e-300)).unwrap();
        let members = [Vector1::new(0.0), Vector1::new(1e10)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        assert_eq!(
            filter.update(&sensor, &Vector1::new(0.0)).err(),
            Some(FilterError::NonFinite)
        );
        assert_eq!(filter.members(), members);

        let sensor = LinearMeasurement::new(Matrix1::new(1.0_f32), Matrix1::new(2e-38)).unwrap();
        let members = [Vector1::new(0.0), Vector1::new(100.0)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        assert_eq!(
            filter.update(&sensor, &Vector1::new(0.0)).err(),
            Some(FilterError::NonFinite)
        );
        assert_eq!(filter.members(), members);

        // The variance is finite, but the covariance with the second component is not.
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0_f64, 0.0), Matrix1::new(1e-240)).unwrap();
        let members = [Vector2::new(0.0, 0.0), Vector2::new(1.0, 1e200)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        assert_eq!(
            filter.update(&sensor, &Vector1::new(0.5)).err(),
            Some(FilterError::NonFinite)
        );
        assert_eq!(filter.members(), members);
    }

    /// The members barely differ in what is observed, next to its noise.
    #[test]
    fn adjustment_handles_a_tiny_observed_variance() {
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0_f64, 0.0), Matrix1::new(1.0)).unwrap();
        // The variance, 5e-321, is subnormal.
        let members = [Vector2::new(0.0, 0.0), Vector2::new(1e-160, 1.0)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        filter.update(&sensor, &Vector1::new(0.0)).unwrap();
        for (member, before) in filter.members().iter().zip(&members) {
            assert!((member - before).norm() < 1e-15, "{member} vs {before}");
        }

        // The variance, 5e-17, vanishes next to the noise's 1, but not its covariance of 0.5 with
        // the second component. The innovation is −1.
        let members = [Vector2::new(1.0, 0.0), Vector2::new(1.0 + 1e-8, 1e8)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        let before = filter.estimate().unwrap();
        filter.update(&sensor, &Vector1::new(0.0)).unwrap();
        let shift = (filter.estimate().unwrap() - before).y;
        assert!((shift + 0.5).abs() < 1e-7, "{shift}");

        // The same in f32: a variance of 5e-9 and a covariance of 0.5.
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0_f32, 0.0), Matrix1::new(1.0)).unwrap();
        let members = [Vector2::new(0.0, -5e3), Vector2::new(1e-4, 5e3)];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1))
            .unwrap()
            .with_analysis(Analysis::Adjustment);
        filter.update(&sensor, &Vector1::new(-1.0)).unwrap();
        let shift = filter.estimate().unwrap().y;
        assert!((shift + 0.5).abs() < 1e-3, "{shift}");
    }

    /// The state itself, with this noise variance on every component.
    struct Direct(f64);

    impl<X> MeasurementModel<X> for Direct {
        type Z = X;
    }

    impl<X> GaussianMeasurement<X> for Direct
    where
        X: Manifold<Scalar = f64>,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        fn observe(&self, state: &X) -> X {
            state.clone()
        }
        fn measurement_noise(&self, _state: &X) -> OMatrix<f64, X::Dim, X::Dim> {
            OMatrix::<f64, X::Dim, X::Dim>::identity() * self.0
        }
    }

    /// Headings a half turn or less from their mean behave like numbers on a line, also when some of
    /// the members are more than a half turn from the measurement.
    #[test]
    fn headings_match_numbers_on_a_line() {
        let sensor = Direct(0.05);
        for analysis in [Analysis::PerturbedObservations, Analysis::Adjustment] {
            // About 2.9 rad, so on both sides of ±π.
            let line = [2.6, 2.7, 2.9, 3.1, 3.2].map(Vector1::new);
            let headings = line.map(|angle| So2::from_radians(angle.x));
            let mut on_line = EnsembleKalmanFilter::new(line, Pcg64Mcg::new(4))
                .unwrap()
                .with_analysis(analysis);
            let mut on_circle = EnsembleKalmanFilter::new(headings, Pcg64Mcg::new(4))
                .unwrap()
                .with_analysis(analysis);
            for turn in [3.0, -3.0, 0.5] {
                let measurement = on_line.estimate().unwrap() + Vector1::new(turn);
                let expected = on_line.update(&sensor, &measurement).unwrap();
                let report = on_circle.update(&sensor, &So2::from_radians(measurement.x)).unwrap();
                assert!((report.innovation() - expected.innovation()).norm() < 1e-9);
                on_line.inflate_observed(&sensor, 4.0).unwrap();
                on_circle.inflate_observed(&sensor, 4.0).unwrap();
                for (heading, angle) in on_circle.members().iter().zip(on_line.members()) {
                    let error = heading.boxminus(&So2::from_radians(angle.x)).norm();
                    assert!(
                        error < 1e-9,
                        "{analysis:?}, turn {turn}: {} vs {}",
                        heading.radians(),
                        angle.x
                    );
                }
                let difference = on_circle.covariance().unwrap() - on_line.covariance().unwrap();
                assert!(difference.norm() < 1e-9, "{analysis:?}, turn {turn}: {difference}");
            }
        }
    }

    /// Attitudes spread about one axis, and measured nearly a half turn away about the same axis:
    /// a gain of 1.8 / 2.8, so they turn by 1.93 rad.
    #[test]
    fn attitudes_turn_toward_a_measurement_near_a_half_turn_away() {
        let start = Attitude::from_rotation_vector(&Vector3::new(0.3, -1.2, 0.8));
        let axis = Vector3::new(2.0, -1.0, 2.0) / 3.0;
        let members = [start.boxplus(&(axis * -0.3)), start.boxplus(&(axis * 0.3))];
        let measurement = start.boxplus(&(axis * 3.0));
        for analysis in [Analysis::PerturbedObservations, Analysis::Adjustment] {
            for seed in 0..10 {
                let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(seed))
                    .unwrap()
                    .with_analysis(analysis);
                filter.update(&Direct(0.1), &measurement).unwrap();
                let expected = start.boxplus(&(axis * (3.0 * 1.8 / 2.8)));
                // The perturbations have a standard deviation of 0.2 rad after the gain.
                let (mean_bound, spread_bound) = match analysis {
                    Analysis::Adjustment => (1e-9, 0.3 / 2.8_f64.sqrt() + 1e-9),
                    Analysis::PerturbedObservations => (0.6, 0.9),
                };
                let mean = filter.estimate().unwrap();
                assert!(mean.boxminus(&expected).norm() < mean_bound, "{analysis:?}");
                for member in filter.members() {
                    assert!(member.boxminus(&mean).norm() < spread_bound, "{analysis:?}");
                }
            }
        }
    }

    /// Away from the half turn, the residual is $z \boxminus h(x^i)$, also where rotations do not
    /// commute; past it, it keeps turning the ensemble's way.
    #[test]
    fn residual_continues_past_the_half_turn() {
        let mut rng = Pcg64Mcg::new(17);
        let mut direction = || Vector3::from_fn(|_, _| standard_normal::<f64, _>(&mut rng)).normalize();
        let mean = Attitude::from_rotation_vector(&Vector3::new(0.3, -1.2, 0.8));
        for turn in [0.1, 0.5, 1.0] {
            for _ in 0..20 {
                let (prediction, innovation) = (mean.boxplus(&(direction() * 0.5)), direction() * turn);
                let measurement = mean.boxplus(&innovation);
                let residual = residual_beside_mean(&measurement, &prediction, &mean, &innovation);
                let error = (residual - measurement.boxminus(&prediction)).norm();
                assert!(error < 1e-3 * turn, "turn {turn}: {error}");
            }
        }
        let [mean, prediction, measurement] = [0.0_f64, -0.3, 3.0].map(So2::from_radians);
        let residual = residual_beside_mean(&measurement, &prediction, &mean, &Vector1::new(3.0));
        assert!((residual.x - 3.3).abs() < 1e-12);
        let [mean, prediction, measurement] = [2.0, -3.0, 1e6].map(Vector1::new);
        let residual = residual_beside_mean(&measurement, &prediction, &mean, &(measurement - mean));
        assert_eq!(residual, Vector1::new(1e6 + 3.0));
    }

    /// In `f32`, one rounding of a coordinate of 10⁴ is more than the mean's default tolerance.
    #[test]
    fn large_states_update_in_f32() {
        let mut rng = Pcg64Mcg::new(8);
        for size in [1e3_f32, 1e4, 1e5, 1e6] {
            for analysis in [Analysis::PerturbedObservations, Analysis::Adjustment] {
                for _ in 0..20 {
                    let centre = Vector2::new(size, -size);
                    let members: [Vector2<f32>; 20] =
                        core::array::from_fn(|_| centre + Vector2::from_fn(|_, _| standard_normal::<f32, _>(&mut rng)));
                    let mut filter = EnsembleKalmanFilter::new(members, rng.clone())
                        .unwrap()
                        .with_analysis(analysis);
                    let prior = filter.estimate().unwrap();
                    let measurement = prior + Vector2::new(1.0, -1.0);
                    filter.update(&Whole(1e-2_f32), &measurement).unwrap();
                    // With so little noise, the members end up at the measurement.
                    let distance = (filter.estimate().unwrap() - measurement).amax();
                    assert!(distance < 0.2, "{analysis:?} at {size}: {distance}");
                }
            }
        }
    }

    #[test]
    fn covariance_overflow_is_an_error() {
        let members = [Vector1::new(-1e200_f64), Vector1::new(1e200)];
        let filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1)).unwrap();
        assert_eq!(filter.covariance(), Err(FilterError::NonFinite));
        let members = [Vector1::new(-1e30_f32), Vector1::new(1e30)];
        let filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(1)).unwrap();
        assert_eq!(filter.covariance(), Err(FilterError::NonFinite));
    }
}
