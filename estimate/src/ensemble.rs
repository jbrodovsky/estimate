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
//!   fixed-size array ([`EnsembleArray`]) without an allocator or a `Vec` ([`EnsembleVec`]) with
//!   `alloc`. The update never allocates: $P_{xz}$ ($n \times m$) and $S$ ($m \times m$) are
//!   built by rank-one updates.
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
use nalgebra::{Cholesky, DefaultAllocator, Dim, OMatrix, OVector, RealField, U1};
use rand_core::Rng;

use crate::FilterError;
use crate::covariance::Gain;
use crate::filter::{Estimate, Filter, Predict, Update};
use crate::gaussian::GaussianReport;
use crate::manifold::{Manifold, MeanOptions, Tangent, weighted_mean};
use crate::model::{GaussianMeasurement, SampleProcess, semidefinite_cholesky, standard_normal};
use conjugate::Manifold as _;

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

/// Ensemble members in a `Vec`, sized at run time (needs `alloc`).
///
/// # Examples
///
/// ```
/// use estimate::ensemble::EnsembleVec;
/// use estimate::nalgebra::Vector1;
///
/// let members: EnsembleVec<Vector1<f64>> = (0..20).map(|index| Vector1::new(f64::from(index))).collect();
/// assert_eq!(members.len(), 20);
/// ```
#[cfg(feature = "alloc")]
pub type EnsembleVec<X> = alloc::vec::Vec<X>;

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
    /// Simple, and correct in distribution, but the perturbations add sampling noise.
    #[default]
    PerturbedObservations,
    /// The ensemble adjustment Kalman filter (EAKF), deterministic and serial.
    ///
    /// The measurement is whitened with $R = L L^\top$, then each whitened component
    /// $y = (L^{-1} (h(x) \boxminus z))_j$ (observed value $0$, variance $1$) is assimilated in
    /// turn. The observed ensemble is shifted and shrunk to the exact scalar posterior,
    ///
    /// ```math
    /// \sigma_a^2 = \frac{\sigma^2}{\sigma^2 + 1}, \qquad
    /// \bar y_a = \frac{\bar y}{\sigma^2 + 1}, \qquad
    /// \Delta y^i = \bar y_a + \frac{\sigma_a}{\sigma} (y^i - \bar y) - y^i,
    /// ```
    ///
    /// and each member moves by regression, $x^i \boxplus \frac{\operatorname{cov}(x, y)}{\sigma^2}
    /// \Delta y^i$. No perturbations, so less sampling noise at small $N$; the variant used in
    /// epidemic forecasting. A correlated $R$ is handled by the whitening.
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
    /// $N - 1 > 0$), [`FilterError::DimensionMismatch`] if `Dyn` members disagree in dimension,
    /// and [`FilterError::NonFinite`] for a NaN or infinite member.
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
        let dim = slice
            .first()
            .map(conjugate::Manifold::tangent_dim)
            .ok_or(FilterError::Degenerate)?;
        if slice.len() < 2 {
            return Err(FilterError::Degenerate);
        }
        for member in slice {
            check_state(member, dim)?;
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
    /// [`FilterError::NonFinite`] unless $\gamma$ is finite and at least 1.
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
    /// assert!(filter.with_inflation(0.9).is_err());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_inflation(mut self, inflation: T) -> Result<Self, FilterError> {
        if inflation.is_finite() && inflation >= T::one() {
            self.inflation = inflation;
            Ok(self)
        } else {
            Err(FilterError::NonFinite)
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
    /// let options = MeanOptions { tolerance: 1e-12, max_iterations: 50 };
    /// let filter = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0))?
    ///     .with_mean_options(options);
    /// assert_eq!(filter.mean_options().max_iterations, 50);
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
    /// assert_eq!(filter.mean_options().max_iterations, 20);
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
    /// [`FilterError::NotConverged`] if the manifold mean does not converge.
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
        let zero = mean.boxminus(&mean);
        let (rows, _) = zero.shape_generic();
        let mut covariance = OMatrix::<T, X::Dim, X::Dim>::zeros_generic(rows, rows);
        for member in members {
            let anomaly = member.boxminus(&mean);
            covariance.ger(sample_weight.clone(), &anomaly, &anomaly, T::one());
        }
        Ok(covariance)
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
            let dim = member.tangent_dim();
            let next = model.sample(member, input, &mut self.rng)?;
            check_state(&next, dim)?;
            *member = next;
        }
        if self.inflation > T::one() {
            let mean = members_mean(moved.as_ref(), &self.mean_options)?;
            for member in moved.as_mut() {
                let dim = member.tangent_dim();
                let inflated = mean.boxplus(&(member.boxminus(&mean) * self.inflation.clone()));
                check_state(&inflated, dim)?;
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
        let members = self.members.as_ref();
        let sample_weight = unbiased_weight::<T>(members.len())?;
        let member_weight = T::one() / count_as_scalar(members.len())?;
        let prior_mean = members_mean(members, &self.mean_options)?;
        let first_prediction = model.observe(&prior_mean);
        let measurement_dim = first_prediction.tangent_dim();
        // A `Dyn` measurement of the wrong length would make ⊟ panic, so check first.
        if measurement.tangent_dim() != measurement_dim {
            return Err(FilterError::DimensionMismatch {
                expected: measurement_dim,
                found: measurement.tangent_dim(),
            });
        }
        let predictions = members
            .iter()
            .map(|member| (model.observe(member), member_weight.clone()));
        let predicted_mean = weighted_mean(&first_prediction, &predictions, &self.mean_options)?;
        let measurement_noise = model.measurement_noise(&prior_mean);
        check_square(&measurement_noise, measurement_dim)?;

        // P_xz = Σ aᵢ ζᵢᵀ / (N − 1), S = Σ ζᵢ ζᵢᵀ / (N − 1) + R.
        let (state_rows, _) = prior_mean.boxminus(&prior_mean).shape_generic();
        let (measurement_rows, _) = predicted_mean.boxminus(&predicted_mean).shape_generic();
        let mut cross_covariance =
            OMatrix::<T, X::Dim, <H::Z as Manifold>::Dim>::zeros_generic(state_rows, measurement_rows);
        let mut innovation_covariance = measurement_noise.clone();
        for member in members {
            let anomaly = member.boxminus(&prior_mean);
            let prediction = model.observe(member);
            if prediction.tangent_dim() != measurement_dim {
                return Err(FilterError::DimensionMismatch {
                    expected: measurement_dim,
                    found: prediction.tangent_dim(),
                });
            }
            let measurement_anomaly = prediction.boxminus(&predicted_mean);
            cross_covariance.ger(sample_weight.clone(), &anomaly, &measurement_anomaly, T::one());
            innovation_covariance.ger(
                sample_weight.clone(),
                &measurement_anomaly,
                &measurement_anomaly,
                T::one(),
            );
        }
        let gain = Gain::from_cross_covariance(&cross_covariance, innovation_covariance)?;
        let report = GaussianReport::new(&gain, measurement.boxminus(&predicted_mean))?;

        let mut updated = self.members.clone();
        match self.analysis {
            Analysis::PerturbedObservations => {
                let noise_root = semidefinite_cholesky(&measurement_noise, measurement_dim)?;
                for member in updated.as_mut() {
                    let dim = member.tangent_dim();
                    let perturbation =
                        OVector::<T, <H::Z as Manifold>::Dim>::from_fn_generic(measurement_rows, U1, |_, _| {
                            standard_normal(&mut self.rng)
                        });
                    let residual = measurement.boxminus(&model.observe(member)) + &noise_root * perturbation;
                    let next = member.boxplus(&(gain.kalman_gain() * residual));
                    check_state(&next, dim)?;
                    *member = next;
                }
            }
            Analysis::Adjustment => {
                adjust(
                    updated.as_mut(),
                    model,
                    measurement,
                    &measurement_noise,
                    &self.mean_options,
                )?;
            }
        }
        self.members = updated;
        Ok(report)
    }
}

/// The serial EAKF analysis, one whitened measurement component at a time.
fn adjust<T, X, H>(
    members: &mut [X],
    model: &H,
    measurement: &H::Z,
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
    // y = (L⁻¹ (h(x) ⊟ z))_component: observed value 0, variance 1.
    let observed = |state: &X, component: usize| -> Result<T, FilterError> {
        let residual = model.observe(state).boxminus(measurement);
        lower
            .solve_lower_triangular(&residual)
            .and_then(|whitened| whitened.get(component).cloned())
            .filter(T::is_finite)
            .ok_or(FilterError::NonFinite)
    };
    for component in 0..measurement.tangent_dim() {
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
        if observed_variance <= T::zero() {
            // The ensemble does not see this component: nothing to learn from it.
            continue;
        }
        let regression = covariance * (sample_weight.clone() / observed_variance.clone());
        let denominator = observed_variance + T::one();
        let posterior_mean = observed_mean.clone() / denominator.clone();
        let shrink = (T::one() / denominator).sqrt();
        for member in members.iter_mut() {
            let value = observed(member, component)?;
            let increment = posterior_mean.clone() + shrink.clone() * (value.clone() - observed_mean.clone()) - value;
            let dim = member.tangent_dim();
            let next = member.boxplus(&(&regression * increment));
            check_state(&next, dim)?;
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

/// Checks a square `Dyn` matrix's size and finiteness.
fn check_square<T: RealField, M: Dim>(matrix: &OMatrix<T, M, M>, dim: usize) -> Result<(), FilterError>
where
    DefaultAllocator: Allocator<M, M>,
{
    let (rows, columns) = matrix.shape();
    if rows != dim || columns != dim {
        return Err(FilterError::DimensionMismatch {
            expected: dim,
            found: if rows == dim { columns } else { rows },
        });
    }
    if matrix.iter().all(T::is_finite) {
        Ok(())
    } else {
        Err(FilterError::NonFinite)
    }
}

/// A member's dimension and finiteness.
fn check_state<T: RealField, X: Manifold<Scalar = T>>(state: &X, dim: usize) -> Result<(), FilterError>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    if state.tangent_dim() != dim {
        return Err(FilterError::DimensionMismatch {
            expected: dim,
            found: state.tangent_dim(),
        });
    }
    if state.boxminus(state).iter().all(T::is_finite) {
        Ok(())
    } else {
        Err(FilterError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Matrix3, SMatrix, SVector, Vector1, Vector2, Vector3};
    use rand_pcg::Pcg64Mcg;

    use super::{Analysis, EnsembleKalmanFilter};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
    use crate::gaussian::Kf;

    use crate::manifold::so3::{Right, So3};
    use crate::model::{
        GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel,
        standard_normal,
    };
    use conjugate::Manifold as _;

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
        let dynamic = [
            nalgebra::DVector::from_element(2, 0.0),
            nalgebra::DVector::from_element(3, 0.0),
        ];
        assert!(matches!(
            EnsembleKalmanFilter::new(dynamic, Pcg64Mcg::new(0)).err(),
            Some(FilterError::DimensionMismatch { .. })
        ));
        assert_eq!(
            EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(f64::NAN)], Pcg64Mcg::new(0)).err(),
            Some(FilterError::NonFinite)
        );
        let empty: [Vector1<f64>; 0] = [];
        assert_eq!(
            EnsembleKalmanFilter::new(empty, Pcg64Mcg::new(0)).err(),
            Some(FilterError::Degenerate)
        );
        // A `Dyn` measurement of the wrong length.
        let members = [
            nalgebra::DVector::from_element(1, 0.0),
            nalgebra::DVector::from_element(1, 1.0),
        ];
        let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(0)).unwrap();
        let sensor =
            LinearMeasurement::new(nalgebra::DMatrix::identity(1, 1), nalgebra::DMatrix::identity(1, 1)).unwrap();
        assert!(matches!(
            filter.update(&sensor, &nalgebra::DVector::from_element(2, 0.0)),
            Err(FilterError::DimensionMismatch { .. })
        ));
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
        assert!(filter.clone().with_inflation(f64::NAN).is_err());
    }
}
