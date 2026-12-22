//! Rejecting outliers, and recovering from a wrong rejection.
//!
//! A Gaussian filter believes every measurement, so one wild reading can drag the estimate far
//! off. A [`Gate`] compares how surprising a measurement is with what chance allows, and drops it
//! when it is too surprising. The measure is the normalized innovation squared (NIS), which has no
//! units and which every Gaussian update reports
//! ([`GaussianReport::nis`](crate::gaussian::GaussianReport::nis)):
//!
//! ```math
//! \epsilon_\nu = y^\top S^{-1} y \le \gamma, \qquad
//! \gamma = F^{-1}_{\chi^2_m}(p)
//! ```
//!
//! The threshold $\gamma$ is the $\chi^2$ quantile at a probability $p$ the caller chooses, with
//! as many degrees of freedom as the measurement has dimensions.
//!
//! - [`Gate`] — the threshold, and how many readings in a row have failed it
//! - [`GateOutcome`] — what happened to one measurement, with its report
//! - [`GateRecovery`] — what to do about a rejection, so that a wrong filter finds its way back
//!
//! A gate belongs to one stream of measurements. Keep one per sensor, next to the filter, so that
//! one sensor's readings do not reset another's count.
//!
//! # Why recovery matters
//!
//! A gate cannot tell a bad measurement from a bad filter: both give a large NIS. A filter that is
//! wrong and sure of itself rejects the reading that would correct it, then the next one, and
//! never recovers. [`GateRecovery`] offers two ways back:
//!
//! - **Inflation** grows the covariance on each rejection, only in the directions the measurement
//!   observes ([`InflateObserved`]). The filter grows less sure until it listens again.
//! - **A forced update** applies the $n$-th failure in a row, whatever its NIS. It bounds how long
//!   the filter goes without this sensor, but it takes the reading at face value.
//!
//! Neither tells a jump in the state from a sensor that has failed and stays wrong: with recovery
//! on, **a persistent fault is accepted in the end**. That is the price of being able to recover.
//! If a wrong reading is worse than none, leave recovery off and watch
//! [`consecutive_rejections`](Gate::consecutive_rejections) instead.
//!
//! # Choosing the probability
//!
//! A consistent filter rejects a fraction $1 - p$ of good readings. In use it is a little more,
//! because a filter that goes without a good reading is a little more wrong at the next one. A
//! larger $p$ loses fewer good readings and lets larger outliers through. There is no default, because the right value depends on
//! how common outliers are and what each kind of mistake costs.
//!
//! # Examples
//!
//! The charge of a battery, from a voltage reading. The pack is swapped for a full one, so every
//! reading is suddenly far from the estimate. The gate rejects the first few, the filter grows
//! less sure, and then follows:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Filter, Predict};
//! use estimate::gate::{Gate, GateOutcome, GateRecovery};
//! use estimate::gaussian::Kf;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, U1, Vector1};
//!
//! // Charge from 0 to 1; the voltage above empty is 1.2 V when full.
//! let discharge = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(1.0), Matrix1::new(1e-6))?;
//! let voltmeter = LinearMeasurement::new(Matrix1::new(1.2), Matrix1::new(1e-4))?;
//! let mut filter = Kf::new(Vector1::new(0.3), Dense::new(Matrix1::new(1e-4))?)?;
//!
//! // Reject what a good reading would exceed once in a hundred times; double P on a rejection.
//! let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none().with_inflation(2.0)?)?;
//!
//! let mut rejected = 0;
//! for _ in 0..30 {
//!     filter.predict(&discharge, &Vector1::new(0.0))?;
//!     match gate.update(&mut filter, &voltmeter, &Vector1::new(1.2))? {
//!         GateOutcome::Accepted(_) | GateOutcome::Forced(_) => {}
//!         GateOutcome::Rejected(_) => rejected += 1,
//!     }
//! }
//! assert!((1..15).contains(&rejected));
//! assert!((filter.belief().mean().x - 1.0).abs() < 0.01);
//! # Ok::<(), FilterError>(())
//! ```
//!
//! With `GateRecovery::none()`, the same loop rejects all thirty.

use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, RealField};

use crate::FilterError;
use crate::consistency::chi_squared_quantile;
use crate::filter::{InflateObserved, Update};
use crate::gaussian::GaussianReport;
use crate::model::MeasurementModel;

/// What a [`Gate`] does after a rejection.
///
/// Start from [`none`](Self::none) and add either way back, or both. With both, the covariance
/// grows on each rejection and the $n$-th failure in a row is applied. The
/// [module docs](self#why-recovery-matters) compare them.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::gate::GateRecovery;
///
/// let recovery = GateRecovery::none().with_inflation(1.5)?.with_forced_update(20)?;
/// assert_eq!((recovery.inflation(), recovery.forced_update()), (1.5, Some(20)));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateRecovery<T> {
    /// The covariance factor on each rejection; one is no inflation.
    inflation: T,
    /// The failure in a row that is applied anyway; never zero.
    forced_update: Option<u32>,
}

impl<T: RealField> GateRecovery<T> {
    /// No recovery: a rejection changes nothing.
    ///
    /// # Returns
    ///
    /// The setting under which a rejected measurement leaves the filter exactly as it was.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::gate::GateRecovery;
    ///
    /// let recovery = GateRecovery::<f64>::none();
    /// assert_eq!((recovery.inflation(), recovery.forced_update()), (1.0, None));
    /// ```
    pub fn none() -> Self {
        Self {
            inflation: T::one(),
            forced_update: None,
        }
    }

    /// Grows the covariance by a factor on each rejection, in the directions observed.
    ///
    /// ```math
    /// P \leftarrow P + (\alpha - 1)\, G M^{+} G^\top, \qquad G = P_{xz}, \qquad M = S - R
    /// ```
    ///
    /// The predicted variance of the measurement, $M$, grows by exactly $\alpha$. After $k$
    /// rejections in a row it has grown by about $\alpha^k$, so a filter that is $e$ standard
    /// deviations wrong listens again after about $2 \ln e / \ln \alpha$ readings.
    ///
    /// # Arguments
    ///
    /// * `factor` - The factor $\alpha \ge 1$; one is no inflation.
    ///
    /// # Returns
    ///
    /// The recovery with this inflation.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if the factor is below one or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gate::GateRecovery;
    ///
    /// assert_eq!(GateRecovery::none().with_inflation(2.0)?.inflation(), 2.0);
    /// assert_eq!(GateRecovery::none().with_inflation(0.5), Err(FilterError::InvalidArgument));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_inflation(mut self, factor: T) -> Result<Self, FilterError> {
        if !factor.is_finite() || factor < T::one() {
            return Err(FilterError::InvalidArgument);
        }
        self.inflation = factor;
        Ok(self)
    }

    /// Applies the $n$-th failure in a row, whatever its NIS.
    ///
    /// # Arguments
    ///
    /// * `failure` - Which failure in a row to apply, $n \ge 1$. One applies every measurement and
    ///   only labels the ones that failed.
    ///
    /// # Returns
    ///
    /// The recovery with this forced update.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] for zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gate::GateRecovery;
    ///
    /// // Four rejections, then the fifth failure is applied.
    /// let recovery = GateRecovery::<f64>::none().with_forced_update(5)?;
    /// assert_eq!(recovery.forced_update(), Some(5));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_forced_update(mut self, failure: u32) -> Result<Self, FilterError> {
        if failure == 0 {
            return Err(FilterError::InvalidArgument);
        }
        self.forced_update = Some(failure);
        Ok(self)
    }

    /// The covariance factor applied on each rejection.
    ///
    /// # Returns
    ///
    /// $\alpha$; one means no inflation.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::gate::GateRecovery;
    ///
    /// assert_eq!(GateRecovery::<f32>::none().inflation(), 1.0);
    /// ```
    pub fn inflation(&self) -> T {
        self.inflation.clone()
    }

    /// The failure in a row that is applied anyway.
    ///
    /// # Returns
    ///
    /// $n$, or `None` if no failure is ever applied.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::gate::GateRecovery;
    ///
    /// assert_eq!(GateRecovery::<f64>::none().forced_update(), None);
    /// ```
    pub const fn forced_update(&self) -> Option<u32> {
        self.forced_update
    }
}

/// What a [`Gate`] did with one measurement, and the update's report.
///
/// The report is there in every case, so a rejected measurement's NIS can still be logged or
/// averaged.
///
/// # Examples
///
/// ```
/// use estimate::gate::GateOutcome;
///
/// let outcome = GateOutcome::Rejected(42.0);
/// assert!(!outcome.is_applied());
/// assert_eq!(*outcome.report(), 42.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use = "a rejected measurement did not update the filter"]
pub enum GateOutcome<R> {
    /// The measurement passed the gate and was applied.
    Accepted(R),
    /// The measurement failed the gate but was applied, because too many in a row had failed.
    ///
    /// Only with [`GateRecovery::with_forced_update`].
    Forced(R),
    /// The measurement failed the gate and was not applied.
    ///
    /// The belief is unchanged, apart from any inflation the caller asked for with
    /// [`GateRecovery::with_inflation`].
    Rejected(R),
}

impl<R> GateOutcome<R> {
    /// Whether the filter took the measurement.
    ///
    /// # Returns
    ///
    /// `true` for [`Accepted`](Self::Accepted) and [`Forced`](Self::Forced).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::gate::GateOutcome;
    ///
    /// assert!(GateOutcome::Accepted(()).is_applied());
    /// assert!(GateOutcome::Forced(()).is_applied());
    /// assert!(!GateOutcome::Rejected(()).is_applied());
    /// ```
    pub const fn is_applied(&self) -> bool {
        matches!(self, Self::Accepted(_) | Self::Forced(_))
    }

    /// The update's report, whatever happened to the measurement.
    ///
    /// # Returns
    ///
    /// The report by reference; [`into_report`](Self::into_report) takes it out.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::gate::GateOutcome;
    ///
    /// assert_eq!(GateOutcome::Forced(3).report(), &3);
    /// ```
    pub const fn report(&self) -> &R {
        match self {
            Self::Accepted(report) | Self::Forced(report) | Self::Rejected(report) => report,
        }
    }

    /// The update's report, whatever happened to the measurement.
    ///
    /// # Returns
    ///
    /// The report by value.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::gate::GateOutcome;
    ///
    /// assert_eq!(GateOutcome::Rejected(3).into_report(), 3);
    /// ```
    pub fn into_report(self) -> R {
        match self {
            Self::Accepted(report) | Self::Forced(report) | Self::Rejected(report) => report,
        }
    }
}

/// Rejects a measurement whose NIS exceeds the $\chi^2$ quantile at `M` degrees of freedom.
///
/// `T` is the scalar and `M` the tangent dimension of the measurement. The gate sees only the
/// update's report, never the state, so one gate works with every filter that reports a NIS and on
/// every manifold.
///
/// The gate is not part of the filter: the caller owns it and passes the filter in. Its only state
/// is the count of failures in a row. Inside [`Rollback`](crate::fusion::Rollback) and
/// [`DelayedHorizon`](crate::fusion::DelayedHorizon) that count has to be replayed with the belief,
/// so put the filter and its gates in one struct and wrap that.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::gate::{Gate, GateRecovery};
/// use estimate::gaussian::Kf;
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
///
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none())?;
///
/// assert!(gate.update(&mut filter, &sensor, &Vector1::new(0.5))?.is_applied());
/// let before = filter.clone();
/// assert!(!gate.update(&mut filter, &sensor, &Vector1::new(100.0))?.is_applied());
/// assert_eq!(filter, before);
/// # Ok::<(), FilterError>(())
/// ```
///
/// A gate for a measurement of another dimension does not compile:
///
/// ```compile_fail,E0271
/// # use estimate::FilterError;
/// # use estimate::covariance::Dense;
/// # use estimate::gate::{Gate, GateRecovery};
/// # use estimate::gaussian::Kf;
/// # use estimate::model::LinearMeasurement;
/// # use estimate::nalgebra::{Matrix1, U2, Vector1};
/// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// # let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let mut gate = Gate::<f64, U2>::new(0.99, GateRecovery::none())?;
/// gate.update(&mut filter, &sensor, &Vector1::new(0.5))?; // a one-dimensional sensor
/// # Ok::<(), FilterError>(())
/// ```
///
/// Nor does one around a particle filter, which reports no NIS:
///
/// ```compile_fail,E0277
/// # use estimate::FilterError;
/// # use estimate::gate::{Gate, GateRecovery};
/// # use estimate::model::LinearMeasurement;
/// # use estimate::nalgebra::{Matrix1, U1, Vector1};
/// # use estimate::particle::{Particle, ParticleFilter};
/// # use rand_pcg::Pcg64Mcg;
/// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// # let particles = [Particle::new(Vector1::new(0.0)), Particle::new(Vector1::new(1.0))];
/// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
/// let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none())?;
/// gate.update(&mut filter, &sensor, &Vector1::new(0.5))?;
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate<T, M> {
    threshold: T,
    recovery: GateRecovery<T>,
    consecutive_rejections: u32,
    measurement_dimension: PhantomData<M>,
}

impl<T: RealField, M: DimName> Gate<T, M> {
    /// A gate that a good measurement passes with a given probability.
    ///
    /// The threshold is computed here, once; see [`chi_squared_quantile`] for its cost.
    ///
    /// # Arguments
    ///
    /// * `probability` - The probability $p$ that a consistent filter accepts a good measurement,
    ///   in $(0, 1)$.
    /// * `recovery` - What to do after a rejection.
    ///
    /// # Returns
    ///
    /// The gate, with no rejections counted.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if the probability is outside $(0, 1)$ or the measurement
    /// has no dimensions, and [`FilterError::NotConverged`] if the quantile cannot be computed in
    /// `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gate::{Gate, GateRecovery};
    /// use estimate::nalgebra::U3;
    ///
    /// let gate = Gate::<f64, U3>::new(0.95, GateRecovery::none())?;
    /// assert!((gate.threshold() - 7.815).abs() < 1e-3); // the chi-squared table, 3 degrees of freedom
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(probability: T, recovery: GateRecovery<T>) -> Result<Self, FilterError> {
        let dof = u32::try_from(M::DIM).map_err(|_| FilterError::InvalidArgument)?;
        Ok(Self {
            threshold: chi_squared_quantile(probability, dof)?,
            recovery,
            consecutive_rejections: 0,
            measurement_dimension: PhantomData,
        })
    }

    /// Updates the filter with a measurement, unless the measurement fails the gate.
    ///
    /// # Arguments
    ///
    /// * `filter` - The filter to update.
    /// * `model` - The measurement model, as for [`Update::update`].
    /// * `measurement` - The measurement.
    ///
    /// # Returns
    ///
    /// What happened, with the report of the update that was applied or would have been.
    ///
    /// # Errors
    ///
    /// Whatever the filter's `update` returns, such as [`FilterError::NonFinite`] for a NaN
    /// measurement: such a measurement is never forced through. With inflation, also what
    /// [`InflateObserved::inflate_observed`] returns. The filter and the count are then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gate::{Gate, GateOutcome, GateRecovery};
    /// use estimate::gaussian::Kf;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, U1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none().with_forced_update(2)?)?;
    ///
    /// let far = Vector1::new(100.0);
    /// assert!(matches!(gate.update(&mut filter, &sensor, &far)?, GateOutcome::Rejected(_)));
    /// assert!(matches!(gate.update(&mut filter, &sensor, &far)?, GateOutcome::Forced(_)));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update<F, H>(
        &mut self,
        filter: &mut F,
        model: &H,
        measurement: &H::Z,
    ) -> Result<GateOutcome<GaussianReport<T, M>>, FilterError>
    where
        F: InflateObserved<H> + Update<H, Report = GaussianReport<T, M>> + Clone,
        H: MeasurementModel<F::State>,
        DefaultAllocator: Allocator<M> + Allocator<M, M>,
    {
        // Update a copy: whether to keep it is known only from its report.
        let mut updated = filter.clone();
        let report = updated.update(model, measurement)?;
        if report.nis() <= self.threshold {
            *filter = updated;
            self.reset();
            return Ok(GateOutcome::Accepted(report));
        }
        let failures = self.consecutive_rejections.saturating_add(1);
        if self.recovery.forced_update.is_some_and(|limit| failures >= limit) {
            *filter = updated;
            self.reset();
            return Ok(GateOutcome::Forced(report));
        }
        if self.recovery.inflation > T::one() {
            filter.inflate_observed(model, self.recovery.inflation())?;
        }
        self.consecutive_rejections = failures;
        Ok(GateOutcome::Rejected(report))
    }

    /// The NIS above which a measurement fails.
    ///
    /// # Returns
    ///
    /// $\gamma$, the $\chi^2_m$ quantile at the gate's probability.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gate::{Gate, GateRecovery};
    /// use estimate::nalgebra::U1;
    ///
    /// let gate = Gate::<f64, U1>::new(0.99, GateRecovery::none())?;
    /// assert!((gate.threshold() - 6.635).abs() < 1e-3);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn threshold(&self) -> T {
        self.threshold.clone()
    }

    /// How many measurements in a row the gate has rejected.
    ///
    /// # Returns
    ///
    /// The count since the last measurement that was applied; it stops at [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gate::{Gate, GateRecovery};
    /// use estimate::nalgebra::U1;
    ///
    /// let gate = Gate::<f64, U1>::new(0.99, GateRecovery::none())?;
    /// assert_eq!(gate.consecutive_rejections(), 0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn consecutive_rejections(&self) -> u32 {
        self.consecutive_rejections
    }

    /// Forgets the rejections counted so far, for example when the filter is reinitialized.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gate::{Gate, GateRecovery};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// # let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none())?;
    /// assert!(!gate.update(&mut filter, &sensor, &Vector1::new(100.0))?.is_applied());
    /// assert_eq!(gate.consecutive_rejections(), 1);
    /// gate.reset();
    /// assert_eq!(gate.consecutive_rejections(), 0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn reset(&mut self) {
        self.consecutive_rejections = 0;
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::allocator::Allocator;
    use nalgebra::{
        DefaultAllocator, DimName, Matrix1, Matrix1x2, Matrix1x3, Matrix2, Matrix2x1, Matrix3, OVector, RealField,
        SMatrix, U1, U2, U3, Vector1, Vector2, Vector3,
    };
    use rand_core::Rng;
    use rand_pcg::Pcg64Mcg;

    use super::{Gate, GateOutcome, GateRecovery};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::ensemble::{Analysis, EnsembleKalmanFilter};
    use crate::filter::{Estimate, Filter, InflateObserved, Predict, Update};
    use crate::gaussian::{Ekf, GaussianReport, Kf, Ukf};
    use crate::manifold::so2::So2;
    use crate::manifold::so3::{Right, So3};
    use crate::manifold::{Manifold, Tangent};
    use crate::model::{
        GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearizeMeasurement, LinearizeProcess,
        MeasurementModel, ProcessModel, StateMatrix, standard_normal,
    };

    type Attitude<T> = So3<T, Right>;

    /// x ⊞ w with w ~ N(0, variance · I), on any manifold.
    fn perturb<T, X, R>(state: &X, variance: &T, rng: &mut R) -> X
    where
        T: RealField,
        X: Manifold<Scalar = T>,
        R: Rng,
        DefaultAllocator: Allocator<X::Dim>,
    {
        let deviation = variance.clone().sqrt();
        let noise: Tangent<X> = OVector::<T, X::Dim>::from_fn(|_, _| standard_normal::<T, R>(rng) * deviation.clone());
        state.boxplus(&noise)
    }

    /// A random walk with this variance per step, on any manifold.
    struct Drift<T>(T);

    impl<T: RealField, X: Manifold<Scalar = T>> ProcessModel<X> for Drift<T>
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        type Input = ();
    }

    impl<T: RealField, X: Manifold<Scalar = T>> GaussianProcess<X> for Drift<T>
    where
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        fn transition(&self, state: &X, _input: &()) -> X {
            state.clone()
        }
        fn process_noise(&self, _state: &X, _input: &()) -> StateMatrix<X> {
            StateMatrix::<X>::identity() * self.0.clone()
        }
    }

    impl<T: RealField, X: Manifold<Scalar = T>> LinearizeProcess<X> for Drift<T> where
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>
    {
    }

    /// Observes the whole state with this variance: a measurement on the state's own manifold.
    struct Whole<T>(T);

    impl<T: RealField, X: Manifold<Scalar = T>> MeasurementModel<X> for Whole<T>
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        type Z = X;
    }

    impl<T: RealField, X: Manifold<Scalar = T>> GaussianMeasurement<X> for Whole<T>
    where
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        fn observe(&self, state: &X) -> X {
            state.clone()
        }
        fn measurement_noise(&self, _state: &X) -> StateMatrix<X> {
            StateMatrix::<X>::identity() * self.0.clone()
        }
    }

    impl<T: RealField, X: Manifold<Scalar = T>> LinearizeMeasurement<X> for Whole<T> where
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>
    {
    }

    /// The direction of a fixed vector, in body axes: it says nothing about turns around it.
    struct Direction;

    impl MeasurementModel<Attitude<f64>> for Direction {
        type Z = Vector3<f64>;
    }

    impl GaussianMeasurement<Attitude<f64>> for Direction {
        fn observe(&self, state: &Attitude<f64>) -> Vector3<f64> {
            state
                .unit_quaternion()
                .inverse_transform_vector(&Vector3::new(0.0, 0.0, 1.0))
        }
        fn measurement_noise(&self, _state: &Attitude<f64>) -> Matrix3<f64> {
            Matrix3::identity() * 1e-4
        }
    }

    impl LinearizeMeasurement<Attitude<f64>> for Direction {}

    /// A composite manifold: a heading and a position in the plane.
    #[derive(Clone, Debug, PartialEq)]
    struct Pose<T: RealField> {
        heading: So2<T>,
        position: Vector2<T>,
    }

    impl<T: RealField> Manifold for Pose<T> {
        type Scalar = T;
        type Dim = U3;
        fn boxplus(&self, delta: &Vector3<T>) -> Self {
            Self {
                heading: self.heading.boxplus(&Vector1::new(delta.x.clone())),
                position: self.position.boxplus(&Vector2::new(delta.y.clone(), delta.z.clone())),
            }
        }
        fn boxminus(&self, base: &Self) -> Vector3<T> {
            let turn = self.heading.boxminus(&base.heading);
            let shift = self.position.boxminus(&base.position);
            Vector3::new(turn.x.clone(), shift.x.clone(), shift.y.clone())
        }
    }

    fn scalar<T: RealField>(value: f64) -> T {
        nalgebra::convert(value)
    }

    fn covariance<T: RealField, N: DimName>(variance: f64) -> Dense<T, N>
    where
        DefaultAllocator: Allocator<N, N>,
    {
        Dense::new(nalgebra::OMatrix::<T, N, N>::identity() * scalar::<T>(variance)).unwrap()
    }

    /// Runs a filter on data from its own model, and returns the fraction the gate rejected.
    ///
    /// The gate decides on a copy and the filter takes every reading, so that it stays consistent.
    /// A filter that goes without a good reading is a little wrong, and so rejects a few more.
    fn rejected_fraction<T, X, F>(filter: &mut F, start: X, probability: f64, steps: u32) -> f64
    where
        T: RealField,
        X: Manifold<Scalar = T>,
        F: Predict<Drift<T>>
            + InflateObserved<Whole<T>>
            + Update<Whole<T>, Report = GaussianReport<T, X::Dim>>
            + Filter<State = X>
            + Clone,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        let (drift, sensor) = (Drift(scalar::<T>(0.01)), Whole(scalar::<T>(0.04)));
        let mut gate = Gate::<T, X::Dim>::new(scalar(probability), GateRecovery::none()).unwrap();
        let mut rng = Pcg64Mcg::new(17);
        let mut truth = start;
        let mut rejected = 0_u32;
        for _ in 0..steps {
            truth = perturb(&truth, &drift.0, &mut rng);
            filter.predict(&drift, &()).unwrap();
            let measurement = perturb(&truth, &sensor.0, &mut rng);
            let outcome = gate.update(&mut filter.clone(), &sensor, &measurement).unwrap();
            if !outcome.is_applied() {
                rejected = rejected.saturating_add(1);
            }
            filter.update(&sensor, &measurement).unwrap();
        }
        f64::from(rejected) / f64::from(steps)
    }

    /// Within four standard deviations of a Monte Carlo estimate of `1 - probability`.
    fn assert_rejects(name: &str, fraction: f64, probability: f64, steps: u32) {
        let expected = 1.0 - probability;
        let deviation = (expected * probability / f64::from(steps)).sqrt();
        std::println!("{name}: rejected {fraction}, expected {expected} ± {deviation}");
        assert!(
            (fraction - expected).abs() < 4.0 * deviation,
            "{name}: {fraction} vs {expected}"
        );
    }

    #[test]
    fn a_consistent_filter_rejects_the_stated_fraction() {
        const STEPS: u32 = 5000;
        for probability in [0.9, 0.99] {
            let mut kalman = Kf::new(Vector2::new(1.0, 2.0), covariance::<f64, U2>(0.04)).unwrap();
            let fraction = rejected_fraction(&mut kalman, Vector2::new(1.0, 2.0), probability, STEPS);
            assert_rejects("KF on ℝ²", fraction, probability, STEPS);

            let start = Attitude::<f64>::from_rotation_vector(&Vector3::new(0.3, -0.2, 0.1));
            let mut extended = Ekf::new(start, covariance::<f64, U3>(0.04)).unwrap();
            let fraction = rejected_fraction(&mut extended, start, probability, STEPS);
            assert_rejects("EKF on SO(3)", fraction, probability, STEPS);

            let mut unscented = Ukf::new(start, covariance::<f64, U3>(0.04)).unwrap();
            let fraction = rejected_fraction(&mut unscented, start, probability, STEPS);
            assert_rejects("UKF on SO(3)", fraction, probability, STEPS);
        }
    }

    /// The same gate on every kind of state, in both scalars, with a measurement on the state's
    /// own manifold.
    #[test]
    fn works_on_any_manifold_and_scalar() {
        fn check<T: RealField>(name: &str) {
            const STEPS: u32 = 2000;
            let heading = So2::from_radians(scalar::<T>(3.0));
            let mut filter = Ekf::new(heading.clone(), covariance::<T, U1>(0.04)).unwrap();
            let fraction = rejected_fraction(&mut filter, heading.clone(), 0.95, STEPS);
            assert_rejects(&std::format!("SO(2), {name}"), fraction, 0.95, STEPS);

            let pose = Pose {
                heading,
                position: Vector2::new(scalar(1.0), scalar(-1.0)),
            };
            let mut filter = Ekf::new(pose.clone(), covariance::<T, U3>(0.04)).unwrap();
            let fraction = rejected_fraction(&mut filter, pose.clone(), 0.95, STEPS);
            assert_rejects(&std::format!("EKF on a pose, {name}"), fraction, 0.95, STEPS);

            let mut filter = Ukf::new(pose.clone(), covariance::<T, U3>(0.04)).unwrap();
            let fraction = rejected_fraction(&mut filter, pose, 0.95, STEPS);
            assert_rejects(&std::format!("UKF on a pose, {name}"), fraction, 0.95, STEPS);
        }
        check::<f64>("f64");
        check::<f32>("f32");
    }

    fn walker() -> (Kf<Vector1<f64>>, Whole<f64>) {
        (
            Kf::new(Vector1::new(0.0), covariance::<f64, U1>(1.0)).unwrap(),
            Whole(1.0),
        )
    }

    #[test]
    fn a_rejection_leaves_the_filter_alone_and_returns_the_report() {
        let (mut filter, sensor) = walker();
        let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none()).unwrap();
        let before = filter.clone();
        let outcome = gate.update(&mut filter, &sensor, &Vector1::new(10.0)).unwrap();
        assert_eq!(filter, before);
        // y = 10, S = 1 + 1.
        let GateOutcome::Rejected(report) = outcome else {
            panic!("{outcome:?}");
        };
        assert!((report.nis() - 50.0).abs() < 1e-12);
    }

    #[test]
    fn an_accepted_update_is_the_plain_update() {
        let (mut filter, sensor) = walker();
        let mut plain = filter.clone();
        let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none().with_inflation(2.0).unwrap()).unwrap();
        let outcome = gate.update(&mut filter, &sensor, &Vector1::new(0.7)).unwrap();
        let report = plain.update(&sensor, &Vector1::new(0.7)).unwrap();
        assert_eq!(outcome, GateOutcome::Accepted(report));
        assert_eq!(filter, plain);
    }

    #[test]
    fn a_forced_update_is_the_plain_update_and_restarts_the_count() {
        let (mut filter, sensor) = walker();
        let recovery = GateRecovery::none().with_forced_update(3).unwrap();
        let mut gate = Gate::<f64, U1>::new(0.99, recovery).unwrap();
        let far = Vector1::new(100.0);
        for count in 1..=2 {
            assert!(!gate.update(&mut filter, &sensor, &far).unwrap().is_applied());
            assert_eq!(gate.consecutive_rejections(), count);
        }
        let mut plain = filter.clone();
        let outcome = gate.update(&mut filter, &sensor, &far).unwrap();
        assert_eq!(outcome, GateOutcome::Forced(plain.update(&sensor, &far).unwrap()));
        assert_eq!(filter, plain);
        assert_eq!(gate.consecutive_rejections(), 0);
    }

    #[test]
    fn a_non_finite_measurement_is_never_forced_through() {
        let (mut filter, sensor) = walker();
        let recovery = GateRecovery::none()
            .with_forced_update(1)
            .unwrap()
            .with_inflation(2.0)
            .unwrap();
        let mut gate = Gate::<f64, U1>::new(0.99, recovery).unwrap();
        let (filter_before, gate_before) = (filter.clone(), gate);
        for value in [f64::NAN, f64::INFINITY] {
            let outcome = gate.update(&mut filter, &sensor, &Vector1::new(value));
            assert_eq!(outcome, Err(FilterError::NonFinite));
            assert_eq!((&filter, gate), (&filter_before, gate_before));
        }
    }

    #[test]
    fn streams_are_independent() {
        let (mut filter, sensor) = walker();
        let mut faulty = Gate::<f64, U1>::new(0.99, GateRecovery::none()).unwrap();
        let mut healthy = faulty;
        for count in 1..=5 {
            assert!(
                !faulty
                    .update(&mut filter, &sensor, &Vector1::new(100.0))
                    .unwrap()
                    .is_applied()
            );
            assert!(
                healthy
                    .update(&mut filter, &sensor, &Vector1::new(0.0))
                    .unwrap()
                    .is_applied()
            );
            assert_eq!(
                (faulty.consecutive_rejections(), healthy.consecutive_rejections()),
                (count, 0)
            );
        }
    }

    /// The true value jumps by 20 once the filter has settled, and 900 readings follow. Returns
    /// how many were rejected and the final error.
    fn after_a_jump<F>(filter: &mut F, recovery: GateRecovery<f64>) -> (u32, f64)
    where
        F: Predict<Drift<f64>>
            + InflateObserved<Whole<f64>>
            + Update<Whole<f64>, Report = GaussianReport<f64, U1>>
            + Estimate
            + Filter<State = Vector1<f64>>
            + Clone,
    {
        let (drift, sensor) = (Drift(1e-3), Whole(1.0));
        let mut gate = Gate::<f64, U1>::new(0.997, recovery).unwrap();
        let mut rng = Pcg64Mcg::new(3);
        let mut truth = Vector1::new(0.0);
        let mut rejected = 0_u32;
        for step in 0..1000 {
            truth = perturb(&truth, &drift.0, &mut rng);
            if step == 100 {
                truth.x += 20.0;
            }
            filter.predict(&drift, &()).unwrap();
            let measurement = perturb(&truth, &sensor.0, &mut rng);
            let outcome = gate.update(filter, &sensor, &measurement).unwrap();
            if step >= 100 && !outcome.is_applied() {
                rejected = rejected.saturating_add(1);
            }
        }
        (rejected, filter.estimate().unwrap().x - truth.x)
    }

    fn random_walk_members() -> [Vector1<f64>; 60] {
        let mut rng = Pcg64Mcg::new(5);
        core::array::from_fn(|_| Vector1::new(standard_normal(&mut rng)))
    }

    #[test]
    fn recovers_from_a_jump_only_with_recovery() {
        let inflation = GateRecovery::none().with_inflation(2.0).unwrap();
        let start = || (Vector1::new(0.0), covariance::<f64, U1>(1.0));
        let kalman = || Kf::new(start().0, start().1).unwrap();

        let (rejected, error) = after_a_jump(&mut kalman(), GateRecovery::none());
        std::println!("none: {rejected} rejected, error {error}");
        assert_eq!(rejected, 900);
        assert!(error < -15.0);

        for recovery in [inflation, inflation.with_forced_update(50).unwrap()] {
            let mut unscented = Ukf::new(start().0, start().1).unwrap();
            let mut ensemble = EnsembleKalmanFilter::new(random_walk_members(), Pcg64Mcg::new(9))
                .unwrap()
                .with_analysis(Analysis::Adjustment);
            for (name, (rejected, error)) in [
                ("KF", after_a_jump(&mut kalman(), recovery)),
                ("UKF", after_a_jump(&mut unscented, recovery)),
                ("EnKF", after_a_jump(&mut ensemble, recovery)),
            ] {
                std::println!("{name}: {rejected} rejected, error {error}");
                assert!((1..60).contains(&rejected), "{name}: {rejected}");
                assert!(error.abs() < 0.8, "{name}: {error}");
            }
        }

        // Forcing alone moves the estimate, but slowly.
        let forced = GateRecovery::none().with_forced_update(5).unwrap();
        let (rejected, error) = after_a_jump(&mut kalman(), forced);
        std::println!("forced: {rejected} rejected, error {error}");
        assert!(rejected < 900 && error > -15.0);
    }

    /// Rescaling the state, or the measurement with its noise, changes no decision, with
    /// inflation on.
    #[test]
    fn decisions_do_not_depend_on_units() {
        // Position and velocity, and a sensor of both with very different scales.
        let decisions = |state_scale: Matrix2<f64>, measurement_scale: Matrix2<f64>| {
            let state_unscale = state_scale.try_inverse().unwrap();
            let transition = state_scale * Matrix2::new(1.0, 0.1, 0.0, 1.0) * state_unscale;
            let process_noise = state_scale * Matrix2::identity() * 1e-3 * state_scale;
            let motion = crate::model::LinearProcess::new(transition, Matrix2x1::zeros(), process_noise).unwrap();
            let sensor = LinearMeasurement::new(
                measurement_scale * Matrix2::new(1.0, 0.0, 0.5, 1.0) * state_unscale,
                measurement_scale * Matrix2::identity() * 0.1 * measurement_scale,
            )
            .unwrap();
            let prior = Dense::new(state_scale * Matrix2::identity() * state_scale).unwrap();
            let mut filter = Kf::new(Vector2::zeros(), prior).unwrap();
            let recovery = GateRecovery::none().with_inflation(1.5).unwrap();
            let mut gate = Gate::<f64, U2>::new(0.9, recovery).unwrap();
            let mut rng = Pcg64Mcg::new(23);
            let mut applied = std::vec::Vec::new();
            for step in 0..300 {
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                let jump = if step > 150 { 10.0 } else { 0.0 };
                let reading = perturb(&Vector2::new(jump, 0.0), &0.1, &mut rng);
                let outcome = gate
                    .update(&mut filter, &sensor, &(measurement_scale * reading))
                    .unwrap();
                applied.push(outcome.is_applied());
            }
            applied
        };
        let reference = decisions(Matrix2::identity(), Matrix2::identity());
        assert!(reference.iter().any(|applied| *applied) && reference.iter().any(|applied| !*applied));
        let scale = Matrix2::from_diagonal(&Vector2::new(1e6, 1e-6));
        assert_eq!(decisions(scale, Matrix2::identity()), reference);
        assert_eq!(decisions(Matrix2::identity(), scale), reference);
        assert_eq!(decisions(scale, scale), reference);
    }

    /// Position, velocity and a clock offset; the sensor sees a mix of the first two.
    fn correlated() -> (Vector3<f64>, Matrix3<f64>, LinearMeasurement<f64, U1, U3>) {
        let covariance = Matrix3::new(4.0, 0.5, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 3.0);
        let sensor = LinearMeasurement::new(Matrix1x3::new(1.0, 0.5, 0.0), Matrix1::new(0.25)).unwrap();
        (Vector3::zeros(), covariance, sensor)
    }

    /// Inflation multiplies the predicted measurement variance by the factor, leaves what the
    /// measurement says nothing about alone, and does not move the mean.
    #[test]
    fn inflation_grows_only_what_is_observed() {
        let (mean, prior, sensor) = correlated();
        let row = sensor.observation_jacobian(&mean).unwrap();
        // P − G M⁻¹ Gᵀ: the uncertainty left once the measured quantity is known.
        let unexplained = |covariance: &Matrix3<f64>| {
            let cross = covariance * row.transpose();
            covariance - cross * cross.transpose() / (row * cross).x
        };
        let check = |inflated: Matrix3<f64>, found_mean: &Vector3<f64>| {
            let (before, after) = (row * prior * row.transpose(), row * inflated * row.transpose());
            assert!((after.x - 3.0 * before.x).abs() < 1e-9, "{after} vs 3 × {before}");
            assert!((unexplained(&inflated) - unexplained(&prior)).norm() < 1e-9);
            assert!((inflated.m33 - prior.m33).abs() < 1e-12);
            assert_eq!(found_mean, &mean);
        };
        let mut kalman = Kf::new(mean, Dense::new(prior).unwrap()).unwrap();
        kalman.inflate_observed(&sensor, 3.0).unwrap();
        check(kalman.belief().covariance().dense(), kalman.belief().mean());
        let mut unscented = Ukf::new(mean, Dense::new(prior).unwrap()).unwrap();
        unscented.inflate_observed(&sensor, 3.0).unwrap();
        check(unscented.belief().covariance().dense(), unscented.belief().mean());
    }

    #[test]
    fn ensemble_inflation_matches_the_kalman_filter() {
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.5), Matrix1::new(0.25)).unwrap();
        let mut rng = Pcg64Mcg::new(11);
        let members: [Vector2<f64>; 12] = core::array::from_fn(|_| {
            let (first, second) = (standard_normal::<f64, _>(&mut rng), standard_normal::<f64, _>(&mut rng));
            Vector2::new(first, 0.4 * first + second)
        });
        let mut ensemble = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(0)).unwrap();
        let mean = ensemble.estimate().unwrap();
        let mut kalman = Kf::new(mean, Dense::new(ensemble.covariance().unwrap()).unwrap()).unwrap();
        ensemble.inflate_observed(&sensor, 3.0).unwrap();
        kalman.inflate_observed(&sensor, 3.0).unwrap();
        let difference = ensemble.covariance().unwrap() - kalman.belief().covariance().dense();
        assert!(difference.norm() < 1e-9, "{difference}");
        assert!((ensemble.estimate().unwrap() - mean).norm() < 1e-9);
    }

    /// A direction has three components and only two degrees of freedom, so $M$ is singular.
    #[test]
    fn inflation_handles_a_measurement_with_redundant_components() {
        let start = Attitude::<f64>::from_rotation_vector(&Vector3::new(0.4, -0.3, 0.2));
        let prior = Matrix3::new(0.02, 0.005, 0.0, 0.005, 0.03, 0.004, 0.0, 0.004, 0.05);
        let mut filter = Ekf::new(start, Dense::new(prior).unwrap()).unwrap();
        filter.inflate_observed(&Direction, 2.5).unwrap();
        let inflated = filter.belief().covariance().dense();
        let jacobian = Direction.observation_jacobian(&start).unwrap();
        let (before, after) = (
            jacobian * prior * jacobian.transpose(),
            jacobian * inflated * jacobian.transpose(),
        );
        assert!((after - before * 2.5).norm() < 1e-9, "{after} vs {before}");
        // The turn around the direction itself is not observed on its own.
        let axis = Direction.observe(&start);
        let unseen = |covariance: &Matrix3<f64>| {
            let information = covariance.try_inverse().unwrap();
            1.0 / (axis.transpose() * information * axis).x
        };
        assert!((unseen(&inflated) - unseen(&prior)).abs() < 1e-9);

        let mut unscented = Ukf::new(start, Dense::new(prior).unwrap()).unwrap();
        unscented.inflate_observed(&Direction, 2.5).unwrap();
        assert!((unscented.belief().covariance().dense() - inflated).norm() < 0.02);
    }

    /// A settled filter's covariance is small and uneven, so rounding can push the singular $M$
    /// of a direction slightly below zero. That is not an error.
    #[test]
    fn inflation_survives_rounding_in_a_singular_prediction() {
        /// Gravity in body axes, in m/s²: large next to a settled filter's uncertainty.
        struct Gravity;
        impl MeasurementModel<Attitude<f64>> for Gravity {
            type Z = Vector3<f64>;
        }
        impl GaussianMeasurement<Attitude<f64>> for Gravity {
            fn observe(&self, state: &Attitude<f64>) -> Vector3<f64> {
                Direction.observe(state) * 9.81
            }
            fn measurement_noise(&self, _state: &Attitude<f64>) -> Matrix3<f64> {
                Matrix3::identity() * 2.5e-3
            }
        }
        impl LinearizeMeasurement<Attitude<f64>> for Gravity {}

        let mut rng = Pcg64Mcg::new(31);
        for _ in 0..500 {
            let turn = Vector3::from_fn(|_, _| standard_normal::<f64, _>(&mut rng));
            let start = Attitude::<f64>::from_rotation_vector(&turn);
            // Tilt known to a fraction of a degree, heading to several: each axis its own scale.
            let root = Matrix3::from_fn(|_, column| {
                let scale = Vector3::new(1e-1, 1e-3, 1e-5)[column];
                standard_normal::<f64, _>(&mut rng) * scale
            });
            let prior = root * root.transpose() + Matrix3::identity() * 1e-12;
            let jacobian = Gravity.observation_jacobian(&start).unwrap();
            let predicted = jacobian * prior * jacobian.transpose();

            let mut extended = Ekf::new(start, Dense::new(prior).unwrap()).unwrap();
            extended.inflate_observed(&Gravity, 2.0).unwrap();
            let inflated = extended.belief().covariance().dense();
            let grown = jacobian * inflated * jacobian.transpose();
            assert!((grown - predicted * 2.0).norm() < 1e-6 * predicted.norm());
            assert!((inflated - prior).norm() < 1.001 * prior.norm());

            let mut unscented = Ukf::new(start, Dense::new(prior).unwrap()).unwrap();
            unscented.inflate_observed(&Gravity, 2.0).unwrap();
            let inflated = unscented.belief().covariance().dense();
            assert!((inflated - prior).norm() < 1.001 * prior.norm());
        }
    }

    /// A measurement of nothing cannot make the filter less sure of anything.
    #[test]
    fn inflation_ignores_what_is_not_observed() {
        let sensor = LinearMeasurement::new(Matrix1x2::zeros(), Matrix1::new(1.0)).unwrap();
        let mut filter = Kf::new(Vector2::new(1.0, 2.0), covariance::<f64, U2>(3.0)).unwrap();
        let before = filter.clone();
        filter.inflate_observed(&sensor, 10.0).unwrap();
        assert_eq!(filter, before);
    }

    #[test]
    fn inflation_errors_leave_the_filter_unchanged() {
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0)).unwrap();
        let kalman = Kf::new(Vector1::new(0.0), covariance::<f64, U1>(1.0)).unwrap();
        let unscented = Ukf::new(Vector1::new(0.0), covariance::<f64, U1>(1.0)).unwrap();
        let ensemble = EnsembleKalmanFilter::new([Vector1::new(0.0), Vector1::new(1.0)], Pcg64Mcg::new(0)).unwrap();
        for factor in [0.5, f64::NAN, f64::INFINITY] {
            let (mut first, mut second, mut third) = (kalman.clone(), unscented.clone(), ensemble.clone());
            assert_eq!(
                first.inflate_observed(&sensor, factor),
                Err(FilterError::InvalidArgument)
            );
            assert_eq!(
                second.inflate_observed(&sensor, factor),
                Err(FilterError::InvalidArgument)
            );
            assert_eq!(
                third.inflate_observed(&sensor, factor),
                Err(FilterError::InvalidArgument)
            );
            assert_eq!((&first, &second, &third), (&kalman, &unscented, &ensemble));
        }
        // An overflow is reported, not stored.
        let mut huge = Kf::new(Vector1::new(0.0), covariance::<f64, U1>(1e300)).unwrap();
        let before = huge.clone();
        assert_eq!(huge.inflate_observed(&sensor, 1e300), Err(FilterError::NonFinite));
        assert_eq!(huge, before);
    }

    #[test]
    fn rejects_bad_settings() {
        for probability in [0.0, 1.0, -0.1, f64::NAN] {
            let gate = Gate::<f64, U1>::new(probability, GateRecovery::none());
            assert_eq!(gate, Err(FilterError::InvalidArgument));
        }
        for factor in [0.99, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                GateRecovery::none().with_inflation(factor),
                Err(FilterError::InvalidArgument)
            );
        }
        assert_eq!(
            GateRecovery::<f64>::none().with_forced_update(0),
            Err(FilterError::InvalidArgument)
        );
    }

    /// The Kalman filter's inflation on a wide state agrees with the formula written out.
    #[test]
    fn inflation_matches_the_formula_with_several_components() {
        let prior = Matrix3::new(4.0, 0.5, 0.1, 0.5, 2.0, 0.2, 0.1, 0.2, 3.0);
        let jacobian = SMatrix::<f64, 2, 3>::new(1.0, 0.5, 0.0, 0.0, 1.0, -1.0);
        let sensor = LinearMeasurement::new(jacobian, Matrix2::identity()).unwrap();
        let mut filter = Kf::new(Vector3::zeros(), Dense::new(prior).unwrap()).unwrap();
        filter.inflate_observed(&sensor, 1.7).unwrap();
        let cross = prior * jacobian.transpose();
        let expected = prior + cross * (jacobian * cross).try_inverse().unwrap() * cross.transpose() * 0.7;
        assert!((filter.belief().covariance().dense() - expected).norm() < 1e-12);
    }
}
