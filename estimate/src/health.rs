//! Noticing that a filter has gone wrong without ever returning an error.
//!
//! A filter refuses a NaN and says so. It does not say when its covariance is too small, when a
//! sensor is always rejected, or when its uncertainty keeps growing. The checks here judge a filter
//! by evidence that every filter of its family produces, whatever its state means:
//!
//! | Evidence | Finding | Where |
//! |---|---|---|
//! | the average NIS over a window of updates | over- or underconfident | [`NisMonitor`] |
//! | rejections in a row by a gate | a sensor and the filter disagree | [`Gate::consecutive_rejections`](crate::gate::Gate::consecutive_rejections) |
//! | each variance against the caller's limit | too uncertain to use, or corrupt | [`UncertaintyLimits`] |
//! | $N_{\text{eff}} / N$ | particle weights degenerate | [`ParticleReport::effective_fraction`](crate::particle::ParticleReport::effective_fraction) |
//! | errors in a row | the filter is failing | [`FailureCounter`] |
//!
//! They are separate pieces, not one monitor, because only the application knows what losing a
//! given sensor means. Use one [`NisMonitor`] per sensor, so that a fast healthy one does not hide
//! a slow failing one. A check that does not apply to a filter does not compile.
//!
//! The checks only observe. What to do about a finding (reset, switch, warn) is the caller's
//! choice. They count updates, not seconds, so a sensor that has gone silent goes unnoticed here:
//! that takes a clock.
//!
//! # With a gate
//!
//! Give the monitor every report, also of the measurements a [`Gate`](crate::gate::Gate) rejects:
//! [`GateOutcome::report`](crate::gate::GateOutcome::report) has it. A filter that rejects
//! everything would otherwise look healthy. A tight gate raises the monitor's false alarms a
//! little, because a filter that goes without a good reading is a little more wrong at the next.
//!
//! # With delayed measurements
//!
//! [`Rollback`](crate::fusion::Rollback) replays updates, and
//! [`DelayedHorizon`](crate::fusion::DelayedHorizon) runs them late. Feed the monitor from their
//! methods whose names end in `_with`, such as
//! [`update_with`](crate::fusion::Rollback::update_with): they pass on the report of each measurement
//! once, with its final value.
//!
//! If the filter has to react to the monitor inside [`Models`](crate::fusion::Models), keep the monitor
//! in the same struct as the filter, as for a gate: it is then restored and replayed with the belief.
//! Each stored predict then holds a copy of the window.
//!
//! # Examples
//!
//! A cold store's thermometer is ten times noisier than its model says, so the filter trusts it too
//! much. No update fails, but the monitor notices:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::health::{Consistency, NisMonitor};
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, U1, Vector1};
//!
//! let drift = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(1e-4))?;
//! let thermometer = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01))?; // (0.1 °C)²
//! let mut filter = Kf::new(Vector1::new(-18.0), Dense::new(Matrix1::new(0.01))?)?;
//!
//! // Judge the last 8 readings; this linear filter, if its model were right, would be inside the
//! // bounds 99% of the time.
//! let mut monitor = NisMonitor::<f64, U1, 8>::new(0.99)?;
//! for reading in [-17.1, -18.9, -18.2, -16.8, -19.3, -17.5, -18.8, -17.2] {
//!     assert_eq!(monitor.consistency(), Consistency::Undecided); // the window is not full yet
//!     filter.predict(&drift, &Vector1::new(0.0))?;
//!     let report = filter.update(&thermometer, &Vector1::new(reading))?;
//!     monitor.update(&report);
//! }
//! assert_eq!(monitor.consistency(), Consistency::Overconfident);
//! # Ok::<(), FilterError>(())
//! ```

use core::cmp::Ordering;
use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, RealField};

use crate::FilterError;
use crate::consistency::chi_squared_bounds;
use crate::gaussian::GaussianReport;
use crate::manifold::{Manifold, Tangent};
use crate::model::StateMatrix;

/// What a window of NIS values says about a filter.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::health::{Consistency, NisMonitor};
/// use estimate::nalgebra::U2;
///
/// // No evidence is not good news.
/// let monitor = NisMonitor::<f64, U2, 20>::new(0.99)?;
/// assert_eq!(monitor.consistency(), Consistency::Undecided);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Consistency {
    /// Too few updates to say.
    Undecided,
    /// The average NIS is within its bounds.
    Consistent,
    /// The average NIS is above its bounds: the errors are larger than the filter believes.
    ///
    /// Usual causes: process or measurement noise set too small, an unmodelled bias or motion, a
    /// failing sensor, or an estimate that has diverged.
    Overconfident,
    /// The average NIS is below its bounds: the errors are smaller than the filter believes.
    ///
    /// Usual causes: process or measurement noise set too large, or readings that were already
    /// smoothed or are repeats of the last one. The estimate is usable but worse than it could be.
    Underconfident,
}

/// Judges one stream of measurements by its average NIS over the last `W` updates.
///
/// ```math
/// \bar\epsilon = \frac{1}{W} \sum_{i=k-W+1}^{k} \epsilon_{\nu,i}, \qquad
/// \frac{1}{W} \chi^2_{W m}\!\left(\frac{1 - p}{2}\right) \le \bar\epsilon
/// \le \frac{1}{W} \chi^2_{W m}\!\left(\frac{1 + p}{2}\right)
/// ```
///
/// `T` is the scalar, `M` the tangent dimension of the measurement and `W` the window. The bounds
/// are exact for a linear Gaussian filter with the right model, a
/// [diagnostic](crate::consistency#when-the-bounds-hold) for any other, and computed once. The memory is `W` scalars and the cost
/// per update is one pass over them, with no allocation.
///
/// A longer window finds smaller faults and takes longer to find any. The false alarm rate $1 - p$
/// is for one look at a full window. A monitor that is read after every update looks many times, so
/// over a long run it raises some false alarms: ask for a $p$ closer to one, or for the finding to
/// last.
///
/// Two monitors are equal if they have the same bounds and the same NIS values in the window, in the
/// same order: from then on, the same reports give the same findings. Values that have dropped out do
/// not count.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::filter::Update;
/// use estimate::gaussian::Kf;
/// use estimate::health::{Consistency, NisMonitor};
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
///
/// // The same reading over and over is less scatter than the model claims.
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let mut monitor = NisMonitor::<f64, U1, 10>::new(0.95)?;
/// for _ in 0..10 {
///     monitor.update(&filter.update(&sensor, &Vector1::new(0.1))?);
/// }
/// assert_eq!(monitor.consistency(), Consistency::Underconfident);
/// # Ok::<(), FilterError>(())
/// ```
///
/// A monitor for a measurement of another dimension does not compile:
///
/// ```compile_fail,E0308
/// # use estimate::FilterError;
/// # use estimate::covariance::Dense;
/// # use estimate::filter::Update;
/// # use estimate::gaussian::Kf;
/// # use estimate::health::NisMonitor;
/// # use estimate::model::LinearMeasurement;
/// # use estimate::nalgebra::{Matrix1, U2, Vector1};
/// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// # let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let mut monitor = NisMonitor::<f64, U2, 10>::new(0.95)?;
/// monitor.update(&filter.update(&sensor, &Vector1::new(0.1))?); // a one-dimensional sensor
/// # Ok::<(), FilterError>(())
/// ```
///
/// Nor does one for a particle filter, which reports no NIS:
///
/// ```compile_fail,E0308
/// # use estimate::FilterError;
/// # use estimate::filter::Update;
/// # use estimate::health::NisMonitor;
/// # use estimate::model::LinearMeasurement;
/// # use estimate::nalgebra::{Matrix1, U1, Vector1};
/// # use estimate::particle::{Particle, ParticleFilter};
/// # use rand_pcg::Pcg64Mcg;
/// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// # let particles = [Particle::new(Vector1::new(0.0)), Particle::new(Vector1::new(1.0))];
/// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
/// let mut monitor = NisMonitor::<f64, U1, 10>::new(0.95)?;
/// monitor.update(&filter.update(&sensor, &Vector1::new(0.1))?);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, Eq)]
pub struct NisMonitor<T, M, const W: usize> {
    /// The last NIS values, oldest overwritten first; the first `filled` are in use, and the others
    /// are left over from before a reset. Read it through `values`.
    window: [T; W],
    /// The slot the next value goes to.
    next: usize,
    filled: usize,
    lower: T,
    upper: T,
    measurement_dimension: PhantomData<M>,
}

impl<T, M, const W: usize> NisMonitor<T, M, W> {
    /// The NIS values in the window, oldest first.
    fn values(&self) -> impl Iterator<Item = &T> {
        // A full window's oldest value is in slot `next`. Until then `next` is `filled`, and the
        // first part is empty.
        let in_use = self.window.iter().take(self.filled);
        in_use.clone().skip(self.next).chain(in_use.take(self.next))
    }
}

/// Compares the values in the window, not the slots they are in.
impl<T: PartialEq, M: PartialEq, const W: usize> PartialEq for NisMonitor<T, M, W> {
    fn eq(&self, other: &Self) -> bool {
        self.lower == other.lower && self.upper == other.upper && self.values().eq(other.values())
    }
}

impl<T: RealField, M: DimName, const W: usize> NisMonitor<T, M, W> {
    /// A monitor with an empty window.
    ///
    /// Computes the bounds; see [`chi_squared_bounds`] for the cost.
    ///
    /// # Arguments
    ///
    /// * `probability` - The probability $p$ that a consistent filter's full window is inside the
    ///   bounds, in $(0, 1)$.
    ///
    /// # Returns
    ///
    /// The monitor, undecided until it has seen `W` updates.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if the probability is outside $(0, 1)$, or the window or the
    /// measurement is empty. [`FilterError::NotConverged`] if the bounds cannot be computed in `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::NisMonitor;
    /// use estimate::nalgebra::U1;
    ///
    /// assert!(NisMonitor::<f64, U1, 50>::new(0.99).is_ok());
    /// assert_eq!(NisMonitor::<f64, U1, 0>::new(0.99), Err(FilterError::InvalidArgument));
    /// ```
    pub fn new(probability: T) -> Result<Self, FilterError> {
        let samples = u32::try_from(W).map_err(|_| FilterError::InvalidArgument)?;
        let dof = u32::try_from(M::DIM).map_err(|_| FilterError::InvalidArgument)?;
        let (lower, upper) = chi_squared_bounds(samples, dof, probability)?;
        Ok(Self {
            window: core::array::from_fn(|_| T::zero()),
            next: 0,
            filled: 0,
            lower,
            upper,
            measurement_dimension: PhantomData,
        })
    }

    /// Adds one update's NIS, and forgets the oldest once the window is full.
    ///
    /// # Arguments
    ///
    /// * `report` - The update's report, whether or not a gate applied the measurement.
    ///
    /// # Returns
    ///
    /// The finding with this update, as [`consistency`](Self::consistency) gives it.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gate::{Gate, GateRecovery};
    /// use estimate::gaussian::Kf;
    /// use estimate::health::{Consistency, NisMonitor};
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, U1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut gate = Gate::<f64, U1>::new(0.99, GateRecovery::none())?;
    /// let mut monitor = NisMonitor::<f64, U1, 2>::new(0.99)?;
    /// for _ in 0..2 {
    ///     let outcome = gate.update(&mut filter, &sensor, &Vector1::new(100.0))?;
    ///     monitor.update(outcome.report()); // rejected, and still evidence
    /// }
    /// assert_eq!(monitor.consistency(), Consistency::Overconfident);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update(&mut self, report: &GaussianReport<T, M>) -> Consistency
    where
        DefaultAllocator: Allocator<M> + Allocator<M, M>,
    {
        // `next` is always inside the window; an empty window never gets past `new`.
        if let Some(slot) = self.window.get_mut(self.next) {
            *slot = report.nis();
        }
        let next = self.next.saturating_add(1);
        self.next = if next < W { next } else { 0 };
        self.filled = self.filled.saturating_add(1).min(W);
        self.consistency()
    }

    /// The finding from the window as it stands.
    ///
    /// # Returns
    ///
    /// [`Consistency::Undecided`] until the window is full, then what the average says.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::{Consistency, NisMonitor};
    /// use estimate::nalgebra::U3;
    ///
    /// let monitor = NisMonitor::<f32, U3, 30>::new(0.95)?;
    /// assert_eq!(monitor.consistency(), Consistency::Undecided);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn consistency(&self) -> Consistency {
        match self.mean() {
            Some(mean) if self.filled == W => {
                if mean > self.upper {
                    Consistency::Overconfident
                } else if mean < self.lower {
                    Consistency::Underconfident
                } else {
                    Consistency::Consistent
                }
            }
            _ => Consistency::Undecided,
        }
    }

    /// The average NIS over the window.
    ///
    /// # Returns
    ///
    /// The average of the values in the window, full or not, or `None` before the first.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Update;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::health::NisMonitor;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// # let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut monitor = NisMonitor::<f64, U1, 50>::new(0.95)?;
    /// assert_eq!(monitor.mean(), None);
    /// let report = filter.update(&sensor, &Vector1::new(2.0))?;
    /// monitor.update(&report);
    /// assert_eq!(monitor.mean(), Some(report.nis()));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn mean(&self) -> Option<T> {
        if self.filled == 0 {
            return None;
        }
        // Summed afresh, so a huge value leaves no rounding error behind when it drops out, and oldest
        // first, so that equal monitors round alike.
        let sum = self.values().fold(T::zero(), |sum, nis| sum + nis.clone());
        T::from_usize(self.filled).map(|count| sum / count)
    }

    /// The bounds on the average of a full window.
    ///
    /// # Returns
    ///
    /// `(lower, upper)`, from [`chi_squared_bounds`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::NisMonitor;
    /// use estimate::nalgebra::U2;
    ///
    /// let (lower, upper) = NisMonitor::<f64, U2, 50>::new(0.95)?.bounds();
    /// assert!(lower < 2.0 && 2.0 < upper); // the expected NIS is the measurement's dimension
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn bounds(&self) -> (T, T) {
        (self.lower.clone(), self.upper.clone())
    }

    /// Empties the window, for example when the filter is reinitialized.
    ///
    /// The monitor then equals a new one with the same bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Update;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::health::NisMonitor;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// # let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut monitor = NisMonitor::<f64, U1, 50>::new(0.95)?;
    /// monitor.update(&filter.update(&sensor, &Vector1::new(2.0))?);
    /// monitor.reset();
    /// assert_eq!(monitor.mean(), None);
    /// assert_eq!(monitor, NisMonitor::new(0.95)?);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn reset(&mut self) {
        self.next = 0;
        self.filled = 0;
    }
}

/// The largest standard deviation the caller accepts for each component of the error.
///
/// A covariance that keeps growing means that nothing observes that direction any more. How much
/// is too much depends on the application and on each component's units, so there is one limit per
/// tangent component and no default. The limits bound the filter's own uncertainty, not its error:
/// an overconfident filter passes them, and [`NisMonitor`] is the check for that.
///
/// # Examples
///
/// An attitude that is usable while its tilt is known to 2 degrees, whatever its heading does:
///
/// ```
/// use estimate::FilterError;
/// use estimate::health::UncertaintyLimits;
/// use estimate::manifold::so3::{Left, So3};
/// use estimate::nalgebra::{Matrix3, Vector3};
///
/// let tilt = 2.0_f64.to_radians();
/// let limits = UncertaintyLimits::<So3<f64, Left>>::new(Vector3::new(tilt, tilt, f64::INFINITY))?;
///
/// let settled = Matrix3::from_diagonal(&Vector3::new(1e-4, 1e-4, 1.0));
/// assert_eq!(limits.exceeded(&settled), None);
/// let drifted = Matrix3::from_diagonal(&Vector3::new(1e-4, 1e-2, 1.0));
/// assert_eq!(limits.exceeded(&drifted), Some(1)); // the second component of the tangent space
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct UncertaintyLimits<X: Manifold>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    standard_deviations: Tangent<X>,
}

impl<T, X> UncertaintyLimits<X>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// Limits from one standard deviation per tangent component.
    ///
    /// # Arguments
    ///
    /// * `standard_deviations` - The largest acceptable standard deviation of each component, in
    ///   that component's units. $+\infty$ leaves a component unlimited.
    ///
    /// # Returns
    ///
    /// The limits.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if a limit is zero, negative or NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::UncertaintyLimits;
    /// use estimate::nalgebra::Vector2;
    ///
    /// assert!(UncertaintyLimits::<Vector2<f64>>::new(Vector2::new(0.5, 20.0)).is_ok());
    /// let limits = UncertaintyLimits::<Vector2<f64>>::new(Vector2::new(0.5, 0.0));
    /// assert_eq!(limits, Err(FilterError::InvalidArgument));
    /// ```
    pub fn new(standard_deviations: Tangent<X>) -> Result<Self, FilterError> {
        if standard_deviations.iter().all(|limit| *limit > T::zero()) {
            Ok(Self { standard_deviations })
        } else {
            Err(FilterError::InvalidArgument)
        }
    }

    /// The component furthest above its limit, if any is.
    ///
    /// A covariance with a NaN or negative variance is corrupt, and its other variances mean nothing
    /// either. The first such component is returned ahead of any other, whatever its limit.
    ///
    /// The exception is a negative variance that is zero to rounding,
    ///
    /// ```math
    /// -\sqrt{\varepsilon}\, \sigma_{\max,i}^2 \le P_{ii} < 0,
    /// ```
    ///
    /// with $\varepsilon$ the machine epsilon and $\sigma_{\max,i}$ the component's limit. It counts as
    /// zero, because a healthy filter has such variances for what it knows exactly, as after a
    /// noise-free measurement. The limit sets the scale because it is in the component's own units;
    /// an unlimited component has no scale, so there any negative variance is corrupt.
    ///
    /// # Arguments
    ///
    /// * `covariance` - The covariance $P$, for example
    ///   [`belief().covariance().dense()`](crate::covariance::Covariance::dense), or
    ///   [`EnsembleKalmanFilter::covariance`](crate::ensemble::EnsembleKalmanFilter::covariance).
    ///
    /// # Returns
    ///
    /// The index of the first corrupt component, else of the one with the largest $\sqrt{P_{ii}}$
    /// relative to its limit, or `None` if every component is within its limit. An unlimited
    /// component is within its limit even at a variance of $+\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::filter::Filter;
    /// use estimate::gaussian::Kf;
    /// use estimate::health::UncertaintyLimits;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// // A tank's level in metres and its inflow in litres per second.
    /// let limits = UncertaintyLimits::<Vector2<f64>>::new(Vector2::new(0.1, 5.0))?;
    /// let covariance = Dense::new(Matrix2::new(0.09, 0.0, 0.0, 1.0))?;
    /// let filter = Kf::new(Vector2::new(2.0, 0.0), covariance)?;
    /// // The level is known to 0.3 m and the inflow to 1 L/s.
    /// assert_eq!(limits.exceeded(&filter.belief().covariance().dense()), Some(0));
    /// // A variance cannot be negative, so this covariance is corrupt.
    /// assert_eq!(limits.exceeded(&Matrix2::new(0.09, 0.0, 0.0, -1.0)), Some(1));
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn exceeded(&self, covariance: &StateMatrix<X>) -> Option<usize>
    where
        DefaultAllocator: Allocator<X::Dim, X::Dim>,
    {
        // Rounding is a few ε of the variances that cancelled. √ε leaves room for ones far above the
        // limit, and is still far too little to matter beside it.
        let rounding = T::default_epsilon().sqrt();
        let mut worst: Option<(usize, T)> = None;
        for (index, limit) in self.standard_deviations.iter().enumerate() {
            let variance = covariance.get((index, index))?;
            // Divide before squaring anything, so a limit in tiny units does not underflow.
            let corrupt = match variance.partial_cmp(&T::zero()) {
                None => true, // NaN.
                Some(Ordering::Less) => {
                    !limit.is_finite() || variance.clone() / limit.clone() / limit.clone() < -rounding.clone()
                }
                Some(_) => false,
            };
            if corrupt {
                return Some(index);
            }
            // ∞ / ∞ is NaN, which is not above anything, so an unlimited component stays unlimited.
            let ratio = variance.clone().max(T::zero()).sqrt() / limit.clone();
            let largest = worst.as_ref().map_or_else(T::one, |(_, ratio)| ratio.clone());
            if ratio > largest {
                worst = Some((index, ratio));
            }
        }
        worst.map(|(index, _)| index)
    }
}

/// Counts how many times in a row a step has failed.
///
/// One error is ordinary: the filter skips the step and carries on. A run of them means that the
/// filter no longer moves, and its belief is stale. Works for any filter, and for `predict` and
/// `update` alike.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::filter::Update;
/// use estimate::gaussian::Kf;
/// use estimate::health::FailureCounter;
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let mut failures = FailureCounter::new();
/// for reading in [f64::NAN, f64::NAN, f64::NAN] {
///     failures.update(&filter.update(&sensor, &Vector1::new(reading)));
/// }
/// assert_eq!(failures.consecutive(), 3);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FailureCounter {
    consecutive: u32,
}

impl FailureCounter {
    /// A counter at zero.
    ///
    /// # Returns
    ///
    /// The counter.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::health::FailureCounter;
    ///
    /// assert_eq!(FailureCounter::new().consecutive(), 0);
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self { consecutive: 0 }
    }

    /// Counts one step's result.
    ///
    /// # Arguments
    ///
    /// * `result` - What the step returned. An `Err` adds one and an `Ok` starts again from zero.
    ///
    /// # Returns
    ///
    /// The failures in a row, this one included.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::FailureCounter;
    ///
    /// let mut failures = FailureCounter::new();
    /// assert_eq!(failures.update::<()>(&Err(FilterError::NonFinite)), 1);
    /// assert_eq!(failures.update::<()>(&Err(FilterError::NonFinite)), 2);
    /// assert_eq!(failures.update(&Ok(())), 0);
    /// ```
    pub const fn update<R>(&mut self, result: &Result<R, FilterError>) -> u32 {
        self.consecutive = if result.is_ok() {
            0
        } else {
            self.consecutive.saturating_add(1)
        };
        self.consecutive
    }

    /// How many steps in a row have failed.
    ///
    /// # Returns
    ///
    /// The count since the last success; it stops at [`u32::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::FailureCounter;
    ///
    /// let mut failures = FailureCounter::new();
    /// failures.update::<()>(&Err(FilterError::Degenerate));
    /// assert_eq!(failures.consecutive(), 1);
    /// ```
    #[must_use]
    pub const fn consecutive(&self) -> u32 {
        self.consecutive
    }

    /// Starts again from zero, for example when the filter is reinitialized.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::health::FailureCounter;
    ///
    /// let mut failures = FailureCounter::new();
    /// failures.update::<()>(&Err(FilterError::Degenerate));
    /// failures.reset();
    /// assert_eq!(failures.consecutive(), 0);
    /// ```
    pub const fn reset(&mut self) {
        self.consecutive = 0;
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::allocator::Allocator;
    use nalgebra::{DefaultAllocator, Matrix1, Matrix2, RealField, U1, U2, U3, Vector1, Vector2, Vector3};
    use rand_pcg::Pcg64Mcg;

    use super::{Consistency, FailureCounter, NisMonitor, UncertaintyLimits};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gate::{Gate, GateRecovery};
    use crate::gaussian::{Ekf, GaussianReport, Kf, Ukf};
    use crate::manifold::Manifold;
    use crate::manifold::so2::So2;
    use crate::model::LinearMeasurement;
    use crate::particle::{Particle, ParticleFilter};
    use crate::test_models::{Attitude, Drift, Pose, Whole, covariance, perturb, scalar};

    const WINDOW: usize = 50;

    /// The shares of separate full windows found over- and underconfident, when the true
    /// measurement variance is `noise_ratio` times what the filter's model says.
    fn flagged<T, X, F>(filter: &mut F, start: X, probability: f64, noise_ratio: f64, windows: u32) -> (f64, f64)
    where
        T: RealField,
        X: Manifold<Scalar = T>,
        F: Predict<Drift<T>> + Update<Whole<T>, Report = GaussianReport<T, X::Dim>> + Filter<State = X>,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        let (drift, sensor) = (Drift(scalar::<T>(0.01)), Whole(scalar::<T>(0.04)));
        let true_variance = sensor.0.clone() * scalar(noise_ratio);
        let mut monitor = NisMonitor::<T, X::Dim, WINDOW>::new(scalar(probability)).unwrap();
        let mut rng = Pcg64Mcg::new(41);
        let mut truth = start;
        let (mut over, mut under) = (0.0, 0.0);
        for _ in 0..windows {
            monitor.reset();
            for _ in 0..WINDOW {
                assert_eq!(monitor.consistency(), Consistency::Undecided);
                truth = perturb(&truth, &drift.0, &mut rng);
                filter.predict(&drift, &()).unwrap();
                let reading = perturb(&truth, &true_variance, &mut rng);
                let finding = monitor.update(&filter.update(&sensor, &reading).unwrap());
                assert_eq!(finding, monitor.consistency());
            }
            match monitor.consistency() {
                Consistency::Overconfident => over += 1.0,
                Consistency::Underconfident => under += 1.0,
                Consistency::Consistent => {}
                Consistency::Undecided => panic!("a full window is decided"),
            }
        }
        (over / f64::from(windows), under / f64::from(windows))
    }

    /// Within four standard deviations of a Monte Carlo estimate of the false alarm rate.
    fn assert_calibrated(name: &str, (over, under): (f64, f64), probability: f64, windows: u32) {
        let expected = 1.0 - probability;
        let deviation = (expected * probability / f64::from(windows)).sqrt();
        std::println!("{name}: over {over}, under {under}, expected {expected} ± {deviation}");
        assert!((over + under - expected).abs() < 4.0 * deviation, "{name}");
    }

    #[test]
    fn false_alarms_match_the_probability() {
        for (probability, windows) in [(0.95, 2000), (0.99, 4000)] {
            let mut kalman = Kf::new(Vector1::new(0.0), covariance::<f64, U1>(0.04)).unwrap();
            let shares = flagged(&mut kalman, Vector1::new(0.0), probability, 1.0, windows);
            assert_calibrated("KF", shares, probability, windows);
        }
    }

    #[test]
    fn works_on_any_manifold_and_scalar() {
        fn check<T: RealField>(name: &str) {
            const WINDOWS: u32 = 300;
            let pose = Pose {
                heading: So2::from_radians(scalar::<T>(3.0)),
                position: Vector2::new(scalar(1.0), scalar(-1.0)),
            };
            let mut filter = Ekf::new(pose.clone(), covariance::<T, U3>(0.04)).unwrap();
            let shares = flagged(&mut filter, pose, 0.95, 1.0, WINDOWS);
            assert_calibrated(&std::format!("EKF on a pose, {name}"), shares, 0.95, WINDOWS);
        }
        check::<f64>("f64");
        check::<f32>("f32");
        let start = Attitude::<f64>::from_rotation_vector(&Vector3::new(0.3, -0.2, 0.1));
        let mut filter = Ukf::new(start, covariance::<f64, U3>(0.04)).unwrap();
        assert_calibrated("UKF on SO(3)", flagged(&mut filter, start, 0.95, 1.0, 300), 0.95, 300);
    }

    #[test]
    fn wrong_noise_is_flagged_the_right_way_round() {
        let shares = |ratio| {
            let mut kalman = Kf::new(Vector1::new(0.0), covariance::<f64, U1>(0.04)).unwrap();
            flagged(&mut kalman, Vector1::new(0.0), 0.99, ratio, 500)
        };
        let (over, under) = shares(2.0);
        std::println!("noise understated: over {over}, under {under}");
        assert!(over > 0.5 && under < 0.001);
        let (over, under) = shares(0.25);
        std::println!("noise overstated: over {over}, under {under}");
        assert!(under > 0.9 && over < 0.001);
    }

    fn walker() -> (Kf<Vector1<f64>>, Whole<f64>) {
        (
            Kf::new(Vector1::new(0.0), covariance::<f64, U1>(1.0)).unwrap(),
            Whole(1.0),
        )
    }

    /// The window holds exactly the last `W` values, and says nothing before that.
    #[test]
    fn the_window_slides() {
        let (filter, sensor) = walker();
        // S = 2 for a copy of the prior, so the NIS is z² / 2.
        let report = |nis: f64| {
            filter
                .clone()
                .update(&sensor, &Vector1::new((2.0 * nis).sqrt()))
                .unwrap()
        };
        let mut monitor = NisMonitor::<f64, U1, 3>::new(0.9).unwrap();
        for (nis, mean, finding) in [
            (60.0, 60.0, Consistency::Undecided),
            (1.0, 30.5, Consistency::Undecided),
            (2.0, 21.0, Consistency::Overconfident),
            (0.0, 1.0, Consistency::Consistent),
            (0.0, 2.0 / 3.0, Consistency::Consistent),
            (0.0, 0.0, Consistency::Underconfident),
        ] {
            assert_eq!(monitor.update(&report(nis)), finding);
            assert!((monitor.mean().unwrap() - mean).abs() < 1e-12);
        }
        monitor.reset();
        assert_eq!((monitor.consistency(), monitor.mean()), (Consistency::Undecided, None));
    }

    /// Monitors that behave alike from here on are equal, whatever they have seen before.
    #[test]
    fn equality_compares_the_values_in_the_window() {
        let (filter, sensor) = walker();
        let empty = NisMonitor::<f64, U1, 3>::new(0.9).unwrap();
        let after = |readings: &[f64]| {
            let mut monitor = empty;
            for reading in readings {
                monitor.update(&filter.clone().update(&sensor, &Vector1::new(*reading)).unwrap());
            }
            monitor
        };
        // The same three values at each offset in the ring.
        let reference = after(&[1.0, 2.0, 3.0]);
        assert_eq!(after(&[9.0, 1.0, 2.0, 3.0]), reference);
        assert_eq!(after(&[9.0, 9.0, 1.0, 2.0, 3.0]), reference);
        assert_ne!(after(&[1.0, 2.0, 4.0]), reference);
        // In another order, another value drops out next.
        assert_ne!(after(&[2.0, 3.0, 1.0]), reference);
        // The unused slots do not count, but how many there are does.
        assert_ne!(after(&[1.0, 2.0]), reference);
        assert_ne!(after(&[0.0]), empty);
        // Another probability gives other bounds.
        assert_ne!(NisMonitor::<f64, U1, 3>::new(0.95).unwrap(), empty);
    }

    #[test]
    fn a_reset_monitor_equals_a_new_one() {
        let (mut filter, sensor) = walker();
        let new = NisMonitor::<f64, U1, 3>::new(0.9).unwrap();
        let mut monitor = new;
        for reading in [1.0, 2.0, 3.0, 4.0] {
            monitor.update(&filter.update(&sensor, &Vector1::new(reading)).unwrap());
            assert_ne!(monitor, new);
            let mut reset = monitor;
            reset.reset();
            assert_eq!(reset, new);
        }
    }

    /// Equal monitors give the same average to the last bit: the sum does not depend on the offset.
    #[test]
    fn equal_monitors_have_equal_means() {
        let (filter, sensor) = walker();
        let report = |reading: f64| filter.clone().update(&sensor, &Vector1::new(reading)).unwrap();
        let mut rng = Pcg64Mcg::new(133);
        let mut long = NisMonitor::<f64, U1, 5>::new(0.9).unwrap();
        let mut reports = std::vec::Vec::new();
        for _ in 0..200 {
            reports.push(report(perturb(&Vector1::new(0.0), &100.0, &mut rng).x));
            long.update(&reports[reports.len() - 1]);
            let mut short = NisMonitor::<f64, U1, 5>::new(0.9).unwrap();
            for report in reports.iter().rev().take(5).rev() {
                short.update(report);
            }
            assert_eq!(short, long);
            assert_eq!(short.mean(), long.mean());
        }
    }

    /// One huge value must not leave rounding error behind once it has left the window.
    #[test]
    fn a_huge_value_leaves_no_trace() {
        let (filter, sensor) = walker();
        let report = |reading: f64| filter.clone().update(&sensor, &Vector1::new(reading)).unwrap();
        let mut monitor = NisMonitor::<f64, U1, 4>::new(0.9).unwrap();
        monitor.update(&report(1e12));
        for _ in 0..4 {
            monitor.update(&report(1.0));
        }
        assert!((monitor.mean().unwrap() - 0.5).abs() < 1e-12);
        // Values whose sum overflows are still far too large, not a NaN.
        for _ in 0..4 {
            monitor.update(&report(1.5e154));
        }
        assert_eq!(monitor.consistency(), Consistency::Overconfident);
    }

    /// A filter that rejects everything returns no error and is flagged, and a healthy sensor on
    /// the same filter does not hide it.
    #[test]
    fn a_gated_out_stream_is_flagged_on_its_own() {
        let (mut filter, sensor) = walker();
        let mut gates = [Gate::<f64, U1>::new(0.99, GateRecovery::none()).unwrap(); 2];
        let mut monitors = [NisMonitor::<f64, U1, 10>::new(0.999).unwrap(); 2];
        let mut rng = Pcg64Mcg::new(2);
        for _ in 0..10 {
            for (offset, (gate, monitor)) in [0.0, 50.0].into_iter().zip(gates.iter_mut().zip(&mut monitors)) {
                let reading = perturb(&Vector1::new(offset), &1.0, &mut rng);
                monitor.update(gate.update(&mut filter, &sensor, &reading).unwrap().report());
            }
        }
        assert_eq!(gates[1].consecutive_rejections(), 10);
        assert_eq!(monitors[0].consistency(), Consistency::Consistent);
        assert_eq!(monitors[1].consistency(), Consistency::Overconfident);
    }

    /// Rescaling the state with its limits, or the measurement with its noise, changes no finding.
    #[test]
    fn findings_do_not_depend_on_units() {
        let findings = |state_scale: Matrix2<f64>, measurement_scale: Matrix2<f64>| {
            let motion = crate::model::LinearProcess::new(
                Matrix2::identity(),
                nalgebra::Matrix2x1::zeros(),
                state_scale * Matrix2::from_diagonal(&Vector2::new(0.01, 0.02)) * state_scale,
            )
            .unwrap();
            let sensor = LinearMeasurement::new(
                measurement_scale * Matrix2::new(1.0, 0.0, 0.5, 1.0) * state_scale.try_inverse().unwrap(),
                measurement_scale * Matrix2::identity() * 0.1 * measurement_scale,
            )
            .unwrap();
            let prior = Dense::new(state_scale * Matrix2::identity() * state_scale).unwrap();
            let mut filter = Kf::new(Vector2::zeros(), prior).unwrap();
            let limits = UncertaintyLimits::<Vector2<f64>>::new(state_scale * Vector2::new(0.3, 0.2)).unwrap();
            let mut monitor = NisMonitor::<f64, U2, 10>::new(0.8).unwrap();
            let mut rng = Pcg64Mcg::new(29);
            let mut found = std::vec::Vec::new();
            for step in 0..200 {
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                // Every other stretch has no measurements, so the uncertainty grows past its limits.
                if step % 40 < 20 {
                    let reading = measurement_scale * perturb(&Vector2::zeros(), &0.1, &mut rng);
                    monitor.update(&filter.update(&sensor, &reading).unwrap());
                }
                let exceeded = limits.exceeded(&filter.belief().covariance().dense());
                found.push((monitor.consistency(), exceeded));
            }
            found
        };
        let reference = findings(Matrix2::identity(), Matrix2::identity());
        for expected in [Consistency::Consistent, Consistency::Underconfident] {
            assert!(reference.iter().any(|(finding, _)| *finding == expected));
        }
        for expected in [None, Some(1)] {
            assert!(reference.iter().any(|(_, exceeded)| *exceeded == expected));
        }
        let scale = Matrix2::from_diagonal(&Vector2::new(1e6, 1e-6));
        assert_eq!(findings(scale, Matrix2::identity()), reference);
        assert_eq!(findings(Matrix2::identity(), scale), reference);
    }

    #[test]
    fn limits_name_the_worst_component() {
        let limits = UncertaintyLimits::<Vector3<f64>>::new(Vector3::new(1.0, 10.0, f64::INFINITY)).unwrap();
        let exceeded =
            |variances: [f64; 3]| limits.exceeded(&nalgebra::Matrix3::from_diagonal(&Vector3::from(variances)));
        assert_eq!(exceeded([1.0, 100.0, 1e300]), None); // at the limit is within it
        assert_eq!(exceeded([1.1, 0.0, 0.0]), Some(0));
        assert_eq!(exceeded([4.0, 900.0, 0.0]), Some(1)); // 2 times the limit against 3
        assert_eq!(exceeded([9.0, 400.0, 0.0]), Some(0));
        assert_eq!(exceeded([9.0, f64::NAN, 0.0]), Some(1));
        assert_eq!(exceeded([f64::NAN, 1e9, 0.0]), Some(0));
        assert_eq!(exceeded([0.0, 0.0, f64::NAN]), Some(2));
        for bad in [0.0, -1.0, f64::NAN] {
            let limits = UncertaintyLimits::<Vector2<f64>>::new(Vector2::new(1.0, bad));
            assert_eq!(limits, Err(FilterError::InvalidArgument));
        }
    }

    #[test]
    fn a_corrupt_variance_is_never_within_a_limit() {
        fn check<T: RealField>() {
            for limit in [0.1, f64::INFINITY] {
                let limits = UncertaintyLimits::<Vector2<T>>::new(Vector2::new(scalar(0.1), scalar(limit))).unwrap();
                let exceeded = |variances: [f64; 2]| {
                    limits.exceeded(&Matrix2::from_diagonal(&Vector2::from(variances.map(scalar::<T>))))
                };
                for corrupt in [-100.0, -1e-4, f64::NEG_INFINITY, f64::NAN] {
                    assert_eq!(exceeded([corrupt, 0.0]), Some(0));
                    assert_eq!(exceeded([0.0, corrupt]), Some(1));
                    assert_eq!(exceeded([1.0, corrupt]), Some(1)); // corrupt goes before too uncertain
                }
                assert_eq!(exceeded([-100.0, f64::NEG_INFINITY]), Some(0));
                assert_eq!(exceeded([0.0, -0.0]), None);
            }
        }
        check::<f64>();
        check::<f32>();
    }

    /// Rounding of what is known exactly is not a finding, in any units, but the same number is one
    /// where it is not small.
    #[test]
    fn a_variance_that_is_zero_to_rounding_is_within_its_limit() {
        fn check<T: RealField>(rounding: f64) {
            for limit in [1.0, 1e-15, 1e15] {
                let limits = UncertaintyLimits::<Vector2<T>>::new(Vector2::new(scalar(limit), scalar(1.0))).unwrap();
                let exceeded = |ratio: f64, other: f64| {
                    let variances = Vector2::new(scalar(ratio * limit * limit), scalar(other));
                    limits.exceeded(&Matrix2::from_diagonal(&variances))
                };
                assert_eq!(exceeded(-rounding, 0.5), None);
                assert_eq!(exceeded(-rounding, 4.0), Some(1));
                assert_eq!(exceeded(-1e-2, 4.0), Some(0));
            }
            // Without a limit there is no scale to call it small by.
            let unlimited = UncertaintyLimits::<Vector1<T>>::new(Vector1::new(scalar(f64::INFINITY))).unwrap();
            assert_eq!(unlimited.exceeded(&Matrix1::new(scalar(-rounding))), Some(0));
        }
        check::<f64>(1e-15);
        check::<f32>(1e-6);
    }

    /// A noise-free sensor leaves variances that are zero, give or take the rounding.
    #[test]
    fn a_filter_that_knows_a_component_exactly_is_within_its_limits() {
        fn check<T: RealField>() {
            let limits = UncertaintyLimits::<Vector2<T>>::new(Vector2::repeat(scalar(1.0))).unwrap();
            let mut rng = Pcg64Mcg::new(133);
            let mut negative = 0;
            for _ in 0..1000 {
                let [first, second, third] =
                    [(); 3].map(|()| perturb(&Vector1::new(T::zero()), &scalar(0.1), &mut rng).x.clone());
                let root = Matrix2::new(first, T::zero(), second, third);
                let mut filter = Kf::new(Vector2::zeros(), Dense::new(&root * root.transpose()).unwrap()).unwrap();
                let sensor =
                    LinearMeasurement::new(nalgebra::Matrix1x2::new(T::one(), scalar(0.3)), Matrix1::new(T::zero()))
                        .unwrap();
                filter.update(&sensor, &Vector1::new(T::zero())).unwrap();
                // The state in other coordinates, the first of them the one just measured.
                let motion = crate::model::LinearProcess::new(
                    Matrix2::new(T::one(), scalar(0.3), T::zero(), T::one()),
                    nalgebra::Matrix2x1::zeros(),
                    Matrix2::zeros(),
                )
                .unwrap();
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                let covariance = filter.belief().covariance().dense();
                negative += i32::from(covariance.m11 < T::zero());
                assert_eq!(limits.exceeded(&covariance), None, "{covariance}");
            }
            assert!(negative > 0, "the test needs some negative variances");
        }
        check::<f64>();
        check::<f32>();
    }

    /// "Unlimited" holds for any variance, and an infinite one is above every other limit.
    #[test]
    fn infinite_variances() {
        let limits = UncertaintyLimits::<Vector2<f64>>::new(Vector2::new(f64::INFINITY, 1e300)).unwrap();
        let exceeded = |variances: [f64; 2]| limits.exceeded(&Matrix2::from_diagonal(&Vector2::from(variances)));
        assert_eq!(exceeded([f64::INFINITY, 1.0]), None);
        assert_eq!(exceeded([f64::INFINITY, f64::INFINITY]), Some(1));
    }

    #[test]
    fn failures_count_until_a_success() {
        let mut failures = FailureCounter::new();
        let (mut filter, sensor) = walker();
        let mut step = |reading: f64| failures.update(&filter.update(&sensor, &Vector1::new(reading)));
        assert_eq!(
            [step(f64::NAN), step(f64::INFINITY), step(0.0), step(f64::NAN)],
            [1, 2, 0, 1]
        );
        let mut full = FailureCounter { consecutive: u32::MAX };
        assert_eq!(full.update::<()>(&Err(FilterError::NonFinite)), u32::MAX);
    }

    /// The report has the weights' spread before resampling makes them equal again.
    #[test]
    fn degenerate_weights_show_in_the_report() {
        let particles = [-5.0, -4.0, 4.0, 5.0].map(|position| Particle::new(Vector1::new(position)));
        let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0)).unwrap();
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01)).unwrap();
        let report = filter.update(&sensor, &Vector1::new(5.0)).unwrap();
        assert!((report.effective_fraction() - 0.25_f64).abs() < 1e-9);
        assert!(report.resampled() && (filter.effective_sample_size() - 4.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_bad_settings() {
        for probability in [0.0, 1.0, f64::NAN] {
            assert_eq!(
                NisMonitor::<f64, U1, 5>::new(probability),
                Err(FilterError::InvalidArgument)
            );
        }
        assert_eq!(NisMonitor::<f64, U1, 0>::new(0.9), Err(FilterError::InvalidArgument));
    }
}
