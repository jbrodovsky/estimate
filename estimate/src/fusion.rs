//! Time handling around any filter: delayed and out-of-sequence measurements.
//!
//! The core framework is discrete-time; time enters only through a model's `Input`. This module
//! is where delayed and out-of-sequence measurements are handled, as wrappers over any filter
//! rather than as part of the filter math.
//!
//! - [`Rollback`] — exact and general: a fixed-capacity history of $(t, \text{filter}, \text{step})$;
//!   a late measurement restores the snapshot before it, is applied, and every later step is
//!   replayed. Memory is $O(N \cdot \text{filter})$, which is large for a particle filter.
//! - [`DelayedHorizon`] — cheap and approximate: the filter runs a fixed `D` steps behind the
//!   present, so measurements up to `D` steps late arrive on time for it, and an output predictor
//!   ([`PropagateEstimate`]) carries a point estimate to the present with a complementary
//!   correction. Memory is $O(D)$ inputs and states, no filter snapshots, and each step costs the
//!   same.
//! - [`Models`] — what a wrapper replays: how to predict and update the inner filter. Inputs and
//!   measurements are user types (usually enums over sensors), so replay stays static dispatch.
//!
//! **Time** is a user type `Time: PartialOrd + Copy`: integer ticks, `f64` seconds, or anything
//! ordered. A late measurement must be stamped with a time the filter was at, the time of a stored
//! predict or the horizon; the wrapper does not split a predict interval, since only the model
//! knows how. With floating-point times, stamp measurements with the exact value passed to
//! `predict`.
//!
//! # Examples
//!
//! A position fix that arrives two steps late gives the same belief as one on time:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::fusion::{Models, Rollback};
//! use estimate::gaussian::Kf;
//! use estimate::covariance::Dense;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Vector1, Vector2};
//!
//! /// Constant velocity and a position sensor.
//! struct Tracking {
//!     motion: LinearProcess<f64, estimate::nalgebra::U2, estimate::nalgebra::U1>,
//!     position: LinearMeasurement<f64, estimate::nalgebra::U1, estimate::nalgebra::U2>,
//! }
//!
//! impl Models<Kf<Vector2<f64>>> for Tracking {
//!     type Input = ();
//!     type Measurement = f64;
//!     fn predict(&self, filter: &mut Kf<Vector2<f64>>, _input: &()) -> Result<(), FilterError> {
//!         filter.predict(&self.motion, &Vector1::zeros())
//!     }
//!     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<(), FilterError> {
//!         filter.update(&self.position, &Vector1::new(*position)).map(|_| ())
//!     }
//! }
//!
//! let models = Tracking {
//!     motion: LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), Matrix2x1::zeros(), Matrix2::identity() * 0.01)?,
//!     position: LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5))?,
//! };
//! let start = Kf::new(Vector2::new(0.0, 1.0), Dense::new(Matrix2::identity())?)?;
//!
//! // On time: predict to t = 1, update, predict to 2 and 3.
//! let mut on_time = Rollback::<_, _, u32, 8>::new(start.clone(), Tracking { ..models }, 0);
//! on_time.predict((), 1)?;
//! on_time.update(1.1, 1)?;
//! on_time.predict((), 2)?;
//! on_time.predict((), 3)?;
//!
//! // Late: the fix stamped t = 1 arrives at t = 3.
//! # let models = Tracking {
//! #     motion: LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), Matrix2x1::zeros(), Matrix2::identity() * 0.01)?,
//! #     position: LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5))?,
//! # };
//! let mut late = Rollback::<_, _, u32, 8>::new(start, models, 0);
//! late.predict((), 1)?;
//! late.predict((), 2)?;
//! late.predict((), 3)?;
//! late.update(1.1, 1)?;
//!
//! assert!((on_time.belief().mean() - late.belief().mean()).norm() < 1e-12);
//! # Ok::<(), FilterError>(())
//! ```

use core::cmp::Ordering;

use crate::FilterError;
use nalgebra::allocator::Allocator;
use nalgebra::{ComplexField, DefaultAllocator};

use crate::filter::{Estimate, Filter};
use crate::manifold::Manifold;

/// How a fusion wrapper predicts and updates its inner filter.
///
/// A wrapper stores inputs and measurements and replays them later, so it cannot hold the models
/// themselves (each sensor has its own type). Instead it holds one `Models` value and hands back
/// the stored [`Input`](Self::Input)s and [`Measurement`](Self::Measurement)s. With several
/// sensors, `Measurement` is an enum and [`update`](Self::update) matches on it. Everything stays
/// static dispatch.
///
/// Both methods must be deterministic functions of their arguments (and the filter, including its
/// random number generator): a wrapper that has to undo a failed replay recomputes the old steps.
///
/// # Examples
///
/// Two sensors on one Kalman filter:
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Predict, Update};
/// use estimate::fusion::Models;
/// use estimate::gaussian::Kf;
/// use estimate::model::{LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{U1, U2, Vector1, Vector2};
///
/// enum Reading {
///     Position(f64),
///     Velocity(f64),
/// }
///
/// struct Tracking {
///     motion: LinearProcess<f64, U2, U1>,
///     position: LinearMeasurement<f64, U1, U2>,
///     velocity: LinearMeasurement<f64, U1, U2>,
/// }
///
/// impl Models<Kf<Vector2<f64>>> for Tracking {
///     type Input = f64; // acceleration
///     type Measurement = Reading;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, acceleration: &f64) -> Result<(), FilterError> {
///         filter.predict(&self.motion, &Vector1::new(*acceleration))
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, reading: &Reading) -> Result<(), FilterError> {
///         match reading {
///             Reading::Position(z) => filter.update(&self.position, &Vector1::new(*z)).map(|_| ()),
///             Reading::Velocity(z) => filter.update(&self.velocity, &Vector1::new(*z)).map(|_| ()),
///         }
///     }
/// }
/// ```
pub trait Models<F> {
    /// The input to one predict step, $u_k$ (often including the step's duration).
    type Input;
    /// One measurement, from any of the sensors (usually an enum).
    type Measurement;

    /// Predicts the filter one step.
    ///
    /// # Arguments
    ///
    /// * `filter` - The filter to predict.
    /// * `input` - The step's input $u_k$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter holds the prediction.
    ///
    /// # Errors
    ///
    /// Whatever the filter's `predict` returns; the filter is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::Models;
    /// struct Counting;
    /// impl Models<u32> for Counting {
    ///     type Input = u32;
    ///     type Measurement = ();
    ///     fn predict(&self, count: &mut u32, steps: &u32) -> Result<(), FilterError> {
    ///         *count = count.checked_add(*steps).ok_or(FilterError::NonFinite)?;
    ///         Ok(())
    ///     }
    ///     fn update(&self, _count: &mut u32, _measurement: &()) -> Result<(), FilterError> {
    ///         Ok(())
    ///     }
    /// }
    /// let mut count = 0;
    /// Counting.predict(&mut count, &3)?;
    /// assert_eq!(count, 3);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn predict(&self, filter: &mut F, input: &Self::Input) -> Result<(), FilterError>;

    /// Updates the filter with one measurement.
    ///
    /// # Arguments
    ///
    /// * `filter` - The filter to update.
    /// * `measurement` - The measurement.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter holds the posterior. The filter's report is dropped: a replayed
    /// update has no caller to give it to.
    ///
    /// # Errors
    ///
    /// Whatever the filter's `update` returns, including [`FilterError::Gated`]; the filter is
    /// then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::Models;
    /// struct Latest;
    /// impl Models<f64> for Latest {
    ///     type Input = ();
    ///     type Measurement = f64;
    ///     fn predict(&self, _value: &mut f64, _input: &()) -> Result<(), FilterError> {
    ///         Ok(())
    ///     }
    ///     fn update(&self, value: &mut f64, measurement: &f64) -> Result<(), FilterError> {
    ///         *value = *measurement;
    ///         Ok(())
    ///     }
    /// }
    /// let mut value = 0.0;
    /// Latest.update(&mut value, &2.5)?;
    /// assert_eq!(value, 2.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn update(&self, filter: &mut F, measurement: &Self::Measurement) -> Result<(), FilterError>;
}

/// One stored step: a predict with its input, or an update with its measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Step<I, Z> {
    Predict(I),
    Update(Z),
}

/// A step, the time the filter reached with it, and the filter just before it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry<F, I, Z, Time> {
    time: Time,
    step: Step<I, Z>,
    before: F,
}

/// The ring of stored steps.
type History<F, M, Time, const N: usize> =
    Ring<Entry<F, <M as Models<F>>::Input, <M as Models<F>>::Measurement, Time>, N>;

/// Rollback for delayed and out-of-sequence measurements around any filter.
///
/// It keeps the last `N` steps, each with a snapshot (a clone) of the filter before it. A
/// measurement stamped $t_z$, older than the latest step, is fused exactly:
///
/// 1. restore the snapshot just after the last step at or before $t_z$;
/// 2. apply the measurement;
/// 3. replay every later step (predicts and updates) with the stored inputs and measurements;
/// 4. store the new snapshots and the measurement, so a later late measurement sees it.
///
/// The result is the belief the filter would have had if every measurement had arrived on time.
///
/// - **Horizon.** The ring holds `N` steps; the oldest falls off when it is full. The
///   [`horizon`](Self::horizon) is the time of the oldest state still restorable. A measurement
///   older than it returns [`FilterError::OutsideHorizon`]; one stamped between stored step
///   times, or after the latest, returns [`FilterError::UnalignedTime`].
/// - **Errors.** On `Err` (including one from the inner filter during replay) the filter, the
///   history and the time are unchanged. Undoing a failed replay recomputes the old snapshots,
///   which is why [`Models`] must be deterministic.
/// - **Cost.** Memory is `N` clones of the filter plus the stored inputs and measurements, with no
///   allocation (it builds without `alloc`). A late measurement costs one replay of the steps after
///   it. For a large filter (particles) or a long delay, the delayed-horizon estimator is the
///   cheaper, approximate alternative.
///
/// `Rollback` is a [`Filter`] (its belief is the inner filter's) and an [`Estimate`] when the
/// inner filter is. Its `predict` and `update` take a time, so it does not implement
/// [`Predict`](crate::filter::Predict) / [`Update`](crate::filter::Update).
///
/// # Examples
///
/// See the [module docs](self) for a late fix; here, the horizon:
///
/// ```
/// use estimate::FilterError;
/// use estimate::fusion::{Models, Rollback};
///
/// /// A filter that just counts predicts and records the last measurement.
/// struct Counting;
/// impl Models<(u32, u32)> for Counting {
///     type Input = ();
///     type Measurement = u32;
///     fn predict(&self, state: &mut (u32, u32), _input: &()) -> Result<(), FilterError> {
///         state.0 = state.0.saturating_add(1);
///         Ok(())
///     }
///     fn update(&self, state: &mut (u32, u32), measurement: &u32) -> Result<(), FilterError> {
///         state.1 = *measurement;
///         Ok(())
///     }
/// }
///
/// let mut rollback = Rollback::<_, _, u32, 2>::new((0, 0), Counting, 0);
/// for time in 1..=4 {
///     rollback.predict((), time)?;
/// }
/// // Two steps stored: the states at t = 2, 3 and 4 are reachable.
/// assert_eq!(rollback.horizon(), 2);
/// assert_eq!(rollback.update(7, 1), Err(FilterError::OutsideHorizon));
/// rollback.update(7, 2)?;
/// assert_eq!(*rollback.filter(), (4, 7));
/// # Ok::<(), FilterError>(())
/// ```
pub struct Rollback<F, M: Models<F>, Time, const N: usize> {
    filter: F,
    models: M,
    time: Time,
    horizon: Time,
    history: History<F, M, Time, N>,
}

impl<F, M, Time, const N: usize> Rollback<F, M, Time, N>
where
    F: Clone,
    M: Models<F>,
    Time: PartialOrd + Copy,
{
    /// A rollback wrapper around a filter at a start time, with an empty history.
    ///
    /// # Arguments
    ///
    /// * `filter` - The inner filter, at `time`.
    /// * `models` - How to predict and update it.
    /// * `time` - The filter's current time; also the first horizon.
    ///
    /// # Returns
    ///
    /// The wrapper.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Nothing;
    /// # impl Models<f64> for Nothing {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let rollback = Rollback::<_, _, f64, 16>::new(1.5, Nothing, 0.0);
    /// assert_eq!(rollback.time(), 0.0);
    /// assert!(rollback.is_empty());
    /// ```
    pub fn new(filter: F, models: M, time: Time) -> Self {
        Self {
            filter,
            models,
            time,
            horizon: time,
            history: Ring::new(),
        }
    }

    /// Predicts the filter to a later time.
    ///
    /// # Arguments
    ///
    /// * `input` - The step's input, stored for replay.
    /// * `time` - The time the step reaches, at or after [`time`](Self::time).
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter is at `time`.
    ///
    /// # Errors
    ///
    /// [`FilterError::UnalignedTime`] if `time` is before the current time (or unordered, such as
    /// NaN), and whatever the inner filter returns. The wrapper is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Counting;
    /// # impl Models<u32> for Counting {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, count: &mut u32, _: &()) -> Result<(), FilterError> { *count = count.saturating_add(1); Ok(()) }
    /// #     fn update(&self, _: &mut u32, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let mut rollback = Rollback::<_, _, f64, 4>::new(0, Counting, 0.0);
    /// rollback.predict((), 0.5)?;
    /// assert_eq!((*rollback.filter(), rollback.time()), (1, 0.5));
    /// assert_eq!(rollback.predict((), 0.25), Err(FilterError::UnalignedTime));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn predict(&mut self, input: M::Input, time: Time) -> Result<(), FilterError> {
        if !matches!(time.partial_cmp(&self.time), Some(Ordering::Greater | Ordering::Equal)) {
            return Err(FilterError::UnalignedTime);
        }
        let before = self.filter.clone();
        self.models.predict(&mut self.filter, &input)?;
        self.push(Entry {
            time,
            step: Step::Predict(input),
            before,
        });
        self.time = time;
        Ok(())
    }

    /// Updates the filter with a measurement stamped at the current time or earlier.
    ///
    /// At the current time it is an ordinary update. Earlier, the filter is rolled back to
    /// `time`, updated, and every later stored step replayed.
    ///
    /// # Arguments
    ///
    /// * `measurement` - The measurement, stored for later replays.
    /// * `time` - When it was taken: the current time, the [`horizon`](Self::horizon), or the time
    ///   of a stored step.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter includes the measurement.
    ///
    /// # Errors
    ///
    /// [`FilterError::OutsideHorizon`] if `time` is older than the horizon,
    /// [`FilterError::UnalignedTime`] if it falls between stored step times or after the current
    /// time, and whatever the inner filter returns, for this measurement or for any replayed step.
    /// The filter, history and time are then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// /// Sums predicts' inputs, and multiplies by each measurement.
    /// struct Arithmetic;
    /// impl Models<i64> for Arithmetic {
    ///     type Input = i64;
    ///     type Measurement = i64;
    ///     fn predict(&self, value: &mut i64, input: &i64) -> Result<(), FilterError> {
    ///         *value = value.saturating_add(*input);
    ///         Ok(())
    ///     }
    ///     fn update(&self, value: &mut i64, factor: &i64) -> Result<(), FilterError> {
    ///         *value = value.saturating_mul(*factor);
    ///         Ok(())
    ///     }
    /// }
    /// let mut rollback = Rollback::<_, _, u8, 4>::new(0, Arithmetic, 0);
    /// rollback.predict(1, 1)?; // 1
    /// rollback.predict(1, 2)?; // 2
    /// rollback.update(10, 1)?; // as if (0 + 1) · 10 + 1
    /// assert_eq!(*rollback.filter(), 11);
    /// assert_eq!(rollback.update(10, 3), Err(FilterError::UnalignedTime)); // not there yet
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update(&mut self, measurement: M::Measurement, time: Time) -> Result<(), FilterError> {
        if time.partial_cmp(&self.time) == Some(Ordering::Equal) {
            let before = self.filter.clone();
            self.models.update(&mut self.filter, &measurement)?;
            self.push(Entry {
                time,
                step: Step::Update(measurement),
                before,
            });
            return Ok(());
        }
        if time.partial_cmp(&self.horizon) == Some(Ordering::Less) {
            return Err(FilterError::OutsideHorizon);
        }
        let aligned = time.partial_cmp(&self.horizon) == Some(Ordering::Equal)
            || self
                .entries()
                .any(|entry| time.partial_cmp(&entry.time) == Some(Ordering::Equal));
        if !aligned {
            return Err(FilterError::UnalignedTime);
        }
        // The measurement goes after every stored step at or before its time.
        let position = self
            .entries()
            .take_while(|entry| matches!(entry.time.partial_cmp(&time), Some(Ordering::Less | Ordering::Equal)))
            .count();
        self.replay(position, measurement, time)
    }

    /// The inner filter, at [`time`](Self::time).
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Nothing;
    /// # impl Models<f64> for Nothing {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let rollback = Rollback::<_, _, u32, 4>::new(1.5, Nothing, 0);
    /// assert_eq!(*rollback.filter(), 1.5);
    /// ```
    pub const fn filter(&self) -> &F {
        &self.filter
    }

    /// The models the wrapper predicts and updates with.
    ///
    /// # Returns
    ///
    /// The models.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// struct Scaled(f64);
    /// # impl Models<f64> for Scaled {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let rollback = Rollback::<_, _, u32, 4>::new(0.0, Scaled(2.0), 0);
    /// assert_eq!(rollback.models().0, 2.0);
    /// ```
    pub const fn models(&self) -> &M {
        &self.models
    }

    /// The time of the latest step.
    ///
    /// # Returns
    ///
    /// The time the filter is at.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Nothing;
    /// # impl Models<f64> for Nothing {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let mut rollback = Rollback::<_, _, u32, 4>::new(0.0, Nothing, 10);
    /// rollback.predict((), 12)?;
    /// assert_eq!(rollback.time(), 12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn time(&self) -> Time {
        self.time
    }

    /// The oldest time a late measurement can still be stamped with.
    ///
    /// # Returns
    ///
    /// The time of the state before the oldest stored step: the start time until the history
    /// fills, then the time of the last step to fall off.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Nothing;
    /// # impl Models<f64> for Nothing {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let mut rollback = Rollback::<_, _, u32, 1>::new(0.0, Nothing, 0);
    /// rollback.predict((), 1)?;
    /// assert_eq!(rollback.horizon(), 0);
    /// rollback.predict((), 2)?;
    /// assert_eq!(rollback.horizon(), 1);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn horizon(&self) -> Time {
        self.horizon
    }

    /// The number of stored steps, at most `N`.
    ///
    /// # Returns
    ///
    /// The count of predicts and updates in the history.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Nothing;
    /// # impl Models<f64> for Nothing {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let mut rollback = Rollback::<_, _, u32, 2>::new(0.0, Nothing, 0);
    /// for time in 1..=5 {
    ///     rollback.predict((), time)?;
    /// }
    /// assert_eq!(rollback.len(), 2);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn len(&self) -> usize {
        self.history.len()
    }

    /// Whether the history is empty.
    ///
    /// # Returns
    ///
    /// `true` before the first step.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Nothing;
    /// # impl Models<f64> for Nothing {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// let rollback = Rollback::<_, _, u32, 2>::new(0.0, Nothing, 0);
    /// assert!(rollback.is_empty());
    /// ```
    pub const fn is_empty(&self) -> bool {
        self.history.len() == 0
    }

    /// The stored entries, oldest first.
    fn entries(&self) -> impl Iterator<Item = &Entry<F, M::Input, M::Measurement, Time>> {
        self.history.iter()
    }

    /// Appends an entry, dropping the oldest when full.
    fn push(&mut self, entry: Entry<F, M::Input, M::Measurement, Time>) {
        if let Some(dropped) = self.history.push_back(entry) {
            self.horizon = dropped.time;
        }
    }

    /// Applies a measurement at `position` in the history and replays every later step.
    fn replay(&mut self, position: usize, measurement: M::Measurement, time: Time) -> Result<(), FilterError> {
        let Some(origin) = self.history.get(position).map(|entry| entry.before.clone()) else {
            // Not reachable: a time before the current one has a stored step after it.
            return Err(FilterError::UnalignedTime);
        };
        let mut filter = origin.clone();
        self.models.update(&mut filter, &measurement)?;
        for index in position..self.history.len() {
            let Some(entry) = self.history.get_mut(index) else {
                continue;
            };
            entry.before = filter.clone();
            if let Err(error) = apply(&self.models, &mut filter, &entry.step) {
                self.restore(position, index, origin);
                return Err(error);
            }
        }
        self.filter = filter;
        self.insert(
            position,
            Entry {
                time,
                step: Step::Update(measurement),
                before: origin,
            },
        );
        Ok(())
    }

    /// Recomputes the snapshots of entries `first..=last` from the original snapshot at `first`,
    /// undoing a replay that failed at `last`.
    fn restore(&mut self, first: usize, last: usize, origin: F) {
        let mut filter = origin;
        for index in first..=last {
            let Some(entry) = self.history.get_mut(index) else {
                continue;
            };
            entry.before = filter.clone();
            if index < last {
                // These steps succeeded on this same filter before; `Models` is deterministic.
                let _ = apply(&self.models, &mut filter, &entry.step);
            }
        }
    }

    /// Inserts an entry at a logical position, dropping the oldest when full.
    fn insert(&mut self, position: usize, entry: Entry<F, M::Input, M::Measurement, Time>) {
        let mut position = position;
        if self.history.is_full() {
            if position == 0 {
                // The new entry would be the oldest: its effect is already in every later
                // snapshot, so the horizon moves to its time and it is not kept.
                self.horizon = entry.time;
                return;
            }
            if let Some(dropped) = self.history.pop_front() {
                self.horizon = dropped.time;
            }
            position = position.saturating_sub(1);
        }
        let end = self.history.len();
        self.push(entry);
        // Swap it down from the end to `position`.
        for index in (position..end).rev() {
            self.history.swap(index, index.saturating_add(1));
        }
    }
}

/// Applies one stored step to a filter.
fn apply<F, M: Models<F>>(
    models: &M,
    filter: &mut F,
    step: &Step<M::Input, M::Measurement>,
) -> Result<(), FilterError> {
    match step {
        Step::Predict(input) => models.predict(filter, input),
        Step::Update(measurement) => models.update(filter, measurement),
    }
}

/// A fixed-capacity ring buffer: `N` slots, oldest first, no allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ring<E, const N: usize> {
    slots: [Option<E>; N],
    start: usize,
    len: usize,
}

impl<E, const N: usize> Ring<E, N> {
    fn new() -> Self {
        Self {
            slots: core::array::from_fn(|_| None),
            start: 0,
            len: 0,
        }
    }

    const fn len(&self) -> usize {
        self.len
    }

    const fn is_full(&self) -> bool {
        self.len >= N
    }

    /// The array slot of a logical position, or `None` for an empty ring.
    fn slot(&self, logical: usize) -> Option<usize> {
        self.start.checked_add(logical)?.checked_rem(N)
    }

    fn get(&self, logical: usize) -> Option<&E> {
        if logical >= self.len {
            return None;
        }
        self.slots.get(self.slot(logical)?)?.as_ref()
    }

    fn get_mut(&mut self, logical: usize) -> Option<&mut E> {
        if logical >= self.len {
            return None;
        }
        let slot = self.slot(logical)?;
        self.slots.get_mut(slot)?.as_mut()
    }

    fn iter(&self) -> impl Iterator<Item = &E> {
        (0..self.len).filter_map(|logical| self.get(logical))
    }

    /// Appends at the back; when full, the oldest entry is removed and returned (with `N = 0`,
    /// the new entry itself).
    fn push_back(&mut self, entry: E) -> Option<E> {
        let dropped = if self.is_full() { self.pop_front() } else { None };
        match self.slot(self.len) {
            Some(slot) => {
                if let Some(cell) = self.slots.get_mut(slot) {
                    *cell = Some(entry);
                    self.len = self.len.saturating_add(1);
                }
                dropped
            }
            None => Some(entry),
        }
    }

    fn pop_front(&mut self) -> Option<E> {
        if self.len == 0 {
            return None;
        }
        let slot = self.slot(0)?;
        let entry = self.slots.get_mut(slot)?.take();
        self.start = self.slot(1).unwrap_or(0);
        self.len = self.len.saturating_sub(1);
        entry
    }

    /// Swaps two logical positions; out-of-range positions are ignored.
    fn swap(&mut self, first: usize, second: usize) {
        if first < self.len
            && second < self.len
            && let (Some(first), Some(second)) = (self.slot(first), self.slot(second))
        {
            self.slots.swap(first, second);
        }
    }
}

impl<F, M, Time, const N: usize> Clone for Rollback<F, M, Time, N>
where
    F: Clone,
    M: Models<F> + Clone,
    M::Input: Clone,
    M::Measurement: Clone,
    Time: Clone,
{
    fn clone(&self) -> Self {
        Self {
            filter: self.filter.clone(),
            models: self.models.clone(),
            time: self.time.clone(),
            horizon: self.horizon.clone(),
            history: self.history.clone(),
        }
    }
}

impl<F, M, Time, const N: usize> core::fmt::Debug for Rollback<F, M, Time, N>
where
    F: core::fmt::Debug,
    M: Models<F> + core::fmt::Debug,
    M::Input: core::fmt::Debug,
    M::Measurement: core::fmt::Debug,
    Time: core::fmt::Debug,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Rollback")
            .field("filter", &self.filter)
            .field("models", &self.models)
            .field("time", &self.time)
            .field("horizon", &self.horizon)
            .field("history", &self.history)
            .finish()
    }
}

impl<F, M, Time, const N: usize> PartialEq for Rollback<F, M, Time, N>
where
    F: PartialEq,
    M: Models<F> + PartialEq,
    M::Input: PartialEq,
    M::Measurement: PartialEq,
    Time: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.filter == other.filter
            && self.models == other.models
            && self.time == other.time
            && self.horizon == other.horizon
            && self.history == other.history
    }
}

impl<F, M, Time, const N: usize> Filter for Rollback<F, M, Time, N>
where
    F: Filter + Clone,
    M: Models<F>,
    Time: PartialOrd + Copy,
{
    type State = F::State;
    type Belief = F::Belief;

    fn belief(&self) -> &F::Belief {
        self.filter.belief()
    }
}

impl<F, M, Time, const N: usize> Estimate for Rollback<F, M, Time, N>
where
    F: Estimate + Clone,
    M: Models<F>,
    Time: PartialOrd + Copy,
{
    /// The inner filter's estimate.
    fn estimate(&self) -> Result<F::State, FilterError> {
        self.filter.estimate()
    }
}

/// How a delayed-horizon estimator propagates its present-time estimate.
///
/// The output predictor runs at the present with the newest inputs, on a point estimate only (no
/// covariance): $\hat x \leftarrow f(\hat x, u)$, the process model's mean.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Predict, Update};
/// use estimate::fusion::{Models, PropagateEstimate};
/// use estimate::gaussian::Kf;
/// use estimate::model::{GaussianProcess, LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{U1, U2, Vector1, Vector2};
///
/// struct Tracking {
///     motion: LinearProcess<f64, U2, U1>,
///     position: LinearMeasurement<f64, U1, U2>,
/// }
///
/// impl Models<Kf<Vector2<f64>>> for Tracking {
///     type Input = f64;
///     type Measurement = f64;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, acceleration: &f64) -> Result<(), FilterError> {
///         filter.predict(&self.motion, &Vector1::new(*acceleration))
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<(), FilterError> {
///         filter.update(&self.position, &Vector1::new(*position)).map(|_| ())
///     }
/// }
///
/// impl PropagateEstimate<Kf<Vector2<f64>>> for Tracking {
///     fn propagate(&self, state: &Vector2<f64>, acceleration: &f64) -> Result<Vector2<f64>, FilterError> {
///         Ok(self.motion.transition(state, &Vector1::new(*acceleration)))
///     }
/// }
/// ```
pub trait PropagateEstimate<F: Filter>: Models<F> {
    /// The state one step later, $f(\hat x, u)$.
    ///
    /// # Arguments
    ///
    /// * `state` - The present estimate $\hat x$.
    /// * `input` - The step's input $u$.
    ///
    /// # Returns
    ///
    /// $f(\hat x, u)$.
    ///
    /// # Errors
    ///
    /// Any [`FilterError`], for example [`FilterError::NonFinite`] for a model that overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::Vector1;
    /// /// Drifts by the input.
    /// struct Drift;
    /// # impl Models<Kf<Vector1<f64>>> for Drift {
    /// #     type Input = f64;
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &f64) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// impl PropagateEstimate<Kf<Vector1<f64>>> for Drift {
    ///     fn propagate(&self, state: &Vector1<f64>, drift: &f64) -> Result<Vector1<f64>, FilterError> {
    ///         Ok(state.add_scalar(*drift))
    ///     }
    /// }
    /// assert_eq!(Drift.propagate(&Vector1::new(1.0), &0.5)?, Vector1::new(1.5));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn propagate(&self, state: &F::State, input: &Self::Input) -> Result<F::State, FilterError>;
}

/// What one [`DelayedHorizon::step`] did.
///
/// # Examples
///
/// ```
/// use estimate::fusion::StepReport;
///
/// let report = StepReport::default();
/// assert_eq!((report.fused, report.rejected, report.advanced), (0, 0, false));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepReport {
    /// Whether the delayed filter advanced (it waits until `D` inputs are buffered).
    pub advanced: bool,
    /// Buffered measurements fused into the delayed filter.
    pub fused: usize,
    /// Buffered measurements the delayed filter rejected (gated or failed); they are dropped.
    pub rejected: usize,
}

/// An input waiting for the delayed filter, with the output predictor's state at its time.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Pending<Time, I, X> {
    time: Time,
    input: I,
    output: X,
}

/// A buffered measurement, with its arrival order.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Buffered<Time, Z> {
    arrival: u64,
    time: Time,
    measurement: Z,
}

/// A delayed-horizon estimator: the filter runs `D` steps behind, an output predictor runs ahead.
///
/// This is the approach of PX4's EKF2.
///
/// Each [`step`](Self::step) buffers the newest input. Once `D` inputs are waiting, the oldest is
/// applied to the inner (delayed) filter, followed by every buffered measurement stamped at that
/// step's time, so a measurement up to `D` steps late arrives "on time" for the delayed filter.
/// Meanwhile the output predictor propagates a point estimate at the present with the newest
/// inputs, $\hat x_{\text{out}} \leftarrow f(\hat x_{\text{out}}, u)$
/// ([`PropagateEstimate`]), and is pulled toward the delayed filter with a complementary
/// correction each time that filter changes:
///
/// ```math
/// e = \hat x_{\text{delayed}} \boxminus \hat x_{\text{out}}(t - d), \qquad
/// \hat x_{\text{out}}(s) \leftarrow \hat x_{\text{out}}(s) \boxplus \tau e
/// \quad \text{for every stored } s \in [t - d, t]
/// ```
///
/// where $\hat x_{\text{out}}(t - d)$ is the output predictor's own value at the delayed filter's
/// time, kept in the input buffer, and $\tau \in (0, 1]$ is
/// [`correction_gain`](Self::correction_gain). With $\tau = 1$ the output state at the delayed
/// time snaps to the delayed estimate; smaller values smooth the jumps a measurement causes.
///
/// - **Against [`Rollback`].** Memory is $O(D \cdot (\text{input} + \text{state}) + K \cdot
///   \text{measurement})$ with no filter snapshots, and each step costs one predict plus the
///   measurements due, never a replay. But the present estimate is approximate (mean propagation
///   and a correction, no covariance), there is one fixed delay (a measurement more than `D`
///   steps late is rejected; a measurement on time waits `D` steps anyway), and it needs a
///   [`PropagateEstimate`] model.
/// - **Measurements** go in a `K`-slot buffer until the delayed filter reaches their time; one
///   stamped at the delayed filter's current time is fused at once. A rejected buffered
///   measurement is dropped and counted in the [`StepReport`].
/// - **Errors.** On `Err` from [`step`](Self::step) or [`measure`](Self::measure), the estimator
///   is unchanged.
///
/// # Examples
///
/// A position fix that arrives two steps late, with `D = 2`:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::filter::{Filter, Predict, Update};
/// use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
/// use estimate::gaussian::Kf;
/// use estimate::model::{GaussianProcess, LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, U1, U2, Vector1, Vector2};
///
/// struct Tracking {
///     motion: LinearProcess<f64, U2, U1>,
///     position: LinearMeasurement<f64, U1, U2>,
/// }
/// impl Models<Kf<Vector2<f64>>> for Tracking {
///     type Input = ();
///     type Measurement = f64;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, _input: &()) -> Result<(), FilterError> {
///         filter.predict(&self.motion, &Vector1::zeros())
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<(), FilterError> {
///         filter.update(&self.position, &Vector1::new(*position)).map(|_| ())
///     }
/// }
/// impl PropagateEstimate<Kf<Vector2<f64>>> for Tracking {
///     fn propagate(&self, state: &Vector2<f64>, _input: &()) -> Result<Vector2<f64>, FilterError> {
///         Ok(self.motion.transition(state, &Vector1::zeros()))
///     }
/// }
///
/// let models = Tracking {
///     motion: LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), Matrix2x1::zeros(), Matrix2::identity() * 0.01)?,
///     position: LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5))?,
/// };
/// let start = Kf::new(Vector2::new(0.0, 1.0), Dense::new(Matrix2::identity())?)?;
/// let mut estimator = DelayedHorizon::<_, _, u32, 2, 4>::new(start, models, 0)?;
///
/// estimator.step((), 1)?;
/// estimator.step((), 2)?;
/// estimator.measure(0.9, 1)?; // taken at t = 1, arrives at t = 2: buffered
/// let report = estimator.step((), 3)?; // the delayed filter reaches t = 1 and fuses it
/// assert_eq!((report.advanced, report.fused), (true, 1));
/// assert_eq!((estimator.delayed_time(), estimator.time()), (1, 3));
/// assert!((estimator.output().x - 3.0).abs() < 0.2);
/// # Ok::<(), FilterError>(())
/// ```
pub struct DelayedHorizon<F, M, Time, const D: usize, const K: usize>
where
    F: Filter,
    F::State: Manifold,
    M: Models<F>,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    filter: F,
    models: M,
    time: Time,
    delayed_time: Time,
    output: F::State,
    delayed_output: F::State,
    correction_gain: <F::State as Manifold>::Scalar,
    inputs: Ring<Pending<Time, M::Input, F::State>, D>,
    measurements: [Option<Buffered<Time, M::Measurement>>; K],
    arrivals: u64,
}

impl<F, M, Time, const D: usize, const K: usize> DelayedHorizon<F, M, Time, D, K>
where
    F: Estimate,
    F::State: Manifold,
    M: PropagateEstimate<F>,
    Time: PartialOrd + Copy,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    /// A delayed-horizon estimator around a filter at a start time.
    ///
    /// The buffers start empty and the correction gain at 1.
    ///
    /// # Arguments
    ///
    /// * `filter` - The inner filter, at `time`.
    /// * `models` - How to predict, update and propagate the estimate.
    /// * `time` - The start time, for both the present and the delayed filter.
    ///
    /// # Returns
    ///
    /// The estimator, with the output predictor at the filter's estimate.
    ///
    /// # Errors
    ///
    /// Whatever the filter's [`Estimate::estimate`] returns.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let estimator = DelayedHorizon::<_, _, f64, 3, 8>::new(start, Still, 0.0)?;
    /// assert_eq!(*estimator.output(), Vector1::new(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(filter: F, models: M, time: Time) -> Result<Self, FilterError> {
        let output = filter.estimate()?;
        Ok(Self {
            filter,
            models,
            time,
            delayed_time: time,
            delayed_output: output.clone(),
            output,
            correction_gain: nalgebra::one(),
            inputs: Ring::new(),
            measurements: core::array::from_fn(|_| None),
            arrivals: 0,
        })
    }

    /// The same estimator with a different correction gain $\tau$.
    ///
    /// # Arguments
    ///
    /// * `correction_gain` - $\tau \in (0, 1]$: the fraction of the error removed per correction.
    ///
    /// # Returns
    ///
    /// The estimator.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] unless $0 < \tau \le 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let estimator = DelayedHorizon::<_, _, f64, 3, 8>::new(start, Still, 0.0)?.with_correction_gain(0.2)?;
    /// assert_eq!(estimator.correction_gain(), 0.2);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_correction_gain(
        mut self,
        correction_gain: <F::State as Manifold>::Scalar,
    ) -> Result<Self, FilterError> {
        let zero: <F::State as Manifold>::Scalar = nalgebra::zero();
        let one = nalgebra::one();
        if correction_gain > zero && correction_gain <= one {
            self.correction_gain = correction_gain;
            Ok(self)
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// Advances the present by one step.
    ///
    /// The output predictor propagates with `input`, and the input is buffered. When `D` inputs
    /// were already waiting, the oldest is applied to the delayed filter, then every buffered
    /// measurement stamped at its time, then the output is corrected.
    ///
    /// # Arguments
    ///
    /// * `input` - The newest input $u$.
    /// * `time` - The present time it reaches, at or after [`time`](Self::time).
    ///
    /// # Returns
    ///
    /// A [`StepReport`]: whether the delayed filter advanced, and how many measurements it fused
    /// or rejected.
    ///
    /// # Errors
    ///
    /// [`FilterError::UnalignedTime`] if `time` is before the present (or unordered), and whatever
    /// the output propagation or the delayed filter's predict returns. The estimator is then
    /// unchanged. Rejected measurements are not errors.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Drift;
    /// # impl Models<Kf<Vector1<f64>>> for Drift {
    /// #     type Input = f64;
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &f64) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Drift {
    /// #     fn propagate(&self, state: &Vector1<f64>, drift: &f64) -> Result<Vector1<f64>, FilterError> { Ok(state.add_scalar(*drift)) }
    /// # }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, u32, 1, 4>::new(start, Drift, 0)?;
    /// assert!(!estimator.step(1.0, 1)?.advanced); // buffered
    /// assert!(estimator.step(1.0, 2)?.advanced); // the delayed filter reaches t = 1
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn step(&mut self, input: M::Input, time: Time) -> Result<StepReport, FilterError> {
        if !matches!(time.partial_cmp(&self.time), Some(Ordering::Greater | Ordering::Equal)) {
            return Err(FilterError::UnalignedTime);
        }
        let output = self.models.propagate(&self.output, &input)?;
        let pending = Pending {
            time,
            input,
            output: output.clone(),
        };
        // The step the delayed filter takes now, if any: the oldest buffered one (or this one
        // when D = 0).
        let due = if self.inputs.is_full() {
            let oldest = self.inputs.get(0).unwrap_or(&pending);
            self.models.predict(&mut self.filter, &oldest.input)?;
            self.inputs.push_back(pending)
        } else {
            let _ = self.inputs.push_back(pending);
            None
        };
        self.output = output;
        self.time = time;
        let Some(due) = due else {
            return Ok(StepReport::default());
        };
        self.delayed_time = due.time;
        self.delayed_output = due.output;
        let (fused, rejected) = self.fuse_due();
        self.correct();
        Ok(StepReport {
            advanced: true,
            fused,
            rejected,
        })
    }

    /// Takes a measurement stamped at a past or present step.
    ///
    /// Stamped at the delayed filter's time, it is fused at once and the output corrected; later,
    /// it is buffered until the delayed filter gets there.
    ///
    /// # Arguments
    ///
    /// * `measurement` - The measurement.
    /// * `time` - When it was taken: the [`delayed_time`](Self::delayed_time) or the time of a
    ///   buffered step.
    ///
    /// # Returns
    ///
    /// `Ok(())` once it is fused or buffered.
    ///
    /// # Errors
    ///
    /// [`FilterError::OutsideHorizon`] if `time` is before the delayed filter's (more than `D`
    /// steps late), [`FilterError::UnalignedTime`] if it falls between step times or after the
    /// present, [`FilterError::BufferFull`] when all `K` measurement slots are taken, and whatever
    /// the delayed filter's update returns for an immediate fusion. The estimator is then
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, u32, 1, 1>::new(start, Still, 0)?;
    /// estimator.step((), 1)?;
    /// estimator.measure((), 1)?; // buffered for t = 1
    /// assert_eq!(estimator.measure((), 1), Err(FilterError::BufferFull));
    /// assert_eq!(estimator.measure((), 2), Err(FilterError::UnalignedTime)); // the future
    /// estimator.step((), 2)?;
    /// assert_eq!(estimator.measure((), 0), Err(FilterError::OutsideHorizon));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn measure(&mut self, measurement: M::Measurement, time: Time) -> Result<(), FilterError> {
        match time.partial_cmp(&self.delayed_time) {
            Some(Ordering::Less) => return Err(FilterError::OutsideHorizon),
            Some(Ordering::Equal) => {
                self.models.update(&mut self.filter, &measurement)?;
                self.correct();
                return Ok(());
            }
            Some(Ordering::Greater) => {}
            None => return Err(FilterError::UnalignedTime),
        }
        if !self
            .inputs
            .iter()
            .any(|pending| pending.time.partial_cmp(&time) == Some(Ordering::Equal))
        {
            return Err(FilterError::UnalignedTime);
        }
        let arrival = self.arrivals;
        let cell = self
            .measurements
            .iter_mut()
            .find(|cell| cell.is_none())
            .ok_or(FilterError::BufferFull)?;
        *cell = Some(Buffered {
            arrival,
            time,
            measurement,
        });
        self.arrivals = arrival.wrapping_add(1);
        Ok(())
    }

    /// The inner filter, at [`delayed_time`](Self::delayed_time).
    ///
    /// # Returns
    ///
    /// The delayed filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Filter;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let estimator = DelayedHorizon::<_, _, f64, 3, 8>::new(start, Still, 0.0)?;
    /// assert_eq!(*estimator.filter().belief().mean(), Vector1::new(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn filter(&self) -> &F {
        &self.filter
    }

    /// The models.
    ///
    /// # Returns
    ///
    /// The models the estimator predicts, updates and propagates with.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// struct Still(u8);
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let estimator = DelayedHorizon::<_, _, f64, 3, 8>::new(start, Still(7), 0.0)?;
    /// assert_eq!(estimator.models().0, 7);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn models(&self) -> &M {
        &self.models
    }

    /// The output predictor's estimate at the present, [`time`](Self::time).
    ///
    /// # Returns
    ///
    /// $\hat x_{\text{out}}(t)$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Drift;
    /// # impl Models<Kf<Vector1<f64>>> for Drift {
    /// #     type Input = f64;
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &f64) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Drift {
    /// #     fn propagate(&self, state: &Vector1<f64>, drift: &f64) -> Result<Vector1<f64>, FilterError> { Ok(state.add_scalar(*drift)) }
    /// # }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, u32, 4, 4>::new(start, Drift, 0)?;
    /// estimator.step(0.5, 1)?;
    /// assert_eq!(*estimator.output(), Vector1::new(0.5));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn output(&self) -> &F::State {
        &self.output
    }

    /// The present time.
    ///
    /// # Returns
    ///
    /// The time of the latest [`step`](Self::step).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, f64, 3, 8>::new(start, Still, 0.0)?;
    /// estimator.step((), 0.1)?;
    /// assert_eq!(estimator.time(), 0.1);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn time(&self) -> Time {
        self.time
    }

    /// The delayed filter's time, `D` steps behind the present once the buffer has filled.
    ///
    /// # Returns
    ///
    /// The time of the delayed filter, and the oldest time a measurement can still carry.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, u32, 2, 8>::new(start, Still, 0)?;
    /// for time in 1..=5 {
    ///     estimator.step((), time)?;
    /// }
    /// assert_eq!(estimator.delayed_time(), 3);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn delayed_time(&self) -> Time {
        self.delayed_time
    }

    /// The correction gain $\tau$.
    ///
    /// # Returns
    ///
    /// $\tau \in (0, 1]$; 1 unless set with [`with_correction_gain`](Self::with_correction_gain).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Still;
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = ();
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let estimator = DelayedHorizon::<_, _, f64, 3, 8>::new(start, Still, 0.0)?;
    /// assert_eq!(estimator.correction_gain(), 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn correction_gain(&self) -> <F::State as Manifold>::Scalar {
        self.correction_gain.clone()
    }

    /// Fuses every buffered measurement stamped at the delayed time, in arrival order.
    fn fuse_due(&mut self) -> (usize, usize) {
        let (mut fused, mut rejected) = (0_usize, 0_usize);
        loop {
            let delayed_time = self.delayed_time;
            let next = self
                .measurements
                .iter_mut()
                .filter(|cell| {
                    cell.as_ref()
                        .is_some_and(|buffered| buffered.time.partial_cmp(&delayed_time) != Some(Ordering::Greater))
                })
                .min_by_key(|cell| cell.as_ref().map_or(u64::MAX, |buffered| buffered.arrival));
            let Some(buffered) = next.and_then(Option::take) else {
                break;
            };
            // A measurement left behind by an earlier step (none should be) is dropped as late.
            if buffered.time.partial_cmp(&delayed_time) == Some(Ordering::Equal)
                && self.models.update(&mut self.filter, &buffered.measurement).is_ok()
            {
                fused = fused.saturating_add(1);
            } else {
                rejected = rejected.saturating_add(1);
            }
        }
        (fused, rejected)
    }

    /// Pulls the output predictor toward the delayed estimate: every stored output state moves by
    /// $\tau (\hat x_{\text{delayed}} \boxminus \hat x_{\text{out}}(t - d))$.
    fn correct(&mut self) {
        let Ok(delayed) = self.filter.estimate() else {
            return;
        };
        if delayed.tangent_dim() != self.delayed_output.tangent_dim() {
            return;
        }
        let correction = delayed.boxminus(&self.delayed_output) * self.correction_gain.clone();
        if !correction.iter().all(ComplexField::is_finite) {
            return;
        }
        self.delayed_output = self.delayed_output.boxplus(&correction);
        self.output = self.output.boxplus(&correction);
        for index in 0..self.inputs.len() {
            if let Some(pending) = self.inputs.get_mut(index) {
                pending.output = pending.output.boxplus(&correction);
            }
        }
    }
}

impl<F, M, Time, const D: usize, const K: usize> Clone for DelayedHorizon<F, M, Time, D, K>
where
    F: Filter + Clone,
    F::State: Manifold,
    M: Models<F> + Clone,
    M::Input: Clone,
    M::Measurement: Clone,
    Time: Clone,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    fn clone(&self) -> Self {
        Self {
            filter: self.filter.clone(),
            models: self.models.clone(),
            time: self.time.clone(),
            delayed_time: self.delayed_time.clone(),
            output: self.output.clone(),
            delayed_output: self.delayed_output.clone(),
            correction_gain: self.correction_gain.clone(),
            inputs: self.inputs.clone(),
            measurements: self.measurements.clone(),
            arrivals: self.arrivals,
        }
    }
}

impl<F, M, Time, const D: usize, const K: usize> core::fmt::Debug for DelayedHorizon<F, M, Time, D, K>
where
    F: Filter + core::fmt::Debug,
    F::State: Manifold + core::fmt::Debug,
    M: Models<F> + core::fmt::Debug,
    M::Input: core::fmt::Debug,
    M::Measurement: core::fmt::Debug,
    Time: core::fmt::Debug,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("DelayedHorizon")
            .field("filter", &self.filter)
            .field("models", &self.models)
            .field("time", &self.time)
            .field("delayed_time", &self.delayed_time)
            .field("output", &self.output)
            .field("delayed_output", &self.delayed_output)
            .field("correction_gain", &self.correction_gain)
            .field("inputs", &self.inputs)
            .field("measurements", &self.measurements)
            .field("arrivals", &self.arrivals)
            .finish()
    }
}

impl<F, M, Time, const D: usize, const K: usize> PartialEq for DelayedHorizon<F, M, Time, D, K>
where
    F: Filter + PartialEq,
    F::State: Manifold + PartialEq,
    M: Models<F> + PartialEq,
    M::Input: PartialEq,
    M::Measurement: PartialEq,
    Time: PartialEq,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    fn eq(&self, other: &Self) -> bool {
        self.filter == other.filter
            && self.models == other.models
            && self.time == other.time
            && self.delayed_time == other.delayed_time
            && self.output == other.output
            && self.delayed_output == other.delayed_output
            && self.correction_gain == other.correction_gain
            && self.inputs == other.inputs
            && self.measurements == other.measurements
            && self.arrivals == other.arrivals
    }
}

impl<F, M, Time, const D: usize, const K: usize> Filter for DelayedHorizon<F, M, Time, D, K>
where
    F: Filter,
    F::State: Manifold,
    M: Models<F>,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    type State = F::State;
    type Belief = F::Belief;

    /// The delayed filter's belief, at [`delayed_time`](DelayedHorizon::delayed_time).
    fn belief(&self) -> &F::Belief {
        self.filter.belief()
    }
}

impl<F, M, Time, const D: usize, const K: usize> Estimate for DelayedHorizon<F, M, Time, D, K>
where
    F: Filter,
    F::State: Manifold,
    M: Models<F>,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
    /// The output predictor's estimate at the present.
    fn estimate(&self) -> Result<F::State, FilterError> {
        Ok(self.output.clone())
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Vector1, Vector2};

    use super::{Models, Rollback};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, Predict, Update};
    use crate::gaussian::{Ekf, Kf};
    use crate::model::{GaussianMeasurement, LinearMeasurement, LinearProcess, LinearizeMeasurement, MeasurementModel};

    /// Distance to a beacon at (0, 1) in (position, velocity) space: nonlinear in position.
    struct Beacon;

    impl MeasurementModel<Vector2<f64>> for Beacon {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector2<f64>> for Beacon {
        fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
            Vector1::new(state.x.hypot(1.0))
        }
        fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
            Matrix1::new(0.04)
        }
    }

    impl LinearizeMeasurement<Vector2<f64>> for Beacon {}

    #[derive(Clone, Debug, PartialEq)]
    enum Reading {
        Position(f64),
        Range(f64),
        /// A position fix gated at a distance from the current mean.
        Gated {
            position: f64,
            limit: f64,
        },
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Tracking {
        motion: LinearProcess<f64, nalgebra::U2, nalgebra::U1>,
        position: LinearMeasurement<f64, nalgebra::U1, nalgebra::U2>,
    }

    impl Tracking {
        fn new() -> Self {
            Self {
                motion: LinearProcess::new(
                    Matrix2::new(1.0, 1.0, 0.0, 1.0),
                    Matrix2x1::new(0.5, 1.0),
                    Matrix2::new(1.0 / 3.0, 0.5, 0.5, 1.0) * 0.05,
                )
                .unwrap(),
                position: LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25)).unwrap(),
            }
        }
    }

    /// The KF and the EKF are one type, so these models drive both.
    macro_rules! tracking_models {
        ($filter:ty) => {
            impl Models<$filter> for Tracking {
                type Input = f64;
                type Measurement = Reading;
                fn predict(&self, filter: &mut $filter, acceleration: &f64) -> Result<(), FilterError> {
                    filter.predict(&self.motion, &Vector1::new(*acceleration))
                }
                fn update(&self, filter: &mut $filter, reading: &Reading) -> Result<(), FilterError> {
                    match *reading {
                        Reading::Position(z) => filter.update(&self.position, &Vector1::new(z)).map(|_| ()),
                        Reading::Range(z) => filter.update(&Beacon, &Vector1::new(z)).map(|_| ()),
                        Reading::Gated { position, limit } => {
                            if (position - filter.belief().mean().x).abs() > limit {
                                Err(FilterError::Gated)
                            } else {
                                filter.update(&self.position, &Vector1::new(position)).map(|_| ())
                            }
                        }
                    }
                }
            }
        };
    }

    tracking_models!(Kf<Vector2<f64>>);

    const STEPS: u32 = 24;

    fn acceleration(time: u32) -> f64 {
        f64::from(time % 5) * 0.1 - 0.2
    }

    /// A measurement or two per step, taken at the step's time.
    fn readings(time: u32, nonlinear: bool) -> std::vec::Vec<Reading> {
        let position = f64::from(time) * 1.1 + f64::from(time % 3) * 0.2;
        let mut readings = std::vec![Reading::Position(position)];
        if nonlinear && time.is_multiple_of(2) {
            readings.push(Reading::Range(position.hypot(1.0) + 0.05));
        }
        readings
    }

    /// Feeds every measurement on time, and again with each one `delay(time)` steps late, and
    /// compares the final beliefs.
    fn out_of_order_matches_in_order<F>(start: &F, nonlinear: bool, delay: impl Fn(u32) -> u32)
    where
        F: Filter<State = Vector2<f64>, Belief = crate::gaussian::Gaussian<Vector2<f64>, Dense<f64, nalgebra::U2>>>
            + Clone,
        Tracking: Models<F, Input = f64, Measurement = Reading>,
    {
        let mut on_time = Rollback::<F, Tracking, u32, 64>::new(start.clone(), Tracking::new(), 0);
        let mut late = Rollback::<F, Tracking, u32, 64>::new(start.clone(), Tracking::new(), 0);
        let mut pending: std::vec::Vec<(u32, u32, Reading)> = std::vec::Vec::new();
        for time in 1..=STEPS {
            on_time.predict(acceleration(time), time).unwrap();
            late.predict(acceleration(time), time).unwrap();
            for reading in readings(time, nonlinear) {
                on_time.update(reading.clone(), time).unwrap();
                pending.push((time.saturating_add(delay(time)), time, reading));
            }
            // Deliver everything due now, newest stamp first, to scramble the order further.
            pending.sort_by_key(|&(due, stamp, _)| (due, core::cmp::Reverse(stamp)));
            let due_now = pending.iter().take_while(|(due, _, _)| *due <= time).count();
            for (_, stamp, reading) in pending.drain(..due_now) {
                late.update(reading, stamp).unwrap();
            }
        }
        for (_, stamp, reading) in pending {
            late.update(reading, stamp).unwrap();
        }
        let (expected, found) = (on_time.belief(), late.belief());
        assert!(
            (expected.mean() - found.mean()).norm() < 1e-10,
            "{} vs {}",
            expected.mean(),
            found.mean()
        );
        assert!((expected.covariance().dense() - found.covariance().dense()).norm() < 1e-10);
    }

    fn prior() -> (Vector2<f64>, Dense<f64, nalgebra::U2>) {
        (
            Vector2::new(0.0, 1.0),
            Dense::new(Matrix2::new(1.0, 0.0, 0.0, 0.5)).unwrap(),
        )
    }

    #[test]
    fn late_measurements_match_on_time_kf() {
        let (mean, covariance) = prior();
        let start = Kf::new(mean, covariance).unwrap();
        for delay in [|_| 0, |_| 1, |time| time % 4, |time| (time * 7) % 5] {
            out_of_order_matches_in_order(&start, false, delay);
        }
    }

    #[test]
    fn late_measurements_match_on_time_ekf() {
        let (mean, covariance) = prior();
        let start = Ekf::new(mean, covariance).unwrap();
        for delay in [|_| 0, |time| time % 3, |time| (time * 5) % 6] {
            out_of_order_matches_in_order(&start, true, delay);
        }
    }

    fn short_history() -> Rollback<Kf<Vector2<f64>>, Tracking, u32, 4> {
        let (mean, covariance) = prior();
        let mut rollback = Rollback::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
        for time in 1..=6 {
            rollback.predict(0.0, time).unwrap();
        }
        rollback
    }

    #[test]
    fn horizon_edge_is_inside_and_one_step_older_is_outside() {
        let mut rollback = short_history();
        assert_eq!((rollback.horizon(), rollback.len()), (2, 4));
        let before = rollback.clone();
        assert_eq!(
            rollback.update(Reading::Position(2.0), 1),
            Err(FilterError::OutsideHorizon)
        );
        assert_eq!(rollback, before);

        // At the edge: the update is the new oldest step, so it is folded into the snapshots and
        // the horizon stays at 2.
        rollback.update(Reading::Position(2.5), 2).unwrap();
        assert_eq!((rollback.horizon(), rollback.len()), (2, 4));
        let (mean, covariance) = prior();
        let mut expected = Kf::new(mean, covariance).unwrap();
        for time in 1..=6 {
            expected.predict(&Tracking::new().motion, &Vector1::new(0.0)).unwrap();
            if time == 2 {
                expected.update(&Tracking::new().position, &Vector1::new(2.5)).unwrap();
            }
        }
        assert!((rollback.belief().mean() - expected.belief().mean()).norm() < 1e-12);
        assert_eq!(rollback.estimate().unwrap(), *rollback.belief().mean());

        // One step inside: kept, and the oldest predict falls off instead.
        rollback.update(Reading::Position(3.4), 3).unwrap();
        assert_eq!((rollback.horizon(), rollback.len()), (3, 4));
    }

    #[test]
    fn unaligned_and_future_times_are_errors() {
        let (mean, covariance) = prior();
        let mut rollback = Rollback::<_, _, f64, 8>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0.0);
        rollback.predict(0.0, 1.0).unwrap();
        rollback.predict(0.0, 2.0).unwrap();
        let before = rollback.clone();
        for time in [0.5, 2.5, f64::NAN] {
            assert_eq!(
                rollback.update(Reading::Position(1.0), time),
                Err(FilterError::UnalignedTime)
            );
        }
        assert_eq!(rollback.predict(0.0, 1.5), Err(FilterError::UnalignedTime));
        assert_eq!(rollback.predict(0.0, f64::NAN), Err(FilterError::UnalignedTime));
        assert_eq!(
            rollback.update(Reading::Position(1.0), -1.0),
            Err(FilterError::OutsideHorizon)
        );
        assert_eq!(rollback, before);
        // The start time is the first horizon, and still reachable.
        rollback.update(Reading::Position(0.1), 0.0).unwrap();
        assert_eq!(rollback.len(), 3);
    }

    /// A late fix that moves the mean makes a stored, gated fix fail on replay: the call fails
    /// and nothing changes.
    #[test]
    fn failure_during_replay_leaves_everything_unchanged() {
        let (mean, covariance) = prior();
        let mut rollback = Rollback::<_, _, u32, 8>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
        rollback.predict(0.0, 1).unwrap();
        rollback.predict(0.0, 2).unwrap();
        rollback
            .update(
                Reading::Gated {
                    position: 2.0,
                    limit: 0.5,
                },
                2,
            )
            .unwrap();
        rollback.predict(0.0, 3).unwrap();
        let before = rollback.clone();
        assert_eq!(rollback.update(Reading::Position(-5.0), 1), Err(FilterError::Gated));
        assert_eq!(rollback, before);
        // The wrapper still works afterwards.
        rollback.update(Reading::Position(1.0), 1).unwrap();
        assert_eq!(rollback.len(), 5);
        // A failing in-order update leaves it unchanged too.
        let before = rollback.clone();
        assert_eq!(
            rollback.update(
                Reading::Gated {
                    position: 50.0,
                    limit: 0.5
                },
                3
            ),
            Err(FilterError::Gated)
        );
        assert_eq!(rollback, before);
    }

    #[test]
    fn zero_capacity_is_a_plain_filter() {
        let (mean, covariance) = prior();
        let mut rollback = Rollback::<_, _, u32, 0>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
        rollback.predict(0.0, 1).unwrap();
        rollback.update(Reading::Position(1.0), 1).unwrap();
        assert!(rollback.is_empty());
        assert_eq!(rollback.horizon(), 1);
        rollback.predict(0.0, 2).unwrap();
        assert_eq!(
            rollback.update(Reading::Position(1.0), 1),
            Err(FilterError::OutsideHorizon)
        );
        assert!(std::format!("{rollback:?}").starts_with("Rollback"));
        assert_eq!(rollback.models(), &Tracking::new());
        assert_eq!(rollback.time(), 2);
        let _: &Kf<Vector2<f64>> = rollback.filter();
    }

    // ---- Delayed horizon ----

    use super::{DelayedHorizon, PropagateEstimate, StepReport};
    use crate::model::GaussianProcess;

    impl PropagateEstimate<Kf<Vector2<f64>>> for Tracking {
        fn propagate(&self, state: &Vector2<f64>, acceleration: &f64) -> Result<Vector2<f64>, FilterError> {
            Ok(self.motion.transition(state, &Vector1::new(*acceleration)))
        }
    }

    fn start_filter() -> Kf<Vector2<f64>> {
        let (mean, covariance) = prior();
        Kf::new(mean, covariance).unwrap()
    }

    #[test]
    fn zero_delay_is_the_plain_filter() {
        let models = Tracking::new();
        let mut plain = start_filter();
        let mut delayed = DelayedHorizon::<_, _, u32, 0, 2>::new(start_filter(), Tracking::new(), 0).unwrap();
        for time in 1..=STEPS {
            plain
                .predict(&models.motion, &Vector1::new(acceleration(time)))
                .unwrap();
            let report = delayed.step(acceleration(time), time).unwrap();
            assert!(report.advanced);
            for reading in readings(time, false) {
                Models::update(&models, &mut plain, &reading).unwrap();
                delayed.measure(reading, time).unwrap();
            }
            assert_eq!(delayed.delayed_time(), time);
            assert!((delayed.belief().mean() - plain.belief().mean()).norm() < 1e-12);
            // τ = 1 and no delay: the output is the filter's estimate.
            assert!((delayed.estimate().unwrap() - plain.belief().mean()).norm() < 1e-12);
        }
    }

    /// Measurements exactly `D` steps late, delivered just before (buffered) or just after (fused
    /// on arrival) the step that brings the delayed filter to their time: the delayed filter is
    /// the on-time filter at that time.
    #[test]
    fn exact_delay_matches_on_time_filtering() {
        const DELAY: u32 = 3;
        for buffered in [true, false] {
            let mut on_time = Rollback::<_, _, u32, 4>::new(start_filter(), Tracking::new(), 0);
            let mut history = std::vec![on_time.belief().clone()];
            let mut delayed = DelayedHorizon::<_, _, u32, 3, 4>::new(start_filter(), Tracking::new(), 0).unwrap();
            for time in 1..=STEPS {
                on_time.predict(acceleration(time), time).unwrap();
                for reading in readings(time, false) {
                    on_time.update(reading, time).unwrap();
                }
                history.push(on_time.belief().clone());
                let stamp = time.checked_sub(DELAY);
                // Buffered: delivered just before the step that brings the delayed filter to it.
                if buffered && let Some(stamp) = stamp.filter(|&stamp| stamp >= 1) {
                    for reading in readings(stamp, false) {
                        delayed.measure(reading, stamp).unwrap();
                    }
                }
                let report = delayed.step(acceleration(time), time).unwrap();
                assert_eq!(report.advanced, time > DELAY);
                if !buffered {
                    if let Some(stamp) = stamp.filter(|&stamp| stamp >= 1) {
                        for reading in readings(stamp, false) {
                            delayed.measure(reading, stamp).unwrap();
                        }
                    }
                } else if time > DELAY {
                    assert_eq!(
                        report,
                        StepReport {
                            advanced: true,
                            fused: 1,
                            rejected: 0
                        }
                    );
                }
                let expected = history.get(usize::try_from(delayed.delayed_time()).unwrap()).unwrap();
                assert!((delayed.filter().belief().mean() - expected.mean()).norm() < 1e-12);
                assert!(
                    (delayed.filter().belief().covariance().dense() - expected.covariance().dense()).norm() < 1e-12
                );
            }
            assert_eq!(delayed.delayed_time(), STEPS - DELAY);
        }
    }

    /// A small deterministic noise source (SplitMix64 + Box–Muller).
    struct Noise(u64);

    impl Noise {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (f64::from(u32::try_from(z >> 32).unwrap()) + 1.0) / 4_294_967_296.0
        }

        fn normal(&mut self) -> f64 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
        }
    }

    /// The present-time output tracks a constant-velocity target with bounded error, close to the
    /// delayed estimate propagated to the present through the buffered inputs.
    #[test]
    fn output_tracks_the_truth() {
        const DELAY: usize = 4;
        let models = Tracking::new();
        let mut noise = Noise(7);
        for correction_gain in [1.0, 0.3] {
            let mut delayed = DelayedHorizon::<_, _, u32, DELAY, 8>::new(start_filter(), Tracking::new(), 0)
                .unwrap()
                .with_correction_gain(correction_gain)
                .unwrap();
            let mut truth = std::vec![Vector2::new(0.0, 1.0)];
            let (mut output_error, mut propagated_error, mut count) = (0.0, 0.0, 0.0);
            for time in 1..=200_u32 {
                let previous = *truth.last().unwrap();
                let next = models.motion.transition(&previous, &Vector1::new(acceleration(time)))
                    + Vector2::new(0.1 * noise.normal(), 0.2 * noise.normal());
                truth.push(next);
                delayed.step(acceleration(time), time).unwrap();
                if let Some(stamp) = usize::try_from(time)
                    .unwrap()
                    .checked_sub(DELAY)
                    .filter(|&stamp| stamp >= 1)
                {
                    let position = truth.get(stamp).unwrap().x + 0.5 * noise.normal();
                    delayed
                        .measure(Reading::Position(position), u32::try_from(stamp).unwrap())
                        .unwrap();
                }
                if time > 20 {
                    output_error += (delayed.output().x - next.x).powi(2);
                    // The best a mean-only predictor can do: the delayed estimate propagated
                    // through the buffered inputs.
                    let mut propagated = *delayed.filter().belief().mean();
                    for step in delayed.delayed_time().saturating_add(1)..=time {
                        propagated = models.motion.transition(&propagated, &Vector1::new(acceleration(step)));
                    }
                    propagated_error += (propagated.x - next.x).powi(2);
                    count += 1.0;
                }
            }
            let (output_rmse, propagated_rmse) = ((output_error / count).sqrt(), (propagated_error / count).sqrt());
            std::println!("τ = {correction_gain}: output RMSE {output_rmse}, propagated RMSE {propagated_rmse}");
            // τ = 1 is within 10% of the ideal; a smaller τ trades accuracy for smoothness.
            let allowance = if correction_gain < 1.0 { 1.5 } else { 1.1 };
            assert!(
                output_rmse < allowance * propagated_rmse,
                "output RMSE {output_rmse} vs {propagated_rmse}"
            );
        }
    }

    #[test]
    fn delayed_horizon_errors_leave_it_unchanged() {
        let mut delayed = DelayedHorizon::<_, _, u32, 2, 1>::new(start_filter(), Tracking::new(), 0).unwrap();
        delayed.step(0.0, 1).unwrap();
        delayed.step(0.0, 2).unwrap();
        delayed.step(0.0, 3).unwrap();
        let before = delayed.clone();
        assert_eq!(delayed.step(0.0, 2), Err(FilterError::UnalignedTime));
        assert_eq!(
            delayed.measure(Reading::Position(0.0), 0),
            Err(FilterError::OutsideHorizon)
        );
        assert_eq!(
            delayed.measure(Reading::Position(0.0), 4),
            Err(FilterError::UnalignedTime)
        );
        // Fused on arrival at the delayed time, so a failure is the caller's.
        assert_eq!(
            delayed.measure(
                Reading::Gated {
                    position: 50.0,
                    limit: 1.0
                },
                1
            ),
            Err(FilterError::Gated)
        );
        assert_eq!(delayed, before);
        delayed
            .measure(
                Reading::Gated {
                    position: 50.0,
                    limit: 1.0,
                },
                2,
            )
            .unwrap();
        assert_eq!(delayed.measure(Reading::Position(2.0), 3), Err(FilterError::BufferFull));
        // A buffered measurement the filter rejects is dropped and counted.
        let report = delayed.step(0.0, 4).unwrap();
        assert_eq!(
            report,
            StepReport {
                advanced: true,
                fused: 0,
                rejected: 1
            }
        );
        assert!(
            DelayedHorizon::<_, _, u32, 2, 1>::new(start_filter(), Tracking::new(), 0)
                .unwrap()
                .with_correction_gain(0.0)
                .is_err()
        );
        assert!(
            DelayedHorizon::<_, _, u32, 2, 1>::new(start_filter(), Tracking::new(), 0)
                .unwrap()
                .with_correction_gain(1.5)
                .is_err()
        );
        assert!(std::format!("{delayed:?}").starts_with("DelayedHorizon"));
        assert_eq!(delayed.models(), &Tracking::new());
        assert_eq!((delayed.time(), delayed.correction_gain()), (4, 1.0));
    }
}
