//! Time handling around any filter: delayed and out-of-sequence measurements.
//!
//! The core framework is discrete-time; time enters only through a model's `Input`. This module
//! is where delayed and out-of-sequence measurements are handled, as wrappers over any filter
//! rather than as part of the filter math.
//!
//! - [`Rollback`] — exact and general: a fixed-capacity history of $(t, \text{filter}, \text{step})$;
//!   a late measurement restores the snapshot before it, is applied, and every later step is
//!   replayed. Memory is $O(N \cdot \text{filter})$, which is large for a particle filter.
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
use crate::filter::{Estimate, Filter};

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
    [Option<Entry<F, <M as Models<F>>::Input, <M as Models<F>>::Measurement, Time>>; N];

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
    start: usize,
    len: usize,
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
            history: core::array::from_fn(|_| None),
            start: 0,
            len: 0,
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
        self.len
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
        self.len == 0
    }

    /// The stored entries, oldest first.
    fn entries(&self) -> impl Iterator<Item = &Entry<F, M::Input, M::Measurement, Time>> {
        (0..self.len).filter_map(|logical| {
            ring_slot(self.start, logical, N)
                .and_then(|slot| self.history.get(slot))
                .and_then(Option::as_ref)
        })
    }

    /// Appends an entry, dropping the oldest when full.
    fn push(&mut self, entry: Entry<F, M::Input, M::Measurement, Time>) {
        if self.len >= N {
            self.evict_oldest();
        }
        match ring_slot(self.start, self.len, N).and_then(|slot| self.history.get_mut(slot)) {
            Some(cell) => {
                *cell = Some(entry);
                self.len = self.len.saturating_add(1);
            }
            // N = 0: nothing is kept, and the horizon follows the filter.
            None => self.horizon = entry.time,
        }
    }

    /// Drops the oldest entry; the horizon moves to its time.
    fn evict_oldest(&mut self) {
        if let Some(oldest) = ring_slot(self.start, 0, N).and_then(|slot| self.history.get_mut(slot)) {
            if let Some(entry) = oldest.take() {
                self.horizon = entry.time;
            }
            self.start = ring_slot(self.start, 1, N).unwrap_or(0);
            self.len = self.len.saturating_sub(1);
        }
    }

    /// Applies a measurement at `position` in the history and replays every later step.
    fn replay(&mut self, position: usize, measurement: M::Measurement, time: Time) -> Result<(), FilterError> {
        let Some(origin) = self.entry(position).map(|entry| entry.before.clone()) else {
            // Not reachable: a time before the current one has a stored step after it.
            return Err(FilterError::UnalignedTime);
        };
        let mut filter = origin.clone();
        self.models.update(&mut filter, &measurement)?;
        for index in position..self.len {
            let Some(slot) = ring_slot(self.start, index, N) else {
                continue;
            };
            let Some(entry) = self.history.get_mut(slot).and_then(Option::as_mut) else {
                continue;
            };
            entry.before = filter.clone();
            let result = match &entry.step {
                Step::Predict(input) => self.models.predict(&mut filter, input),
                Step::Update(stored) => self.models.update(&mut filter, stored),
            };
            if let Err(error) = result {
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
            let Some(entry) = ring_slot(self.start, index, N)
                .and_then(|slot| self.history.get_mut(slot))
                .and_then(Option::as_mut)
            else {
                continue;
            };
            entry.before = filter.clone();
            if index < last {
                // These steps succeeded on this same filter before; `Models` is deterministic.
                let _ = match &entry.step {
                    Step::Predict(input) => self.models.predict(&mut filter, input),
                    Step::Update(stored) => self.models.update(&mut filter, stored),
                };
            }
        }
    }

    /// Inserts an entry at a logical position, dropping the oldest when full.
    fn insert(&mut self, position: usize, entry: Entry<F, M::Input, M::Measurement, Time>) {
        let mut position = position;
        if self.len >= N {
            if position == 0 {
                // The new entry would be the oldest: its effect is already in every later
                // snapshot, so the horizon moves to its time and it is not kept.
                self.horizon = entry.time;
                return;
            }
            self.evict_oldest();
            position = position.saturating_sub(1);
        }
        let end = self.len;
        self.push(entry);
        // Swap it down from the end to `position`.
        for index in (position..end).rev() {
            if let (Some(lower), Some(upper)) = (
                ring_slot(self.start, index, N),
                ring_slot(self.start, index.saturating_add(1), N),
            ) {
                self.history.swap(lower, upper);
            }
        }
    }

    /// The entry at a logical position (0 is the oldest).
    fn entry(&self, logical: usize) -> Option<&Entry<F, M::Input, M::Measurement, Time>> {
        ring_slot(self.start, logical, N)
            .and_then(|slot| self.history.get(slot))
            .and_then(Option::as_ref)
    }
}

/// The array slot of a logical ring position, or `None` for an empty ring.
fn ring_slot(start: usize, logical: usize, capacity: usize) -> Option<usize> {
    start.checked_add(logical)?.checked_rem(capacity)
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
            start: self.start,
            len: self.len,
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
            .field("start", &self.start)
            .field("len", &self.len)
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
            && self.start == other.start
            && self.len == other.len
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
}
