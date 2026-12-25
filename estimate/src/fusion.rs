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
//! **Reports.** A wrapper updates later than you ask it to, or more than once, so its methods do not
//! return a report. Those whose names end in `_with` take a closure instead, and call it once for each
//! measurement, with the report of the update that counts:
//!
//! | Wrapper | A measurement is reported | At the end of a run |
//! |---|---|---|
//! | [`Rollback`] | when no measurement can be fused before it any more, so that no replay can change it: when the predict before it leaves the history | [`flush`](Rollback::flush) |
//! | [`DelayedHorizon`] | when it is fused, which happens once | keep stepping: a measurement still waiting is not fused yet |
//!
//! Reports come in the order the filter fuses the measurements: by time, then by arrival. A call that
//! returns an error reports nothing.
//!
//! **Time** is a user type `Time: PartialOrd + Copy`: integer ticks, `f64` seconds, or anything
//! ordered. A late measurement must be stamped with a time the filter was at, the time of a stored
//! predict or the horizon. With floating-point times, stamp measurements with the exact value passed
//! to `predict`. Time never runs backwards, and a wrapper cannot tell a wrong time from a right one:
//! after a step to a time far in the future (or to $+\infty$), it refuses every step before that
//! time.
//!
//! **Times between predicts.** Only the model knows how to split a predict in two. If yours can,
//! implement [`SplitInput`] and switch it on with [`Rollback::with_split_steps`] or
//! [`DelayedHorizon::with_split_steps`]; a measurement may then carry any time that the wrapper still
//! reaches.
//!
//! # Examples
//!
//! A position fix that arrives two steps late gives the same belief as one on time:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::fusion::{Models, Rollback};
//! use estimate::gaussian::{GaussianReport, Kf};
//! use estimate::covariance::Dense;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, U1, U2, Vector1, Vector2};
//!
//! /// Constant velocity and a position sensor.
//! struct Tracking {
//!     motion: LinearProcess<f64, U2, U1>,
//!     position: LinearMeasurement<f64, U1, U2>,
//! }
//!
//! impl Models<Kf<Vector2<f64>>> for Tracking {
//!     type Input = ();
//!     type Measurement = f64;
//!     type Report = GaussianReport<f64, U1>;
//!     fn predict(&self, filter: &mut Kf<Vector2<f64>>, _input: &()) -> Result<(), FilterError> {
//!         filter.predict(&self.motion, &Vector1::zeros())
//!     }
//!     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
//!         filter.update(&self.position, &Vector1::new(*position))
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
//!
//! // So is its report: the normalized innovation it had when everything was in its place.
//! let (mut expected, mut found) = (Vec::new(), Vec::new());
//! on_time.flush(|report, time| expected.push((time, report.nis())));
//! late.flush(|report, time| found.push((time, report.nis())));
//! assert_eq!(found, expected);
//! # Ok::<(), FilterError>(())
//! ```

use core::cmp::Ordering;
use core::marker::PhantomData;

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
/// [`Report`](Self::Report) is what one update has to tell: the filter's own report, the
/// [`GateOutcome`](crate::gate::GateOutcome) around it, an enum over sensors whose reports differ, or
/// `()` if nobody asks. It can carry anything from the measurement too, such as a sensor's number.
///
/// Both methods must be deterministic functions of their arguments (and the filter, including its
/// random number generator): a wrapper that has to undo a failed replay recomputes the old steps, and
/// [`Rollback`] runs an update once more to report it.
///
/// # Examples
///
/// Two sensors on one Kalman filter:
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Predict, Update};
/// use estimate::fusion::Models;
/// use estimate::gaussian::{GaussianReport, Kf};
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
///     type Report = GaussianReport<f64, U1>;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, acceleration: &f64) -> Result<(), FilterError> {
///         filter.predict(&self.motion, &Vector1::new(*acceleration))
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, reading: &Reading) -> Result<Self::Report, FilterError> {
///         match reading {
///             Reading::Position(z) => filter.update(&self.position, &Vector1::new(*z)),
///             Reading::Velocity(z) => filter.update(&self.velocity, &Vector1::new(*z)),
///         }
///     }
/// }
/// ```
pub trait Models<F> {
    /// The input to one predict step, $u_k$ (often including the step's duration).
    type Input;
    /// One measurement, from any of the sensors (usually an enum).
    type Measurement;
    /// What one update reports, such as the filter's own report; `()` for nothing.
    type Report;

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
    ///     type Report = ();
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
    /// The report, once the filter holds the posterior. A wrapper may update with one measurement
    /// several times; it passes on one of the reports, the one that counts (see the
    /// [module docs](self)).
    ///
    /// # Errors
    ///
    /// Whatever the filter's `update` returns; the filter is then unchanged. An error during a
    /// replay fails the whole late measurement, so do not return one for a measurement that a
    /// [`Gate`](crate::gate::Gate) rejects: return the
    /// [`GateOutcome`](crate::gate::GateOutcome) as the report, and the replay carries on.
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
    ///     type Report = f64; // how far the value moved
    ///     fn predict(&self, _value: &mut f64, _input: &()) -> Result<(), FilterError> {
    ///         Ok(())
    ///     }
    ///     fn update(&self, value: &mut f64, measurement: &f64) -> Result<f64, FilterError> {
    ///         let innovation = measurement - *value;
    ///         *value = *measurement;
    ///         Ok(innovation)
    ///     }
    /// }
    /// let mut value = 1.0;
    /// assert_eq!(Latest.update(&mut value, &2.5)?, 1.5);
    /// assert_eq!(value, 2.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn update(&self, filter: &mut F, measurement: &Self::Measurement) -> Result<Self::Report, FilterError>;
}

/// How to split one predict step in two, so that a measurement can fall inside it.
///
/// Optional, on top of [`Models`]: a wrapper asks for it only
/// [with split steps](Rollback::with_split_steps). The input must say how long its step is, and so
/// must the model's process noise, since the two parts are shorter.
///
/// # What the model must guarantee
///
/// The wrapper cannot check these. If they do not hold, it still gives the belief of a run whose
/// predict was split there from the start, but that is not the belief of a run with the whole step.
///
/// - **The two parts do what the whole step does.** For an input $u$ split into $u_1$ and $u_2$, with
///   $F_2$ the Jacobian of the second part,
///
/// ```math
/// f(f(x, u_1), u_2) = f(x, u), \qquad
/// F_2 \, Q(u_1) \, F_2^\top + Q(u_2) = Q(u)
/// ```
///
///   A constant input over the step and noise integrated from continuous time satisfy both. A discrete
///   noise model may not: noise that is one constant acceleration per step, with
///   $Q = \sigma^2 G G^\top$ and $G = (\Delta t^2 / 2, \Delta t)^\top$, becomes two independent
///   accelerations. For a nonlinear model or a filter that samples, the best it can do is approximate
///   them.
/// - **A part can be split again**, and the order does not matter: splitting at $t_1$ and then at $t_2$
///   gives the same three inputs as $t_2$ and then $t_1$. Durations taken as differences of the times do
///   that exactly; durations scaled by a fraction do so only up to rounding, and then so do the beliefs.
/// - **It is deterministic**, as [`Models`] is.
///
/// # Examples
///
/// Constant velocity driven by an acceleration, with white-noise acceleration of density $q$:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::filter::{Filter, Predict, Update};
/// use estimate::fusion::{Models, Rollback, SplitInput};
/// use estimate::gaussian::{GaussianReport, Kf};
/// use estimate::model::{LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, U1, Vector1, Vector2};
///
/// /// An acceleration and how long it lasts, in seconds.
/// #[derive(Clone, Copy)]
/// struct Push {
///     acceleration: f64,
///     duration: f64,
/// }
///
/// struct Tracking;
/// impl Models<Kf<Vector2<f64>>> for Tracking {
///     type Input = Push;
///     type Measurement = f64;
///     type Report = GaussianReport<f64, U1>;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, push: &Push) -> Result<(), FilterError> {
///         let (density, time_step) = (0.1, push.duration);
///         let motion = LinearProcess::new(
///             Matrix2::new(1.0, time_step, 0.0, 1.0),
///             Vector2::new(time_step.powi(2) / 2.0, time_step),
///             density * Matrix2::new(
///                 time_step.powi(3) / 3.0, time_step.powi(2) / 2.0,
///                 time_step.powi(2) / 2.0, time_step,
///             ),
///         )?;
///         filter.predict(&motion, &Vector1::new(push.acceleration))
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
///         let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5))?;
///         filter.update(&sensor, &Vector1::new(*position))
///     }
/// }
///
/// /// Times are in milliseconds. Each part has the same acceleration, for a part of the time.
/// impl SplitInput<Kf<Vector2<f64>>, u32> for Tracking {
///     fn split(&self, push: &Push, from: u32, at: u32, to: u32) -> Option<(Push, Push)> {
///         let part = |start: u32, end: u32| {
///             let duration = f64::from(end.checked_sub(start)?) / 1000.0;
///             Some(Push { duration, ..*push })
///         };
///         Some((part(from, at)?, part(at, to)?))
///     }
/// }
///
/// let push = |duration| Push { acceleration: 0.3, duration };
/// let start = Kf::new(Vector2::new(0.0, 1.0), Dense::new(Matrix2::identity())?)?;
///
/// // The predict split at 40 ms from the start.
/// let mut on_time = Rollback::<_, _, u32, 8>::new(start.clone(), Tracking, 0);
/// on_time.predict(push(0.04), 40)?;
/// on_time.update(0.05, 40)?;
/// on_time.predict(push(0.06), 100)?;
///
/// // One predict to 100 ms, and then a fix that was taken at 40 ms.
/// let mut late = Rollback::<_, _, u32, 8>::new(start, Tracking, 0).with_split_steps();
/// late.predict(push(0.1), 100)?;
/// late.update(0.05, 40)?;
/// assert_eq!(late.belief().mean(), on_time.belief().mean());
/// # Ok::<(), FilterError>(())
/// ```
pub trait SplitInput<F, Time>: Models<F> {
    /// Splits the input of a step that goes from `from` to `to` at a time between them.
    ///
    /// # Arguments
    ///
    /// * `input` - The step's input $u$, or a part of one that has been split before.
    /// * `from` - The time the step starts at.
    /// * `at` - Where to split it, after `from` and before `to`.
    /// * `to` - The time the step reaches.
    ///
    /// # Returns
    ///
    /// The inputs $u_1$ from `from` to `at` and $u_2$ from `at` to `to`. `None` if this input cannot be
    /// split there; the measurement is then refused with [`FilterError::UnalignedTime`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, SplitInput};
    /// /// A distance driven at a constant speed, whose input is that speed and a number of ticks.
    /// struct Odometer;
    /// impl Models<f64> for Odometer {
    ///     type Input = (f64, u32);
    ///     // ...
    /// #     type Measurement = ();
    /// #     type Report = ();
    /// #     fn predict(&self, distance: &mut f64, (speed, ticks): &(f64, u32)) -> Result<(), FilterError> {
    /// #         *distance += speed * f64::from(*ticks);
    /// #         Ok(())
    /// #     }
    /// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// }
    /// impl SplitInput<f64, u32> for Odometer {
    ///     fn split(&self, (speed, _): &(f64, u32), from: u32, at: u32, to: u32) -> Option<((f64, u32), (f64, u32))> {
    ///         Some(((*speed, at.checked_sub(from)?), (*speed, to.checked_sub(at)?)))
    ///     }
    /// }
    /// assert_eq!(Odometer.split(&(0.5, 10), 20, 23, 30), Some(((0.5, 3), (0.5, 7))));
    /// ```
    fn split(&self, input: &Self::Input, from: Time, at: Time, to: Time) -> Option<(Self::Input, Self::Input)>;
}

mod sealed {
    /// Keeps [`Steps`](super::Steps) to the two kinds here.
    pub trait Sealed {}
    impl Sealed for super::WholeSteps {}
    impl Sealed for super::SplitSteps {}
}

/// Whether a wrapper splits a predict for a measurement that falls inside it.
///
/// The two kinds are [`WholeSteps`] and [`SplitSteps`]. The kind is the last type parameter of
/// [`Rollback`] and [`DelayedHorizon`], so a wrapper that keeps its steps whole does not carry the code
/// that splits them. You need the name only to be generic over both kinds; the trait is sealed.
///
/// # Examples
///
/// ```
/// use estimate::fusion::{Models, Rollback, Steps};
///
/// /// The span a late measurement can come from, for a wrapper of either kind.
/// fn reach<F: Clone, M: Models<F>, const N: usize, S: Steps<F, M, u32>>(rollback: &Rollback<F, M, u32, N, S>) -> u32 {
///     rollback.time().saturating_sub(rollback.horizon())
/// }
/// # struct Nothing;
/// # impl Models<f64> for Nothing {
/// #     type Input = ();
/// #     type Measurement = ();
/// #     type Report = ();
/// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), estimate::FilterError> { Ok(()) }
/// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), estimate::FilterError> { Ok(()) }
/// # }
/// let mut rollback = Rollback::<_, _, u32, 4>::new(0.0, Nothing, 10);
/// rollback.predict((), 15)?;
/// assert_eq!(reach(&rollback), 5);
/// # Ok::<(), estimate::FilterError>(())
/// ```
pub trait Steps<F, M: Models<F>, Time>: sealed::Sealed {
    #[doc(hidden)]
    fn split(models: &M, input: &M::Input, from: Time, at: Time, to: Time) -> Option<(M::Input, M::Input)>;

    /// A copy of the filter to go back to if the second part of a split step fails.
    #[doc(hidden)]
    fn copy(filter: &F) -> Option<F>;
}

/// Steps stay whole, and a measurement stamped inside one is refused.
///
/// The error is [`FilterError::UnalignedTime`]. This is the default, and works with any [`Models`].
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
/// #     type Report = ();
/// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
/// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
/// # }
/// let mut rollback = Rollback::<_, _, u32, 4>::new(0.0, Nothing, 0);
/// rollback.predict((), 10)?;
/// assert_eq!(rollback.update((), 5), Err(FilterError::UnalignedTime));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WholeSteps;

/// Steps are split where a measurement needs it, with the model's [`SplitInput`].
///
/// # Examples
///
/// To name the type of a wrapper that splits steps, in a struct for example:
///
/// ```
/// # use estimate::FilterError;
/// # use estimate::fusion::{Models, SplitInput};
/// use estimate::fusion::{Rollback, SplitSteps};
/// # struct Odometer;
/// # impl Models<f64> for Odometer {
/// #     type Input = u32;
/// #     type Measurement = ();
/// #     type Report = ();
/// #     fn predict(&self, distance: &mut f64, ticks: &u32) -> Result<(), FilterError> { *distance += f64::from(*ticks); Ok(()) }
/// #     fn update(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
/// # }
/// # impl SplitInput<f64, u32> for Odometer {
/// #     fn split(&self, _: &u32, from: u32, at: u32, to: u32) -> Option<(u32, u32)> { Some((at.checked_sub(from)?, to.checked_sub(at)?)) }
/// # }
///
/// struct Vehicle {
///     navigation: Rollback<f64, Odometer, u32, 16, SplitSteps>,
/// }
/// let mut vehicle = Vehicle { navigation: Rollback::new(0.0, Odometer, 0).with_split_steps() };
/// vehicle.navigation.predict(10, 10)?;
/// vehicle.navigation.update((), 5)?; // between the two times the filter was at
/// assert_eq!(*vehicle.navigation.filter(), 10.0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitSteps;

impl<F, M: Models<F>, Time> Steps<F, M, Time> for WholeSteps {
    fn split(_models: &M, _input: &M::Input, _from: Time, _at: Time, _to: Time) -> Option<(M::Input, M::Input)> {
        None
    }

    fn copy(_filter: &F) -> Option<F> {
        None
    }
}

impl<F: Clone, M: SplitInput<F, Time>, Time> Steps<F, M, Time> for SplitSteps {
    fn split(models: &M, input: &M::Input, from: Time, at: Time, to: Time) -> Option<(M::Input, M::Input)> {
        models.split(input, from, at, to)
    }

    fn copy(filter: &F) -> Option<F> {
        Some(filter.clone())
    }
}

/// Whether a time lies strictly between two others.
fn between<Time: PartialOrd>(from: &Time, time: &Time, to: &Time) -> bool {
    from.partial_cmp(time) == Some(Ordering::Less) && time.partial_cmp(to) == Some(Ordering::Less)
}

/// One stored step: a predict with its input and the filter just before it, or an update with its
/// measurement.
///
/// Only predicts keep a snapshot. A late measurement restarts from the first step after its time,
/// and that is always a predict: an update shares its time with the step before it, or, as the
/// oldest entry, with the horizon, so it never comes first after a time a measurement can carry.
/// If the measurement's time is inside that predict, the predict becomes two.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Step<F, I, Z> {
    Predict { input: I, before: F },
    Update(Z),
}

/// A step and the time the filter reached with it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry<F, I, Z, Time> {
    time: Time,
    step: Step<F, I, Z>,
}

/// The ring of stored steps.
type History<F, M, Time, const N: usize> =
    Ring<Entry<F, <M as Models<F>>::Input, <M as Models<F>>::Measurement, Time>, N>;

/// Rollback for delayed and out-of-sequence measurements around any filter.
///
/// It keeps the last `N` steps, and a snapshot (a clone) of the filter before each predict. A
/// measurement stamped $t_z$, older than the latest step, is fused exactly:
///
/// 1. restore the snapshot just after the last step at or before $t_z$;
/// 2. apply the measurement;
/// 3. replay every later step (predicts and updates) with the stored inputs and measurements;
/// 4. store the new snapshots and the measurement, so a later late measurement sees it.
///
/// The result is the belief the filter would have had if every measurement had arrived on time.
/// [`update_batch`](Self::update_batch) fuses several late measurements with one restore and one
/// replay, from the oldest.
///
/// - **Horizon.** The ring holds `N` steps; the oldest falls off when it is full. The
///   [`horizon`](Self::horizon) is the time of the oldest state still restorable. A measurement
///   older than it returns [`FilterError::OutsideHorizon`]; one stamped between stored step
///   times, or after the latest, returns [`FilterError::UnalignedTime`].
/// - **Split steps.** [`with_split_steps`](Self::with_split_steps) also takes a measurement stamped
///   between two stored steps, if the model has [`SplitInput`]. The predict across that time is
///   replaced by its two parts, so the history is the one of a run split there from the start. The
///   extra part takes a slot: in a full history, such a measurement drops the two oldest steps rather
///   than one.
/// - **Errors.** On `Err` (including one from the inner filter during replay) the filter, the
///   history and the time are unchanged. Undoing a failed replay recomputes the old snapshots,
///   which is why [`Models`] must be deterministic.
/// - **Reports.** An older measurement changes the report of every update replayed after it, so a
///   report is passed on only when it is final: when the predict before the measurement leaves the
///   history, and with it the last place an older one could go. [`predict_with`](Self::predict_with),
///   [`update_with`](Self::update_with) and [`update_batch_with`](Self::update_batch_with) pass on the
///   reports that become final in that call, and [`flush`](Self::flush) the rest. Nothing is stored
///   for them. The predict that leaves and the updates after it are run once more, from its snapshot,
///   which costs time only if you ask for reports.
/// - **Cost.** Memory is `N` slots, each large enough for a clone of the filter, plus the stored
///   inputs and measurements, with no allocation. Only predicts hold a clone,
///   so a filter that keeps its data on the heap (a `Vec` of particles) uses heap memory for the
///   stored predicts alone. A late measurement costs one replay of the steps after it, and a batch
///   one replay from its oldest stamp. For a large filter (particles) or a long delay, the
///   delayed-horizon estimator is the cheaper, approximate alternative.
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
///     type Report = ();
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
pub struct Rollback<F, M: Models<F>, Time, const N: usize, S = WholeSteps> {
    filter: F,
    models: M,
    time: Time,
    horizon: Time,
    history: History<F, M, Time, N>,
    steps: PhantomData<S>,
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
    /// #     type Report = ();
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
            steps: PhantomData,
        }
    }

    /// The same wrapper, but one that takes measurements stamped between two predicts.
    ///
    /// The predict across such a time is split in two with the model's [`SplitInput`], which says what
    /// the model has to guarantee.
    ///
    /// # Returns
    ///
    /// The wrapper, with the same filter and history.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback, SplitInput};
    /// /// A distance driven at a constant speed, whose input is that speed and a number of ticks.
    /// /// A measurement of the distance replaces it.
    /// struct Odometer;
    /// # impl Models<f64> for Odometer {
    /// #     type Input = (f64, u32);
    /// #     type Measurement = f64;
    /// #     type Report = ();
    /// #     fn predict(&self, distance: &mut f64, (speed, ticks): &(f64, u32)) -> Result<(), FilterError> {
    /// #         *distance += speed * f64::from(*ticks);
    /// #         Ok(())
    /// #     }
    /// #     fn update(&self, distance: &mut f64, measured: &f64) -> Result<(), FilterError> { *distance = *measured; Ok(()) }
    /// # }
    /// impl SplitInput<f64, u32> for Odometer {
    ///     fn split(&self, (speed, _): &(f64, u32), from: u32, at: u32, to: u32) -> Option<((f64, u32), (f64, u32))> {
    ///         Some(((*speed, at.checked_sub(from)?), (*speed, to.checked_sub(at)?)))
    ///     }
    /// }
    /// let mut rollback = Rollback::<_, _, u32, 8>::new(0.0, Odometer, 0).with_split_steps();
    /// rollback.predict((0.5, 10), 10)?;
    /// rollback.update(3.0, 4)?; // at 3 after 4 ticks, and 6 more at 0.5
    /// assert_eq!(*rollback.filter(), 6.0);
    /// assert_eq!(rollback.len(), 3); // two predicts and the update between them
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_split_steps(self) -> Rollback<F, M, Time, N, SplitSteps>
    where
        M: SplitInput<F, Time>,
    {
        Rollback {
            filter: self.filter,
            models: self.models,
            time: self.time,
            horizon: self.horizon,
            history: self.history,
            steps: PhantomData,
        }
    }
}

impl<F, M, Time, const N: usize, S> Rollback<F, M, Time, N, S>
where
    F: Clone,
    M: Models<F>,
    Time: PartialOrd + Copy,
    S: Steps<F, M, Time>,
{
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
    /// #     type Report = ();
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
        self.predict_reporting(input, time, None::<fn(M::Report, Time)>)
    }

    /// [`predict`](Self::predict), passing on the reports that become final.
    ///
    /// A predict into a full history drops the oldest step. If that is a predict too, the updates
    /// after it become final.
    ///
    /// # Arguments
    ///
    /// * `input` - The step's input, stored for replay.
    /// * `time` - The time the step reaches, at or after [`time`](Self::time).
    /// * `on_report` - Called with each final report and its measurement's time, in order of time.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter is at `time`.
    ///
    /// # Errors
    ///
    /// As for [`predict`](Self::predict). Nothing is reported then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Latest;
    /// # impl Models<f64> for Latest {
    /// #     type Input = ();
    /// #     type Measurement = f64;
    /// #     type Report = f64;
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, value: &mut f64, measurement: &f64) -> Result<f64, FilterError> {
    /// #         let innovation = measurement - *value;
    /// #         *value = *measurement;
    /// #         Ok(innovation)
    /// #     }
    /// # }
    /// // `Latest` moves to each measurement, and reports how far that was.
    /// let mut rollback = Rollback::<_, _, u32, 3>::new(0.0, Latest, 0);
    /// rollback.predict((), 1)?;
    /// rollback.predict((), 2)?;
    /// rollback.update(5.0, 2)?; // moves by 5
    /// rollback.update(3.0, 1)?; // an older one, so the last moved by 2; the predict to 1 drops off
    ///
    /// let mut reports = Vec::new();
    /// rollback.predict_with((), 3, |moved, time| reports.push((time, moved)))?;
    /// assert_eq!(reports, []); // the predict to 2 is still there, and with it a place before the last
    /// rollback.predict_with((), 4, |moved, time| reports.push((time, moved)))?;
    /// assert_eq!(reports, [(2, 2.0)]);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn predict_with(
        &mut self,
        input: M::Input,
        time: Time,
        on_report: impl FnMut(M::Report, Time),
    ) -> Result<(), FilterError> {
        self.predict_reporting(input, time, Some(on_report))
    }

    /// [`predict_with`](Self::predict_with), or [`predict`](Self::predict) for `None`.
    fn predict_reporting<OnReport>(
        &mut self,
        input: M::Input,
        time: Time,
        on_report: Option<OnReport>,
    ) -> Result<(), FilterError>
    where
        OnReport: FnMut(M::Report, Time),
    {
        if !matches!(time.partial_cmp(&self.time), Some(Ordering::Greater | Ordering::Equal)) {
            return Err(FilterError::UnalignedTime);
        }
        let before = self.filter.clone();
        self.models.predict(&mut self.filter, &input)?;
        self.time = time;
        self.insert(
            self.history.len(),
            Entry {
                time,
                step: Step::Predict { input, before },
            },
            &mut Reporter::new(on_report, None),
        );
        Ok(())
    }

    /// Updates the filter with a measurement stamped at the current time or earlier.
    ///
    /// At the current time it is an ordinary update. Earlier, the filter is rolled back to
    /// `time`, updated, and every later stored step replayed. For several late measurements at
    /// once, [`update_batch`](Self::update_batch) rolls back and replays once for all of them.
    ///
    /// # Arguments
    ///
    /// * `measurement` - The measurement, stored for later replays.
    /// * `time` - When it was taken: the current time, the [`horizon`](Self::horizon), or the time
    ///   of a stored step; [with split steps](Self::with_split_steps), any time since the horizon.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter includes the measurement.
    ///
    /// # Errors
    ///
    /// [`FilterError::OutsideHorizon`] if `time` is older than the horizon,
    /// [`FilterError::UnalignedTime`] if it is after the current time, or between stored step times
    /// and the predict there cannot be split, and whatever the inner filter returns, for this
    /// measurement or for any replayed step. The filter, history and time are then unchanged.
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
    ///     type Report = ();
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
        self.update_reporting(measurement, time, None::<fn(M::Report, Time)>)
    }

    /// [`update`](Self::update), passing on the reports that become final.
    ///
    /// The report of `measurement` itself is among them only if no predict is stored before it: at
    /// the [`horizon`](Self::horizon), or before the first predict. Otherwise a later call passes it
    /// on. A measurement stored in a full history can also make older ones final, by dropping the
    /// oldest step.
    ///
    /// # Arguments
    ///
    /// * `measurement` - The measurement, stored for later replays.
    /// * `time` - When it was taken, as for [`update`](Self::update).
    /// * `on_report` - Called with each final report and its measurement's time, in order of time.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter includes the measurement.
    ///
    /// # Errors
    ///
    /// As for [`update`](Self::update). Nothing is reported then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Latest;
    /// # impl Models<f64> for Latest {
    /// #     type Input = ();
    /// #     type Measurement = f64;
    /// #     type Report = f64;
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, value: &mut f64, measurement: &f64) -> Result<f64, FilterError> {
    /// #         let innovation = measurement - *value;
    /// #         *value = *measurement;
    /// #         Ok(innovation)
    /// #     }
    /// # }
    /// // `Latest` moves to each measurement, and reports how far that was.
    /// let mut rollback = Rollback::<_, _, u32, 8>::new(0.0, Latest, 0);
    /// rollback.predict((), 1)?;
    ///
    /// let mut reports = Vec::new();
    /// rollback.update_with(5.0, 1, |moved, time| reports.push((time, moved)))?;
    /// assert_eq!(reports, []); // one stamped 0 could still come, and does
    /// rollback.update_with(4.0, 0, |moved, time| reports.push((time, moved)))?;
    /// assert_eq!(reports, [(0, 4.0)]); // nothing can come before the horizon
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update_with(
        &mut self,
        measurement: M::Measurement,
        time: Time,
        on_report: impl FnMut(M::Report, Time),
    ) -> Result<(), FilterError> {
        self.update_reporting(measurement, time, Some(on_report))
    }

    /// [`update_with`](Self::update_with), or [`update`](Self::update) for `None`.
    fn update_reporting<OnReport>(
        &mut self,
        measurement: M::Measurement,
        time: Time,
        mut on_report: Option<OnReport>,
    ) -> Result<(), FilterError>
    where
        OnReport: FnMut(M::Report, Time),
    {
        if time.partial_cmp(&self.time) == Some(Ordering::Equal) {
            let report = self.models.update(&mut self.filter, &measurement)?;
            if let Some(on_report) = &mut on_report
                && self.final_updates() == self.history.len()
            {
                on_report(report, time);
            }
            self.insert(
                self.history.len(),
                Entry {
                    time,
                    step: Step::Update(measurement),
                },
                &mut Reporter::new(on_report, None),
            );
            return Ok(());
        }
        let position = self.position(time)?;
        let late = [(measurement, time)];
        let before = self.replay(position, &late)?;
        let mut reporter = Reporter::new(on_report, Some(before));
        self.split_step(time, &late, &mut reporter);
        let [(measurement, time)] = late;
        self.store(measurement, time, &mut reporter);
        Ok(())
    }

    /// Updates the filter with several measurements, rolling back and replaying once.
    ///
    /// Each measurement is stamped at the current time or earlier. The filter is rolled back to
    /// the oldest stamp, and the replay applies each measurement as it passes the measurement's
    /// time: after every stored step at or before that time, in order of time, and in the order
    /// given among equal times. The filter and the history end up as if
    /// [`update`](Self::update) had been called for each measurement in that order, which costs
    /// one replay per measurement instead of one in all.
    ///
    /// Every stamp is checked against the history as it is before the batch. One call at a time
    /// in another order can reject a stamp that the batch accepts: once the history is full,
    /// each measurement stored drops the oldest step, which can move the horizon past a stamp
    /// still waiting.
    ///
    /// Ordering $k$ measurements costs $O(k^2)$ time comparisons, and storing them $O(kN)$ moves
    /// of history entries, next to one replay of the filter.
    ///
    /// # Arguments
    ///
    /// * `measurements` - `(measurement, time)` pairs in any order, each stamped as for
    ///   [`update`](Self::update). The measurements are cloned into the history.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter includes every measurement; an empty batch changes nothing.
    ///
    /// # Errors
    ///
    /// The error [`update`](Self::update) would return for the first measurement, in the order
    /// given, whose time is out of reach: [`FilterError::OutsideHorizon`] or
    /// [`FilterError::UnalignedTime`]. Otherwise, whatever the inner filter returns for any
    /// measurement or replayed step. None of the batch is fused then: the filter, history and time
    /// are unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// /// Sums predicts' inputs, and multiplies by each measurement.
    /// #[derive(Clone, Debug, PartialEq)]
    /// struct Arithmetic;
    /// impl Models<i64> for Arithmetic {
    ///     type Input = i64;
    ///     type Measurement = i64;
    ///     type Report = ();
    ///     fn predict(&self, value: &mut i64, input: &i64) -> Result<(), FilterError> {
    ///         *value = value.saturating_add(*input);
    ///         Ok(())
    ///     }
    ///     fn update(&self, value: &mut i64, factor: &i64) -> Result<(), FilterError> {
    ///         *value = value.saturating_mul(*factor);
    ///         Ok(())
    ///     }
    /// }
    /// let mut batch = Rollback::<_, _, u8, 8>::new(0, Arithmetic, 0);
    /// for time in 1..=3 {
    ///     batch.predict(1, time)?;
    /// }
    /// let mut one_at_a_time = batch.clone();
    ///
    /// // Factors stamped t = 2, 1 and 3 arrive together at t = 3.
    /// let late = [(10, 2), (3, 1), (2, 3)];
    /// batch.update_batch(&late)?;
    /// assert_eq!(*batch.filter(), 82); // ((0 + 1) · 3 + 1) · 10 + 1, then · 2
    ///
    /// // The same as three updates, which would roll back twice.
    /// for (factor, time) in late {
    ///     one_at_a_time.update(factor, time)?;
    /// }
    /// assert_eq!(batch, one_at_a_time);
    ///
    /// // A batch with any measurement out of reach fuses none of them.
    /// assert_eq!(batch.update_batch(&[(5, 2), (5, 4)]), Err(FilterError::UnalignedTime));
    /// assert_eq!(*batch.filter(), 82);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update_batch(&mut self, measurements: &[(M::Measurement, Time)]) -> Result<(), FilterError>
    where
        M::Measurement: Clone,
    {
        self.update_batch_reporting(measurements, None::<fn(M::Report, Time)>)
    }

    /// [`update_batch`](Self::update_batch), passing on the reports that become final.
    ///
    /// Which of the batch are among them is as for [`update_with`](Self::update_with), and so is the
    /// order.
    ///
    /// # Arguments
    ///
    /// * `measurements` - `(measurement, time)` pairs in any order, as for
    ///   [`update_batch`](Self::update_batch).
    /// * `on_report` - Called with each final report and its measurement's time, in order of time.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the filter includes every measurement.
    ///
    /// # Errors
    ///
    /// As for [`update_batch`](Self::update_batch). Nothing is reported then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Latest;
    /// # impl Models<f64> for Latest {
    /// #     type Input = ();
    /// #     type Measurement = f64;
    /// #     type Report = f64;
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, value: &mut f64, measurement: &f64) -> Result<f64, FilterError> {
    /// #         let innovation = measurement - *value;
    /// #         *value = *measurement;
    /// #         Ok(innovation)
    /// #     }
    /// # }
    /// // `Latest` moves to each measurement, and reports how far that was.
    /// let mut rollback = Rollback::<_, _, u32, 2>::new(0.0, Latest, 0);
    /// rollback.predict((), 1)?;
    ///
    /// // Three measurements into the one free slot: two of them can no longer change.
    /// let mut reports = Vec::new();
    /// let late = [(5.0, 1), (4.0, 0), (7.0, 1)];
    /// rollback.update_batch_with(&late, |moved, time| reports.push((time, moved)))?;
    /// assert_eq!(reports, [(0, 4.0), (1, 1.0), (1, 2.0)]);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update_batch_with(
        &mut self,
        measurements: &[(M::Measurement, Time)],
        on_report: impl FnMut(M::Report, Time),
    ) -> Result<(), FilterError>
    where
        M::Measurement: Clone,
    {
        self.update_batch_reporting(measurements, Some(on_report))
    }

    /// [`update_batch_with`](Self::update_batch_with), or [`update_batch`](Self::update_batch) for
    /// `None`.
    fn update_batch_reporting<OnReport>(
        &mut self,
        measurements: &[(M::Measurement, Time)],
        on_report: Option<OnReport>,
    ) -> Result<(), FilterError>
    where
        M::Measurement: Clone,
        OnReport: FnMut(M::Report, Time),
    {
        // Check every stamp before fusing any; the replay starts at the oldest.
        let mut position = self.history.len();
        for (_, time) in measurements {
            position = position.min(self.position(*time)?);
        }
        let Some(first) = next_in_time_order(measurements, None) else {
            return Ok(());
        };
        let before = self.replay(position, measurements)?;
        // Store them in the order the replay applied them, as `update` would one at a time.
        let mut reporter = Reporter::new(on_report, Some(before));
        let mut next = Some(first);
        while let Some(index) = next {
            if let Some((measurement, time)) = measurements.get(index) {
                self.split_step(*time, measurements, &mut reporter);
                self.store(measurement.clone(), *time, &mut reporter);
            }
            next = next_in_time_order(measurements, Some(index));
        }
        Ok(())
    }

    /// Empties the history, passing on every report not passed on yet.
    ///
    /// Call it at the end of a run, or when no older measurement can come any more. The filter stays
    /// as it is, and the current time becomes the [`horizon`](Self::horizon).
    ///
    /// # Arguments
    ///
    /// * `on_report` - Called with each report and its measurement's time, in order of time.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::fusion::{Models, Rollback};
    /// # struct Latest;
    /// # impl Models<f64> for Latest {
    /// #     type Input = ();
    /// #     type Measurement = f64;
    /// #     type Report = f64;
    /// #     fn predict(&self, _: &mut f64, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, value: &mut f64, measurement: &f64) -> Result<f64, FilterError> {
    /// #         let innovation = measurement - *value;
    /// #         *value = *measurement;
    /// #         Ok(innovation)
    /// #     }
    /// # }
    /// // `Latest` moves to each measurement, and reports how far that was.
    /// let mut rollback = Rollback::<_, _, u32, 8>::new(0.0, Latest, 0);
    /// rollback.predict((), 1)?;
    /// rollback.predict((), 2)?;
    /// rollback.update(5.0, 2)?;
    /// rollback.update(3.0, 1)?;
    ///
    /// let mut reports = Vec::new();
    /// rollback.flush(|moved, time| reports.push((time, moved)));
    /// assert_eq!(reports, [(1, 3.0), (2, 2.0)]);
    /// assert!(rollback.is_empty());
    /// assert_eq!((rollback.horizon(), *rollback.filter()), (2, 5.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn flush(&mut self, on_report: impl FnMut(M::Report, Time)) {
        // The updates before the first predict have been passed on, so the reporter starts there.
        let mut reporter = Reporter::new(Some(on_report), None);
        while let Some(Entry { time, step }) = self.history.pop_front() {
            self.horizon = time;
            match step {
                Step::Predict { input, before } => reporter.start(before, input),
                Step::Update(measurement) => reporter.pass_on(&self.models, &measurement, time),
            }
        }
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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

    /// The number of stored updates before the first predict. They are final: nothing can be fused
    /// before them any more. (A late measurement goes after every step at or before its time, and
    /// these are at the horizon.)
    fn final_updates(&self) -> usize {
        self.entries()
            .take_while(|entry| matches!(entry.step, Step::Update(_)))
            .count()
    }

    /// Where a measurement stamped `time` goes in the history, after checking that it is in
    /// reach: the current time, the horizon, the time of a stored step, or a time at which the
    /// predict across it can be split.
    fn position(&self, time: Time) -> Result<usize, FilterError> {
        if time.partial_cmp(&self.time) != Some(Ordering::Equal)
            && time.partial_cmp(&self.horizon) == Some(Ordering::Less)
        {
            return Err(FilterError::OutsideHorizon);
        }
        let position = self.steps_until(time);
        let from = self.time_before(position);
        if time.partial_cmp(&from) == Some(Ordering::Equal) || time.partial_cmp(&self.time) == Some(Ordering::Equal) {
            return Ok(position);
        }
        match self.history.get(position) {
            Some(Entry {
                time: to,
                step: Step::Predict { input, .. },
            }) if between(&from, &time, to) && S::split(&self.models, input, from, time, *to).is_some() => Ok(position),
            _ => Err(FilterError::UnalignedTime),
        }
    }

    /// The time the filter was at before the step at `position`.
    fn time_before(&self, position: usize) -> Time {
        position
            .checked_sub(1)
            .and_then(|previous| self.history.get(previous))
            .map_or(self.horizon, |entry| entry.time)
    }

    /// The number of stored steps at or before `time`: a measurement stamped `time` goes after
    /// them.
    fn steps_until(&self, time: Time) -> usize {
        self.entries()
            .take_while(|entry| matches!(entry.time.partial_cmp(&time), Some(Ordering::Less | Ordering::Equal)))
            .count()
    }

    /// Restores the filter before the step at `position`, replays every later step and applies
    /// `batch` on the way, each measurement once the replay has passed every step at or before
    /// its time (in [`next_in_time_order`]). The new snapshots replace the old ones, and the
    /// result becomes the filter; the measurements are left for the caller to [`store`](Self::store),
    /// each after a [`split_step`](Self::split_step). Returns the restored filter, as it was before
    /// the first of the batch. On `Err` everything is unchanged.
    fn replay(&mut self, position: usize, batch: &[(M::Measurement, Time)]) -> Result<F, FilterError> {
        let origin = match self.history.get(position).map(|entry| &entry.step) {
            Some(Step::Predict { before, .. }) => before.clone(),
            // Not reachable: an update shares its time with the step before it (see `Step`).
            Some(Step::Update(_)) => return Err(FilterError::UnalignedTime),
            // Every measurement is at the current time, so there is nothing to replay.
            None => self.filter.clone(),
        };
        let mut filter = origin.clone();
        let mut reached = self.time_before(position);
        let mut next = next_in_time_order(batch, None);
        for index in position..=self.history.len() {
            if let Err(error) = self.replay_step(index, &mut filter, &mut reached, batch, &mut next) {
                self.restore(position, index.saturating_add(1), origin);
                return Err(error);
            }
        }
        self.filter = filter;
        Ok(origin)
    }

    /// One step of a [`replay`](Self::replay), from the time `reached`: applies the measurements of
    /// the batch, from `next` on, that are stamped before the step's time, then the step. If the step
    /// is a predict across the time of a measurement, it is taken in parts. Past the last step, every
    /// measurement left is due.
    fn replay_step(
        &mut self,
        index: usize,
        filter: &mut F,
        reached: &mut Time,
        batch: &[(M::Measurement, Time)],
        next: &mut Option<usize>,
    ) -> Result<(), FilterError> {
        let mut entry = self.history.get_mut(index);
        // What is left of the predict's input after a split.
        let mut rest = None;
        while let Some((current, (measurement, time))) = next.and_then(|current| Some((current, batch.get(current)?))) {
            if let Some(Entry { time: step_time, step }) = entry.as_deref_mut() {
                if time.partial_cmp(step_time) != Some(Ordering::Less) {
                    break;
                }
                if let Step::Predict { input, before } = step
                    && between(reached, time, step_time)
                {
                    let whole = rest.as_ref().unwrap_or(input);
                    let (first, second) =
                        S::split(&self.models, whole, *reached, *time, *step_time).ok_or(FilterError::UnalignedTime)?;
                    if rest.is_none() {
                        *before = filter.clone();
                    }
                    self.models.predict(filter, &first)?;
                    rest = Some(second);
                    *reached = *time;
                }
            }
            self.models.update(filter, measurement)?;
            *next = next_in_time_order(batch, Some(current));
        }
        let Some(entry) = entry else {
            return Ok(());
        };
        if let Some(rest) = &rest {
            self.models.predict(filter, rest)?;
        } else {
            if let Step::Predict { before, .. } = &mut entry.step {
                *before = filter.clone();
            }
            apply(&self.models, filter, &entry.step)?;
        }
        *reached = entry.time;
        Ok(())
    }

    /// Recomputes the snapshots of entries `first..end` from `origin`, the original snapshot at
    /// `first`, undoing a replay that failed before reaching `end`. The inputs are the original ones: a
    /// replay does not touch them.
    fn restore(&mut self, first: usize, end: usize, origin: F) {
        let mut filter = origin;
        for index in first..end {
            let Some(entry) = self.history.get_mut(index) else {
                continue;
            };
            if let Step::Predict { before, .. } = &mut entry.step {
                *before = filter.clone();
            }
            if index.saturating_add(1) < end {
                // These steps succeeded on this same filter before; `Models` is deterministic.
                let _ = apply(&self.models, &mut filter, &entry.step);
            }
        }
    }

    /// Splits the stored predict across `time`, if there is one, so that a measurement can be stored
    /// at that time. It is for a measurement of `batch` that a [`replay`](Self::replay) has applied.
    /// The snapshot of the second part comes after every measurement of the batch at that time.
    fn split_step<OnReport>(
        &mut self,
        time: Time,
        batch: &[(M::Measurement, Time)],
        reporter: &mut Reporter<F, M::Input, OnReport>,
    ) where
        OnReport: FnMut(M::Report, Time),
    {
        let position = self.steps_until(time);
        let from = self.time_before(position);
        let Some(Entry {
            time: to,
            step: Step::Predict { input, before },
        }) = self.history.get_mut(position)
        else {
            return;
        };
        if !between(&from, &time, to) {
            return;
        }
        let Some((first, second)) = S::split(&self.models, input, from, time, *to) else {
            return;
        };
        // These steps succeeded in the replay; `Models` is deterministic.
        let mut between_parts = before.clone();
        let _ = self.models.predict(&mut between_parts, &first);
        for (measurement, stamp) in batch {
            if stamp.partial_cmp(&time) == Some(Ordering::Equal) {
                let _ = self.models.update(&mut between_parts, measurement);
            }
        }
        *input = second;
        let before = core::mem::replace(before, between_parts);
        self.insert(
            position,
            Entry {
                time,
                step: Step::Predict { input: first, before },
            },
            reporter,
        );
    }

    /// Stores a late measurement that a [`replay`](Self::replay) has applied, after every step at or
    /// before its time. Several must come in the order the replay applied them.
    fn store<OnReport>(
        &mut self,
        measurement: M::Measurement,
        time: Time,
        reporter: &mut Reporter<F, M::Input, OnReport>,
    ) where
        OnReport: FnMut(M::Report, Time),
    {
        let position = self.steps_until(time);
        if position <= self.final_updates() {
            reporter.pass_on(&self.models, &measurement, time);
        }
        self.insert(
            position,
            Entry {
                time,
                step: Step::Update(measurement),
            },
            reporter,
        );
    }

    /// Inserts an entry at a logical position, dropping the oldest when full. If that is a predict,
    /// the updates after it are final now, and `reporter` passes them on.
    fn insert<OnReport>(
        &mut self,
        position: usize,
        entry: Entry<F, M::Input, M::Measurement, Time>,
        reporter: &mut Reporter<F, M::Input, OnReport>,
    ) where
        OnReport: FnMut(M::Report, Time),
    {
        let dropped = if self.history.is_full() && position == 0 {
            // The new entry is the oldest: its effect is already in every later snapshot, so it is
            // not kept.
            Some(entry)
        } else {
            let dropped = if self.history.is_full() {
                self.history.pop_front()
            } else {
                None
            };
            let position = position.saturating_sub(usize::from(dropped.is_some()));
            let end = self.history.len();
            let _ = self.history.push_back(entry);
            // Swap it down from the end to `position`.
            for index in (position..end).rev() {
                self.history.swap(index, index.saturating_add(1));
            }
            dropped
        };
        let Some(Entry { time, step }) = dropped else {
            return;
        };
        self.horizon = time;
        if let Step::Predict { input, before } = step {
            reporter.start(before, input);
            for entry in self.history.iter() {
                let Step::Update(measurement) = &entry.step else {
                    break;
                };
                reporter.pass_on(&self.models, measurement, entry.time);
            }
        }
    }
}

/// Passes on the report of each measurement of a [`Rollback`] once it is final.
///
/// No report is stored: a replay could not store those of a batch without allocating, since the
/// measurements themselves are stored only once it has succeeded. Instead the reporter is a filter
/// at the horizon, which takes each final measurement once more. It starts from the snapshot of the
/// predict that has just left the history, so it repeats the last replay of these steps exactly.
struct Reporter<F, I, OnReport> {
    /// Who gets the reports. For `None`, nothing is run again.
    on_report: Option<OnReport>,
    /// The filter after every measurement passed on so far, and a predict it takes before the next.
    horizon: Option<(F, Option<I>)>,
}

impl<F, I, OnReport> Reporter<F, I, OnReport> {
    /// A reporter whose filter is at the horizon already, or that waits for a predict to leave.
    fn new(on_report: Option<OnReport>, filter: Option<F>) -> Self {
        Self {
            on_report,
            horizon: filter.map(|filter| (filter, None)),
        }
    }

    /// Starts again from a predict that has left the history, taken when a measurement needs it.
    fn start(&mut self, before: F, input: I) {
        self.horizon = Some((before, Some(input)));
    }

    /// Passes on the report of the next final measurement.
    fn pass_on<M, Time>(&mut self, models: &M, measurement: &M::Measurement, time: Time)
    where
        M: Models<F, Input = I>,
        OnReport: FnMut(M::Report, Time),
    {
        let (Some(on_report), Some((filter, input))) = (&mut self.on_report, &mut self.horizon) else {
            return;
        };
        // These steps succeeded on this same filter before; `Models` is deterministic.
        if let Some(input) = input.take() {
            let _ = models.predict(filter, &input);
        }
        if let Ok(report) = models.update(filter, measurement) {
            on_report(report, time);
        }
    }
}

/// Applies one stored step to a filter.
fn apply<F, M: Models<F>>(
    models: &M,
    filter: &mut F,
    step: &Step<F, M::Input, M::Measurement>,
) -> Result<(), FilterError> {
    match step {
        Step::Predict { input, .. } => models.predict(filter, input),
        Step::Update(measurement) => models.update(filter, measurement).map(|_| ()),
    }
}

/// The index of the measurement in a batch that comes after the one at `previous`, or first for
/// `None`: in order of time, and in the order given among equal times, as
/// [`Rollback::update`] would store them one at a time. `None` after the last.
fn next_in_time_order<Z, Time: PartialOrd>(batch: &[(Z, Time)], previous: Option<usize>) -> Option<usize> {
    let previous = match previous {
        Some(index) => Some((index, &batch.get(index)?.1)),
        None => None,
    };
    let mut next: Option<(usize, &Time)> = None;
    for (index, (_, time)) in batch.iter().enumerate() {
        let comes_after = previous.is_none_or(|(previous, previous_time)| match time.partial_cmp(previous_time) {
            Some(Ordering::Greater) => true,
            Some(Ordering::Equal) => index > previous,
            _ => false,
        });
        if comes_after && next.is_none_or(|(_, next_time)| time.partial_cmp(next_time) == Some(Ordering::Less)) {
            next = Some((index, time));
        }
    }
    next.map(|(index, _)| index)
}

/// A fixed-capacity ring buffer: `N` slots, oldest first, no allocation.
#[derive(Clone, Debug, Eq)]
struct Ring<E, const N: usize> {
    slots: [Option<E>; N],
    start: usize,
    len: usize,
}

/// Equal when they hold the same entries in the same order, whichever slots those are in.
impl<E: PartialEq, const N: usize> PartialEq for Ring<E, N> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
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

impl<F, M, Time, const N: usize, S> Clone for Rollback<F, M, Time, N, S>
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
            steps: PhantomData,
        }
    }
}

impl<F, M, Time, const N: usize, S> core::fmt::Debug for Rollback<F, M, Time, N, S>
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
            .field("steps", &self.steps)
            .finish()
    }
}

/// Equal when the filters, the models, the times and the stored steps are. How the measurements
/// arrived does not matter, except that those with one stamp are stored, and replayed, in order of
/// arrival. A predict that was split is two steps, and equal to two predicts.
impl<F, M, Time, const N: usize, S> PartialEq for Rollback<F, M, Time, N, S>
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

impl<F, M, Time, const N: usize, S> Filter for Rollback<F, M, Time, N, S>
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

impl<F, M, Time, const N: usize, S> Estimate for Rollback<F, M, Time, N, S>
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
/// use estimate::gaussian::{GaussianReport, Kf};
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
///     type Report = GaussianReport<f64, U1>;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, acceleration: &f64) -> Result<(), FilterError> {
///         filter.predict(&self.motion, &Vector1::new(*acceleration))
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
///         filter.update(&self.position, &Vector1::new(*position))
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
    /// $f(\hat x, u)$. It need not be checked here: [`DelayedHorizon::step`] refuses a state with a
    /// NaN or $\pm\infty$.
    ///
    /// # Errors
    ///
    /// Any [`FilterError`], for example for an input the model does not accept.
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
    /// #     type Report = ();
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
/// A measurement that a [`Gate`](crate::gate::Gate) turned away was handled, so it counts as fused.
/// Its [`Models::Report`] says what the gate did, and [`DelayedHorizon::step_with`] passes that on.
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
#[non_exhaustive]
pub struct StepReport {
    /// Whether the delayed filter advanced (it waits until `D` inputs are buffered).
    pub advanced: bool,
    /// Buffered measurements fused into the delayed filter.
    pub fused: usize,
    /// Buffered measurements whose [`Models::update`] failed; they are dropped, with no report.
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
#[derive(Clone, Debug)]
struct Buffered<Time, Z> {
    arrival: u64,
    time: Time,
    measurement: Z,
}

/// The buffered measurements stamped `time`, in the order the delayed filter will fuse them: the
/// order they arrived in.
fn waiting_at<'a, Time: PartialEq, Z>(
    buffer: &'a [Option<Buffered<Time, Z>>],
    time: &'a Time,
) -> impl Iterator<Item = &'a Z> {
    let next = move |previous: Option<u64>| {
        buffer
            .iter()
            .flatten()
            .filter(|buffered| buffered.time == *time && previous.is_none_or(|previous| buffered.arrival > previous))
            .min_by_key(|buffered| buffered.arrival)
    };
    core::iter::successors(next(None), move |previous| next(Some(previous.arrival)))
        .map(|buffered| &buffered.measurement)
}

/// The first time strictly between two others that a buffered measurement carries.
fn next_between<Time: PartialOrd + Copy, Z>(
    buffer: &[Option<Buffered<Time, Z>>],
    from: Time,
    to: Time,
) -> Option<Time> {
    buffer
        .iter()
        .flatten()
        .map(|buffered| buffered.time)
        .filter(|time| between(&from, time, &to))
        .reduce(|first, time| if time < first { time } else { first })
}

/// Predicts a filter from one time to another, stopping where the buffered measurements between them
/// are due. Returns how many of those it fused and how many failed, and passes on the reports.
///
/// The filter is left halfway if a part of the predict fails.
fn predict_in_parts<F, M, Time, S, OnReport>(
    models: &M,
    filter: &mut F,
    input: &M::Input,
    (from, to): (Time, Time),
    buffer: &[Option<Buffered<Time, M::Measurement>>],
    mut on_report: Option<&mut OnReport>,
) -> Result<(usize, usize), FilterError>
where
    M: Models<F>,
    Time: PartialOrd + Copy,
    S: Steps<F, M, Time>,
    OnReport: FnMut(M::Report, Time),
{
    let (mut fused, mut rejected) = (0_usize, 0_usize);
    // The time the filter has reached, and what is left of the input there.
    let (mut reached, mut rest) = (from, None);
    let mut due = next_between(buffer, from, to);
    while let Some(time) = due {
        // `measure` checked that the input can be split, but it can have been replaced since.
        let parts = S::split(models, rest.as_ref().unwrap_or(input), reached, time, to);
        let splits = parts.is_some();
        if let Some((first, second)) = parts {
            models.predict(filter, &first)?;
            (reached, rest) = (time, Some(second));
        }
        for measurement in waiting_at(buffer, &time) {
            if splits && let Ok(report) = models.update(filter, measurement) {
                fused = fused.saturating_add(1);
                if let Some(on_report) = &mut on_report {
                    on_report(report, time);
                }
            } else {
                rejected = rejected.saturating_add(1);
            }
        }
        due = next_between(buffer, time, to);
    }
    models.predict(filter, rest.as_ref().unwrap_or(input))?;
    Ok((fused, rejected))
}

/// Whether two buffers will be fused alike: the same measurements at each time, in the same order.
/// The slots they are in and the order in which different times arrived make no difference to the
/// filter.
fn fused_alike<Time: PartialEq, Z: PartialEq>(
    first: &[Option<Buffered<Time, Z>>],
    second: &[Option<Buffered<Time, Z>>],
) -> bool {
    // With equal counts, `second` cannot hold a time that `first` does not.
    first.iter().flatten().count() == second.iter().flatten().count()
        && first
            .iter()
            .flatten()
            .all(|buffered| waiting_at(first, &buffered.time).eq(waiting_at(second, &buffered.time)))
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
///   stamped at the delayed filter's current time is fused at once. A buffered measurement whose
///   update fails is dropped and counted in the [`StepReport`].
/// - **Reports.** Each measurement is fused once, and [`step_with`](Self::step_with) and
///   [`measure_with`](Self::measure_with) pass on its report then. One still waiting at the end of a
///   run has not been fused; keep stepping to have it.
/// - **Split steps.** [`with_split_steps`](Self::with_split_steps) also takes a measurement stamped
///   between two steps, if the model has [`SplitInput`]. It waits like the others, and the delayed
///   filter splits its predict there when it comes to it. `D` still counts whole steps, and the output
///   predictor takes whole steps.
/// - **Corrections.** $e$ is measured afresh each time the delayed filter changes. When it cannot
///   be applied, because the filter has no finite estimate or the output would overflow, the
///   output runs on by itself, and the next correction starts from the whole error.
/// - **Errors.** On `Err` from [`step`](Self::step) or [`measure`](Self::measure), the estimator
///   is unchanged, waiting inputs included. So an input that the output predictor takes and the
///   delayed filter refuses `D` steps later fails every `step` from then on, until it is repaired
///   through [`oldest_input_mut`](Self::oldest_input_mut).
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
/// use estimate::gaussian::{GaussianReport, Kf};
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
///     type Report = GaussianReport<f64, U1>;
///     fn predict(&self, filter: &mut Kf<Vector2<f64>>, _input: &()) -> Result<(), FilterError> {
///         filter.predict(&self.motion, &Vector1::zeros())
///     }
///     fn update(&self, filter: &mut Kf<Vector2<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
///         filter.update(&self.position, &Vector1::new(*position))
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
pub struct DelayedHorizon<F, M, Time, const D: usize, const K: usize, S = WholeSteps>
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
    steps: PhantomData<S>,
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
    /// Whatever the filter's [`Estimate::estimate`] returns, and [`FilterError::NonFinite`] if the
    /// estimate has a NaN or $\pm\infty$.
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
    /// #     type Report = ();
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
        let output = finite(filter.estimate()?)?;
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
            steps: PhantomData,
        })
    }

    /// The same estimator, but one that takes measurements stamped between two steps.
    ///
    /// When the delayed filter comes to such a measurement, it takes its predict in parts, with the
    /// model's [`SplitInput`], which says what the model has to guarantee. The filter is copied for
    /// that step, since a later part may fail; and with [`step_with`](Self::step_with) the step runs
    /// twice, so that nothing is reported if it does.
    ///
    /// # Returns
    ///
    /// The estimator, with the same filter and buffers.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::{Predict, Update};
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate, SplitInput};
    /// # use estimate::gaussian::{GaussianReport, Kf};
    /// # use estimate::model::{LinearMeasurement, LinearProcess};
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// /// A random walk: the input is a number of ticks, and the variance grows by 0.1 in each.
    /// struct Walk;
    /// # impl Models<Kf<Vector1<f64>>> for Walk {
    /// #     type Input = u32;
    /// #     type Measurement = f64;
    /// #     type Report = GaussianReport<f64, U1>;
    /// #     fn predict(&self, filter: &mut Kf<Vector1<f64>>, ticks: &u32) -> Result<(), FilterError> {
    /// #         let walk = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.1 * f64::from(*ticks)))?;
    /// #         filter.predict(&walk, &Vector1::zeros())
    /// #     }
    /// #     fn update(&self, filter: &mut Kf<Vector1<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
    /// #         filter.update(&LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?, &Vector1::new(*position))
    /// #     }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Walk {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &u32) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// impl SplitInput<Kf<Vector1<f64>>, u32> for Walk {
    ///     fn split(&self, _ticks: &u32, from: u32, at: u32, to: u32) -> Option<(u32, u32)> {
    ///         Some((at.checked_sub(from)?, to.checked_sub(at)?))
    ///     }
    /// }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, u32, 1, 4>::new(start, Walk, 0)?.with_split_steps();
    /// estimator.step(10, 10)?;
    /// estimator.measure(1.0, 3)?;
    /// let report = estimator.step(10, 20)?; // the delayed filter goes to 3, fuses it, and goes on to 10
    /// assert_eq!((report.fused, estimator.delayed_time()), (1, 10));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_split_steps(self) -> DelayedHorizon<F, M, Time, D, K, SplitSteps>
    where
        F: Clone,
        M: SplitInput<F, Time>,
    {
        DelayedHorizon {
            filter: self.filter,
            models: self.models,
            time: self.time,
            delayed_time: self.delayed_time,
            output: self.output,
            delayed_output: self.delayed_output,
            correction_gain: self.correction_gain,
            inputs: self.inputs,
            measurements: self.measurements,
            arrivals: self.arrivals,
            steps: PhantomData,
        }
    }
}

impl<F, M, Time, const D: usize, const K: usize, S> DelayedHorizon<F, M, Time, D, K, S>
where
    F: Estimate,
    F::State: Manifold,
    M: PropagateEstimate<F>,
    Time: PartialOrd + Copy,
    S: Steps<F, M, Time>,
    DefaultAllocator: Allocator<<F::State as Manifold>::Dim>,
{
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
    /// #     type Report = ();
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
    /// or dropped because their update failed.
    ///
    /// # Errors
    ///
    /// [`FilterError::UnalignedTime`] if `time` is before the present (or unordered),
    /// [`FilterError::NonFinite`] if the propagated output has a NaN or $\pm\infty$, and whatever
    /// the output propagation or the delayed filter's predict returns. The estimator is then
    /// unchanged. A measurement whose update fails is not an error here, but dropped and counted.
    ///
    /// The delayed filter predicts with the oldest waiting input, not with `input`, so its error
    /// comes back at every step until that input is repaired: see
    /// [`oldest_input_mut`](Self::oldest_input_mut).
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
    /// #     type Report = ();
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
        self.step_reporting(input, time, None::<fn(M::Report, Time)>)
    }

    /// [`step`](Self::step), passing on the report of each measurement it fuses.
    ///
    /// # Arguments
    ///
    /// * `input` - The newest input $u$.
    /// * `time` - The present time it reaches, at or after [`time`](Self::time).
    /// * `on_report` - Called with each report and its measurement's time, in order of time, and of
    ///   arrival among equal times.
    ///
    /// # Returns
    ///
    /// A [`StepReport`], as for [`step`](Self::step).
    ///
    /// # Errors
    ///
    /// As for [`step`](Self::step). Nothing is reported then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Update;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::{GaussianReport, Kf};
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// /// A position that does not move, and a sensor for it.
    /// struct Still(LinearMeasurement<f64, U1, U1>);
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = f64;
    /// #     type Report = GaussianReport<f64, U1>;
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, filter: &mut Kf<Vector1<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
    /// #         filter.update(&self.0, &Vector1::new(*position))
    /// #     }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let sensor = Still(LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(3.0))?);
    /// let mut estimator = DelayedHorizon::<_, _, u32, 1, 4>::new(start, sensor, 0)?;
    /// estimator.step((), 1)?;
    /// estimator.measure(2.0, 1)?; // waits for the delayed filter
    ///
    /// let mut reports = Vec::new();
    /// estimator.step_with((), 2, |report, time| reports.push((time, report.nis())))?;
    /// assert_eq!(reports, [(1, 1.0)]); // 2² / (1 + 3)
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn step_with(
        &mut self,
        input: M::Input,
        time: Time,
        on_report: impl FnMut(M::Report, Time),
    ) -> Result<StepReport, FilterError> {
        self.step_reporting(input, time, Some(on_report))
    }

    /// [`step_with`](Self::step_with), or [`step`](Self::step) for `None`.
    fn step_reporting<OnReport>(
        &mut self,
        input: M::Input,
        time: Time,
        mut on_report: Option<OnReport>,
    ) -> Result<StepReport, FilterError>
    where
        OnReport: FnMut(M::Report, Time),
    {
        if !matches!(time.partial_cmp(&self.time), Some(Ordering::Greater | Ordering::Equal)) {
            return Err(FilterError::UnalignedTime);
        }
        let output = finite(self.models.propagate(&self.output, &input)?)?;
        let pending = Pending {
            time,
            input,
            output: output.clone(),
        };
        // The step the delayed filter takes now, if any: the oldest buffered one (or this one
        // when D = 0).
        let (mut fused, mut rejected) = (0, 0);
        let due = if self.inputs.is_full() {
            let oldest = self.inputs.get(0).unwrap_or(&pending);
            let span = (self.delayed_time, oldest.time);
            if next_between(&self.measurements, span.0, span.1).is_some()
                && let Some(mut trial) = S::copy(&self.filter)
            {
                // A later part can fail after an earlier one has worked, so try them on a copy.
                (fused, rejected) = predict_in_parts::<F, M, Time, S, OnReport>(
                    &self.models,
                    &mut trial,
                    &oldest.input,
                    span,
                    &self.measurements,
                    None,
                )?;
                if on_report.is_some() {
                    // Every part works, so what it reports now stands. `Models` is deterministic.
                    let _ = predict_in_parts::<F, M, Time, S, OnReport>(
                        &self.models,
                        &mut self.filter,
                        &oldest.input,
                        span,
                        &self.measurements,
                        on_report.as_mut(),
                    );
                } else {
                    self.filter = trial;
                }
                for cell in &mut self.measurements {
                    if cell.as_ref().is_some_and(|buffered| buffered.time < oldest.time) {
                        *cell = None;
                    }
                }
            } else {
                self.models.predict(&mut self.filter, &oldest.input)?;
            }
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
        let (fused_at_end, rejected_at_end) = self.fuse_due(&mut on_report);
        self.correct();
        Ok(StepReport {
            advanced: true,
            fused: fused.saturating_add(fused_at_end),
            rejected: rejected.saturating_add(rejected_at_end),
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
    ///   buffered step; [with split steps](Self::with_split_steps), any time since the delayed one.
    ///
    /// # Returns
    ///
    /// `Ok(())` once it is fused or buffered.
    ///
    /// # Errors
    ///
    /// [`FilterError::OutsideHorizon`] if `time` is before the delayed filter's (more than `D`
    /// steps late), [`FilterError::UnalignedTime`] if it is after the present, or between step times
    /// and the input there cannot be split, [`FilterError::BufferFull`] when all `K` measurement slots
    /// are taken, and whatever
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
    /// #     type Report = ();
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
        self.measure_with(measurement, time, |_, _| ())
    }

    /// [`measure`](Self::measure), passing on the report if the measurement is fused at once.
    ///
    /// It is when stamped at the [`delayed_time`](Self::delayed_time). Otherwise it waits, and
    /// [`step_with`](Self::step_with) passes the report on.
    ///
    /// # Arguments
    ///
    /// * `measurement` - The measurement.
    /// * `time` - When it was taken, as for [`measure`](Self::measure).
    /// * `on_report` - Called with the report and `time`, if the measurement is fused now.
    ///
    /// # Returns
    ///
    /// `Ok(())` once it is fused or buffered.
    ///
    /// # Errors
    ///
    /// As for [`measure`](Self::measure). Nothing is reported then.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Update;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::{GaussianReport, Kf};
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// /// A position that does not move, and a sensor for it.
    /// struct Still(LinearMeasurement<f64, U1, U1>);
    /// # impl Models<Kf<Vector1<f64>>> for Still {
    /// #     type Input = ();
    /// #     type Measurement = f64;
    /// #     type Report = GaussianReport<f64, U1>;
    /// #     fn predict(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// #     fn update(&self, filter: &mut Kf<Vector1<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
    /// #         filter.update(&self.0, &Vector1::new(*position))
    /// #     }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Still {
    /// #     fn propagate(&self, state: &Vector1<f64>, _: &()) -> Result<Vector1<f64>, FilterError> { Ok(*state) }
    /// # }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let sensor = Still(LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(3.0))?);
    /// let mut estimator = DelayedHorizon::<_, _, u32, 1, 4>::new(start, sensor, 0)?;
    /// estimator.step((), 1)?;
    ///
    /// let mut reports = Vec::new();
    /// estimator.measure_with(2.0, 0, |report, time| reports.push((time, report.nis())))?;
    /// estimator.measure_with(2.0, 1, |report, time| reports.push((time, report.nis())))?; // waits
    /// assert_eq!(reports, [(0, 1.0)]); // 2² / (1 + 3)
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn measure_with(
        &mut self,
        measurement: M::Measurement,
        time: Time,
        mut on_report: impl FnMut(M::Report, Time),
    ) -> Result<(), FilterError> {
        match time.partial_cmp(&self.delayed_time) {
            Some(Ordering::Less) => return Err(FilterError::OutsideHorizon),
            Some(Ordering::Equal) => {
                let report = self.models.update(&mut self.filter, &measurement)?;
                self.correct();
                on_report(report, time);
                return Ok(());
            }
            Some(Ordering::Greater) => {}
            None => return Err(FilterError::UnalignedTime),
        }
        let mut from = self.delayed_time;
        let reachable = self.inputs.iter().any(|Pending { time: to, input, .. }| {
            let reachable = time.partial_cmp(to) == Some(Ordering::Equal)
                || between(&from, &time, to) && S::split(&self.models, input, from, time, *to).is_some();
            from = *to;
            reachable
        });
        if !reachable {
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

    /// The oldest waiting input, the one the delayed filter takes next, to inspect or repair.
    ///
    /// The output predictor may take an input that the delayed filter refuses `D` steps later: it
    /// never sees the input's noise, for example, and its state is not the filter's.
    /// [`step`](Self::step) then returns the filter's error and changes nothing, so the input
    /// stays first in line and every later `step` fails too. The error is about this input, not
    /// the new one, when [`propagate`](PropagateEstimate::propagate) gives a finite state for the
    /// new one.
    ///
    /// Repair the input here, or replace it, and step again. The delayed filter predicts with the
    /// new value. If that cannot be split where a waiting measurement needs it, the measurement is
    /// dropped and counted as rejected. The output keeps the movement it made with the old one until the next
    /// correction pulls it to the filter. If the filter refuses every input, the fault is in the
    /// filter: start again with [`new`](Self::new).
    ///
    /// # Returns
    ///
    /// The input, or `None` when none is waiting: before the first step, and always for $D = 0$,
    /// where the filter takes each input as it comes.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Predict;
    /// # use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate};
    /// # use estimate::gaussian::Kf;
    /// # use estimate::model::LinearProcess;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// /// A random walk whose input is a drift and that step's variance.
    /// struct Walk;
    /// # impl Models<Kf<Vector1<f64>>> for Walk {
    /// #     type Input = (f64, f64);
    /// #     type Measurement = ();
    /// #     type Report = ();
    /// #     fn predict(&self, filter: &mut Kf<Vector1<f64>>, (drift, variance): &(f64, f64)) -> Result<(), FilterError> {
    /// #         let walk = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(1.0), Matrix1::new(*variance))?;
    /// #         filter.predict(&walk, &Vector1::new(*drift))
    /// #     }
    /// #     fn update(&self, _: &mut Kf<Vector1<f64>>, _: &()) -> Result<(), FilterError> { Ok(()) }
    /// # }
    /// # impl PropagateEstimate<Kf<Vector1<f64>>> for Walk {
    /// #     fn propagate(&self, state: &Vector1<f64>, (drift, _): &(f64, f64)) -> Result<Vector1<f64>, FilterError> { Ok(state.add_scalar(*drift)) }
    /// # }
    /// let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let mut estimator = DelayedHorizon::<_, _, u32, 1, 4>::new(start, Walk, 0)?;
    /// estimator.step((1.0, f64::NAN), 1)?; // the output predictor reads only the drift
    /// assert_eq!(estimator.step((1.0, 0.1), 2), Err(FilterError::NonFinite));
    ///
    /// if let Some((_, variance)) = estimator.oldest_input_mut() {
    ///     *variance = 0.1;
    /// }
    /// assert!(estimator.step((1.0, 0.1), 2)?.advanced);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn oldest_input_mut(&mut self) -> Option<&mut M::Input> {
        self.inputs.get_mut(0).map(|pending| &mut pending.input)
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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
    /// #     type Report = ();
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

    /// Fuses every buffered measurement stamped at the delayed time, in arrival order, and passes on
    /// the reports. Returns how many it fused and how many failed.
    fn fuse_due<OnReport>(&mut self, on_report: &mut Option<OnReport>) -> (usize, usize)
    where
        OnReport: FnMut(M::Report, Time),
    {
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
                && let Ok(report) = self.models.update(&mut self.filter, &buffered.measurement)
            {
                if let Some(on_report) = on_report {
                    on_report(report, delayed_time);
                }
                fused = fused.saturating_add(1);
            } else {
                rejected = rejected.saturating_add(1);
            }
        }
        (fused, rejected)
    }

    /// Pulls the output predictor toward the delayed estimate: every stored output state moves by
    /// $\tau (\hat x_{\text{delayed}} \boxminus \hat x_{\text{out}}(t - d))$. If the filter has no finite
    /// estimate or the output would overflow, none of them moves, so the next correction sees the
    /// whole error.
    fn correct(&mut self) {
        let Ok(delayed) = self.filter.estimate() else {
            return;
        };
        let correction = delayed.boxminus(&self.delayed_output) * self.correction_gain.clone();
        if !correction.iter().all(ComplexField::is_finite) {
            return;
        }
        // Every later step starts from the output. A waiting state that overflows matters less: it
        // only costs the correction at its own step.
        let Ok(output) = finite(self.output.boxplus(&correction)) else {
            return;
        };
        self.output = output;
        self.delayed_output = self.delayed_output.boxplus(&correction);
        for index in 0..self.inputs.len() {
            if let Some(pending) = self.inputs.get_mut(index) {
                pending.output = pending.output.boxplus(&correction);
            }
        }
    }
}

/// Passes a state through if it is finite, checked through $x \boxminus x$ so it works on any
/// manifold: a NaN or $\pm\infty$ anywhere in $x$ makes it NaN.
fn finite<X: Manifold>(state: X) -> Result<X, FilterError>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    if state.boxminus(&state).iter().all(ComplexField::is_finite) {
        Ok(state)
    } else {
        Err(FilterError::NonFinite)
    }
}

impl<F, M, Time, const D: usize, const K: usize, S> Clone for DelayedHorizon<F, M, Time, D, K, S>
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
            steps: PhantomData,
        }
    }
}

impl<F, M, Time, const D: usize, const K: usize, S> core::fmt::Debug for DelayedHorizon<F, M, Time, D, K, S>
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
            .field("steps", &self.steps)
            .finish()
    }
}

/// Equal when the filters, the models, the times, the outputs and what is waiting are. Waiting
/// measurements are compared as the delayed filter will fuse them: in order of time, and in order
/// of arrival among those with one stamp.
impl<F, M, Time, const D: usize, const K: usize, S> PartialEq for DelayedHorizon<F, M, Time, D, K, S>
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
            && fused_alike(&self.measurements, &other.measurements)
    }
}

impl<F, M, Time, const D: usize, const K: usize, S> Filter for DelayedHorizon<F, M, Time, D, K, S>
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

impl<F, M, Time, const D: usize, const K: usize, S> Estimate for DelayedHorizon<F, M, Time, D, K, S>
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

    use super::{Models, Rollback, SplitInput, SplitSteps};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, Predict, Update};
    use crate::gate::{Gate, GateOutcome, GateRecovery};
    use crate::gaussian::{Ekf, GaussianReport, Kf};
    use crate::health::NisMonitor;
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

    /// A reading and the report of its update, so that a test can tell which reading was reported.
    type Reported = (Reading, GaussianReport<f64, nalgebra::U1>);

    /// The KF and the EKF are one type, so these models drive both.
    macro_rules! tracking_models {
        ($filter:ty) => {
            impl Models<$filter> for Tracking {
                type Input = f64;
                type Measurement = Reading;
                type Report = Reported;
                fn predict(&self, filter: &mut $filter, acceleration: &f64) -> Result<(), FilterError> {
                    filter.predict(&self.motion, &Vector1::new(*acceleration))
                }
                fn update(&self, filter: &mut $filter, reading: &Reading) -> Result<Reported, FilterError> {
                    let report = match *reading {
                        Reading::Position(z) => filter.update(&self.position, &Vector1::new(z)),
                        Reading::Range(z) => filter.update(&Beacon, &Vector1::new(z)),
                        Reading::Gated { position, limit } => {
                            if (position - filter.belief().mean().x).abs() > limit {
                                Err(FilterError::Gated)
                            } else {
                                filter.update(&self.position, &Vector1::new(position))
                            }
                        }
                    };
                    Ok((reading.clone(), report?))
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

    /// A filter, its gate and its monitor in one value, so that a replay restores them together.
    #[derive(Clone, Debug, PartialEq)]
    struct GatedTracker {
        filter: Kf<Vector2<f64>>,
        gate: Gate<f64, nalgebra::U1>,
        monitor: NisMonitor<f64, nalgebra::U1, 3>,
        rejected: u32,
    }

    impl GatedTracker {
        fn new(recovery: GateRecovery<f64>) -> Self {
            let (mean, covariance) = prior();
            Self {
                filter: Kf::new(mean, covariance).unwrap(),
                gate: Gate::new(0.99, recovery).unwrap(),
                monitor: NisMonitor::new(0.99).unwrap(),
                rejected: 0,
            }
        }
    }

    impl Filter for GatedTracker {
        type State = Vector2<f64>;
        type Belief = crate::gaussian::Gaussian<Vector2<f64>, Dense<f64, nalgebra::U2>>;
        fn belief(&self) -> &Self::Belief {
            self.filter.belief()
        }
    }

    impl Estimate for GatedTracker {
        fn estimate(&self) -> Result<Vector2<f64>, FilterError> {
            self.filter.estimate()
        }
    }

    impl Models<GatedTracker> for Tracking {
        type Input = f64;
        type Measurement = f64;
        type Report = GateOutcome<GaussianReport<f64, nalgebra::U1>>;
        fn predict(&self, tracker: &mut GatedTracker, acceleration: &f64) -> Result<(), FilterError> {
            tracker.filter.predict(&self.motion, &Vector1::new(*acceleration))
        }
        /// A rejection is `Ok`: the measurement was handled, and a replay carries on.
        fn update(&self, tracker: &mut GatedTracker, position: &f64) -> Result<Self::Report, FilterError> {
            let outcome = tracker
                .gate
                .update(&mut tracker.filter, &self.position, &Vector1::new(*position))?;
            tracker.monitor.update(outcome.report());
            if !outcome.is_applied() {
                tracker.rejected = tracker.rejected.saturating_add(1);
            }
            Ok(outcome)
        }
    }

    impl PropagateEstimate<GatedTracker> for Tracking {
        fn propagate(&self, state: &Vector2<f64>, acceleration: &f64) -> Result<Vector2<f64>, FilterError> {
            Ok(self.motion.transition(state, &Vector1::new(*acceleration)))
        }
    }

    fn recoveries() -> [GateRecovery<f64>; 4] {
        let none = GateRecovery::none();
        let inflating = none.with_inflation(1.5).unwrap();
        [
            none,
            inflating,
            none.with_forced_update(3).unwrap(),
            inflating.with_forced_update(3).unwrap(),
        ]
    }

    /// A late fix makes a stored fix, accepted when it came, fail its gate on replay. The late
    /// fix is still fused, and the result is the in-order one: the belief and the gate's count.
    #[test]
    fn a_gate_that_rejects_during_replay_does_not_lose_the_late_measurement() {
        for recovery in recoveries() {
            let start = GatedTracker::new(recovery);
            let mut late = Rollback::<_, _, u32, 16>::new(start.clone(), Tracking::new(), 0);
            let mut on_time = Rollback::<_, _, u32, 16>::new(start, Tracking::new(), 0);
            let fixes = [(1, -1.2), (2, 4.2), (3, 4.4), (4, 4.6)];
            for (time, fix) in fixes {
                late.predict(0.0, time).unwrap();
                on_time.predict(0.0, time).unwrap();
                on_time.update(fix, time).unwrap();
                if time > 1 {
                    late.update(fix, time).unwrap();
                }
            }
            assert_eq!(late.filter().rejected, 0);
            late.update(-1.2, 1).unwrap();
            assert!(late.filter().rejected > 0, "the stored fix passed on replay");
            assert_eq!(late.filter(), on_time.filter());

            // The replayed count carries on: the next fix, on time in both, gets the same answer.
            for rollback in [&mut late, &mut on_time] {
                rollback.predict(0.0, 5).unwrap();
                rollback.update(4.8, 5).unwrap();
            }
            assert_eq!(late.filter(), on_time.filter());

            // Each fix's outcome is the one of the replay, a rejection of a fix accepted at first
            // among them, and a monitor outside the filter sees what the replayed one does.
            let mut monitor = NisMonitor::<f64, nalgebra::U1, 3>::new(0.99).unwrap();
            let mut outcomes = std::vec::Vec::new();
            late.flush(|outcome, time| {
                monitor.update(outcome.report());
                outcomes.push((time, outcome));
            });
            assert_eq!(
                outcomes.iter().map(|&(time, _)| time).collect::<std::vec::Vec<_>>(),
                [1, 2, 3, 4, 5]
            );
            let rejected = outcomes.iter().filter(|(_, outcome)| !outcome.is_applied()).count();
            assert_eq!(u32::try_from(rejected).unwrap(), late.filter().rejected);
            assert_eq!(monitor, late.filter().monitor);
        }
    }

    /// The same around a delayed horizon, whose filter sees every measurement in order.
    #[test]
    fn a_gate_works_inside_a_delayed_horizon() {
        let fix = |time: u32| f64::from(time) + if time.is_multiple_of(4) { 30.0 } else { 0.1 };
        for recovery in recoveries() {
            let models = Tracking::new();
            let mut plain = GatedTracker::new(recovery);
            let mut delayed = DelayedHorizon::<_, _, u32, 2, 4>::new(plain.clone(), Tracking::new(), 0).unwrap();
            let (mut outcomes, mut fused) = (std::vec::Vec::new(), 0_usize);
            for time in 1..=STEPS {
                let report = delayed
                    .step_with(acceleration(time), time, |outcome, stamp| {
                        outcomes.push((stamp, outcome));
                    })
                    .unwrap();
                // A gated measurement has been handled, so it counts as fused; its report says more.
                assert_eq!(report.rejected, 0);
                fused = fused.saturating_add(report.fused);
                delayed.measure(fix(time), time).unwrap();
            }
            let mut expected = std::vec::Vec::new();
            for time in 1..=delayed.delayed_time() {
                Models::predict(&models, &mut plain, &acceleration(time)).unwrap();
                expected.push((time, Models::update(&models, &mut plain, &fix(time)).unwrap()));
            }
            assert!(plain.rejected > 0);
            assert_eq!(delayed.filter(), &plain);
            assert_eq!(outcomes, expected);
            assert_eq!(fused, outcomes.len());
        }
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

    // ---- Rollback batches ----

    type Tracker<const N: usize> = Rollback<Kf<Vector2<f64>>, Tracking, u32, N>;

    /// Runs `STEPS` predicts with a position fix every step and a range every other step (two
    /// readings at one time), each `delay(time)` steps late. Each step's arrivals go to one
    /// wrapper as a batch, in the order `deliver` puts them, and to the other through `update`,
    /// in the order `one_at_a_time` puts them. Returns both wrappers.
    fn batch_and_one_at_a_time<const N: usize>(
        delay: impl Fn(u32) -> u32,
        deliver: impl Fn(u32, &mut [(Reading, u32)]),
        one_at_a_time: impl Fn(&mut [(Reading, u32)]),
    ) -> (Tracker<N>, Tracker<N>) {
        let (mean, covariance) = prior();
        let mut batch = Tracker::<N>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
        let mut single = batch.clone();
        let mut pending: std::vec::Vec<(u32, Reading, u32)> = std::vec::Vec::new();
        for time in 1..=STEPS.saturating_add(6) {
            batch.predict(acceleration(time), time).unwrap();
            single.predict(acceleration(time), time).unwrap();
            if time <= STEPS {
                for reading in readings(time, true) {
                    pending.push((time.saturating_add(delay(time)), reading, time));
                }
            }
            let mut arriving: std::vec::Vec<(Reading, u32)> = pending
                .iter()
                .filter(|(due, _, _)| *due <= time)
                .map(|(_, reading, stamp)| (reading.clone(), *stamp))
                .collect();
            pending.retain(|(due, _, _)| *due > time);
            deliver(time, &mut arriving);
            batch.update_batch(&arriving).unwrap();
            one_at_a_time(&mut arriving);
            for (reading, stamp) in arriving {
                single.update(reading, stamp).unwrap();
            }
        }
        assert_eq!(pending.len(), 0);
        (batch, single)
    }

    /// Scrambles a delivery: newest stamp first, the whole delivery reversed on odd steps, so two
    /// readings with one stamp come in both orders.
    fn scramble(time: u32, arriving: &mut [(Reading, u32)]) {
        arriving.sort_by_key(|&(_, stamp)| core::cmp::Reverse(stamp));
        if time % 2 == 1 {
            arriving.reverse();
        }
    }

    /// One at a time in the order of the batch: with room for every step, nothing falls off and
    /// the two wrappers are identical, snapshots and all, bit for bit.
    #[test]
    fn batch_matches_one_at_a_time_in_the_same_order() {
        for delay in [|_| 0, |time| time % 4, |time| (time * 7) % 5, |time| 6 - time % 7] {
            let (batch, single) = batch_and_one_at_a_time::<128>(delay, scramble, |_| {});
            assert!(!batch.is_empty());
            assert_eq!(batch, single);
        }
    }

    /// With a full history steps fall off as measurements go in. A batch matches one at a time in
    /// order of time (equal stamps in the order of the batch), the order it applies them in.
    #[test]
    fn batch_in_a_full_history_matches_one_at_a_time_in_order_of_time() {
        for delay in [|_| 0, |time| time % 3, |time| (time * 5) % 4] {
            let (batch, single) =
                batch_and_one_at_a_time::<12>(delay, scramble, |arriving| arriving.sort_by_key(|&(_, stamp)| stamp));
            assert_eq!(batch.len(), 12);
            assert_eq!(batch, single);
        }
    }

    /// Two late fixes, one at the horizon, into a full history. One at a time, newest first, the
    /// first pushes the horizon past the second; the batch checks both first and takes them.
    #[test]
    fn batch_takes_stamps_one_at_a_time_would_push_out_of_reach() {
        let (mean, covariance) = prior();
        let mut batch = Rollback::<_, _, u32, 2>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
        batch.predict(0.0, 1).unwrap();
        batch.predict(0.0, 2).unwrap();
        let mut in_order_of_time = batch.clone();
        let mut newest_first = batch.clone();

        let late = [(Reading::Position(2.1), 2), (Reading::Position(0.2), 0)];
        newest_first.update(late[0].0.clone(), 2).unwrap();
        assert_eq!(newest_first.horizon(), 1);
        assert_eq!(
            newest_first.update(late[1].0.clone(), 0),
            Err(FilterError::OutsideHorizon)
        );

        batch.update_batch(&late).unwrap();
        in_order_of_time.update(late[1].0.clone(), 0).unwrap();
        in_order_of_time.update(late[0].0.clone(), 2).unwrap();
        assert_eq!((batch.horizon(), batch.len()), (1, 2));
        assert_eq!(batch, in_order_of_time);
    }

    /// Every way a batch can fail leaves the wrapper as it was, and a batch's error for a time out
    /// of reach is `update`'s for the first such measurement in the batch.
    #[test]
    fn batch_errors_leave_everything_unchanged() {
        let mut rollback = short_history();
        rollback
            .update(
                Reading::Gated {
                    position: 5.5,
                    limit: 1.0,
                },
                5,
            )
            .unwrap();
        let before = rollback.clone();
        let fix = |time: u32| (Reading::Position(f64::from(time) * 1.1), time);

        // The gated fix went in at t = 5 and pushed the horizon to 3. Times: older than the
        // horizon, and after the current time (6).
        assert_eq!(rollback.update(fix(1).0, 1), Err(FilterError::OutsideHorizon));
        let cases = [
            ([fix(4), fix(1), fix(6)], FilterError::OutsideHorizon),
            ([fix(3), fix(7), fix(1)], FilterError::UnalignedTime),
            ([fix(1), fix(7), fix(3)], FilterError::OutsideHorizon),
        ];
        for (batch, error) in cases {
            assert_eq!(rollback.update_batch(&batch), Err(error));
            assert_eq!(rollback, before);
        }

        // A fix that moves the mean far enough fails the stored gated fix on replay.
        let moved = [fix(6), (Reading::Position(-20.0), 3)];
        assert_eq!(rollback.update_batch(&moved), Err(FilterError::Gated));
        assert_eq!(rollback, before);

        // A gated measurement in the batch fails: early, before the stored gated fix, or last, at
        // the current time.
        for time in [3, 4, 5, 6] {
            let gated = (
                Reading::Gated {
                    position: 50.0,
                    limit: 0.5,
                },
                time,
            );
            assert_eq!(rollback.update_batch(&[fix(3), gated]), Err(FilterError::Gated));
            assert_eq!(rollback, before);
        }

        // An empty batch changes nothing, and the wrapper still works.
        rollback.update_batch(&[]).unwrap();
        assert_eq!(rollback, before);
        rollback.update_batch(&[fix(6), fix(3)]).unwrap();
        assert_eq!(rollback.len(), 4);
        assert_eq!(rollback.horizon(), 4);
    }

    /// With no history only the current time is in reach, as for `update`.
    #[test]
    fn batch_with_zero_capacity_is_a_plain_filter() {
        let (mean, covariance) = prior();
        let mut batch = Rollback::<_, _, u32, 0>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
        batch.predict(0.0, 1).unwrap();
        let mut single = batch.clone();
        let readings = [(Reading::Position(1.0), 1), (Reading::Range(1.5), 1)];
        batch.update_batch(&readings).unwrap();
        for (reading, time) in readings {
            single.update(reading, time).unwrap();
        }
        assert_eq!(batch, single);
        assert!(batch.is_empty());
        batch.predict(0.0, 2).unwrap();
        assert_eq!(
            batch.update_batch(&[(Reading::Position(1.0), 1)]),
            Err(FilterError::OutsideHorizon)
        );
    }

    mod batch_properties {
        use proptest::prelude::*;

        use super::{Kf, Reading, Tracker, Tracking, prior};

        /// A late reading: a range (or a position), its value, and how many steps back it is
        /// stamped.
        type LateReading = (bool, f64, u32);

        /// A step: an acceleration, then the late readings that arrive.
        type Step = (f64, std::vec::Vec<LateReading>);

        /// Up to 30 random steps, with up to 5 readings each, up to 7 steps late.
        fn steps() -> impl Strategy<Value = std::vec::Vec<Step>> {
            prop::collection::vec(
                (
                    -0.5..0.5_f64,
                    prop::collection::vec((any::<bool>(), 0.0..20.0_f64, 0..8_u32), 0..6),
                ),
                1..30,
            )
        }

        /// Feeds the same steps to a batch wrapper and to one fed one at a time in order of time,
        /// stamping each reading no earlier than the horizon. Every integer time from the horizon
        /// on is a stored step, so every stamp is in reach.
        fn check<const N: usize>(steps: std::vec::Vec<Step>) -> Result<(), TestCaseError> {
            let (mean, covariance) = prior();
            let mut batch = Tracker::<N>::new(Kf::new(mean, covariance).unwrap(), Tracking::new(), 0);
            let mut single = batch.clone();
            for (time, (acceleration, late)) in (1..).zip(steps) {
                batch.predict(acceleration, time).unwrap();
                single.predict(acceleration, time).unwrap();
                let horizon = batch.horizon();
                let mut arriving: std::vec::Vec<(Reading, u32)> = late
                    .into_iter()
                    .map(|(range, value, back)| {
                        let reading = if range {
                            Reading::Range(value)
                        } else {
                            Reading::Position(value)
                        };
                        (reading, time.saturating_sub(back).max(horizon))
                    })
                    .collect();
                prop_assert_eq!(batch.update_batch(&arriving), Ok(()));
                arriving.sort_by_key(|&(_, stamp)| stamp);
                for (reading, stamp) in arriving {
                    prop_assert_eq!(single.update(reading, stamp), Ok(()));
                }
                prop_assert_eq!(&batch, &single);
            }
            Ok(())
        }

        proptest! {
            /// The batch and one at a time agree exactly, with and without steps falling off.
            #[test]
            fn batch_matches_one_at_a_time_in_order_of_time(steps in steps()) {
                check::<5>(steps.clone())?;
                check::<64>(steps)?;
            }
        }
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

    // ---- Non-finite values ----

    use std::fmt::Debug;

    use nalgebra::allocator::Allocator;
    use nalgebra::{DefaultAllocator, Vector3};

    use rand_pcg::Pcg64Mcg;

    use crate::filter::UpdateReport;
    use crate::manifold::{Manifold, Tangent};
    use crate::model::{LinearizeProcess, ProcessModel, StateMatrix};
    use crate::particle::{Particle, ParticleArray, ParticleFilter};
    use crate::test_models::{Attitude, Pose, Whole, covariance};

    /// A filter that is only its estimate, which may be missing: enough to run a wrapper on any
    /// manifold.
    #[derive(Clone, Debug, PartialEq)]
    struct Point<X>(Option<X>);

    impl<X> Filter for Point<X> {
        type State = X;
        type Belief = Option<X>;
        fn belief(&self) -> &Option<X> {
            &self.0
        }
    }

    impl<X: Clone> Estimate for Point<X> {
        fn estimate(&self) -> Result<X, FilterError> {
            self.0.clone().ok_or(FilterError::NotConverged)
        }
    }

    /// Moves a [`Point`] by each input and to each measurement, and checks nothing.
    #[derive(Clone, Debug, PartialEq)]
    struct Reckoning;

    impl<X: Manifold> Models<Point<X>> for Reckoning
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        type Input = Tangent<X>;
        type Measurement = Option<X>;
        type Report = ();
        fn predict(&self, point: &mut Point<X>, movement: &Tangent<X>) -> Result<(), FilterError> {
            point.0 = point.0.as_ref().map(|state| state.boxplus(movement));
            Ok(())
        }
        fn update(&self, point: &mut Point<X>, fix: &Option<X>) -> Result<(), FilterError> {
            point.0.clone_from(fix);
            Ok(())
        }
    }

    impl<X: Manifold> PropagateEstimate<Point<X>> for Reckoning
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        fn propagate(&self, state: &X, movement: &Tangent<X>) -> Result<X, FilterError> {
            Ok(state.boxplus(movement))
        }
    }

    /// A movement that makes the output non-finite is refused, before and after the buffer fills,
    /// and changes nothing; the good one that follows is taken.
    fn refuses_non_finite_movements<X>(start: X, movement: &Tangent<X>, bad: impl Fn(X::Scalar) -> Tangent<X>)
    where
        X: Manifold + Debug + PartialEq,
        DefaultAllocator: Allocator<X::Dim>,
    {
        let mut estimator = DelayedHorizon::<_, _, u32, 2, 4>::new(Point(Some(start)), Reckoning, 0).unwrap();
        for time in 1..=6 {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let before = estimator.clone();
                assert_eq!(
                    estimator.step(bad(nalgebra::convert(value)), time),
                    Err(FilterError::NonFinite)
                );
                assert_eq!(estimator, before);
            }
            assert_eq!(estimator.step(movement.clone(), time).unwrap().advanced, time > 2);
        }
        assert_eq!((estimator.delayed_time(), estimator.time()), (4, 6));
    }

    #[test]
    fn step_refuses_a_non_finite_output_on_any_manifold() {
        refuses_non_finite_movements(Vector1::new(1.0_f64), &Vector1::new(0.5), Vector1::new);
        refuses_non_finite_movements(Vector2::new(1.0_f32, 2.0), &Vector2::new(0.5, 0.0), |bad| {
            Vector2::new(0.0, bad)
        });
        refuses_non_finite_movements(Attitude::<f64>::identity(), &Vector3::new(0.1, 0.2, 0.3), |bad| {
            Vector3::new(0.0, bad, 0.0)
        });
        let pose = Pose {
            heading: crate::manifold::so2::So2::from_radians(0.3_f32),
            position: Vector2::new(1.0, 2.0),
        };
        refuses_non_finite_movements(pose.clone(), &Vector3::new(0.1, 0.2, 0.3), |bad| {
            Vector3::new(bad, 0.0, 0.0)
        });
        refuses_non_finite_movements(pose, &Vector3::new(0.1, 0.2, 0.3), |bad| Vector3::new(0.0, 0.0, bad));
    }

    /// The case of #131: one NaN input among good ones, around a Kalman filter.
    #[test]
    fn a_nan_input_does_not_reach_the_buffer_or_the_output() {
        let mut estimator = DelayedHorizon::<_, _, u32, 2, 4>::new(start_filter(), Tracking::new(), 0).unwrap();
        let mut expected = estimator.clone();
        assert_eq!(estimator.step(f64::NAN, 1), Err(FilterError::NonFinite));
        assert_eq!(estimator, expected);
        for time in 1..=STEPS {
            assert_eq!(
                estimator.step(acceleration(time), time),
                expected.step(acceleration(time), time)
            );
        }
        assert_eq!(estimator, expected);
        assert_eq!(estimator.delayed_time(), STEPS - 2);
    }

    /// A random walk whose input is a drift and the variance of that step. The output predictor
    /// reads only the drift, so it takes an input with a bad variance.
    #[derive(Clone, Debug, PartialEq)]
    struct NoisyDrift;

    impl ProcessModel<Vector1<f64>> for NoisyDrift {
        type Input = (f64, f64);
    }

    impl GaussianProcess<Vector1<f64>> for NoisyDrift {
        fn transition(&self, state: &Vector1<f64>, (drift, _): &(f64, f64)) -> Vector1<f64> {
            state.add_scalar(*drift)
        }
        fn process_noise(&self, _state: &Vector1<f64>, (_, variance): &(f64, f64)) -> StateMatrix<Vector1<f64>> {
            Matrix1::new(*variance)
        }
    }

    impl LinearizeProcess<Vector1<f64>> for NoisyDrift {}

    impl Models<Kf<Vector1<f64>>> for NoisyDrift {
        type Input = (f64, f64);
        type Measurement = f64;
        type Report = GaussianReport<f64, nalgebra::U1>;
        fn predict(&self, filter: &mut Kf<Vector1<f64>>, input: &(f64, f64)) -> Result<(), FilterError> {
            filter.predict(self, input)
        }
        fn update(&self, filter: &mut Kf<Vector1<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
            filter.update(&Whole(0.25), &Vector1::new(*position))
        }
    }

    impl PropagateEstimate<Kf<Vector1<f64>>> for NoisyDrift {
        fn propagate(&self, state: &Vector1<f64>, input: &(f64, f64)) -> Result<Vector1<f64>, FilterError> {
            Ok(self.transition(state, input))
        }
    }

    /// An input that `propagate` takes and the delayed filter refuses `D` steps later stops every
    /// `step`, until the caller repairs it where it waits.
    #[test]
    fn a_waiting_input_the_filter_refuses_can_be_repaired() {
        let start = Kf::new(Vector1::new(0.0), covariance(1.0)).unwrap();
        let mut expected = DelayedHorizon::<_, _, u32, 2, 4>::new(start, NoisyDrift, 0).unwrap();
        let mut estimator = expected.clone();
        assert_eq!(estimator.oldest_input_mut(), None);

        expected.step((0.5, 0.1), 1).unwrap();
        estimator.step((0.5, f64::INFINITY), 1).unwrap();
        for estimator in [&mut estimator, &mut expected] {
            estimator.step((0.5, 0.1), 2).unwrap();
            estimator.measure(0.7, 1).unwrap();
        }
        let before = estimator.clone();
        for time in [3, 3, 4] {
            assert_eq!(estimator.step((0.5, 0.1), time), Err(FilterError::NonFinite));
            assert_eq!(estimator, before);
        }

        let waiting = estimator.oldest_input_mut().unwrap();
        assert_eq!(*waiting, (0.5, f64::INFINITY));
        waiting.1 = 0.1;
        for time in 3..=8 {
            assert_eq!(estimator.step((0.5, 0.1), time), expected.step((0.5, 0.1), time));
        }
        assert_eq!(estimator, expected);

        // Another drift moves the delayed filter elsewhere, and the output follows it.
        *estimator.oldest_input_mut().unwrap() = (-3.0, 0.1);
        estimator.step((0.5, 0.1), 9).unwrap();
        let mean = estimator.filter().belief().mean().x;
        assert!((mean - (expected.filter().belief().mean().x - 3.0)).abs() < 1e-12);
        assert!((estimator.output().x - (mean + 1.0)).abs() < 1e-12);
    }

    /// With no delay the filter takes each input as it comes, so none waits.
    #[test]
    fn zero_delay_has_no_waiting_input() {
        let start = Kf::new(Vector1::new(0.0), covariance(1.0)).unwrap();
        let mut estimator = DelayedHorizon::<_, _, u32, 0, 1>::new(start, NoisyDrift, 0).unwrap();
        let before = estimator.clone();
        assert_eq!(estimator.step((0.5, f64::NAN), 1), Err(FilterError::NonFinite));
        assert_eq!(estimator, before);
        estimator.step((0.5, 0.1), 1).unwrap();
        assert_eq!(estimator.oldest_input_mut(), None);
    }

    /// While the delayed filter has no usable estimate, the output runs on by itself. The error is
    /// measured afresh at each correction, so the next one that works removes all of it.
    #[test]
    fn the_output_recovers_after_skipped_corrections() {
        for lost in [None, Some(f64::NAN), Some(f64::INFINITY)] {
            let start = Point(Some(Vector1::new(0.0)));
            let mut estimator = DelayedHorizon::<_, _, u32, 2, 4>::new(start, Reckoning, 0).unwrap();
            for time in 1..=3 {
                estimator.step(Vector1::new(1.0), time).unwrap();
            }
            estimator.measure(lost.map(Vector1::new), 1).unwrap();
            for time in 4..=6 {
                estimator.step(Vector1::new(1.0), time).unwrap();
                assert_eq!(*estimator.output(), Vector1::new(f64::from(time)));
            }
            estimator.measure(Some(Vector1::new(10.0)), 4).unwrap();
            assert_eq!(*estimator.output(), Vector1::new(12.0));
        }
    }

    /// A finite correction can still carry the output past the largest scalar. The output feeds
    /// every later step, so it stays where it was.
    #[test]
    fn a_correction_that_overflows_the_output_is_skipped() {
        let start = Point(Some(Vector1::new(0.0_f32)));
        let mut estimator = DelayedHorizon::<_, _, u32, 1, 1>::new(start, Reckoning, 0).unwrap();
        estimator.step(Vector1::new(3e38), 1).unwrap();
        estimator.measure(Some(Vector1::new(1e38)), 0).unwrap();
        assert_eq!(*estimator.output(), Vector1::new(3e38));
        estimator.measure(Some(Vector1::new(-1e38)), 0).unwrap();
        assert_eq!(*estimator.output(), Vector1::new(3e38 - 1e38));
        estimator.step(Vector1::new(-1e38), 2).unwrap();
        assert!((estimator.output().x - 1e38).abs() < 1e32);
    }

    #[test]
    fn a_delayed_horizon_does_not_start_from_a_non_finite_estimate() {
        for (start, error) in [
            (Some(Vector1::new(f64::NAN)), FilterError::NonFinite),
            (Some(Vector1::new(f64::INFINITY)), FilterError::NonFinite),
            (None, FilterError::NotConverged),
        ] {
            let estimator = DelayedHorizon::<_, _, u32, 2, 4>::new(Point(start), Reckoning, 0);
            assert_eq!(estimator.unwrap_err(), error);
        }
    }

    /// `Rollback` gives each input and measurement to the filter before it stores it, so one that
    /// the filter refuses never enters the history.
    #[test]
    fn rollback_never_stores_a_refused_input_or_measurement() {
        let mut rollback = short_history();
        let mut expected = rollback.clone();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(rollback.predict(bad, 7), Err(FilterError::NonFinite));
            for time in [6, 4, 2] {
                assert_eq!(
                    rollback.update(Reading::Position(bad), time),
                    Err(FilterError::NonFinite)
                );
                let batch = [(Reading::Position(5.0), 6), (Reading::Position(bad), time)];
                assert_eq!(rollback.update_batch(&batch), Err(FilterError::NonFinite));
            }
            assert_eq!(rollback, expected);
        }
        for rollback in [&mut rollback, &mut expected] {
            rollback.predict(0.1, 7).unwrap();
            rollback.update(Reading::Position(5.2), 5).unwrap();
        }
        assert_eq!(rollback, expected);
    }

    // ---- Reports ----

    /// Runs a plain filter with every reading in its place, `readings` in order of time, and returns
    /// what its updates report: what a wrapper must report whatever the order of arrival.
    fn reports_on_time(accelerations: &[f64], readings: &[(Reading, u32)]) -> std::vec::Vec<(u32, Reported)> {
        let models = Tracking::new();
        let mut filter = start_filter();
        let mut readings = readings.iter().peekable();
        let mut reports = std::vec::Vec::new();
        for time in 0..=u32::try_from(accelerations.len()).unwrap() {
            if let Some(index) = usize::try_from(time).unwrap().checked_sub(1) {
                Models::predict(&models, &mut filter, &accelerations[index]).unwrap();
            }
            while let Some((reading, _)) = readings.next_if(|(_, stamp)| *stamp == time) {
                reports.push((time, Models::update(&models, &mut filter, reading).unwrap()));
            }
        }
        assert_eq!(readings.next(), None);
        reports
    }

    /// The case of the issue: the innovation of a fix changes when an older one arrives, and only the
    /// last value is reported, once.
    #[test]
    fn an_older_fix_changes_the_report_of_a_newer_one() {
        let mut rollback = Tracker::<8>::new(start_filter(), Tracking::new(), 0);
        let mut reports = std::vec::Vec::new();
        let mut first_use = std::vec::Vec::new();
        for (time, position) in [(1, 1.6), (2, 2.4)] {
            rollback
                .predict_with(0.0, time, |report, time| reports.push((time, report)))
                .unwrap();
            // What the fix looked like when it came: the filter does not have the one before it.
            if time == 2 {
                let report = Models::update(
                    &Tracking::new(),
                    &mut rollback.filter().clone(),
                    &Reading::Position(position),
                );
                first_use.push(report.unwrap().1.nis());
            }
        }
        for (time, position) in [(2, 2.4), (1, 1.6)] {
            rollback
                .update_with(Reading::Position(position), time, |report, time| {
                    reports.push((time, report));
                })
                .unwrap();
        }
        assert_eq!(reports, []);
        rollback.flush(|report, time| reports.push((time, report)));
        let readings = [(Reading::Position(1.6), 1), (Reading::Position(2.4), 2)];
        assert_eq!(reports, reports_on_time(&[0.0, 0.0], &readings));
        assert!((reports[1].1.1.nis() - first_use[0]).abs() > 1e-3);
        // Nothing is left, and nothing can come before the present any more.
        rollback.flush(|report, time| reports.push((time, report)));
        assert_eq!(reports.len(), 2);
        assert_eq!((rollback.horizon(), rollback.time(), rollback.len()), (2, 2, 0));
        rollback
            .update_with(Reading::Position(2.0), 2, |report, time| reports.push((time, report)))
            .unwrap();
        assert_eq!(reports.len(), 3);
    }

    /// Every way a call can fail reports nothing, although each of these would make reports final if it
    /// worked. The measurements are then reported once, when a call does.
    #[test]
    fn a_failed_call_reports_nothing() {
        let gated = |position, limit| Reading::Gated { position, limit };
        let fix = |position| Reading::Position(position);
        // Full: a predict to 1 and a fix there, a predict to 2, and a fix there that is accepted only
        // while the mean is near 2.
        let mut rollback = Tracker::<4>::new(start_filter(), Tracking::new(), 0);
        for (time, reading) in [(1, fix(1.1)), (2, gated(2.0, 0.5))] {
            rollback.predict(0.0, time).unwrap();
            rollback.update(reading, time).unwrap();
        }
        let before = rollback.clone();
        let mut reports = std::vec::Vec::new();
        let mut on_report = |report, time| reports.push((time, report));

        // The replay fails at the stored gated fix; at the new one; in the inner predict; on a time.
        for (reading, time) in [(fix(-9.0), 1), (gated(50.0, 0.5), 1), (gated(50.0, 0.5), 2)] {
            assert_eq!(
                rollback.update_with(reading.clone(), time, &mut on_report),
                Err(FilterError::Gated)
            );
            assert_eq!(rollback, before);
            // Those of the batch that work come first in time, or last.
            for other in [(fix(0.1), 0), (fix(2.0), 2)] {
                assert_eq!(
                    rollback.update_batch_with(&[(reading.clone(), time), other], &mut on_report),
                    Err(FilterError::Gated)
                );
                assert_eq!(rollback, before);
            }
        }
        assert_eq!(
            rollback.predict_with(f64::NAN, 3, &mut on_report),
            Err(FilterError::NonFinite)
        );
        assert_eq!(
            rollback.predict_with(0.0, 1, &mut on_report),
            Err(FilterError::UnalignedTime)
        );
        assert_eq!(
            rollback.update_with(fix(3.0), 3, &mut on_report),
            Err(FilterError::UnalignedTime)
        );
        assert_eq!(rollback, before);

        rollback.predict_with(0.0, 3, &mut on_report).unwrap();
        rollback.flush(&mut on_report);
        let readings = [(fix(1.1), 1), (gated(2.0, 0.5), 2)];
        assert_eq!(reports, reports_on_time(&[0.0; 3], &readings));
    }

    /// The same for a delayed horizon. A buffered reading whose update fails has no report, only a
    /// count.
    #[test]
    fn a_failed_step_reports_nothing() {
        let start = Kf::new(Vector1::new(0.0), covariance(1.0)).unwrap();
        let mut estimator = DelayedHorizon::<_, _, u32, 1, 4>::new(start, NoisyDrift, 0).unwrap();
        let mut stamps = std::vec::Vec::new();
        estimator.step((0.5, f64::INFINITY), 1).unwrap();
        for position in [0.7, f64::NAN, 0.8] {
            estimator
                .measure_with(position, 1, |_, time| stamps.push(time))
                .unwrap();
        }
        assert_eq!(
            estimator.measure_with(f64::NAN, 0, |_, time| stamps.push(time)),
            Err(FilterError::NonFinite)
        );
        for _ in 0..3 {
            assert_eq!(
                estimator.step_with((0.5, 0.1), 2, |_, time| stamps.push(time)),
                Err(FilterError::NonFinite)
            );
        }
        assert_eq!(stamps, []);
        estimator.oldest_input_mut().unwrap().1 = 0.1;
        let report = estimator.step_with((0.5, 0.1), 2, |_, time| stamps.push(time)).unwrap();
        assert_eq!((report.fused, report.rejected), (2, 1));
        assert_eq!(stamps, [1, 1]);
    }

    /// Moves every particle by its own draw, and reports the evidence of each reading.
    #[derive(Clone, Debug, PartialEq)]
    struct Wander;

    type Cloud = ParticleFilter<Vector1<f64>, ParticleArray<Vector1<f64>, 40>, Pcg64Mcg>;

    impl Models<Cloud> for Wander {
        type Input = (f64, f64);
        type Measurement = f64;
        type Report = f64;
        fn predict(&self, cloud: &mut Cloud, input: &(f64, f64)) -> Result<(), FilterError> {
            cloud.predict(&NoisyDrift, input)
        }
        fn update(&self, cloud: &mut Cloud, position: &f64) -> Result<f64, FilterError> {
            let report = cloud.update(&Whole(0.25), &Vector1::new(*position))?;
            Ok(report.log_marginal_likelihood())
        }
    }

    fn cloud() -> Cloud {
        ParticleFilter::new(
            core::array::from_fn(|index| Particle::new(Vector1::new(f64::from(u8::try_from(index).unwrap()) * 0.05))),
            Pcg64Mcg::new(3),
        )
        .unwrap()
    }

    /// Reports of a filter with random draws are the replay's too: a snapshot holds the generator.
    #[test]
    fn reports_of_a_particle_filter_are_those_on_time() {
        let mut plain = cloud();
        let mut late = Rollback::<_, _, u32, 5>::new(cloud(), Wander, 0);
        let (mut expected, mut reports) = (std::vec::Vec::new(), std::vec::Vec::new());
        let position = |time| f64::from(time) * 0.6;
        for time in 1..=12_u32 {
            Wander.predict(&mut plain, &(0.5, 0.1)).unwrap();
            expected.push((time, Wander.update(&mut plain, &position(time)).unwrap()));
            late.predict_with((0.5, 0.1), time, |report, time| reports.push((time, report)))
                .unwrap();
            // Two at a time, the older one second.
            if time.is_multiple_of(2) {
                for time in [time, time.saturating_sub(1)] {
                    late.update_with(position(time), time, |report, time| reports.push((time, report)))
                        .unwrap();
                }
            }
        }
        assert!(reports.len() > 8);
        late.flush(|report, time| reports.push((time, report)));
        assert_eq!(reports, expected);
        assert_eq!(late.filter().belief(), plain.belief());
    }

    mod report_properties {
        use proptest::prelude::*;

        use super::{DelayedHorizon, Reading, Reported, Tracker, Tracking, reports_on_time, start_filter};

        /// A step: an acceleration, the readings that arrive (a range or a position, its value, and how
        /// many steps late it is), and whether they come as a batch.
        type Step = (f64, std::vec::Vec<(bool, f64, u32)>, bool);

        fn steps() -> impl Strategy<Value = std::vec::Vec<Step>> {
            let reading = (any::<bool>(), 0.0..20.0_f64, 0..8_u32);
            prop::collection::vec(
                (-0.5..0.5_f64, prop::collection::vec(reading, 0..5), any::<bool>()),
                1..25,
            )
        }

        fn reading(range: bool, value: f64) -> Reading {
            if range {
                Reading::Range(value)
            } else {
                Reading::Position(value)
            }
        }

        fn accelerations(steps: &[Step]) -> std::vec::Vec<f64> {
            steps.iter().map(|&(acceleration, _, _)| acceleration).collect()
        }

        /// Feeds readings in any order to a rollback with `N` slots, none older than its horizon. What
        /// it reports must be what a filter that gets them all on time does, each reading once and in
        /// order, and it must not report one before nothing can change it, or later than it has to.
        fn rollback_reports<const N: usize>(steps: &[Step]) -> Result<(), TestCaseError> {
            let mut rollback = Tracker::<N>::new(start_filter(), Tracking::new(), 0);
            let mut silent = rollback.clone();
            let mut readings: std::vec::Vec<(Reading, u32)> = std::vec::Vec::new();
            let mut reports: std::vec::Vec<(u32, Reported)> = std::vec::Vec::new();
            for (time, (acceleration, arriving, batch)) in (1..).zip(steps) {
                let result = rollback.predict_with(*acceleration, time, |report, time| reports.push((time, report)));
                prop_assert_eq!(result, Ok(()));
                prop_assert_eq!(silent.predict(*acceleration, time), Ok(()));
                let horizon = rollback.horizon();
                let mut arriving: std::vec::Vec<(Reading, u32)> = arriving
                    .iter()
                    .map(|&(range, value, back)| (reading(range, value), time.saturating_sub(back).max(horizon)))
                    .collect();
                if *batch {
                    let result = rollback.update_batch_with(&arriving, |report, time| reports.push((time, report)));
                    prop_assert_eq!(result, Ok(()));
                    prop_assert_eq!(silent.update_batch(&arriving), Ok(()));
                } else {
                    for (reading, stamp) in &mut arriving {
                        *stamp = (*stamp).max(rollback.horizon());
                        let result = rollback.update_with(reading.clone(), *stamp, |report, time| {
                            reports.push((time, report));
                        });
                        prop_assert_eq!(result, Ok(()));
                        prop_assert_eq!(silent.update(reading.clone(), *stamp), Ok(()));
                    }
                }
                readings.extend(arriving);
                // Asking for reports changes nothing.
                prop_assert_eq!(&rollback, &silent);
                let horizon = rollback.horizon();
                prop_assert!(reports.iter().all(|&(stamp, _)| stamp <= horizon));
                prop_assert_eq!(
                    reports.len(),
                    readings.iter().filter(|&&(_, stamp)| stamp <= horizon).count()
                );
            }
            rollback.flush(|report, time| reports.push((time, report)));
            prop_assert_eq!(rollback.filter(), silent.filter());
            readings.sort_by_key(|&(_, stamp)| stamp);
            prop_assert_eq!(reports, reports_on_time(&accelerations(steps), &readings));
            Ok(())
        }

        /// The same for a delayed horizon `D` steps behind, which then steps on until it has fused all.
        fn delayed_reports<const D: usize>(steps: &[Step]) -> Result<(), TestCaseError> {
            let mut estimator = DelayedHorizon::<_, _, u32, D, 64>::new(start_filter(), Tracking::new(), 0).unwrap();
            let mut accelerations = accelerations(steps);
            accelerations.extend([0.0; D]);
            let mut readings: std::vec::Vec<(Reading, u32)> = std::vec::Vec::new();
            let mut reports: std::vec::Vec<(u32, Reported)> = std::vec::Vec::new();
            let arrivals = steps.iter().map(|(_, arriving, _)| arriving.as_slice());
            for ((time, acceleration), arriving) in (1..)
                .zip(&accelerations)
                .zip(arrivals.chain(core::iter::repeat(&[][..])))
            {
                let before = reports.len();
                let report = estimator
                    .step_with(*acceleration, time, |report, time| reports.push((time, report)))
                    .unwrap();
                prop_assert_eq!(
                    (report.fused, report.rejected),
                    (reports.len().saturating_sub(before), 0)
                );
                for &(range, value, back) in arriving {
                    let stamp = time.saturating_sub(back).max(estimator.delayed_time());
                    let result = estimator.measure_with(reading(range, value), stamp, |report, time| {
                        reports.push((time, report));
                    });
                    prop_assert_eq!(result, Ok(()));
                    readings.push((reading(range, value), stamp));
                }
            }
            readings.sort_by_key(|&(_, stamp)| stamp);
            prop_assert_eq!(reports, reports_on_time(&accelerations, &readings));
            Ok(())
        }

        proptest! {
            #[test]
            fn rollback_reports_each_reading_once_as_on_time(steps in steps()) {
                rollback_reports::<0>(&steps)?;
                rollback_reports::<1>(&steps)?;
                rollback_reports::<2>(&steps)?;
                rollback_reports::<5>(&steps)?;
                rollback_reports::<12>(&steps)?;
                rollback_reports::<128>(&steps)?;
            }

            #[test]
            fn a_delayed_horizon_reports_each_reading_once_as_on_time(steps in steps()) {
                delayed_reports::<0>(&steps)?;
                delayed_reports::<1>(&steps)?;
                delayed_reports::<4>(&steps)?;
            }
        }
    }

    // ---- Split steps ----

    /// A constant acceleration that lasts a number of ticks.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Push {
        acceleration: f64,
        ticks: u32,
    }

    /// [`Tracking`] in continuous time, with white noise on the acceleration, so that a step does what
    /// its two parts do.
    #[derive(Clone, Debug, PartialEq)]
    struct Coasting {
        sensors: Tracking,
        /// The predict refuses a step of this many ticks, if any.
        refused: Option<u32>,
        /// The longest step that cannot be split.
        indivisible: u32,
    }

    impl Coasting {
        fn new() -> Self {
            Self {
                sensors: Tracking::new(),
                refused: None,
                indivisible: 1,
            }
        }
    }

    impl Models<Kf<Vector2<f64>>> for Coasting {
        type Input = Push;
        type Measurement = Reading;
        type Report = Reported;
        fn predict(&self, filter: &mut Kf<Vector2<f64>>, push: &Push) -> Result<(), FilterError> {
            if self.refused == Some(push.ticks) {
                return Err(FilterError::NonFinite);
            }
            let duration = f64::from(push.ticks) * 0.1;
            let motion = LinearProcess::new(
                Matrix2::new(1.0, duration, 0.0, 1.0),
                Matrix2x1::new(duration.powi(2) / 2.0, duration),
                Matrix2::new(
                    duration.powi(3) / 3.0,
                    duration.powi(2) / 2.0,
                    duration.powi(2) / 2.0,
                    duration,
                ) * 0.05,
            )?;
            filter.predict(&motion, &Vector1::new(push.acceleration))
        }
        fn update(&self, filter: &mut Kf<Vector2<f64>>, reading: &Reading) -> Result<Reported, FilterError> {
            self.sensors.update(filter, reading)
        }
    }

    impl SplitInput<Kf<Vector2<f64>>, u32> for Coasting {
        fn split(&self, push: &Push, from: u32, at: u32, to: u32) -> Option<(Push, Push)> {
            if push.ticks <= self.indivisible {
                return None;
            }
            let part = |start: u32, end: u32| {
                Some(Push {
                    ticks: end.checked_sub(start)?,
                    ..*push
                })
            };
            Some((part(from, at)?, part(at, to)?))
        }
    }

    impl PropagateEstimate<Kf<Vector2<f64>>> for Coasting {
        fn propagate(&self, state: &Vector2<f64>, push: &Push) -> Result<Vector2<f64>, FilterError> {
            let duration = f64::from(push.ticks) * 0.1;
            let speed = state.y + push.acceleration * duration;
            Ok(Vector2::new(state.x + state.y.midpoint(speed) * duration, speed))
        }
    }

    type SplitTracker<const N: usize> = Rollback<Kf<Vector2<f64>>, Coasting, u32, N, SplitSteps>;
    type SplitHorizon<const D: usize, const K: usize> =
        DelayedHorizon<Kf<Vector2<f64>>, Coasting, u32, D, K, SplitSteps>;

    fn split_tracker<const N: usize>(models: Coasting) -> SplitTracker<N> {
        Rollback::new(start_filter(), models, 0).with_split_steps()
    }

    fn split_horizon<const D: usize, const K: usize>(models: Coasting) -> SplitHorizon<D, K> {
        DelayedHorizon::new(start_filter(), models, 0)
            .unwrap()
            .with_split_steps()
    }

    fn push(ticks: u32) -> Push {
        Push {
            acceleration: 0.3,
            ticks,
        }
    }

    /// The model here keeps what `SplitInput` asks for: two parts are the whole step, up to rounding.
    #[test]
    fn the_parts_of_a_step_do_what_the_step_does() {
        let models = Coasting::new();
        let (mut whole, mut parts) = (start_filter(), start_filter());
        models.predict(&mut whole, &push(10)).unwrap();
        let (first, second) = models.split(&push(10), 20, 23, 30).unwrap();
        assert_eq!((first, second), (push(3), push(7)));
        for part in [first, second] {
            models.predict(&mut parts, &part).unwrap();
        }
        let (whole, parts) = (whole.belief(), parts.belief());
        assert!((whole.mean() - parts.mean()).norm() < 1e-14);
        assert!((whole.covariance().dense() - parts.covariance().dense()).norm() < 1e-14);
    }

    /// Without `with_split_steps`, nothing changes for a model that could split.
    #[test]
    fn whole_steps_refuse_a_time_between_predicts() {
        let mut rollback = Rollback::<_, _, u32, 8>::new(start_filter(), Coasting::new(), 0);
        let mut horizon = DelayedHorizon::<_, _, u32, 2, 4>::new(start_filter(), Coasting::new(), 0).unwrap();
        for time in [10, 20] {
            rollback.predict(push(10), time).unwrap();
            let _ = horizon.step(push(10), time).unwrap();
        }
        for time in [5, 15] {
            let fix = Reading::Position(1.0);
            assert_eq!(rollback.update(fix.clone(), time), Err(FilterError::UnalignedTime));
            assert_eq!(
                rollback.update_batch(&[(fix.clone(), 10), (fix.clone(), time)]),
                Err(FilterError::UnalignedTime)
            );
            assert_eq!(horizon.measure(fix, time), Err(FilterError::UnalignedTime));
        }
    }

    /// Floating-point times: a filter that counts the seconds.
    struct Seconds;
    impl Models<f64> for Seconds {
        type Input = f64;
        type Measurement = ();
        type Report = ();
        fn predict(&self, seconds: &mut f64, duration: &f64) -> Result<(), FilterError> {
            *seconds += duration;
            Ok(())
        }
        fn update(&self, _seconds: &mut f64, _measurement: &()) -> Result<(), FilterError> {
            Ok(())
        }
    }
    impl SplitInput<f64, f64> for Seconds {
        fn split(&self, _duration: &f64, from: f64, at: f64, to: f64) -> Option<(f64, f64)> {
            Some((at - from, to - at))
        }
    }

    /// Splitting widens which times are in reach, not how far back or forward they go.
    #[test]
    fn split_steps_refuse_times_out_of_reach() {
        let fix = || Reading::Position(1.0);
        let models = Coasting {
            indivisible: 3,
            ..Coasting::new()
        };
        let mut rollback = split_tracker::<2>(models.clone());
        let mut horizon = split_horizon::<2, 4>(models);
        for (ticks, time) in [(10, 10), (10, 20), (3, 23)] {
            rollback.predict(push(ticks), time).unwrap();
            let _ = horizon.step(push(ticks), time).unwrap();
        }
        let (before, before_horizon) = (rollback.clone(), horizon.clone());
        assert_eq!((rollback.horizon(), horizon.delayed_time()), (10, 10));
        for (time, error) in [
            (9, FilterError::OutsideHorizon),
            (24, FilterError::UnalignedTime), // the future
            (21, FilterError::UnalignedTime), // the model cannot split this one
        ] {
            assert_eq!(rollback.update(fix(), time), Err(error));
            assert_eq!(rollback.update_batch(&[(fix(), 15), (fix(), time)]), Err(error));
            assert_eq!(horizon.measure(fix(), time), Err(error));
        }
        assert_eq!(rollback, before);
        assert_eq!(horizon, before_horizon);

        // An unordered time is refused, not split at.
        let mut seconds = Rollback::<_, _, f64, 4>::new(0.0, Seconds, 0.0).with_split_steps();
        seconds.predict(1.0, 1.0).unwrap();
        assert_eq!(seconds.update((), f64::NAN), Err(FilterError::UnalignedTime));
        assert_eq!(seconds.update((), 0.5), Ok(()));
        assert_eq!((*seconds.filter(), seconds.len()), (1.0, 3));
    }

    /// A step across a measurement can fail in either part, in what is left of it for the next
    /// measurement, or later in the replay. All leave the wrapper as it was, and report nothing.
    #[test]
    fn a_failed_split_leaves_everything_unchanged() {
        let fix = || Reading::Position(1.0);
        let check = |models: Coasting, batch: &[(Reading, u32)], error: FilterError| {
            // Full, and with fixes that are accepted only while the mean is near them.
            let mut rollback = split_tracker::<4>(models);
            for time in [10, 20] {
                rollback.predict(push(10), time).unwrap();
                rollback
                    .update(
                        Reading::Gated {
                            position: f64::from(time) * 0.1,
                            limit: 1.0,
                        },
                        time,
                    )
                    .unwrap();
            }
            let before = rollback.clone();
            let mut reports = 0_u32;
            let mut count = |_, _| reports = reports.saturating_add(1);
            assert_eq!(rollback.update_batch_with(batch, &mut count), Err(error));
            if let [(reading, time)] = batch {
                assert_eq!(rollback.update_with(reading.clone(), *time, &mut count), Err(error));
            }
            assert_eq!(rollback, before);
            assert_eq!(reports, 0);
        };
        let refusing = |ticks| Coasting {
            refused: Some(ticks),
            ..Coasting::new()
        };
        check(refusing(4), &[(fix(), 14)], FilterError::NonFinite);
        check(refusing(6), &[(fix(), 14)], FilterError::NonFinite);
        check(refusing(6), &[(fix(), 4), (fix(), 12)], FilterError::NonFinite);
        check(
            refusing(5),
            &[(fix(), 1), (fix(), 5), (fix(), 14)],
            FilterError::NonFinite,
        );
        check(Coasting::new(), &[(Reading::Position(-30.0), 4)], FilterError::Gated);
        // The part that is left for the fix at 16 is too short.
        let indivisible = Coasting {
            indivisible: 6,
            ..Coasting::new()
        };
        check(indivisible, &[(fix(), 16), (fix(), 14)], FilterError::UnalignedTime);
    }

    /// The same for a delayed horizon, which splits the step when it takes it. The input can then be
    /// repaired, and one that no longer splits costs only the measurement.
    #[test]
    fn a_failed_split_in_a_delayed_horizon_can_be_repaired() {
        let mut estimator = split_horizon::<1, 4>(Coasting {
            refused: Some(6),
            indivisible: 3,
            ..Coasting::new()
        });
        let _ = estimator.step(push(10), 10).unwrap();
        for time in [10, 4] {
            estimator.measure(Reading::Position(1.0), time).unwrap();
        }
        let before = estimator.clone();
        let mut stamps = std::vec::Vec::new();
        for _ in 0..2 {
            // The part to 4 works, the one from 4 does not.
            let result = estimator.step_with(push(10), 20, |_, time| stamps.push(time));
            assert_eq!(result, Err(FilterError::NonFinite));
            assert_eq!(estimator.step(push(10), 20), Err(FilterError::NonFinite));
            assert_eq!(estimator, before);
        }
        assert_eq!(stamps, []);

        estimator.oldest_input_mut().unwrap().ticks = 3;
        let report = estimator.step_with(push(10), 20, |_, time| stamps.push(time)).unwrap();
        assert_eq!((report.fused, report.rejected), (1, 1));
        assert_eq!(stamps, [10]);
        // Nothing is left of the dropped one.
        let report = estimator.step(push(10), 30).unwrap();
        assert_eq!((report.fused, report.rejected), (0, 0));
    }

    /// A reading that fails inside a split step is dropped and counted, like any other.
    #[test]
    fn a_delayed_horizon_counts_readings_inside_a_step() {
        let mut estimator = split_horizon::<1, 8>(Coasting::new());
        let _ = estimator.step(push(10), 10).unwrap();
        let far = || Reading::Gated {
            position: 1e3,
            limit: 1.0,
        };
        for (reading, time) in [
            (far(), 10),
            (Reading::Position(0.5), 7),
            (far(), 4),
            (Reading::Position(1.0), 10),
            (Reading::Position(0.4), 4),
        ] {
            estimator.measure(reading, time).unwrap();
        }
        let mut stamps = std::vec::Vec::new();
        let report = estimator.step_with(push(10), 20, |_, time| stamps.push(time)).unwrap();
        assert_eq!((report.fused, report.rejected), (3, 2));
        assert_eq!(stamps, [4, 7, 10]);
    }

    impl SplitInput<Cloud, u32> for Wander {
        fn split(
            &self,
            &(drift, variance): &(f64, f64),
            from: u32,
            at: u32,
            to: u32,
        ) -> Option<((f64, f64), (f64, f64))> {
            // Drift and variance both grow with time, so each part has its share.
            let share = |start: u32, end: u32| {
                let share = f64::from(end.checked_sub(start)?) / f64::from(to.checked_sub(from)?);
                Some((drift * share, variance * share))
            };
            Some((share(from, at)?, share(at, to)?))
        }
    }

    /// A particle filter draws once for each part, from the generator in the snapshot, so it matches a
    /// run split there from the start particle by particle.
    #[test]
    fn a_split_particle_filter_matches_one_split_from_the_start() {
        let mut late = Rollback::<_, _, u32, 16>::new(cloud(), Wander, 0).with_split_steps();
        for time in [8, 16, 24] {
            late.predict((0.8, 0.2), time).unwrap();
        }
        late.update(1.5, 16).unwrap();
        late.update(1.0, 10).unwrap();

        let mut on_time = Rollback::<_, _, u32, 16>::new(cloud(), Wander, 0).with_split_steps();
        on_time.predict((0.8, 0.2), 8).unwrap();
        on_time.predict((0.8 * 0.25, 0.2 * 0.25), 10).unwrap();
        on_time.update(1.0, 10).unwrap();
        on_time.predict((0.8 * 0.75, 0.2 * 0.75), 16).unwrap();
        on_time.update(1.5, 16).unwrap();
        on_time.predict((0.8, 0.2), 24).unwrap();
        assert_eq!(late.filter().belief(), on_time.filter().belief());
        assert_eq!(late.len(), on_time.len());
    }

    mod split_properties {
        use proptest::prelude::*;

        use super::{
            Coasting, Models, Push, Reading, Reported, SplitTracker, split_horizon, split_tracker, start_filter,
        };

        /// A step: an acceleration and how many ticks it lasts, the readings that arrive (a range or a
        /// position, its value, and how many ticks late it is), and whether they come as a batch.
        type Step = (f64, u32, std::vec::Vec<(bool, f64, u32)>, bool);

        fn steps() -> impl Strategy<Value = std::vec::Vec<Step>> {
            let reading = (any::<bool>(), 0.0..5.0_f64, 0..25_u32);
            let step = (
                -0.5..0.5_f64,
                1..7_u32,
                prop::collection::vec(reading, 0..4),
                any::<bool>(),
            );
            prop::collection::vec(step, 1..20)
        }

        fn reading(range: bool, value: f64) -> Reading {
            if range {
                Reading::Range(value)
            } else {
                Reading::Position(value)
            }
        }

        /// The steps of a run that is split from the start at the time of every reading: each predict
        /// with the time it reaches, and the readings there. `readings` must be in order of time.
        fn split_from_the_start(
            pushes: &[(Push, u32)],
            readings: &[(Reading, u32)],
        ) -> std::vec::Vec<(Option<Push>, u32, std::vec::Vec<Reading>)> {
            let at = |time: u32| {
                let there = readings.iter().filter(|(_, stamp)| *stamp == time);
                there.map(|(reading, _)| reading.clone()).collect::<std::vec::Vec<_>>()
            };
            let mut run = std::vec![(None, 0, at(0))];
            for &(push, to) in pushes {
                let mut from = to.saturating_sub(push.ticks);
                for time in from.saturating_add(1)..=to {
                    let there = at(time);
                    if time == to || !there.is_empty() {
                        let ticks = time.saturating_sub(from);
                        run.push((Some(Push { ticks, ..push }), time, there));
                        from = time;
                    }
                }
            }
            run
        }

        /// Reports of a plain filter that takes such a run, and the filter.
        fn plain_run(
            run: &[(Option<Push>, u32, std::vec::Vec<Reading>)],
        ) -> (super::Kf<super::Vector2<f64>>, std::vec::Vec<(u32, Reported)>) {
            let models = Coasting::new();
            let (mut filter, mut reports) = (start_filter(), std::vec::Vec::new());
            for (push, time, readings) in run {
                if let Some(push) = push {
                    models.predict(&mut filter, push).unwrap();
                }
                for reading in readings {
                    reports.push((*time, models.update(&mut filter, reading).unwrap()));
                }
            }
            (filter, reports)
        }

        /// Readings at any time since the horizon, in any order, end in the history of a run whose
        /// predicts are split there from the start, with the same reports.
        fn rollback_matches<const N: usize>(steps: &[Step]) -> Result<(), TestCaseError> {
            let mut late: SplitTracker<N> = split_tracker(Coasting::new());
            let mut silent = late.clone();
            let mut now = 0_u32;
            let (mut pushes, mut readings) = (std::vec::Vec::new(), std::vec::Vec::<(Reading, u32)>::new());
            let mut reports: std::vec::Vec<(u32, Reported)> = std::vec::Vec::new();
            for &(acceleration, ticks, ref arriving, batch) in steps {
                now = now.saturating_add(ticks);
                let push = Push { acceleration, ticks };
                pushes.push((push, now));
                let result = late.predict_with(push, now, |report, time| reports.push((time, report)));
                prop_assert_eq!(result, Ok(()));
                prop_assert_eq!(silent.predict(push, now), Ok(()));
                let horizon = late.horizon();
                let mut arriving: std::vec::Vec<(Reading, u32)> = arriving
                    .iter()
                    .map(|&(range, value, back)| (reading(range, value), now.saturating_sub(back).max(horizon)))
                    .collect();
                if batch {
                    let result = late.update_batch_with(&arriving, |report, time| reports.push((time, report)));
                    prop_assert_eq!(result, Ok(()));
                    prop_assert_eq!(silent.update_batch(&arriving), Ok(()));
                } else {
                    for (reading, stamp) in &mut arriving {
                        *stamp = (*stamp).max(late.horizon());
                        let result = late.update_with(reading.clone(), *stamp, |report, time| {
                            reports.push((time, report));
                        });
                        prop_assert_eq!(result, Ok(()));
                        prop_assert_eq!(silent.update(reading.clone(), *stamp), Ok(()));
                    }
                }
                readings.extend(arriving);
                prop_assert_eq!(&late, &silent);
            }
            readings.sort_by_key(|&(_, stamp)| stamp);

            let run = split_from_the_start(&pushes, &readings);
            let mut on_time: SplitTracker<N> = split_tracker(Coasting::new());
            for (push, time, readings) in &run {
                if let Some(push) = push {
                    on_time.predict(*push, *time).unwrap();
                }
                for reading in readings {
                    on_time.update(reading.clone(), *time).unwrap();
                }
            }
            prop_assert_eq!(&late, &on_time);

            late.flush(|report, time| reports.push((time, report)));
            let (filter, expected) = plain_run(&run);
            prop_assert_eq!(late.filter(), &filter);
            prop_assert_eq!(reports, expected);
            Ok(())
        }

        /// The same for a delayed horizon, which steps on until it has fused all.
        fn delayed_matches<const D: usize>(steps: &[Step]) -> Result<(), TestCaseError> {
            let mut estimator = split_horizon::<D, 128>(Coasting::new());
            let mut silent = estimator.clone();
            let mut now = 0_u32;
            let (mut pushes, mut readings) = (std::vec::Vec::new(), std::vec::Vec::<(Reading, u32)>::new());
            let mut reports: std::vec::Vec<(u32, Reported)> = std::vec::Vec::new();
            let drain = core::iter::repeat_n((0.1, 2, std::vec::Vec::new(), false), D);
            for (acceleration, ticks, arriving, _) in steps.iter().cloned().chain(drain) {
                now = now.saturating_add(ticks);
                let push = Push { acceleration, ticks };
                pushes.push((push, now));
                let before = reports.len();
                let report = estimator
                    .step_with(push, now, |report, time| reports.push((time, report)))
                    .unwrap();
                prop_assert_eq!(silent.step(push, now), Ok(report));
                prop_assert_eq!(
                    (report.fused, report.rejected),
                    (reports.len().saturating_sub(before), 0)
                );
                for (range, value, back) in arriving {
                    let stamp = now.saturating_sub(back).max(estimator.delayed_time());
                    let result = estimator.measure_with(reading(range, value), stamp, |report, time| {
                        reports.push((time, report));
                    });
                    prop_assert_eq!(result, Ok(()));
                    prop_assert_eq!(silent.measure(reading(range, value), stamp), Ok(()));
                    readings.push((reading(range, value), stamp));
                }
                prop_assert_eq!(&estimator, &silent);
            }
            readings.sort_by_key(|&(_, stamp)| stamp);
            pushes.truncate(steps.len());
            let (filter, expected) = plain_run(&split_from_the_start(&pushes, &readings));
            prop_assert_eq!(estimator.filter(), &filter);
            prop_assert_eq!(reports, expected);
            Ok(())
        }

        proptest! {
            #[test]
            fn rollback_matches_a_run_split_from_the_start(steps in steps()) {
                rollback_matches::<0>(&steps)?;
                rollback_matches::<1>(&steps)?;
                rollback_matches::<2>(&steps)?;
                rollback_matches::<5>(&steps)?;
                rollback_matches::<12>(&steps)?;
                rollback_matches::<128>(&steps)?;
            }

            #[test]
            fn a_delayed_horizon_matches_a_run_split_from_the_start(steps in steps()) {
                delayed_matches::<0>(&steps)?;
                delayed_matches::<1>(&steps)?;
                delayed_matches::<4>(&steps)?;
            }
        }
    }

    // ---- Equality ----

    /// The case of #132: the same history, once with an entry popped from the front of the buffer
    /// and once without.
    #[test]
    fn rollbacks_with_the_same_history_are_equal() {
        let start = Tracker::<2>::new(start_filter(), Tracking::new(), 0);
        let fix = || Reading::Position(1.0);
        let mut on_time = start.clone();
        on_time.update(fix(), 0).unwrap();
        on_time.predict(0.1, 1).unwrap();
        on_time.predict(0.2, 2).unwrap();

        let mut late = start;
        late.predict(0.1, 1).unwrap();
        late.predict(0.2, 2).unwrap();
        assert_ne!(on_time, late);
        late.update(fix(), 0).unwrap();
        assert_eq!(on_time, late);

        // The same filter with a history that reaches further back is not the same.
        let mut longer = Tracker::<3>::new(start_filter(), Tracking::new(), 0);
        longer.predict(0.1, 1).unwrap();
        let mut shorter = Tracker::<3>::new(longer.filter().clone(), Tracking::new(), 1);
        assert_eq!(longer.filter(), shorter.filter());
        assert_ne!(longer, shorter);
        for rollback in [&mut longer, &mut shorter] {
            rollback.predict(0.2, 2).unwrap();
        }
        assert_ne!(longer, shorter);
        // Once both histories are full of the same steps, it is.
        for time in 3..=5 {
            for rollback in [&mut longer, &mut shorter] {
                rollback.predict(0.2, time).unwrap();
            }
        }
        assert_eq!(longer, shorter);
    }

    /// Readings with one stamp are fused in the order they arrive, which a late reading before
    /// them repeats, so their order is part of the history.
    #[test]
    fn rollbacks_differ_in_the_order_of_one_stamp() {
        let mut start = Tracker::<8>::new(start_filter(), Tracking::new(), 0);
        start.predict(0.1, 1).unwrap();
        let (fix, range) = (Reading::Position(1.4), Reading::Range(1.5));
        let mut fix_first = start.clone();
        fix_first.update(fix.clone(), 1).unwrap();
        fix_first.update(range.clone(), 1).unwrap();
        let mut range_first = start;
        range_first.update(range, 1).unwrap();
        range_first.update(fix, 1).unwrap();
        assert_ne!(fix_first, range_first);
    }

    /// Writes each reading into the state as one hexadecimal digit, exactly: the state spells out
    /// which readings were fused, and in what order. Any larger reading is refused.
    #[derive(Clone, Debug, PartialEq)]
    struct Ledger;

    impl Models<Point<Vector1<f64>>> for Ledger {
        type Input = ();
        type Measurement = u8;
        type Report = ();
        fn predict(&self, _point: &mut Point<Vector1<f64>>, _input: &()) -> Result<(), FilterError> {
            Ok(())
        }
        fn update(&self, point: &mut Point<Vector1<f64>>, digit: &u8) -> Result<(), FilterError> {
            if *digit > 15 {
                return Err(FilterError::Gated);
            }
            point.0 = point.0.map(|state| (state / 16.0).add_scalar(f64::from(*digit)));
            Ok(())
        }
    }

    impl PropagateEstimate<Point<Vector1<f64>>> for Ledger {
        fn propagate(&self, state: &Vector1<f64>, _input: &()) -> Result<Vector1<f64>, FilterError> {
            Ok(*state)
        }
    }

    type LedgerHorizon = DelayedHorizon<Point<Vector1<f64>>, Ledger, u32, 3, 8>;

    /// A ledger at $t = 20$ with its last three steps waiting, made at `origin`, up to $t = 17$, and
    /// given `refused` readings after its first step if it has time to drop them. It is the same
    /// estimator for any `origin` and `refused`, with its entries in other slots.
    fn delayed_ledger(origin: u32, refused: usize) -> LedgerHorizon {
        let mut estimator = LedgerHorizon::new(Point(Some(Vector1::new(0.0))), Ledger, origin).unwrap();
        let mut refused = if origin < 17 { refused } else { 0 };
        for time in (1..=20).filter(|&time| time > origin) {
            estimator.step((), time).unwrap();
            for _ in 0..core::mem::take(&mut refused) {
                estimator.measure(u8::MAX, time).unwrap();
            }
        }
        estimator
    }

    #[test]
    fn delayed_horizons_compare_waiting_measurements_as_they_will_be_fused() {
        let deliver = |estimator: &LedgerHorizon, readings: &[(u8, u32)]| {
            let mut estimator = estimator.clone();
            for &(digit, stamp) in readings {
                estimator.measure(digit, stamp).unwrap();
            }
            estimator
        };
        let start = delayed_ledger(17, 0);
        assert_eq!((start.delayed_time(), start.time()), (17, 20));
        let expected = deliver(&start, &[(1, 18), (2, 19), (3, 19)]);
        for (origin, refused) in [(17, 0), (16, 0), (15, 3), (12, 1)] {
            let other = delayed_ledger(origin, refused);
            assert_eq!(start, other);
            // Readings with different stamps are fused in order of time, however they arrive.
            assert_eq!(expected, deliver(&other, &[(1, 18), (2, 19), (3, 19)]));
            assert_eq!(expected, deliver(&other, &[(2, 19), (1, 18), (3, 19)]));
            assert_eq!(expected, deliver(&other, &[(2, 19), (3, 19), (1, 18)]));
            // Those with one stamp are fused in order of arrival, so their order matters.
            assert_ne!(expected, deliver(&other, &[(1, 18), (3, 19), (2, 19)]));
            // As do a reading's value and stamp, and how many slots are taken.
            assert_ne!(expected, deliver(&other, &[(1, 18), (2, 19), (4, 19)]));
            assert_ne!(expected, deliver(&other, &[(1, 18), (2, 19), (3, 20)]));
            assert_ne!(expected, deliver(&other, &[(2, 19), (3, 19)]));
            assert_ne!(deliver(&other, &[(2, 19), (3, 19)]), expected);
            assert_ne!(expected, deliver(&other, &[(1, 18), (2, 19), (3, 19), (3, 19)]));
        }
    }

    mod equality_properties {
        use proptest::prelude::*;
        use proptest::sample::Index;

        use super::{
            Ledger, LedgerHorizon, Point, Reading, Rollback, Tracker, Tracking, Vector1, delayed_ledger, start_filter,
        };

        /// A step: an acceleration, then the readings that arrive, each a range or a position, its
        /// value, and how many steps late it is.
        type Step = (f64, std::vec::Vec<(bool, f64, u32)>);

        fn steps() -> impl Strategy<Value = std::vec::Vec<Step>> {
            let reading = (any::<bool>(), 0.0..20.0_f64, 0..8_u32);
            prop::collection::vec((-0.5..0.5_f64, prop::collection::vec(reading, 0..4)), 1..20)
        }

        /// Feeds late readings to one wrapper, stamped no earlier than its horizon, and to another
        /// the same readings on time. They must be the same wrapper.
        fn late_equals_on_time<const N: usize>(steps: &[Step]) -> Result<(), TestCaseError> {
            let mut late = Tracker::<N>::new(start_filter(), Tracking::new(), 0);
            let mut on_time = late.clone();
            let mut readings: std::vec::Vec<(Reading, u32)> = std::vec::Vec::new();
            for (time, (acceleration, arriving)) in (1..).zip(steps) {
                prop_assert_eq!(late.predict(*acceleration, time), Ok(()));
                for &(range, value, back) in arriving {
                    let reading = if range {
                        Reading::Range(value)
                    } else {
                        Reading::Position(value)
                    };
                    let stamp = time.saturating_sub(back).max(late.horizon());
                    prop_assert_eq!(late.update(reading.clone(), stamp), Ok(()));
                    readings.push((reading, stamp));
                }
            }
            readings.sort_by_key(|&(_, stamp)| stamp);
            let mut readings = readings.into_iter().peekable();
            while let Some((reading, _)) = readings.next_if(|&(_, stamp)| stamp == 0) {
                prop_assert_eq!(on_time.update(reading, 0), Ok(()));
            }
            for (time, (acceleration, _)) in (1..).zip(steps) {
                prop_assert_eq!(on_time.predict(*acceleration, time), Ok(()));
                while let Some((reading, _)) = readings.next_if(|&(_, stamp)| stamp == time) {
                    prop_assert_eq!(on_time.update(reading, time), Ok(()));
                }
            }
            prop_assert_eq!(late, on_time);
            Ok(())
        }

        /// A digit and its stamp, one of the last three steps of a ledger.
        type Digit = (u8, u32);

        type Arrivals = std::vec::Vec<Digit>;

        fn digit() -> impl Strategy<Value = Digit> {
            (1..4_u8, 18..=20_u32)
        }

        /// Some digits in order of arrival, and the same ones in another order, with one of them
        /// changed or not.
        fn arrivals() -> impl Strategy<Value = (Arrivals, Arrivals)> {
            let digits = prop::collection::vec(digit(), 0..=6);
            let shuffled = digits.prop_flat_map(|digits| (Just(digits.clone()), Just(digits).prop_shuffle()));
            let change = prop::option::of((any::<Index>(), digit()));
            (shuffled, change).prop_map(|((digits, mut shuffled), change)| {
                if let Some((index, digit)) = change
                    && !shuffled.is_empty()
                {
                    *index.get_mut(&mut shuffled) = digit;
                }
                (digits, shuffled)
            })
        }

        /// Whether two estimators do the same at every step until both have fused all they hold.
        fn same_future(mut first: LedgerHorizon, mut second: LedgerHorizon) -> bool {
            (21..=23).all(|time| {
                first.step((), time) == second.step((), time)
                    && first.filter() == second.filter()
                    && first.output() == second.output()
            })
        }

        type LedgerRollback = Rollback<Point<Vector1<f64>>, Ledger, u32, 9>;

        /// A ledger at $t = 20$ with its last nine steps stored, made at `origin`, up to $t = 11$. It
        /// is the same rollback for any `origin`, with its entries in other slots.
        fn stored_ledger(origin: u32) -> LedgerRollback {
            let mut rollback = LedgerRollback::new(Point(Some(Vector1::new(0.0))), Ledger, origin);
            for time in (1..=20).filter(|&time| time > origin) {
                rollback.predict((), time).unwrap();
            }
            rollback
        }

        /// Whether one more reading, at any time still in reach, gives the same filter.
        fn same_replays(first: &LedgerRollback, second: &LedgerRollback) -> bool {
            let replayed = |rollback: &LedgerRollback, time| {
                let mut rollback = rollback.clone();
                rollback.update(15, time).map(|()| rollback.filter().clone())
            };
            (0..=20).all(|time| replayed(first, time) == replayed(second, time))
        }

        proptest! {
            /// Order of arrival leaves no trace in a rollback, whether or not steps fall off.
            #[test]
            fn a_late_rollback_equals_the_one_on_time(steps in steps()) {
                late_equals_on_time::<2>(&steps)?;
                late_equals_on_time::<5>(&steps)?;
                late_equals_on_time::<128>(&steps)?;
            }

            /// Two rollbacks are equal exactly when no later reading can tell them apart: any order
            /// of arrival that stores the same history is equal, and any other is not.
            #[test]
            fn rollbacks_are_equal_when_they_replay_alike(
                origin in 0..=11_u32,
                (digits, shuffled) in arrivals(),
            ) {
                let mut first = stored_ledger(11);
                let mut second = stored_ledger(origin);
                for (rollback, digits) in [(&mut first, digits), (&mut second, shuffled)] {
                    for (digit, stamp) in digits {
                        prop_assert_eq!(rollback.update(digit, stamp), Ok(()));
                    }
                }
                prop_assert_eq!(first == second, same_replays(&first, &second));
            }

            /// The same for two delayed horizons, which are equal exactly when they go on alike.
            #[test]
            fn delayed_horizons_are_equal_when_they_go_on_alike(
                (origin, refused) in (12..=17_u32, 0..=8_usize),
                (digits, shuffled) in arrivals(),
            ) {
                let mut first = delayed_ledger(17, 0);
                let mut second = delayed_ledger(origin, refused);
                for (estimator, digits) in [(&mut first, digits), (&mut second, shuffled)] {
                    for (digit, stamp) in digits {
                        prop_assert_eq!(estimator.measure(digit, stamp), Ok(()));
                    }
                }
                prop_assert_eq!(first == second, second == first);
                prop_assert_eq!(first == second, same_future(first, second));
            }
        }
    }
}
