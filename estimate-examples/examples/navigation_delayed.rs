//! 2-D navigation with delayed GNSS: applying late fixes on arrival, the rollback wrapper and the
//! delayed-horizon estimator around the navigation EKF, against the EKF fed every fix at its time
//! of validity.
//!
//! The vehicle drives the v0.1 weave (westward at 5 m/s, crossing $\pm\pi$ every 10 s) with
//! odometry at 100 Hz and a compass at 10 Hz, both on time. GNSS fixes are stamped at their time of
//! validity $t_s$, at 10 Hz, but reach the filter $\tau \sim \mathcal{U}(150, 300)$ ms later, at
//! the next odometry tick: 16 to 30 ticks late, so a fix sometimes overtakes the one before it. The
//! four strategies see identical data and wrap `Ekf<Pose>` with the `Unicycle`, `Gnss` and
//! `Compass` models of `estimate_examples::navigation`, unchanged:
//!
//! - **on arrival** applies each fix when it arrives, as if it had been taken then;
//! - **rollback** (`fusion::Rollback`) restores the belief at $t_s$, applies the fix and replays
//!   every later step;
//! - **delayed horizon** (`fusion::DelayedHorizon`) runs the EKF $\tau_{\max}$ behind, where
//!   every fix is on time, and carries its estimate to the present with an output predictor;
//! - **reference** applies every fix at $t_s$, as if GNSS had no latency. No causal filter can do
//!   that; it bounds the others.
//!
//! A sweep then raises the longest delay to 1 s and 3 s, where the output predictor bridges
//! longer gaps and the rollback history grows. See `docs/examples/navigation.md`.
//!
//! # The models
//!
//! The three models are the v0.1 ones, from `estimate-examples/src/navigation.rs`, and this file
//! adds no model traits to them. What it adds is the glue the fusion wrappers need. A wrapper
//! stores inputs and readings and applies them later, so it cannot be handed a model with each
//! call. It holds one value that knows how to predict and update the filter.
//!
//! | Item | What it is | Traits it implements | Who calls it |
//! |---|---|---|---|
//! | `Unicycle`, `Gnss`, `Compass` | the motion and the two sensors, on `Pose` | as in `navigation`: `GaussianProcess`, `GaussianMeasurement` and the linearization traits | the EKF, in every strategy |
//! | `Reading` | a stored measurement: a fix or a heading | none; an enum, so one buffer holds both sensors | the wrappers store it |
//! | `Navigation` | the three models together | `fusion::Models<Ekf<Pose>>` (`predict`, `update`) | `Rollback` and `DelayedHorizon`, whenever they apply or replay a step |
//! | `Navigation` | | `fusion::PropagateEstimate` (`propagate`), the mean $f(\hat x, \tilde u)$ | `DelayedHorizon`'s output predictor |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `rollback_capacity`, `measurement_slots` | size the wrappers' buffers from the longest delay |
//! | `Reading`, `Navigation` | what the wrappers store, and how they drive the EKF |
//! | `Strategy` | one interface over the plain EKF and the two wrappers, so one loop drives all four |
//! | `Scenario` | the models and the prior; `Scenario::drive` simulates a drive and its delayed fixes |
//! | `advance` | one epoch of one strategy: predict each tick, take the compass, take the fixes due |
//! | `Strategies` | the four filters of one run: `new` builds them, `step` advances each, `presents` reads them |
//! | `run_drive`, `experiment` | one Monte Carlo run, and all runs at one delay setting |
//! | `Metrics`, `Outcome` | the record of one strategy, and of one delay setting |
//! | `main` | runs the three delay settings, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example navigation_delayed`. It prints the
//! harness summary for each strategy, the errors and along-track bias, the memory of each wrapper
//! and the sweep. It writes one CSV per run under `target/examples/navigation_delayed/`, and
//! `--figure` redraws `docs/examples/figures/navigation_delayed_*.svg`. It exits with an error if
//! rollback does not end a run on the reference's belief, if the delayed filter ever differs from
//! the reference at its own time, if a wrapper does not report every fix once with the reference's
//! NIS, if it rejects a reading, if no fix arrives out of order, if the reference or rollback is
//! inconsistent, or if applying fixes on arrival shows no along-track bias.

use std::error::Error;
use std::mem::size_of;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::fusion::{DelayedHorizon, Models, PropagateEstimate, Rollback};
use estimate::gaussian::Ekf;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::GaussianProcess;
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::navigation::{Compass, Gnss, Odometry, Pose, Unicycle, Weave};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, Vector2, Vector3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Odometry ticks per GNSS and compass epoch: 100 Hz against 10 Hz.
const TICKS_PER_EPOCH: usize = 10;
/// Seconds between odometry readings, $\Delta t$.
const ODOMETRY_STEP: f64 = 0.01;
/// Odometry speed noise $\sigma_v$, in m/s.
const SPEED_DEVIATION: f64 = 0.05;
/// Odometry yaw-rate noise $\sigma_\omega$, in rad/s.
const TURN_RATE_DEVIATION: f64 = 0.01;
/// Slip per odometry step, the standard deviations of $Q_0$: position (m) and heading (rad).
const SLIP_DEVIATION: (f64, f64) = (1e-2, 3e-4);
/// GNSS noise $\sigma_g$, in metres.
const GNSS_DEVIATION: f64 = 2.0;
/// Compass noise $\sigma_c$, in degrees.
const COMPASS_DEVIATION_DEGREES: f64 = 3.0;
/// The v0.1 drive: 5 m/s, weaving about due west with amplitude 1.5 rad and period 20 s.
const WEAVE: Weave = Weave {
    speed: 5.0,
    amplitude: 1.5,
    period: 20.0,
    first_crossing: 2.0,
};
/// Prior standard deviations: position (m) and heading (degrees).
const PRIOR_DEVIATION: (f64, f64) = (2.0, 5.0);
/// Offset from the seed for the stream of delays, so they do not share the truth's draws.
const DELAY_SEED_OFFSET: u64 = 0x5eed_0030;
/// The largest difference, in a mean (tangent norm) or a covariance entry, that counts as equal.
const EXACT_TOLERANCE: f64 = 1e-9;
/// The errors and the along-track bias are averaged from this time on, in seconds, so they compare
/// the strategies in steady state. For the first $\tau_{\max}$ the delayed horizon has fused
/// nothing and its output is the prior dead-reckoned, which the figures show; 5 s covers the
/// sweep's 3 s delay and the EKF's convergence after it.
const WARM_UP: f64 = 5.0;
/// Applying fixes on arrival must lag the truth along the track by at least this fraction of
/// $v \bar\tau$, the distance driven during the mean delay.
///
/// On a straight drive the lag is the whole of $v \bar\tau$. On the weave it is about 60%: the
/// EKF averages the lag over its time constant while the track turns under it.
const MINIMUM_BIAS_FRACTION: f64 = 0.25;
/// Rollback and the reference must stay within this fraction of $v \bar\tau$ along the track.
const MAXIMUM_UNBIASED_FRACTION: f64 = 0.1;

/// The main scenario's longest delay $\tau_{\max} = 300$ ms, in odometry ticks.
const DELAY_TICKS: usize = 30;
/// The sweep's longer delays, 1 s and 3 s, in odometry ticks.
const LONG_DELAY_TICKS: usize = 100;
/// See [`LONG_DELAY_TICKS`].
const LONGEST_DELAY_TICKS: usize = 300;

// --8<-- [start:sizing]
/// Rollback history for delays up to $\tau_{\max}$: every step after the oldest pending fix's
/// stamp, so that fix can still be rolled back to.
///
/// ```math
/// N = \underbrace{\tau_{\max} / \Delta t}_{\text{predicts}}
///   + \underbrace{\tau_{\max} / \Delta t_e}_{\text{compass updates}}
///   + \underbrace{\tau_{\max} / \Delta t_e}_{\text{fixes already in}}
/// ```
///
/// with $\Delta t = 10$ ms the odometry step and $\Delta t_e = 100$ ms the epoch.
const fn rollback_capacity(delay_ticks: usize) -> usize {
    let epochs = delay_ticks.saturating_div(TICKS_PER_EPOCH);
    delay_ticks.saturating_add(epochs.saturating_mul(2))
}

/// Measurement slots for the delayed horizon: the compass readings and the fixes that have
/// arrived but are newer than the delayed filter, at most $2 \tau_{\max} / \Delta t_e$.
const fn measurement_slots(delay_ticks: usize) -> usize {
    delay_ticks.saturating_div(TICKS_PER_EPOCH).saturating_mul(2)
}
// --8<-- [end:sizing]

// --8<-- [start:models]
/// A reading the wrappers store and replay: a GNSS fix or a compass heading.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reading {
    /// A GNSS position fix, $z = p + v$.
    Gnss(Vector2<f64>),
    /// A compass heading, $z = \theta \boxplus v$.
    Compass(So2<f64>),
}

/// How the wrappers predict and update the navigation EKF: the v0.1 models, unchanged.
#[derive(Clone, Copy, Debug)]
struct Navigation {
    /// Odometry, with the reading noise and slip in its process noise.
    unicycle: Unicycle,
    /// GNSS position.
    gnss: Gnss,
    /// Compass heading.
    compass: Compass,
}

// `fusion::Models` is not a model trait. It is the recipe a wrapper replays: which process model
// predicts the filter, and which measurement model each stored reading goes to. Both methods
// forward to the EKF's own `predict` and `update` with the v0.1 models.
//
// The report is what an update has to tell the caller: here, the NIS of a GNSS fix, which the
// example scores.
impl Models<Ekf<Pose>> for Navigation {
    type Input = Odometry;
    type Measurement = Reading;
    type Report = Option<f64>;

    fn predict(&self, filter: &mut Ekf<Pose>, odometry: &Odometry) -> Result<(), FilterError> {
        filter.predict(&self.unicycle, odometry)
    }

    fn update(&self, filter: &mut Ekf<Pose>, reading: &Reading) -> Result<Option<f64>, FilterError> {
        match reading {
            Reading::Gnss(fix) => filter.update(&self.gnss, fix).map(|report| Some(report.nis())),
            Reading::Compass(heading) => filter.update(&self.compass, heading).map(|_| None),
        }
    }
}

// The delayed horizon's output predictor carries a point estimate, with no covariance, from the
// delayed filter's time to the present. It needs only the process model's mean.
impl PropagateEstimate<Ekf<Pose>> for Navigation {
    /// The output predictor's step, the unicycle's mean: $\hat x \leftarrow f(\hat x, \tilde u)$.
    fn propagate(&self, state: &Pose, odometry: &Odometry) -> Result<Pose, FilterError> {
        Ok(self.unicycle.transition(state, odometry))
    }
}
// --8<-- [end:models]

/// The NIS of each GNSS fix a strategy has reported, with the tick the fix is stamped at.
type Innovations = Vec<(usize, f64)>;

/// What to do with each report: keep the NIS of a fix, with its stamp.
fn score(innovations: &mut Innovations) -> impl FnMut(Option<f64>, usize) {
    |nis, stamp| innovations.extend(nis.map(|nis| (stamp, nis)))
}

/// What a strategy does with each tick's readings. It adds the NIS of each fix to `innovations`
/// when it has the final value.
trait Strategy {
    /// Predicts to `tick` with the odometry reading that ends there.
    ///
    /// Returns the number of buffered readings the strategy rejected on the way.
    fn odometry(
        &mut self,
        navigation: &Navigation,
        odometry: &Odometry,
        tick: usize,
        innovations: &mut Innovations,
    ) -> Result<usize, FilterError>;

    /// Takes a reading stamped at tick `stamp`: a compass heading at the present, or a GNSS fix.
    fn reading(
        &mut self,
        navigation: &Navigation,
        reading: Reading,
        stamp: usize,
        innovations: &mut Innovations,
    ) -> Result<(), FilterError>;

    /// Ends the run: adds the fixes not reported yet.
    fn finish(&mut self, innovations: &mut Innovations);

    /// The estimate at the present, with its covariance if the strategy has one there.
    fn present(&self) -> (Pose, Option<Matrix3<f64>>);
}

/// The plain EKF: on arrival or the reference, depending on when it is handed the fixes. It takes
/// every reading at once, and just once.
impl Strategy for Ekf<Pose> {
    fn odometry(
        &mut self,
        navigation: &Navigation,
        odometry: &Odometry,
        _tick: usize,
        _innovations: &mut Innovations,
    ) -> Result<usize, FilterError> {
        navigation.predict(self, odometry).map(|()| 0)
    }

    fn reading(
        &mut self,
        navigation: &Navigation,
        reading: Reading,
        stamp: usize,
        innovations: &mut Innovations,
    ) -> Result<(), FilterError> {
        score(innovations)(navigation.update(self, &reading)?, stamp);
        Ok(())
    }

    fn finish(&mut self, _innovations: &mut Innovations) {}

    fn present(&self) -> (Pose, Option<Matrix3<f64>>) {
        (*self.belief().mean(), Some(self.belief().covariance().dense()))
    }
}

// --8<-- [start:rollback]
// Rollback owns the EKF and the models, so its calls take the input or the reading and a time
// stamp, and no model. Each may replay fixes it has applied before, so the NIS comes through a
// closure, once per fix, when no older fix can change it any more.
impl<const N: usize> Strategy for Rollback<Ekf<Pose>, Navigation, usize, N> {
    fn odometry(
        &mut self,
        _navigation: &Navigation,
        odometry: &Odometry,
        tick: usize,
        innovations: &mut Innovations,
    ) -> Result<usize, FilterError> {
        self.predict_with(*odometry, tick, score(innovations)).map(|()| 0)
    }

    /// A fix stamped in the past rolls the EKF back to `stamp`, applies it and replays.
    fn reading(
        &mut self,
        _navigation: &Navigation,
        reading: Reading,
        stamp: usize,
        innovations: &mut Innovations,
    ) -> Result<(), FilterError> {
        self.update_with(reading, stamp, score(innovations))
    }

    /// No fix is still to come, so those in the history are final too.
    fn finish(&mut self, innovations: &mut Innovations) {
        self.flush(score(innovations));
    }

    fn present(&self) -> (Pose, Option<Matrix3<f64>>) {
        (*self.belief().mean(), Some(self.belief().covariance().dense()))
    }
}
// --8<-- [end:rollback]

// --8<-- [start:horizon]
// The delayed horizon is stepped once per tick with that tick's odometry. Readings are handed
// over as they arrive and wait in its buffer. Each is fused once, and its NIS is final then.
impl<const D: usize, const K: usize> Strategy for DelayedHorizon<Ekf<Pose>, Navigation, usize, D, K> {
    fn odometry(
        &mut self,
        _navigation: &Navigation,
        odometry: &Odometry,
        tick: usize,
        innovations: &mut Innovations,
    ) -> Result<usize, FilterError> {
        self.step_with(*odometry, tick, score(innovations))
            .map(|report| report.rejected)
    }

    /// A reading waits in the buffer until the delayed EKF reaches `stamp`. One that arrives just
    /// then is fused at once.
    fn reading(
        &mut self,
        _navigation: &Navigation,
        reading: Reading,
        stamp: usize,
        innovations: &mut Innovations,
    ) -> Result<(), FilterError> {
        self.measure_with(reading, stamp, score(innovations))
    }

    /// The drive runs on for $\tau_{\max}$ after the last fix, so the delayed EKF has fused them all.
    fn finish(&mut self, _innovations: &mut Innovations) {}

    /// The output predictor's point estimate; the EKF's covariance is $\tau_{\max}$ old.
    fn present(&self) -> (Pose, Option<Matrix3<f64>>) {
        (*self.output(), None)
    }
}
// --8<-- [end:horizon]

/// One epoch of a drive, at its last tick: the truth and the readings taken then.
#[derive(Clone, Copy, Debug)]
struct Epoch {
    /// Time, in seconds.
    time: f64,
    /// The true pose.
    truth: Pose,
    /// The compass reading.
    heading: So2<f64>,
    /// The GNSS fix, stamped at this tick.
    fix: Vector2<f64>,
}

/// One simulated drive, shared by every strategy.
#[derive(Debug)]
struct Drive {
    /// One reading per tick: entry $i$ takes the filter from tick $i$ to tick $i + 1$.
    odometry: Vec<Odometry>,
    /// The scored epochs. Odometry runs on for $\tau_{\max}$ after the last, until its fix
    /// arrives.
    epochs: Vec<Epoch>,
    /// For each tick, the epochs whose fixes arrive then, in stamp order.
    arrivals: Vec<Vec<usize>>,
    /// The fixes that arrived before the fix stamped one epoch earlier.
    overtaking: u32,
}

/// The tick at which epoch `epoch`'s readings are taken, its last.
const fn stamp(epoch: usize) -> usize {
    epoch.saturating_add(1).saturating_mul(TICKS_PER_EPOCH)
}

/// The models, the truth's motion and the prior.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    /// The filters' models.
    navigation: Navigation,
    /// The truth's motion: the commanded input exactly, up to slip.
    truth_motion: Unicycle,
    /// The prior mean and covariance, the same for every run; each run's truth is drawn from it.
    prior: (Pose, Matrix3<f64>),
}

impl Scenario {
    /// The v0.1 navigation scenario.
    fn new() -> Self {
        let (slip_position, slip_heading) = SLIP_DEVIATION;
        let slip = Matrix3::from_diagonal(&Vector3::new(
            slip_position.powi(2),
            slip_position.powi(2),
            slip_heading.powi(2),
        ));
        let unicycle = Unicycle {
            time_step: ODOMETRY_STEP,
            speed_deviation: SPEED_DEVIATION,
            turn_rate_deviation: TURN_RATE_DEVIATION,
            slip,
        };
        let (position_deviation, heading_deviation) = PRIOR_DEVIATION;
        Self {
            navigation: Navigation {
                unicycle,
                gnss: Gnss {
                    deviation: GNSS_DEVIATION,
                },
                compass: Compass {
                    deviation: COMPASS_DEVIATION_DEGREES.to_radians(),
                },
            },
            truth_motion: Unicycle {
                speed_deviation: 0.0,
                turn_rate_deviation: 0.0,
                ..unicycle
            },
            prior: (
                Pose {
                    position: Vector2::zeros(),
                    heading: WEAVE.initial_heading(),
                },
                Matrix3::from_diagonal(&Vector3::new(
                    position_deviation.powi(2),
                    position_deviation.powi(2),
                    heading_deviation.to_radians().powi(2),
                )),
            ),
        }
    }

    /// Simulates one drive of `scored` epochs, with fixes delayed by $\mathcal{U}(\tau_{\max}/2,
    /// \tau_{\max}]$, rounded up to the next tick.
    fn drive(
        &self,
        simulator: &mut Simulator,
        delays: &mut StdRng,
        scored: usize,
        delay_ticks: usize,
    ) -> Result<Drive, Box<dyn Error>> {
        let shortest = delay_ticks.saturating_div(2).saturating_add(1);
        let ticks = scored.saturating_mul(TICKS_PER_EPOCH).saturating_add(delay_ticks);
        let (prior_mean, prior_covariance) = self.prior;
        let mut truth = prior_mean.boxplus(&simulator.tangent_noise(&prior_mean, &prior_covariance)?);
        let mut odometry = Vec::with_capacity(ticks);
        let mut epochs = Vec::with_capacity(scored);
        let mut arrivals = vec![Vec::new(); ticks.saturating_add(1)];
        let mut arrival_ticks = Vec::with_capacity(scored);
        let mut time = 0.0;
        for tick in 1..=ticks {
            // The truth follows the command and picks up slip; the reading is the command plus
            // the noise the unicycle's Q describes.
            let commanded = WEAVE.command(time + 0.5 * ODOMETRY_STEP);
            truth = simulator.advance(&self.truth_motion, &truth, &commanded)?;
            odometry.push(Odometry {
                speed: SPEED_DEVIATION.mul_add(simulator.standard_normal(), commanded.speed),
                turn_rate: TURN_RATE_DEVIATION.mul_add(simulator.standard_normal(), commanded.turn_rate),
            });
            time += ODOMETRY_STEP;
            if tick.is_multiple_of(TICKS_PER_EPOCH) && epochs.len() < scored {
                // Both sensors read the truth now. The compass reading is delivered now; the fix
                // is stamped now and delivered `arrival - tick` ticks later.
                let fix = simulator.measure(&self.navigation.gnss, &truth)?;
                let heading = simulator.measure(&self.navigation.compass, &truth)?;
                let arrival = tick.saturating_add(delays.random_range(shortest..=delay_ticks));
                arrivals
                    .get_mut(arrival)
                    .ok_or("a fix arrives after the drive ends")?
                    .push(epochs.len());
                arrival_ticks.push(arrival);
                epochs.push(Epoch {
                    time,
                    truth,
                    heading,
                    fix,
                });
            }
        }
        let overtaking = arrival_ticks
            .windows(2)
            .filter(|pair| matches!(pair, [earlier, later] if later < earlier))
            .count();
        Ok(Drive {
            odometry,
            epochs,
            arrivals,
            overtaking: u32::try_from(overtaking)?,
        })
    }
}

/// Runs one strategy through one epoch's ticks: predict, then the compass at the epoch's last
/// tick, then the fixes due. A strategy `on_time` gets each fix at its stamp; the others get the
/// fixes that arrive at each tick.
///
/// Returns the number of readings the strategy rejected.
fn advance<S: Strategy>(
    strategy: &mut S,
    navigation: &Navigation,
    drive: &Drive,
    epoch: usize,
    on_time: bool,
    innovations: &mut Innovations,
) -> Result<usize, Box<dyn Error>> {
    let last = stamp(epoch);
    let first = last.saturating_sub(TICKS_PER_EPOCH).saturating_add(1);
    let mut rejected = 0_usize;
    for tick in first..=last {
        // Predict to this tick with the odometry reading that ends there.
        let odometry = tick
            .checked_sub(1)
            .and_then(|index| drive.odometry.get(index))
            .ok_or("no odometry for this tick")?;
        rejected = rejected.saturating_add(strategy.odometry(navigation, odometry, tick, innovations)?);
        let reading = drive.epochs.get(epoch).filter(|_| tick == last);
        if let Some(reading) = reading {
            strategy.reading(navigation, Reading::Compass(reading.heading), tick, innovations)?;
            if on_time {
                strategy.reading(navigation, Reading::Gnss(reading.fix), tick, innovations)?;
            }
        }
        // The late fixes that reach the filter at this tick, each with the stamp of when it was
        // taken. What a strategy does with that stamp is the whole difference between them.
        if !on_time {
            for &index in drive.arrivals.get(tick).into_iter().flatten() {
                let fix = drive.epochs.get(index).ok_or("an arrival with no fix")?.fix;
                strategy.reading(navigation, Reading::Gnss(fix), stamp(index), innovations)?;
            }
        }
    }
    Ok(rejected)
}

/// The largest difference between two EKF beliefs: of the means on the manifold, or of a
/// covariance entry.
fn difference(first: &Ekf<Pose>, second: &Ekf<Pose>) -> f64 {
    let mean = first.belief().mean().boxminus(second.belief().mean()).norm();
    let covariance = (first.belief().covariance().dense() - second.belief().covariance().dense()).amax();
    mean.max(covariance)
}

/// Accumulators for one strategy.
#[derive(Debug)]
struct Metrics {
    /// NEES, where the strategy has a covariance at the present, and the runtime per epoch.
    estimate: MonteCarlo,
    /// GNSS NIS, by fix.
    gnss: MonteCarlo,
    /// Per epoch, summed over runs: the along-track error and the squared position error.
    per_epoch: Vec<(f64, f64)>,
    /// After [`WARM_UP`]: sums of the squared position error, the squared heading error and the
    /// along-track error, and the count.
    sums: (f64, f64, f64, f64),
}

impl Metrics {
    /// Empty accumulators.
    fn new(options: &Options, epochs: usize) -> Self {
        Self {
            estimate: MonteCarlo::new(options.runs, options.steps),
            gnss: MonteCarlo::new(options.runs, options.steps),
            per_epoch: vec![(0.0, 0.0); epochs],
            sums: (0.0, 0.0, 0.0, 0.0),
        }
    }

    /// Records the present estimate against the truth at epoch `epoch`, at `time` seconds.
    ///
    /// The along-track error is the position error projected on the true heading,
    /// $(\hat p - p) \cdot (\cos\theta, \sin\theta)$: negative when the estimate lags behind.
    fn record(
        &mut self,
        epoch: usize,
        time: f64,
        present: &(Pose, Option<Matrix3<f64>>),
        truth: &Pose,
    ) -> Result<(), FilterError> {
        let (estimate, covariance) = present;
        if let Some(covariance) = covariance {
            self.estimate.record_estimate(epoch, estimate, covariance, truth)?;
        }
        let error = estimate.boxminus(truth);
        let position_error = error.fixed_rows::<2>(0);
        let heading = truth.heading.radians();
        let along_track = position_error.dot(&Vector2::new(heading.cos(), heading.sin()));
        if let Some(sums) = self.per_epoch.get_mut(epoch) {
            sums.0 += along_track;
            sums.1 += position_error.norm_squared();
        }
        if time < WARM_UP {
            return Ok(());
        }
        self.sums.0 += position_error.norm_squared();
        self.sums.1 += error.z.powi(2);
        self.sums.2 += along_track;
        self.sums.3 += 1.0;
        Ok(())
    }

    /// Position RMSE (m), heading RMSE (rad) and mean along-track error (m), after [`WARM_UP`].
    fn errors(&self) -> (f64, f64, f64) {
        let (position, heading, along_track, count) = self.sums;
        ((position / count).sqrt(), (heading / count).sqrt(), along_track / count)
    }
}

/// The bytes each strategy keeps: the plain EKF, and the two wrappers with their buffers.
#[derive(Clone, Copy, Debug)]
struct Memory {
    /// `Ekf<Pose>`.
    filter: usize,
    /// `Rollback` with its history of `N` snapshots.
    rollback: usize,
    /// `DelayedHorizon` with its `D` inputs and output states and `K` measurement slots.
    horizon: usize,
}

/// Everything one delay setting produced.
#[derive(Debug)]
struct Outcome {
    /// $\tau_{\max}$, in odometry ticks.
    delay_ticks: usize,
    /// Rollback's history `N` and the delayed horizon's measurement slots `K`.
    capacities: (usize, usize),
    /// Applying fixes on arrival.
    on_arrival: Metrics,
    /// The rollback wrapper.
    rollback: Metrics,
    /// The delayed-horizon estimator's output.
    horizon: Metrics,
    /// Every fix at its stamp.
    reference: Metrics,
    /// Each strategy's size.
    memory: Memory,
    /// Fixes that overtook the one before, over every run.
    overtaking: u32,
    /// Readings the delayed horizon rejected, over every run.
    rejected: usize,
    /// Whether both wrappers reported the reference's NIS for every fix, bit for bit, in every run.
    same_innovations: bool,
    /// The largest difference between rollback and the reference once every fix is in.
    rollback_difference: f64,
    /// The largest difference between the delayed EKF and the reference at the delayed time.
    horizon_difference: f64,
    /// The time of each scored epoch, in seconds, for the figures.
    epoch_times: Vec<f64>,
}

impl Outcome {
    /// $\bar\tau$, the mean delay, in seconds: fixes arrive $\tau_{\max}/2 + 1$ to $\tau_{\max}$
    /// ticks late.
    fn mean_delay(&self) -> f64 {
        let shortest = self.delay_ticks.saturating_div(2).saturating_add(1);
        let total = u32::try_from(shortest.saturating_add(self.delay_ticks)).map_or(f64::NAN, f64::from);
        0.5 * total * ODOMETRY_STEP
    }

    /// $\tau_{\max}$, in seconds.
    fn longest_delay(&self) -> f64 {
        u32::try_from(self.delay_ticks).map_or(f64::NAN, f64::from) * ODOMETRY_STEP
    }

    /// The strategies in printing order, with their names.
    const fn strategies(&self) -> [(&'static str, &Metrics); 4] {
        [
            ("on arrival", &self.on_arrival),
            ("rollback", &self.rollback),
            ("delayed horizon", &self.horizon),
            ("reference", &self.reference),
        ]
    }
}

/// Runs every strategy on `options.runs` drives with fixes up to `D` ticks late.
///
/// `N` and `K` size the wrappers; [`rollback_capacity`] and [`measurement_slots`] give them.
fn experiment<const D: usize, const N: usize, const K: usize>(
    scenario: &Scenario,
    options: &Options,
    write_csv: bool,
) -> Result<Outcome, Box<dyn Error>> {
    let scored = usize::try_from(options.steps)?;
    let mut outcome = Outcome {
        delay_ticks: D,
        capacities: (N, K),
        on_arrival: Metrics::new(options, scored),
        rollback: Metrics::new(options, scored),
        horizon: Metrics::new(options, scored),
        reference: Metrics::new(options, scored),
        // --8<-- [start:memory]
        memory: Memory {
            filter: size_of::<Ekf<Pose>>(),
            rollback: size_of::<Rollback<Ekf<Pose>, Navigation, usize, N>>(),
            horizon: size_of::<DelayedHorizon<Ekf<Pose>, Navigation, usize, D, K>>(),
        },
        // --8<-- [end:memory]
        overtaking: 0,
        rejected: 0,
        same_innovations: true,
        rollback_difference: 0.0,
        horizon_difference: 0.0,
        epoch_times: Vec::new(),
    };
    for run in 0..options.runs {
        // Each run has its own streams, so the three delay settings see the same truths.
        let mut simulator = Simulator::new(options.seed.wrapping_add(u64::from(run)));
        let mut delays = StdRng::seed_from_u64((options.seed ^ DELAY_SEED_OFFSET).wrapping_add(u64::from(run)));
        let drive = scenario.drive(&mut simulator, &mut delays, scored, D)?;
        outcome.overtaking = outcome.overtaking.saturating_add(drive.overtaking);
        let csv = if write_csv {
            Some(Csv::create("navigation_delayed", &format!("run-{run}.csv"), &COLUMNS)?)
        } else {
            None
        };
        run_drive::<D, N, K>(scenario, &drive, run, csv, &mut outcome)?;
    }
    Ok(outcome)
}

/// The four filters that follow one drive.
struct Strategies<const D: usize, const N: usize, const K: usize> {
    /// The plain EKF, handed each fix when it arrives.
    on_arrival: Ekf<Pose>,
    /// The EKF inside the rollback wrapper, with a history of `N` steps.
    rollback: Rollback<Ekf<Pose>, Navigation, usize, N>,
    /// The EKF inside the delayed-horizon estimator, `D` ticks behind, with `K` measurement slots.
    horizon: DelayedHorizon<Ekf<Pose>, Navigation, usize, D, K>,
    /// The plain EKF, handed each fix at its stamp.
    reference: Ekf<Pose>,
    /// What each has reported so far, in printing order.
    innovations: [Innovations; 4],
}

impl<const D: usize, const N: usize, const K: usize> Strategies<D, N, K> {
    /// Starts the four strategies from the same prior, at tick 0.
    fn new(scenario: &Scenario) -> Result<Self, FilterError> {
        let navigation = scenario.navigation;
        let (prior_mean, prior_covariance) = scenario.prior;
        // --8<-- [start:strategies]
        let start = Ekf::new(prior_mean, Dense::new(prior_covariance)?)?;
        let on_arrival = start.clone();
        // Each wrapper takes the filter, the models and the time the filter is at.
        let rollback = Rollback::<_, _, usize, N>::new(start.clone(), navigation, 0);
        let horizon = DelayedHorizon::<_, _, usize, D, K>::new(start.clone(), navigation, 0)?;
        let reference = start;
        // --8<-- [end:strategies]
        Ok(Self {
            on_arrival,
            rollback,
            horizon,
            reference,
            innovations: [const { Vec::new() }; 4],
        })
    }

    /// Advances every strategy through one epoch of the drive, each timed for the runtime column.
    fn step(
        &mut self,
        navigation: &Navigation,
        drive: &Drive,
        epoch: usize,
        outcome: &mut Outcome,
    ) -> Result<(), Box<dyn Error>> {
        let [on_arrival, rollback, horizon, reference] = &mut self.innovations;
        outcome
            .on_arrival
            .estimate
            .time(|| advance(&mut self.on_arrival, navigation, drive, epoch, false, on_arrival))?;
        // The reference is the only strategy handed its fixes on time.
        outcome
            .reference
            .estimate
            .time(|| advance(&mut self.reference, navigation, drive, epoch, true, reference))?;
        outcome
            .rollback
            .estimate
            .time(|| advance(&mut self.rollback, navigation, drive, epoch, false, rollback))?;
        let rejected = outcome
            .horizon
            .estimate
            .time(|| advance(&mut self.horizon, navigation, drive, epoch, false, horizon))?;
        outcome.rejected = outcome.rejected.saturating_add(rejected);
        Ok(())
    }

    /// Ends the run and records the GNSS NIS of every fix, once for each strategy. The two wrappers
    /// must report what the reference does: each fix once, in order of time, with the NIS it has when
    /// every fix is in its place.
    fn finish(&mut self, outcome: &mut Outcome) {
        let [on_arrival, rollback, horizon, reference] = &mut self.innovations;
        self.on_arrival.finish(on_arrival);
        self.rollback.finish(rollback);
        self.horizon.finish(horizon);
        self.reference.finish(reference);
        outcome.same_innovations &= rollback == reference && horizon == reference;
        let metrics = [
            &mut outcome.on_arrival,
            &mut outcome.rollback,
            &mut outcome.horizon,
            &mut outcome.reference,
        ];
        for (metrics, innovations) in metrics.into_iter().zip(&self.innovations) {
            for &(stamp, nis) in innovations {
                // The inverse of `stamp`: the epoch whose last tick it is.
                let epoch = stamp.saturating_div(TICKS_PER_EPOCH).saturating_sub(1);
                metrics.gnss.record_nis(epoch, nis, 2);
            }
        }
    }

    /// Each strategy's estimate at the present, in printing order.
    fn presents(&self) -> [(Pose, Option<Matrix3<f64>>); 4] {
        [
            Strategy::present(&self.on_arrival),
            Strategy::present(&self.rollback),
            Strategy::present(&self.horizon),
            Strategy::present(&self.reference),
        ]
    }
}

/// Runs the four strategies through one drive, recording into `outcome`.
fn run_drive<const D: usize, const N: usize, const K: usize>(
    scenario: &Scenario,
    drive: &Drive,
    run: u32,
    mut csv: Option<Csv>,
    outcome: &mut Outcome,
) -> Result<(), Box<dyn Error>> {
    let navigation = scenario.navigation;
    let mut strategies = Strategies::<D, N, K>::new(scenario)?;
    let lag = D.saturating_div(TICKS_PER_EPOCH);
    let mut reference_history: Vec<Ekf<Pose>> = Vec::with_capacity(drive.epochs.len());
    // Odometry runs on past the last scored epoch, until the last fix has arrived.
    let epochs = drive.odometry.len().saturating_div(TICKS_PER_EPOCH);
    for epoch in 0..epochs {
        // Filter: every strategy takes this epoch's ticks and the readings due in them.
        strategies.step(&navigation, drive, epoch, outcome)?;

        // The delayed EKF has every fix stamped up to its time, in the reference's order, so it is
        // the reference `lag` epochs ago.
        if let Some(past) = epoch.checked_sub(lag).and_then(|past| reference_history.get(past)) {
            if strategies.horizon.delayed_time() != stamp(epoch.saturating_sub(lag)) {
                return Err("the delayed EKF is not at the expected time".into());
            }
            outcome.horizon_difference = outcome
                .horizon_difference
                .max(difference(strategies.horizon.filter(), past));
        }
        reference_history.push(strategies.reference.clone());

        // Score: each strategy's estimate at the present against the truth, while there is one.
        let Some(reading) = drive.epochs.get(epoch) else {
            continue;
        };
        let presents = strategies.presents();
        let metrics = [
            &mut outcome.on_arrival,
            &mut outcome.rollback,
            &mut outcome.horizon,
            &mut outcome.reference,
        ];
        for (metrics, present) in metrics.into_iter().zip(&presents) {
            metrics.record(epoch, reading.time, present, &reading.truth)?;
        }
        if let Some(csv) = csv.as_mut() {
            csv.row(&csv_row(reading, &presents))?;
        }
        if run == 0 {
            outcome.epoch_times.push(reading.time);
        }
    }
    // Every fix is in: rollback has applied each at its stamp, as the reference did.
    outcome.rollback_difference = outcome
        .rollback_difference
        .max(difference(strategies.rollback.filter(), &strategies.reference));
    strategies.finish(outcome);
    if let Some(csv) = csv {
        csv.finish()?;
    }
    Ok(())
}

/// One CSV row: the time and the truth, then each strategy's pose.
fn csv_row(reading: &Epoch, presents: &[(Pose, Option<Matrix3<f64>>); 4]) -> Vec<f64> {
    let mut row = vec![
        reading.time,
        reading.truth.position.x,
        reading.truth.position.y,
        reading.truth.heading.radians(),
    ];
    row.extend(
        presents
            .iter()
            .flat_map(|(pose, _)| [pose.position.x, pose.position.y, pose.heading.radians()]),
    );
    row
}

/// The CSV columns, one row per epoch.
const COLUMNS: [&str; 16] = [
    "time",
    "true_x",
    "true_y",
    "true_heading",
    "on_arrival_x",
    "on_arrival_y",
    "on_arrival_heading",
    "rollback_x",
    "rollback_y",
    "rollback_heading",
    "horizon_x",
    "horizon_y",
    "horizon_heading",
    "reference_x",
    "reference_y",
    "reference_heading",
];

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 30,
        runs: 100,
        steps: 600,
        figure: false,
    })?;
    let scenario = Scenario::new();
    // --8<-- [start:sweep]
    let short = experiment::<DELAY_TICKS, { rollback_capacity(DELAY_TICKS) }, { measurement_slots(DELAY_TICKS) }>(
        &scenario, &options, true,
    )?;
    let long = experiment::<
        LONG_DELAY_TICKS,
        { rollback_capacity(LONG_DELAY_TICKS) },
        { measurement_slots(LONG_DELAY_TICKS) },
    >(&scenario, &options, false)?;
    let longest = experiment::<
        LONGEST_DELAY_TICKS,
        { rollback_capacity(LONGEST_DELAY_TICKS) },
        { measurement_slots(LONGEST_DELAY_TICKS) },
    >(&scenario, &options, false)?;
    // --8<-- [end:sweep]
    print_main(&short);
    print_sweep(&[&short, &long, &longest]);
    if options.figure {
        for path in figures(&short, &[&short, &long, &longest], options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&short, &[&short, &long, &longest])
}

/// Prints the main scenario: the harness rows, errors, memory and the exactness checks.
fn print_main(outcome: &Outcome) {
    let distance = WEAVE.speed * outcome.mean_delay();
    println!(
        "GNSS delayed U({:.0}, {:.0}] ms, mean τ̄ = {:.0} ms; {} fixes overtook the one before",
        500.0 * outcome.longest_delay(),
        1000.0 * outcome.longest_delay(),
        1000.0 * outcome.mean_delay(),
        outcome.overtaking,
    );
    println!("{}", Summary::HEADER);
    for (name, metrics) in outcome.strategies() {
        println!("{}", metrics.estimate.summary(name));
        if !metrics.gnss.summary("").nis.mean.is_nan() {
            println!("{}", metrics.gnss.summary("  GNSS"));
        }
    }
    for (name, metrics) in outcome.strategies() {
        let (position, heading, along_track) = metrics.errors();
        println!(
            "  {name}: after {WARM_UP} s, position RMSE {position:.3} m, heading RMSE {:.3}°, mean along-track error \
             {along_track:+.3} m",
            heading.to_degrees(),
        );
    }
    println!(
        "  -v τ̄ = {:+.3} m, the distance driven during the mean delay",
        -distance
    );
    let (history, slots) = outcome.capacities;
    let memory = outcome.memory;
    println!(
        "memory: EKF {} B; rollback, N = {history}: {} B; delayed horizon, D = {}, K = {slots}: {} B",
        memory.filter, memory.rollback, outcome.delay_ticks, memory.horizon,
    );
    println!(
        "rollback ends every run on the reference's belief: largest difference {:.1e}",
        outcome.rollback_difference
    );
    println!(
        "the delayed EKF is the reference {:.0} ms earlier: largest difference {:.1e}",
        1000.0 * outcome.longest_delay(),
        outcome.horizon_difference
    );
    println!(
        "both wrappers report each fix once, with the reference's NIS: {}",
        if outcome.same_innovations { "yes" } else { "no" }
    );
}

/// Prints the sweep over the longest delay: position RMSE, memory and runtime per epoch.
fn print_sweep(outcomes: &[&Outcome]) {
    println!();
    println!(
        "sweep: position RMSE after {WARM_UP} s for each strategy; memory and time per epoch for the two wrappers"
    );
    println!(
        "τ_max    on arrival  rollback  delayed horizon  reference    rollback B  horizon B    rollback µs  horizon µs"
    );
    let micros = |metrics: &Metrics| {
        metrics
            .estimate
            .summary("")
            .runtime_per_step
            .map_or(f64::NAN, |duration| duration.as_secs_f64() * 1e6)
    };
    for outcome in outcomes {
        let [on_arrival, rollback, horizon, reference] = outcome.strategies().map(|(_, metrics)| metrics.errors().0);
        println!(
            "{:4.1} s  {on_arrival:9.3} m  {rollback:6.3} m  {horizon:13.3} m  {reference:7.3} m  {:12}  {:9}  {:13.2}  \
             {:10.2}",
            outcome.longest_delay(),
            outcome.memory.rollback,
            outcome.memory.horizon,
            micros(&outcome.rollback),
            micros(&outcome.horizon),
        );
    }
}

/// The figures: the run-averaged along-track error and position RMSE per epoch, and the sweep.
fn figures(main: &Outcome, sweep: &[&Outcome], runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let runs = f64::from(runs);
    let times = &main.epoch_times;
    let colors = [Color::Orange, Color::Blue, Color::Green, Color::Black];
    let mut along_track = Figure::new("time (s)", "along-track error (m), averaged over runs")
        .line(
            "-v τ̄",
            Color::Grey,
            times.iter().map(|&time| (time, -WEAVE.speed * main.mean_delay())),
        )
        .legend(Corner::LowerRight);
    let mut error = Figure::new("time (s)", "position RMSE over runs (m)").legend(Corner::UpperRight);
    for ((name, metrics), color) in main.strategies().into_iter().zip(colors) {
        along_track = along_track.line(
            name,
            color,
            times
                .iter()
                .zip(&metrics.per_epoch)
                .map(|(&time, &(sum, _))| (time, sum / runs)),
        );
        error = error.line(
            name,
            color,
            times
                .iter()
                .zip(&metrics.per_epoch)
                .map(|(&time, &(_, squared))| (time, (squared / runs).sqrt())),
        );
    }
    let mut delay = Figure::new("longest delay τ_max (s)", "position RMSE (m)");
    for (index, color) in [(1, Color::Blue), (2, Color::Green), (3, Color::Black)] {
        let points: Vec<(f64, f64)> = sweep
            .iter()
            .filter_map(|outcome| {
                let (_, metrics) = outcome.strategies().into_iter().nth(index)?;
                Some((outcome.longest_delay(), metrics.errors().0))
            })
            .collect();
        let name = main.strategies().into_iter().nth(index).map_or("", |(name, _)| name);
        delay = delay.line(name, color, points);
    }
    Ok(vec![
        along_track.save("navigation_delayed_along_track")?,
        error.save("navigation_delayed_error")?,
        delay.save("navigation_delayed_sweep")?,
    ])
}

/// Fails unless the strategies behave as the design says they must.
///
/// - Rollback is exact: once every fix is in, its belief is the reference's, at every delay.
/// - The delayed EKF is exact at its own time: the reference $\tau_{\max}$ earlier.
/// - Both report every fix once, with the NIS the reference has for it.
/// - Neither wrapper rejects a reading, so the capacities from [`rollback_capacity`] and
///   [`measurement_slots`] suffice.
/// - Some fixes arrive out of order, so the scenario tests that.
/// - The reference is consistent, and rollback is at every delay: mean NEES inside the bounds for
///   a single step, as in the v0.1 navigation example.
/// - Applying fixes on arrival lags along the track by a good fraction of $v \bar\tau$, and
///   rollback and the reference do not.
fn check(main: &Outcome, sweep: &[&Outcome]) -> Result<(), Box<dyn Error>> {
    for outcome in sweep {
        let delay = outcome.longest_delay();
        if !(..=EXACT_TOLERANCE).contains(&outcome.rollback_difference) {
            return Err(format!(
                "τ_max {delay} s: rollback ends {:.1e} from the reference",
                outcome.rollback_difference
            )
            .into());
        }
        if !(..=EXACT_TOLERANCE).contains(&outcome.horizon_difference) {
            return Err(format!(
                "τ_max {delay} s: the delayed EKF is {:.1e} from the reference",
                outcome.horizon_difference
            )
            .into());
        }
        if !outcome.same_innovations {
            return Err(format!("τ_max {delay} s: a wrapper's NIS of a fix is not the reference's").into());
        }
        if outcome.rejected > 0 {
            return Err(format!(
                "τ_max {delay} s: the delayed horizon rejected {} readings",
                outcome.rejected
            )
            .into());
        }
        let nees = outcome.rollback.estimate.summary("").nees;
        let (lower, upper) = nees.bounds;
        if !(lower..=upper).contains(&nees.mean) {
            return Err(format!(
                "τ_max {delay} s: rollback mean NEES {:.3} outside [{lower:.3}, {upper:.3}]",
                nees.mean
            )
            .into());
        }
    }
    if main.overtaking == 0 {
        return Err("no fix arrived out of order, so the scenario tests nothing".into());
    }
    let nees = main.reference.estimate.summary("").nees;
    let (lower, upper) = nees.bounds;
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!("reference mean NEES {:.3} outside [{lower:.3}, {upper:.3}]", nees.mean).into());
    }
    let distance = WEAVE.speed * main.mean_delay();
    let (_, _, on_arrival_bias) = main.on_arrival.errors();
    if !(..-MINIMUM_BIAS_FRACTION * distance).contains(&on_arrival_bias) {
        return Err(format!(
            "applying fixes on arrival lags {on_arrival_bias:+.3} m along the track, less than {:.0}% of v τ̄ = \
             {distance:.3} m",
            100.0 * MINIMUM_BIAS_FRACTION
        )
        .into());
    }
    for (name, metrics) in [("reference", &main.reference), ("rollback", &main.rollback)] {
        let (_, _, bias) = metrics.errors();
        if !(..MAXIMUM_UNBIASED_FRACTION * distance).contains(&bias.abs()) {
            return Err(format!("{name} is biased {bias:+.3} m along the track").into());
        }
    }
    Ok(())
}
