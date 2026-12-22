//! Attitude estimation (an AHRS) on $SO(3)$: an EKF with the right and with the left perturbation,
//! on the same data.
//!
//! A gyroscope at 100 Hz drives the prediction; an accelerometer and a magnetometer correct it at
//! 10 Hz. The body cones slowly, tumbles through a full turn (so its rotation passes through π),
//! then cones again, with bursts of linear acceleration that the accelerometer update must reject.
//! Three filters run on each simulated flight: `So3<Right>` and `So3<Left>` with both sensors, and
//! `So3<Left>` with the magnetometer switched off after 5 s. See `docs/examples/attitude.md`.
//!
//! # The models
//!
//! The models are defined in `estimate-examples/src/attitude.rs`, where each `impl` block is the
//! code you would write for a model of your own:
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `Gyroscope` | the process, $f(R, \tilde\omega) = R \operatorname{Exp}(\tilde\omega \Delta t)$ and $Q$, with the gyro reading as its input | `ProcessModel` (the input type) and `GaussianProcess` (`transition`, `process_noise`), once for either side; `LinearizeProcess` (`transition_jacobian`), once per side |
//! | `VectorSensor` | a known world vector seen in the body frame, $h(R) = R^\top \mathbf{v}$ and $R$; built twice, as the accelerometer and as the magnetometer | `MeasurementModel` (the measurement type) and `GaussianMeasurement` (`observe`, `measurement_noise`), once for either side; `LinearizeMeasurement` (`observation_jacobian`), once per side |
//!
//! The state type, `So3<f64, Right>` or `So3<f64, Left>`, is the library's. It implements
//! `Manifold`, which is where $\boxplus$ and $\boxminus$ for a rotation come from; the example
//! writes neither.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `body_rate`, `in_burst` | the true motion and the unmodeled acceleration bursts |
//! | `Models` | the gyroscope, the two vector sensors and the accelerometer gate, built once |
//! | `at_prior` | a filter at the prior, on either side |
//! | `gated_update` | an update that is kept only if its NIS passes the gate |
//! | `Ahrs` | one filter and its metrics: `Ahrs::step` is the predict/update recursion for one epoch, `Ahrs::score` compares the result with the truth |
//! | `Experiment` | the three filters and the simulator: `Experiment::sense` simulates one epoch's readings, `Experiment::fly` is one Monte Carlo run |
//! | `main`, `report` | runs every flight, prints the results, draws the figures and checks them |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example attitude`. It prints the harness summary
//! for each filter and sensor, then attitude errors, accelerometer gating and the yaw deviation.
//! It writes one CSV per run under `target/examples/attitude/`, and `--figure` redraws
//! `docs/examples/figures/attitude_*.svg`. It exits with an error if a filter's mean NEES leaves
//! its bounds, if a sensor's NIS leaves its bounds on too many steps, if the two perturbation sides
//! disagree, if the attitude error jumps at the rotation through π, if an acceleration burst gets
//! through the gate, or if the yaw deviation does not grow without the magnetometer.

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::{chi_squared_bounds, chi_squared_quantile};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, GaussianReport};
use estimate::manifold::Manifold;
use estimate::manifold::so3::{Left, Perturbation, Right, So3};
use estimate::model::{GaussianProcess, LinearizeMeasurement, LinearizeProcess};
use estimate_examples::attitude::{Gyroscope, VectorSensor};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, U3, Vector3};

/// Gyro samples per accelerometer and magnetometer epoch: 100 Hz against 10 Hz.
const GYRO_STEPS_PER_EPOCH: u32 = 10;
/// Seconds between gyro samples, $\Delta t$.
const GYRO_STEP: f64 = 0.01;
/// Gyro rate noise density $\sigma_g$, in rad/s/√Hz.
const GYRO_NOISE_DENSITY: f64 = 0.005;
/// Gravity $g$, in m/s².
const GRAVITY: f64 = 9.81;
/// Accelerometer noise $\sigma_a$, in m/s².
const ACCELEROMETER_DEVIATION: f64 = 0.05;
/// Magnetometer noise $\sigma_m$, on the unit field direction.
const MAGNETOMETER_DEVIATION: f64 = 0.02;
/// Magnetic dip angle $I$, in degrees.
const DIP_DEGREES: f64 = 60.0;
/// The RMS initial attitude error, in degrees; the prior has a third of its square on each axis.
const INITIAL_ERROR_DEGREES: f64 = 30.0;
/// The coning motion's body rate $\lVert\omega\rVert$, in rad/s.
const CONING_RATE: f64 = 0.3;
/// The coning motion's period, in seconds.
const CONING_PERIOD: f64 = 10.0;
/// The tumble: start and duration in seconds. It turns the body through a full turn, so the
/// rotation from the start passes through π.
const TUMBLE: (f64, f64) = (4.0, 4.0);
/// The tumble's body axis, before normalizing.
const TUMBLE_AXIS: [f64; 3] = [1.0, 2.0, 2.0];
/// Acceleration bursts: in each period of this many epochs, the epochs from the second number on
/// carry `BURST_ACCELERATION`. With 10 Hz epochs, a 1 s burst every 10 s, from 9 s.
const BURST_EPOCHS: (u32, u32) = (100, 90);
/// The linear acceleration during a burst, in m/s², in the world frame (East-North-Up).
const BURST_ACCELERATION: [f64; 3] = [1.0, 0.0, 0.0];
/// The accelerometer update is rejected when its NIS exceeds this quantile of $\chi^2_3$.
const GATE_PROBABILITY: f64 = 0.999;
/// The gate is armed from this time on, in seconds. Before it, a large attitude error inflates
/// the NIS through linearization error, and the gate would reject the updates that remove it.
const GATE_ARMED_AFTER: f64 = 2.0;
/// The third filter ignores the magnetometer from this time on, in seconds.
const MAGNETOMETER_CUTOFF: f64 = 5.0;
/// The EKF is overconfident while it converges from the prior; NEES, NIS and the attitude error
/// are judged from this time on, in seconds, and the gate's false alarms are counted from it.
const SETTLED_AFTER: f64 = 5.0;
/// The fraction of steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// The largest allowed change of the attitude error between epochs after convergence, in degrees.
const LARGEST_ERROR_STEP_DEGREES: f64 = 5.0;
/// The largest allowed difference between the right and left estimates, in degrees.
const SIDES_AGREE_DEGREES: f64 = 1e-6;
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 3;

/// The true body rate $\omega(t)$: coning, except during the tumble.
fn body_rate(time: f64) -> Vector3<f64> {
    let (start, duration) = TUMBLE;
    if (start..start + duration).contains(&time) {
        let [x, y, z] = TUMBLE_AXIS;
        Vector3::new(x, y, z).normalize() * (2.0 * PI / duration)
    } else {
        let phase = 2.0 * PI * time / CONING_PERIOD;
        Vector3::new(phase.cos(), phase.sin(), 0.0) * CONING_RATE
    }
}

/// Whether epoch `epoch` (counted from 1, at time `epoch` × 0.1 s) is in an acceleration burst.
fn in_burst(epoch: u32) -> bool {
    let (period, first) = BURST_EPOCHS;
    epoch.checked_rem(period).is_some_and(|offset| offset >= first)
}

/// The rotation as its canonical quaternion, $w \ge 0$: how a truth source outside the filter
/// (a motion-capture system, or Euler angles) would report it.
fn canonical(rotation: &So3<f64, Right>) -> So3<f64, Right> {
    So3::from_rotation_vector(&rotation.rotation_vector())
}

/// The same rotation, with perturbation side `P`.
const fn on_side<P: Perturbation, Q: Perturbation>(rotation: &So3<f64, Q>) -> So3<f64, P> {
    So3::from_unit_quaternion(*rotation.unit_quaternion())
}

/// The attitude error in the body frame, $\hat R \boxminus R$ with the right perturbation, in
/// degrees: the same quantity whatever side the filter uses, so the two are comparable.
fn body_error<P: Perturbation>(estimate: &So3<f64, P>, truth: &So3<f64, Right>) -> Vector3<f64> {
    truth.boxminus(&on_side::<Right, P>(estimate)).map(f64::to_degrees)
}

/// What a filter gets in one epoch.
#[derive(Clone, Debug)]
struct Readings {
    /// The gyro samples.
    rates: Vec<Vector3<f64>>,
    /// The accelerometer reading.
    acceleration: Vector3<f64>,
    /// The magnetometer reading.
    field: Vector3<f64>,
    /// The epoch's time, in seconds.
    time: f64,
    /// Whether the accelerometer reading carries an acceleration burst. The filters are not told;
    /// it is here to score the gate.
    burst: bool,
}

/// The models the filters share.
#[derive(Clone, Copy, Debug)]
struct Models {
    /// Gyro integration.
    gyroscope: Gyroscope,
    /// The accelerometer, measuring $\mathbf{g}_0$.
    accelerometer: VectorSensor,
    /// The magnetometer, measuring $\mathbf{m}_0$.
    magnetometer: VectorSensor,
    /// The accelerometer gate: the NIS above which an update is rejected.
    gate: f64,
}

impl Models {
    /// The scenario's models.
    fn new() -> Result<Self, FilterError> {
        // --8<-- [start:models]
        // The process model. Its parameters are the gyro's sample period and noise density; the
        // gyro's readings arrive later, as the input to each `predict`.
        let gyroscope = Gyroscope {
            time_step: GYRO_STEP,
            noise_density: GYRO_NOISE_DENSITY,
        };
        // Two measurement models of one type. The accelerometer sees gravity, g₀ = (0, 0, g) in
        // East-North-Up.
        let accelerometer = VectorSensor {
            reference: Vector3::new(0.0, 0.0, GRAVITY),
            deviation: ACCELEROMETER_DEVIATION,
        };
        // The magnetometer sees the field direction, m₀ = (0, cos I, −sin I) for dip angle I.
        let dip = DIP_DEGREES.to_radians();
        let magnetometer = VectorSensor {
            reference: Vector3::new(0.0, dip.cos(), -dip.sin()),
            deviation: MAGNETOMETER_DEVIATION,
        };
        // --8<-- [end:models]
        Ok(Self {
            gyroscope,
            accelerometer,
            magnetometer,
            gate: chi_squared_quantile(GATE_PROBABILITY, STATE_DIMENSION)?,
        })
    }
}

// --8<-- [start:gate]
/// Updates `filter` with `reading` only if the NIS is under `gate`.
///
/// `update` commits the posterior before it returns the report, so the update runs on a copy,
/// which replaces the filter only if it passes.
fn gated_update<P: Perturbation>(
    filter: &mut Ekf<So3<f64, P>>,
    sensor: &VectorSensor,
    reading: &Vector3<f64>,
    gate: f64,
) -> Result<Option<GaussianReport<f64, U3>>, FilterError>
where
    VectorSensor: LinearizeMeasurement<So3<f64, P>, Z = Vector3<f64>>,
{
    let mut candidate = filter.clone();
    let report = candidate.update(sensor, reading)?;
    if report.nis() > gate {
        return Ok(None);
    }
    *filter = candidate;
    Ok(Some(report))
}
// --8<-- [end:gate]

// --8<-- [start:filter]
/// An EKF at the prior: the identity rotation, with covariance `prior` in the tangent space.
///
/// The side `P` is chosen by the caller's type, and nothing else about the filter depends on
/// it. The covariance reset is on because the first corrections are large.
fn at_prior<P: Perturbation>(prior: &Matrix3<f64>) -> Result<Ekf<So3<f64, P>>, FilterError> {
    Ok(Ekf::new(So3::<f64, P>::identity(), Dense::new(*prior)?)?.with_covariance_reset(true))
}
// --8<-- [end:filter]

/// The accelerometer's and the magnetometer's update reports from one epoch, if each was applied.
type Reports = (Option<GaussianReport<f64, U3>>, Option<GaussianReport<f64, U3>>);

/// One filter, its magnetometer switch, and its metrics.
#[derive(Debug)]
struct Ahrs<P: Perturbation> {
    /// The filter.
    filter: Ekf<So3<f64, P>>,
    /// The magnetometer is used until this time, in seconds.
    magnetometer_until: f64,
    /// NEES.
    estimate: MonteCarlo,
    /// Accelerometer NIS, of the accepted updates.
    accelerometer: MonteCarlo,
    /// Magnetometer NIS.
    magnetometer: MonteCarlo,
    /// After settling: the sum of squared attitude errors (deg²) and the count.
    squared_error: (f64, f64),
    /// After settling: the largest attitude error, in degrees.
    largest_error: f64,
    /// During the tumble: the largest change of the attitude error between epochs, in degrees.
    largest_error_step: f64,
    /// The previous epoch's attitude error, in degrees.
    previous_error: Option<f64>,
    /// Accelerometer updates rejected in bursts, and burst epochs.
    burst_rejections: (u32, u32),
    /// After settling: accelerometer updates rejected outside bursts, and epochs outside bursts.
    false_rejections: (u32, u32),
}

/// What one filter's epoch produced, for the CSV and the figures.
#[derive(Clone, Copy, Debug)]
struct Outcome {
    /// The estimate, as a body-to-world rotation with the right perturbation.
    estimate: So3<f64, Right>,
    /// The attitude error $\lVert \hat R \boxminus R \rVert$, in degrees.
    error: f64,
    /// Whether the accelerometer update was accepted.
    accepted: bool,
    /// The covariance in the filter's own tangent space.
    covariance: Matrix3<f64>,
}

impl<P: Perturbation> Ahrs<P>
where
    Gyroscope: LinearizeProcess<So3<f64, P>, Input = Vector3<f64>>,
    VectorSensor: LinearizeMeasurement<So3<f64, P>, Z = Vector3<f64>>,
{
    /// A filter at the prior.
    fn new(prior: &Matrix3<f64>, magnetometer_until: f64, options: &Options) -> Result<Self, FilterError> {
        Ok(Self {
            filter: at_prior(prior)?,
            magnetometer_until,
            estimate: MonteCarlo::new(options.runs, options.steps),
            accelerometer: MonteCarlo::new(options.runs, options.steps),
            magnetometer: MonteCarlo::new(options.runs, options.steps),
            squared_error: (0.0, 0.0),
            largest_error: 0.0,
            largest_error_step: 0.0,
            previous_error: None,
            burst_rejections: (0, 0),
            false_rejections: (0, 0),
        })
    }

    /// Restarts the filter at the prior for the next run. The metrics carry on.
    fn reset(&mut self, prior: &Matrix3<f64>) -> Result<(), FilterError> {
        self.filter = at_prior(prior)?;
        self.previous_error = None;
        Ok(())
    }

    // --8<-- [start:epoch]
    /// One epoch of the estimation loop: ten gyro predictions, then the two vector updates.
    fn step(&mut self, readings: &Readings, models: &Models) -> Result<Reports, FilterError> {
        // Until the gate is armed, every accelerometer update is accepted.
        let gate = if readings.time >= GATE_ARMED_AFTER {
            models.gate
        } else {
            f64::INFINITY
        };
        let use_magnetometer = readings.time < self.magnetometer_until;
        let filter = &mut self.filter;
        self.estimate.time(|| {
            // Predict: once per gyro sample. The reading is the process model's input, so the
            // gyro never appears as a measurement.
            for rate in &readings.rates {
                filter.predict(&models.gyroscope, rate)?;
            }
            // Update on gravity, unless the NIS says the reading is not gravity alone.
            let accelerometer = gated_update(filter, &models.accelerometer, &readings.acceleration, gate)?;
            // Update on the field direction: the same model type, another reference vector.
            let magnetometer = if use_magnetometer {
                Some(filter.update(&models.magnetometer, &readings.field)?)
            } else {
                None
            };
            Ok((accelerometer, magnetometer))
        })
    }
    // --8<-- [end:epoch]

    /// Scores the posterior of one epoch against the truth, and tallies the gate's decisions.
    ///
    /// * `step` - The epoch's index, counted from 0.
    /// * `readings` - The epoch's readings, for its time and whether it was in a burst.
    /// * `truth` - The true attitude at the end of the epoch.
    /// * `reports` - What [`Ahrs::step`] returned.
    fn score(
        &mut self,
        step: usize,
        readings: &Readings,
        truth: &So3<f64, Right>,
        reports: &Reports,
    ) -> Result<Outcome, FilterError> {
        let (accelerometer, magnetometer) = reports;
        // NIS, per sensor: the innovations against the covariance the filter predicted for them.
        if let Some(report) = magnetometer {
            self.magnetometer.record_innovation(step, report);
        }
        if let Some(report) = accelerometer {
            self.accelerometer.record_innovation(step, report);
        }
        // NEES: the error in the filter's own tangent space against its own covariance, so the
        // truth is put on the filter's side first.
        let estimate = *self.filter.belief().mean();
        let covariance = self.filter.belief().covariance().dense();
        self.estimate
            .record_estimate(step, &estimate, &covariance, &on_side(truth))?;
        // The attitude error, always in the body frame, so the two sides are comparable.
        let error = body_error(&estimate, truth).norm();
        let (tumble_start, tumble_duration) = TUMBLE;
        if (tumble_start..=tumble_start + tumble_duration).contains(&readings.time)
            && let Some(previous) = self.previous_error
        {
            self.largest_error_step = self.largest_error_step.max((error - previous).abs());
        }
        // The gate: it should reject every burst epoch and almost no other.
        let rejected = u32::from(accelerometer.is_none());
        if readings.burst {
            self.burst_rejections = (
                self.burst_rejections.0.saturating_add(rejected),
                self.burst_rejections.1.saturating_add(1),
            );
        }
        if readings.time >= SETTLED_AFTER {
            self.squared_error.0 += error.powi(2);
            self.squared_error.1 += 1.0;
            self.largest_error = self.largest_error.max(error);
            if !readings.burst {
                self.false_rejections = (
                    self.false_rejections.0.saturating_add(rejected),
                    self.false_rejections.1.saturating_add(1),
                );
            }
        }
        self.previous_error = Some(error);
        Ok(Outcome {
            estimate: on_side(&estimate),
            error,
            accepted: accelerometer.is_some(),
            covariance,
        })
    }

    /// Runs one epoch and scores it: [`Ahrs::step`], then [`Ahrs::score`].
    fn epoch(
        &mut self,
        step: usize,
        readings: &Readings,
        models: &Models,
        truth: &So3<f64, Right>,
    ) -> Result<Outcome, FilterError> {
        let reports = self.step(readings, models)?;
        self.score(step, readings, truth, &reports)
    }

    /// Prints the harness rows, then the attitude error and the accelerometer gating.
    fn print(&self, name: &str, runs: u32) -> Result<(), FilterError> {
        println!("{}", self.estimate.summary(name));
        println!("{}", self.accelerometer.summary("  accelerometer"));
        if self.magnetometer_until.is_finite() {
            println!("  magnetometer        - (off after {MAGNETOMETER_CUTOFF} s)");
        } else {
            println!("{}", self.magnetometer.summary("  magnetometer"));
        }
        let (nees, nees_inside) = settled(&self.estimate.nees_per_step(), runs, STATE_DIMENSION)?;
        let (accelerometer, accelerometer_inside) = settled(&self.accelerometer.nis_per_step(), runs, 3)?;
        print!(
            "  after {SETTLED_AFTER} s: NEES {nees:.3} ({:.1}% in), accelerometer NIS {accelerometer:.3} ({:.1}% in)",
            100.0 * nees_inside,
            100.0 * accelerometer_inside
        );
        let (magnetometer, magnetometer_inside) = settled(&self.magnetometer.nis_per_step(), runs, 3)?;
        if magnetometer.is_nan() {
            println!();
        } else {
            println!(
                ", magnetometer NIS {magnetometer:.3} ({:.1}% in)",
                100.0 * magnetometer_inside
            );
        }
        let (sum, count) = self.squared_error;
        println!(
            "  after {SETTLED_AFTER} s: attitude RMSE {:.3}°, largest {:.3}°; during the tumble, largest change between \
             epochs {:.3}°",
            (sum / count).sqrt(),
            self.largest_error,
            self.largest_error_step,
        );
        let (burst, bursts) = self.burst_rejections;
        let (false_alarms, quiet) = self.false_rejections;
        println!(
            "  accelerometer gate: rejected {burst} of {bursts} burst epochs, {false_alarms} of {quiet} others ({:.2}%)",
            100.0 * f64::from(false_alarms) / f64::from(quiet),
        );
        Ok(())
    }
}

/// Seconds per accelerometer and magnetometer epoch.
fn epoch_duration() -> f64 {
    f64::from(GYRO_STEPS_PER_EPOCH) * GYRO_STEP
}

/// A statistic after the filter settled: the mean of its run averages from `SETTLED_AFTER` on, and
/// the fraction of those steps inside its 95% bounds for `runs` runs and `dof` degrees of freedom.
///
/// Steps without a sample from every run (NaN) are skipped.
fn settled(per_step: &[f64], runs: u32, dof: u32) -> Result<(f64, f64), FilterError> {
    let (lower, upper) = chi_squared_bounds(runs, dof, 0.95)?;
    let averages: Vec<f64> = per_step
        .iter()
        .zip(1_u32..)
        .filter(|&(average, epoch)| f64::from(epoch) * epoch_duration() >= SETTLED_AFTER && !average.is_nan())
        .map(|(&average, _)| average)
        .collect();
    let count = f64::from(u32::try_from(averages.len()).unwrap_or(u32::MAX));
    let inside = averages
        .iter()
        .filter(|average| (lower..=upper).contains(*average))
        .count();
    let inside = f64::from(u32::try_from(inside).unwrap_or(u32::MAX));
    Ok((averages.iter().sum::<f64>() / count, inside / count))
}

/// Run 0, epoch by epoch, for the figures. Angles are in degrees.
#[derive(Clone, Copy, Debug)]
struct Epoch {
    /// Time, in seconds.
    time: f64,
    /// The truth's rotation angle from the start, $\lVert \operatorname{Log}(R) \rVert$.
    truth_angle: f64,
    /// The right filter's attitude error, through $\boxminus$.
    error: f64,
    /// The right filter's attitude error read naively from the quaternions, $2 \arccos w$ of
    /// $\hat q^{-1} q$, without choosing between $q$ and $-q$.
    naive_error: f64,
    /// World-frame yaw and tilt deviations of the left filter with the magnetometer.
    deviations: (f64, f64),
    /// World-frame yaw and tilt deviations of the left filter without it after the cutoff.
    deviations_without_magnetometer: (f64, f64),
}

/// World-frame yaw and tilt standard deviations, in degrees, from a left-perturbation covariance:
/// $\sqrt{P_{zz}}$ about Up, and $\sqrt{P_{xx} + P_{yy}}$ about the horizontal.
fn yaw_and_tilt(covariance: &Matrix3<f64>) -> (f64, f64) {
    (
        covariance.m33.sqrt().to_degrees(),
        (covariance.m11 + covariance.m22).sqrt().to_degrees(),
    )
}

/// Everything the runs share.
#[derive(Debug)]
struct Experiment {
    /// The models.
    models: Models,
    /// The prior covariance: isotropic, so the same on either side.
    prior: Matrix3<f64>,
    /// Epochs per run.
    steps: u32,
    /// The random stream.
    simulator: Simulator,
    /// The right-perturbation filter.
    right: Ahrs<Right>,
    /// The left-perturbation filter.
    left: Ahrs<Left>,
    /// The left-perturbation filter, magnetometer off after the cutoff.
    without_magnetometer: Ahrs<Left>,
    /// The largest difference between the right and left estimates, in degrees.
    sides_differ: f64,
    /// Epochs on which the filter's quaternion was opposite the truth's, $\hat q \cdot q < 0$.
    opposite_epochs: u32,
    /// Run 0, for the figures.
    run_zero: Vec<Epoch>,
}

/// What the three filters produced in one epoch.
#[derive(Clone, Copy, Debug)]
struct Outcomes {
    /// The right-perturbation filter's.
    right: Outcome,
    /// The left-perturbation filter's.
    left: Outcome,
    /// The left-perturbation filter's, without the magnetometer after the cutoff.
    without_magnetometer: Outcome,
}

impl Experiment {
    /// The experiment before its first flight: the models, the prior and three filters at it.
    fn new(options: &Options) -> Result<Self, FilterError> {
        // The prior is isotropic: a third of the squared RMS error on each tangent axis. An
        // isotropic covariance is the same matrix in the body frame and in the world frame, so
        // the right and left filters start from the same belief.
        let axis_deviation = INITIAL_ERROR_DEGREES.to_radians() / f64::from(STATE_DIMENSION).sqrt();
        let prior = Matrix3::identity() * axis_deviation.powi(2);
        Ok(Self {
            models: Models::new()?,
            prior,
            steps: options.steps,
            simulator: Simulator::new(options.seed),
            right: Ahrs::new(&prior, f64::INFINITY, options)?,
            left: Ahrs::new(&prior, f64::INFINITY, options)?,
            without_magnetometer: Ahrs::new(&prior, MAGNETOMETER_CUTOFF, options)?,
            sides_differ: 0.0,
            opposite_epochs: 0,
            run_zero: Vec::new(),
        })
    }

    /// Simulates one epoch: moves the truth through ten gyro samples and reads every sensor.
    ///
    /// The truth is stepped with the filters' own process model at the true rate, without noise.
    /// The gyro reads that rate plus white noise. The accelerometer reads gravity plus, in a
    /// burst, a linear acceleration that no model accounts for.
    ///
    /// * `step` - The epoch's index, counted from 0.
    /// * `truth` - The true attitude, moved to the end of the epoch.
    fn sense(&mut self, step: u32, truth: &mut So3<f64, Right>) -> Result<Readings, FilterError> {
        let epoch = step.saturating_add(1);
        // White rate noise of density σ_g, sampled every Δt, has standard deviation σ_g / √Δt.
        let gyro_noise = GYRO_NOISE_DENSITY / GYRO_STEP.sqrt();
        let start = f64::from(step) * f64::from(GYRO_STEPS_PER_EPOCH) * GYRO_STEP;
        let mut rates = Vec::new();
        for sample in 0..GYRO_STEPS_PER_EPOCH {
            // The true rate at the middle of the sample.
            let rate = body_rate((f64::from(sample) + 0.5).mul_add(GYRO_STEP, start));
            *truth = canonical(&self.models.gyroscope.transition(truth, &rate));
            let noise = Vector3::new(
                self.simulator.standard_normal(),
                self.simulator.standard_normal(),
                self.simulator.standard_normal(),
            );
            rates.push(rate + noise * gyro_noise);
        }
        let burst = in_burst(epoch);
        let [east, north, up] = BURST_ACCELERATION;
        // What the accelerometer really senses: the filters' model with the burst added to its
        // reference vector. Only the simulator has this model.
        let specific_force = VectorSensor {
            reference: self.models.accelerometer.reference
                + if burst {
                    Vector3::new(east, north, up)
                } else {
                    Vector3::zeros()
                },
            ..self.models.accelerometer
        };
        Ok(Readings {
            rates,
            acceleration: self.simulator.measure(&specific_force, truth)?,
            field: self.simulator.measure(&self.models.magnetometer, truth)?,
            time: f64::from(epoch) * f64::from(GYRO_STEPS_PER_EPOCH) * GYRO_STEP,
            burst,
        })
    }

    /// Compares the three filters' outcomes of one epoch, and returns the epoch's CSV row.
    ///
    /// * `run` - The run number; run 0 is kept for the figures.
    /// * `time` - The epoch's time, in seconds.
    /// * `truth` - The true attitude.
    /// * `outcomes` - What each filter produced.
    fn record(&mut self, run: u32, time: f64, truth: &So3<f64, Right>, outcomes: &Outcomes) -> [f64; 9] {
        let Outcomes {
            right,
            left,
            without_magnetometer: without,
        } = outcomes;
        // The two sides should be one filter in two frames.
        self.sides_differ = self
            .sides_differ
            .max(body_error(&left.estimate, &right.estimate).norm());
        // q and −q are the same rotation. Count the epochs on which the filter holds the other
        // one, and compute the error a naive reading of the quaternions would give.
        let estimate_quaternion = right.estimate.unit_quaternion();
        let truth_quaternion = truth.unit_quaternion();
        if estimate_quaternion.coords.dot(&truth_quaternion.coords) < 0.0 {
            self.opposite_epochs = self.opposite_epochs.saturating_add(1);
        }
        let naive_error = 2.0
            * (estimate_quaternion.inverse() * truth_quaternion)
                .w
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
        let truth_angle = truth.rotation_vector().norm().to_degrees();
        if run == 0 {
            self.run_zero.push(Epoch {
                time,
                truth_angle,
                error: right.error,
                naive_error,
                deviations: yaw_and_tilt(&left.covariance),
                deviations_without_magnetometer: yaw_and_tilt(&without.covariance),
            });
        }
        [
            time,
            truth_angle,
            right.error,
            left.error,
            without.error,
            naive_error,
            f64::from(u8::from(right.accepted)),
            yaw_and_tilt(&left.covariance).0,
            yaw_and_tilt(&without.covariance).0,
        ]
    }

    /// One Monte Carlo run: simulates one flight and runs the three filters on it.
    fn fly(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        // The truth starts from a draw of the prior about the identity, so the prior is right.
        let identity = So3::<f64, Right>::identity();
        let mut truth = canonical(&identity.boxplus(&self.simulator.tangent_noise(&identity, &self.prior)?));
        self.right.reset(&self.prior)?;
        self.left.reset(&self.prior)?;
        self.without_magnetometer.reset(&self.prior)?;
        let mut csv = Csv::create("attitude", &format!("run-{run}.csv"), &COLUMNS)?;
        for step in 0..self.steps {
            // Simulate: one epoch of truth and sensor readings.
            let readings = self.sense(step, &mut truth)?;
            // Filter and score: every filter gets the same readings.
            let index = usize::try_from(step)?;
            let outcomes = Outcomes {
                right: self.right.epoch(index, &readings, &self.models, &truth)?,
                left: self.left.epoch(index, &readings, &self.models, &truth)?,
                without_magnetometer: self
                    .without_magnetometer
                    .epoch(index, &readings, &self.models, &truth)?,
            };
            // Record: the filters against each other, and the CSV row.
            csv.row(&self.record(run, readings.time, &truth, &outcomes))?;
        }
        csv.finish()?;
        Ok(())
    }
}

/// The CSV columns, one row per epoch. Angles are in degrees.
const COLUMNS: [&str; 9] = [
    "time",
    "truth_angle",
    "right_error",
    "left_error",
    "no_magnetometer_error",
    "naive_error",
    "accelerometer_accepted",
    "yaw_deviation",
    "no_magnetometer_yaw_deviation",
];

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 25,
        runs: 100,
        steps: 600,
        figure: false,
    })?;
    let mut experiment = Experiment::new(&options)?;
    for run in 0..options.runs {
        experiment.fly(run)?;
    }

    report(&experiment, options.runs)?;
    if options.figure {
        for path in figures(&experiment.run_zero, &experiment.right, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, options.runs)
}

/// Prints each filter's results, how far the two sides differ, and run 0's yaw deviation.
fn report(experiment: &Experiment, runs: u32) -> Result<(), FilterError> {
    println!("{}", Summary::HEADER);
    experiment.right.print("EKF So3<Right>", runs)?;
    experiment.left.print("EKF So3<Left>", runs)?;
    experiment.without_magnetometer.print("  no magnetometer", runs)?;
    println!(
        "right and left estimates differ by at most {:.2e}°; the filter's quaternion was opposite the truth's on {} epochs",
        experiment.sides_differ, experiment.opposite_epochs,
    );
    let final_epoch = experiment.run_zero.last().copied();
    let cutoff_epoch = experiment
        .run_zero
        .iter()
        .find(|epoch| epoch.time >= MAGNETOMETER_CUTOFF)
        .copied();
    if let (Some(cutoff), Some(last)) = (cutoff_epoch, final_epoch) {
        println!(
            "run 0, world-frame yaw deviation: {:.3}° at {MAGNETOMETER_CUTOFF} s, {:.3}° at {:.0} s without the magnetometer, \
             {:.3}° with it",
            cutoff.deviations_without_magnetometer.0,
            last.deviations_without_magnetometer.0,
            last.time,
            last.deviations.0,
        );
    }
    Ok(())
}

/// The figures: the right filter's run-averaged NEES against its 95% bounds, on a log scale, run 0's attitude
/// error through $\boxminus$ and read naively from the quaternions, and run 0's yaw and tilt
/// deviations with and without the magnetometer.
fn figures(run_zero: &[Epoch], right: &Ahrs<Right>, runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let times: Vec<f64> = run_zero.iter().map(|epoch| epoch.time).collect();
    // The convergence from the prior spans two orders of magnitude, so the NEES is drawn as
    // log₁₀ NEES: 0.48 is 3, the expected value.
    let nees = Figure::new("time (s)", "log₁₀ NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            times.iter().map(|&time| (time, lower.log10(), upper.log10())),
        )
        .line(
            "EKF on SO(3)",
            Color::Blue,
            times
                .iter()
                .copied()
                .zip(right.estimate.nees_per_step().into_iter().map(f64::log10)),
        )
        .save("attitude_nees")?;
    let early = |epoch: &&Epoch| epoch.time <= 2.0 * TUMBLE.0 + TUMBLE.1;
    let double_cover = Figure::new("time (s)", "angle (deg)")
        .line(
            "truth's rotation angle",
            Color::Black,
            run_zero
                .iter()
                .filter(early)
                .map(|epoch| (epoch.time, epoch.truth_angle)),
        )
        .line(
            "error from 2 arccos w",
            Color::Orange,
            run_zero
                .iter()
                .filter(early)
                .map(|epoch| (epoch.time, epoch.naive_error)),
        )
        .line(
            "error through ⊟",
            Color::Blue,
            run_zero.iter().filter(early).map(|epoch| (epoch.time, epoch.error)),
        )
        .save("attitude_double_cover")?;
    let deviations = Figure::new("time (s)", "standard deviation (deg)")
        .line(
            "yaw, no magnetometer after 5 s",
            Color::Orange,
            run_zero
                .iter()
                .map(|epoch| (epoch.time, epoch.deviations_without_magnetometer.0)),
        )
        .line(
            "tilt, no magnetometer after 5 s",
            Color::Green,
            run_zero
                .iter()
                .map(|epoch| (epoch.time, epoch.deviations_without_magnetometer.1)),
        )
        .line(
            "yaw, with magnetometer",
            Color::Blue,
            run_zero.iter().map(|epoch| (epoch.time, epoch.deviations.0)),
        )
        .save("attitude_yaw")?;
    Ok(vec![nees, double_cover, deviations])
}

/// Fails if a filter is inconsistent, the two sides disagree, the error jumps at the rotation
/// through π, a burst gets through the gate, or the yaw deviation does not grow without the
/// magnetometer.
///
/// NEES and NIS are judged after `SETTLED_AFTER`, since the EKF is overconfident while it
/// converges from the prior. As in the navigation example, the estimation error is correlated over
/// the filter's time constant, so the NEES check is on its mean; the white NIS keeps the per-step
/// check. Checks of a part of the scenario apply only when the run reaches it.
fn check(experiment: &Experiment, runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let filters: [(&str, &MonteCarlo); 3] = [
        ("right EKF", &experiment.right.estimate),
        ("left EKF", &experiment.left.estimate),
        (
            "left EKF without magnetometer",
            &experiment.without_magnetometer.estimate,
        ),
    ];
    for (name, metrics) in filters {
        let (nees, _) = settled(&metrics.nees_per_step(), runs, STATE_DIMENSION)?;
        // A NaN mean (nothing was recorded) fails too.
        if !(lower..=upper).contains(&nees) {
            return Err(
                format!("{name} mean NEES after {SETTLED_AFTER} s {nees:.3} outside [{lower:.3}, {upper:.3}]").into(),
            );
        }
    }
    let sensors: [(&str, &MonteCarlo); 2] = [
        ("accelerometer", &experiment.right.accelerometer),
        ("magnetometer", &experiment.right.magnetometer),
    ];
    for (name, metrics) in sensors {
        let (_, fraction) = settled(&metrics.nis_per_step(), runs, 3)?;
        if fraction.is_nan() || fraction < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "{name} NIS after {SETTLED_AFTER} s inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * fraction,
                100.0 * MINIMUM_FRACTION_INSIDE
            )
            .into());
        }
    }
    if experiment.sides_differ > SIDES_AGREE_DEGREES {
        return Err(format!("the right and left EKFs differ by {:.2e}°", experiment.sides_differ).into());
    }
    let reached = |time: f64| experiment.run_zero.last().is_some_and(|epoch| epoch.time >= time);
    let (tumble_start, tumble_duration) = TUMBLE;
    if reached(tumble_start + tumble_duration) {
        if experiment.opposite_epochs == 0 {
            return Err("the filter's quaternion never crossed to the truth's opposite, so ⊟ was not exercised".into());
        }
        if experiment.right.largest_error_step > LARGEST_ERROR_STEP_DEGREES {
            return Err(format!(
                "the attitude error jumped by {:.2}° between epochs",
                experiment.right.largest_error_step
            )
            .into());
        }
    }
    let (rejected, bursts) = experiment.right.burst_rejections;
    if rejected < bursts {
        return Err(format!(
            "the accelerometer gate let {} of {bursts} burst epochs through",
            bursts.saturating_sub(rejected)
        )
        .into());
    }
    if reached(2.0 * MAGNETOMETER_CUTOFF) {
        let cutoff = experiment
            .run_zero
            .iter()
            .find(|epoch| epoch.time >= MAGNETOMETER_CUTOFF);
        let last = experiment.run_zero.last();
        if let (Some(cutoff), Some(last)) = (cutoff, last) {
            let (yaw_before, tilt_before) = cutoff.deviations_without_magnetometer;
            let (yaw_after, tilt_after) = last.deviations_without_magnetometer;
            // With no heading reference, the yaw variance grows by the integrated gyro noise,
            // σ_g² per second; allow half of it, since the accelerometer can take some back
            // through correlations.
            let growth = (yaw_after.to_radians().powi(2) - yaw_before.to_radians().powi(2)) / (last.time - cutoff.time);
            if growth < 0.5 * GYRO_NOISE_DENSITY.powi(2) {
                return Err(format!(
                    "without the magnetometer, yaw deviation only went from {yaw_before:.3}° to {yaw_after:.3}°"
                )
                .into());
            }
            if tilt_after > 2.0 * tilt_before {
                return Err(format!(
                    "without the magnetometer, tilt deviation grew from {tilt_before:.3}° to {tilt_after:.3}°"
                )
                .into());
            }
        }
    }
    Ok(())
}
