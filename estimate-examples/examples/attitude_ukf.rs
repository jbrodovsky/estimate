//! Attitude estimation (an AHRS) on $SO(3)$: the UKF against the EKF, with the models of the
//! `attitude` example unchanged, at large initial errors and at high angular rates.
//!
//! The scenario is the `attitude` example's: a gyroscope at 100 Hz drives the prediction, an
//! accelerometer and a magnetometer correct it at 10 Hz, and the body cones, tumbles from 4 s to
//! 8 s, then cones again, with bursts of linear acceleration that a gate on the accelerometer's NIS
//! rejects. The truth is integrated at 2 kHz, and the gyro reports the mean body rate over each of
//! its samples. Each flight is simulated once, and every filter runs on it: the EKF of the
//! `attitude` example, the UKF, and the UKF with its covariance reset on, the same reset the EKF
//! applies after each update. See `docs/examples/attitude.md`.
//!
//! # The models
//!
//! No model is written for this example. They are the ones `attitude` uses, defined in
//! `estimate-examples/src/attitude.rs`:
//!
//! | Model | What it is | Traits it implements | Which of them the UKF calls |
//! |---|---|---|---|
//! | `Gyroscope` | the process, $f(R, \tilde\omega) = R \operatorname{Exp}(\tilde\omega \Delta t)$ and $Q$ | `ProcessModel`, `GaussianProcess`, `LinearizeProcess` per side | `GaussianProcess`: `transition` at each of the 7 sigma points, `process_noise` once |
//! | `VectorSensor` | the accelerometer and the magnetometer, $h(R) = R^\top \mathbf{v}$ and $R$ | `MeasurementModel`, `GaussianMeasurement`, `LinearizeMeasurement` per side | `GaussianMeasurement`: `observe` at each sigma point, `measurement_noise` once |
//!
//! The UKF needs no Jacobian, so the `Linearize*` impls go unused by it. It does lean on the
//! state's `Manifold` impl more than the EKF does: sigma points are placed with $\boxplus$ and
//! averaged with an iterated $\boxminus$.
//!
//! # The experiments
//!
//! There are three, each on its own flights:
//!
//! - a stress test from a 150° initial attitude error, with both perturbation sides and the harness
//!   summary for each filter;
//! - a sweep of the initial error from 10° to 170°, counting the runs that converge;
//! - a sweep of the tumble rate from one to 64 turns in 4 s, about a fixed axis and with the rate
//!   vector coning about it, judged by the NEES during the tumble.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `AttitudeFilter` | a private trait naming what the example asks of a filter, so the rest is written once for the EKF and the UKF |
//! | `Scenario`, `body_rate` | what makes one experiment's flights differ, and the true motion |
//! | `Models` | the gyroscope, the two vector sensors and the gate, built as in `attitude` |
//! | `simulate` | one flight: the truth and every sensor reading |
//! | `surfaced`, `gated_update`, `epoch` | the predict/update recursion for one epoch of any filter |
//! | `Metrics`, `RunLog` | one filter's scores over the runs, and over one run |
//! | `track` | one filter through one flight: filter, score, log |
//! | `Side::fly` | builds the three filters on one perturbation side and tracks each |
//! | `run` | the Monte Carlo loop of one scenario |
//! | `sweep`, `rate_sweep` | the two sweeps, each a loop of `run` over scenarios |
//! | `main` | the three experiments, their tables, the figures and the checks |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example attitude_ukf`. It prints the harness
//! summary for the stress test, then a table for each sweep and the runtime per step. It writes
//! one CSV per stress-test run and one per sweep under `target/examples/attitude_ukf/`, and
//! `--figure` redraws `docs/examples/figures/attitude_ukf_*.svg`. It exits with an error if the
//! UKF's sigma-point mean fails to converge (`FilterError::NotConverged`) anywhere, if a filter is
//! inconsistent once it has converged from 10°, if the EKF and the UKF propagate the gyro
//! differently, if a filter's NEES leaves its bounds during a tumble about a fixed axis, if the EKF
//! and the UKF part from their bounds at different rates in a nutating tumble, or if the UKF with
//! the reset converges in fewer runs than the EKF, in the stress test or at any initial error of
//! the sweep.

use std::error::Error;
use std::f64::consts::PI;
use std::ops::Range;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::{chi_squared_bounds, chi_squared_quantile, nees};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, Gaussian, GaussianReport, Ukf};
use estimate::manifold::Manifold;
use estimate::manifold::so3::{Left, Perturbation, Right, So3};
use estimate::model::GaussianProcess;
use estimate_examples::attitude::{Gyroscope, VectorSensor};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, U3, Vector3};

/// Gyro samples per accelerometer and magnetometer epoch: 100 Hz against 10 Hz.
const GYRO_STEPS_PER_EPOCH: u32 = 10;
/// Seconds between gyro samples, $\Delta t$.
const GYRO_STEP: f64 = 0.01;
/// Truth integration steps per gyro sample: the truth runs at 2 kHz.
const TRUTH_STEPS_PER_SAMPLE: u32 = 20;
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
/// The coning motion's body rate $\lVert\omega\rVert$, in rad/s.
const CONING_RATE: f64 = 0.3;
/// The coning motion's period, in seconds.
const CONING_PERIOD: f64 = 10.0;
/// The tumble: start and duration in seconds.
const TUMBLE: (f64, f64) = (4.0, 4.0);
/// The tumble's body axis $\hat a$, then $\hat b$ and $\hat c = \hat a \times \hat b$, which
/// complete it to an orthonormal frame. Each is a third of these integers.
const TUMBLE_FRAME: [[f64; 3]; 3] = [[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [-2.0, 2.0, -1.0]];
/// The half-angle $\beta$ of the cone the rate vector traces in a nutating tumble, in degrees.
const NUTATION_DEGREES: f64 = 30.0;
/// Acceleration bursts: in each period of this many epochs, the epochs from the second number on
/// carry `BURST_ACCELERATION`. With 10 Hz epochs, a 1 s burst every 10 s, from 9 s.
const BURST_EPOCHS: (u32, u32) = (100, 90);
/// The linear acceleration during a burst, in m/s², in the world frame (East-North-Up).
const BURST_ACCELERATION: [f64; 3] = [1.0, 0.0, 0.0];
/// The accelerometer update is rejected when its NIS exceeds this quantile of $\chi^2_3$.
const GATE_PROBABILITY: f64 = 0.999;
/// The gate is armed from this time on, in seconds, as in the `attitude` example.
const GATE_ARMED_AFTER: f64 = 2.0;
/// The early transient: NEES over the first this many seconds. A converged run is also judged
/// from this long after it converged.
const SETTLED_AFTER: f64 = 5.0;
/// The stress test's initial attitude error, in degrees.
const STRESS_ERROR_DEGREES: f64 = 150.0;
/// The initial attitude errors of the sweep, in degrees.
const SWEEP_ERRORS_DEGREES: [f64; 9] = [10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0];
/// The initial-error sweep's flights are at most this many epochs long: a run that has not
/// converged by then never does.
const SWEEP_STEPS: u32 = 300;
/// The initial error whose run-averaged NEES is drawn, in degrees: every filter converges from it
/// in every run, so the average shows the transient, not runs locked out by the gate.
const NEES_FIGURE_ERROR_DEGREES: f64 = 30.0;
/// The rate sweep's initial attitude error, in degrees: small, so the filters have converged
/// before the tumble.
const RATE_ERROR_DEGREES: f64 = 10.0;
/// The rate sweep's flights are at most this many epochs long, which covers the tumble.
const RATE_STEPS: u32 = 100;
/// The rate sweep: full turns in the 4 s tumble, from the `attitude` example's one turn.
const TUMBLE_TURNS: [f64; 7] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
/// A run has converged once its attitude error stays under this to the end, in degrees.
const CONVERGED_DEGREES: f64 = 5.0;
/// The largest allowed difference between the EKF's and the UKF's gyro propagation: of the
/// means in radians, and of the covariances relative to their size.
const PROPAGATIONS_AGREE: f64 = 1e-9;
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 3;

// --8<-- [start:attitude_filter]
/// A Gaussian filter on $SO(3)$ that runs the `attitude` models: the EKF or a UKF.
///
/// The example's code is written once against this, so the filter type is the only difference.
/// The supertraits are the library's filter traits with this example's models filled in:
/// `Predict<Gyroscope>` is "can predict with the gyroscope model", and each filter implements it
/// for whatever capabilities it needs of that model (the EKF asks for `LinearizeProcess`, the UKF
/// does not).
trait AttitudeFilter<P: Perturbation>:
    Filter<State = So3<f64, P>, Belief = Gaussian<So3<f64, P>, Dense<f64, U3>>>
    + Predict<Gyroscope>
    + Update<VectorSensor, Report = GaussianReport<f64, U3>>
    + Clone
{
}

impl<P: Perturbation, F> AttitudeFilter<P> for F where
    F: Filter<State = So3<f64, P>, Belief = Gaussian<So3<f64, P>, Dense<f64, U3>>>
        + Predict<Gyroscope>
        + Update<VectorSensor, Report = GaussianReport<f64, U3>>
        + Clone
{
}
// --8<-- [end:attitude_filter]

/// What makes one experiment's flights differ.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    /// The initial attitude error, in degrees, about a random axis.
    initial_error: f64,
    /// Full turns in the 4 s tumble.
    turns: f64,
    /// Whether the rate vector cones about the tumble axis during the tumble.
    nutating: bool,
}

impl Scenario {
    /// A scenario with the `attitude` example's tumble, from `initial_error` degrees.
    const fn from_error(initial_error: f64) -> Self {
        Self {
            initial_error,
            turns: 1.0,
            nutating: false,
        }
    }

    /// The prior covariance: isotropic, with RMS $\theta_0$, so $\theta_0^2 / 3$ on each axis.
    fn prior(&self) -> Matrix3<f64> {
        Matrix3::identity() * (self.initial_error.to_radians().powi(2) / f64::from(STATE_DIMENSION))
    }
}

/// The tumble's frame $(\hat a, \hat b, \hat c)$.
fn tumble_frame() -> [Vector3<f64>; 3] {
    TUMBLE_FRAME.map(|[x, y, z]| Vector3::new(x, y, z).normalize())
}

/// The tumble rate $\Omega = 2\pi n / T$ for $n$ turns in the tumble's $T$, in rad/s.
fn tumble_rate(turns: f64) -> f64 {
    let (_, duration) = TUMBLE;
    2.0 * PI * turns / duration
}

/// The true body rate $\omega(t)$: coning, except during the tumble.
///
/// The tumble turns at $\Omega$. About a fixed axis, $\omega = \Omega \hat a$. Nutating, the rate
/// vector cones about $\hat a$ once per turn, at half-angle $\beta$:
///
/// ```math
/// \omega = \Omega \left( \cos\beta\, \hat a + \sin\beta \left( \cos\phi\, \hat b
///   + \sin\phi\, \hat c \right) \right), \qquad \phi = \Omega (t - t_0)
/// ```
fn body_rate(time: f64, scenario: &Scenario) -> Vector3<f64> {
    let (start, duration) = TUMBLE;
    if (start..start + duration).contains(&time) {
        let rate = tumble_rate(scenario.turns);
        let [axis, first, second] = tumble_frame();
        if scenario.nutating {
            let half_angle = NUTATION_DEGREES.to_radians();
            let phase = rate * (time - start);
            (axis * half_angle.cos() + (first * phase.cos() + second * phase.sin()) * half_angle.sin()) * rate
        } else {
            axis * rate
        }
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

/// Seconds per accelerometer and magnetometer epoch.
fn epoch_duration() -> f64 {
    f64::from(GYRO_STEPS_PER_EPOCH) * GYRO_STEP
}

/// The time of the epoch with index `step`, counted from 0, in seconds.
fn epoch_time(step: usize) -> f64 {
    f64::from(u32::try_from(step).unwrap_or(u32::MAX).saturating_add(1)) * epoch_duration()
}

/// The rotation as its canonical quaternion, $w \ge 0$.
fn canonical(rotation: &So3<f64, Right>) -> So3<f64, Right> {
    So3::from_rotation_vector(&rotation.rotation_vector())
}

/// The same rotation, with perturbation side `P`.
const fn on_side<P: Perturbation, Q: Perturbation>(rotation: &So3<f64, Q>) -> So3<f64, P> {
    So3::from_unit_quaternion(*rotation.unit_quaternion())
}

/// The attitude error in the body frame, $\hat R \boxminus R$ with the right perturbation, in
/// degrees: the same quantity whatever side the filter uses, so all filters are comparable.
fn body_error<P: Perturbation>(estimate: &So3<f64, P>, truth: &So3<f64, Right>) -> Vector3<f64> {
    truth.boxminus(&on_side::<Right, P>(estimate)).map(f64::to_degrees)
}

/// What the filters get in one epoch, and the truth at its end.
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
    /// Whether the accelerometer reading carries an acceleration burst.
    burst: bool,
    /// The true attitude.
    truth: So3<f64, Right>,
}

/// The models every filter shares, built as in the `attitude` example.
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
    /// The scenario's models: the same three values the `attitude` example builds.
    ///
    /// Nothing here says which filter will use them. The EKF and the UKF are handed these same
    /// models, and each calls the capabilities it needs.
    fn new() -> Result<Self, FilterError> {
        let dip = DIP_DEGREES.to_radians();
        Ok(Self {
            gyroscope: Gyroscope {
                time_step: GYRO_STEP,
                noise_density: GYRO_NOISE_DENSITY,
            },
            accelerometer: VectorSensor {
                reference: Vector3::new(0.0, 0.0, GRAVITY),
                deviation: ACCELEROMETER_DEVIATION,
            },
            magnetometer: VectorSensor {
                reference: Vector3::new(0.0, dip.cos(), -dip.sin()),
                deviation: MAGNETOMETER_DEVIATION,
            },
            gate: chi_squared_quantile(GATE_PROBABILITY, STATE_DIMENSION)?,
        })
    }
}

/// Three standard normal draws.
fn standard_normal_vector(simulator: &mut Simulator) -> Vector3<f64> {
    Vector3::new(
        simulator.standard_normal(),
        simulator.standard_normal(),
        simulator.standard_normal(),
    )
}

/// Simulates one flight of `steps` epochs: the truth, starting `scenario.initial_error` from the
/// filters' prior mean about a random axis, and every sensor reading.
///
/// The truth is integrated at 2 kHz. The gyro reports the mean rate over each 10 ms sample, as an
/// integrating gyro does, plus white noise.
fn simulate(
    scenario: &Scenario,
    steps: u32,
    models: &Models,
    simulator: &mut Simulator,
) -> Result<Vec<Readings>, FilterError> {
    // The truth starts exactly the initial error from the identity, about a uniformly random axis.
    let axis = standard_normal_vector(simulator)
        .try_normalize(f64::EPSILON)
        .unwrap_or_else(Vector3::x);
    let mut truth: So3<f64, Right> = So3::from_rotation_vector(&(axis * scenario.initial_error.to_radians()));
    // The truth is stepped with the filters' process model, at a finer step and without noise.
    let truth_motion = Gyroscope {
        time_step: GYRO_STEP / f64::from(TRUTH_STEPS_PER_SAMPLE),
        noise_density: 0.0,
    };
    let gyro_noise = GYRO_NOISE_DENSITY / GYRO_STEP.sqrt();
    let [east, north, up] = BURST_ACCELERATION;
    let mut flight = Vec::new();
    for (step, epoch) in (0..steps).zip(1_u32..) {
        let mut rates = Vec::new();
        for sample in 0..GYRO_STEPS_PER_EPOCH {
            let sample_start = f64::from(step).mul_add(f64::from(GYRO_STEPS_PER_EPOCH), f64::from(sample)) * GYRO_STEP;
            let mut integrated = Vector3::zeros();
            for substep in 0..TRUTH_STEPS_PER_SAMPLE {
                let time = (f64::from(substep) + 0.5).mul_add(truth_motion.time_step, sample_start);
                let rate = body_rate(time, scenario);
                truth = truth_motion.transition(&truth, &rate);
                integrated += rate;
            }
            // The gyro reading: the mean rate over the sample, plus white noise.
            let noise = standard_normal_vector(simulator);
            rates.push(integrated / f64::from(TRUTH_STEPS_PER_SAMPLE) + noise * gyro_noise);
        }
        truth = canonical(&truth);
        // In a burst the accelerometer senses gravity plus a linear acceleration. That sensor is
        // the simulator's alone; the filters keep the model without the burst.
        let burst = in_burst(epoch);
        let specific_force = VectorSensor {
            reference: models.accelerometer.reference
                + if burst {
                    Vector3::new(east, north, up)
                } else {
                    Vector3::zeros()
                },
            ..models.accelerometer
        };
        flight.push(Readings {
            rates,
            acceleration: simulator.measure(&specific_force, &truth)?,
            field: simulator.measure(&models.magnetometer, &truth)?,
            time: f64::from(epoch) * epoch_duration(),
            burst,
            truth,
        });
    }
    Ok(flight)
}

// --8<-- [start:surfaced]
/// A filter step's result, with a sigma-point mean that failed to converge counted, not fatal.
///
/// The UKF averages its sigma points on $SO(3)$ with `weighted_mean`, which returns
/// `FilterError::NotConverged` if its tangent step is still above the tolerance after its
/// iteration bound. A filter leaves its belief unchanged on `Err`, so the step is skipped and
/// counted in `failures`, and the count is reported. Every other error ends the run.
fn surfaced<R>(result: Result<R, FilterError>, failures: &mut u32) -> Result<Option<R>, FilterError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(FilterError::NotConverged) => {
            *failures = failures.saturating_add(1);
            Ok(None)
        }
        Err(error) => Err(error),
    }
}
// --8<-- [end:surfaced]

/// Updates `filter` with `reading` only if the NIS is under `gate`.
///
/// `update` commits the posterior before it returns the report, so the update runs on a copy,
/// which replaces the filter only if it passes.
fn gated_update<P: Perturbation, F: AttitudeFilter<P>>(
    filter: &mut F,
    sensor: &VectorSensor,
    reading: &Vector3<f64>,
    gate: f64,
    failures: &mut u32,
) -> Result<Option<GaussianReport<f64, U3>>, FilterError> {
    let mut candidate = filter.clone();
    let Some(report) = surfaced(candidate.update(sensor, reading), failures)? else {
        return Ok(None);
    };
    if report.nis() > gate {
        return Ok(None);
    }
    *filter = candidate;
    Ok(Some(report))
}

/// The accelerometer's and the magnetometer's reports from one epoch, if they were applied.
type Reports = (Option<GaussianReport<f64, U3>>, Option<GaussianReport<f64, U3>>);

// --8<-- [start:epoch]
/// One epoch of any attitude filter: ten gyro predictions, the gated accelerometer update and the
/// magnetometer update.
fn epoch<P: Perturbation, F: AttitudeFilter<P>>(
    filter: &mut F,
    readings: &Readings,
    models: &Models,
    gate: f64,
    failures: &mut u32,
) -> Result<Reports, FilterError> {
    // Predict: once per gyro sample, with the reading as the process model's input. The EKF
    // calls `transition` and `transition_jacobian` at its mean; the UKF calls `transition` at
    // each sigma point.
    for rate in &readings.rates {
        surfaced(filter.predict(&models.gyroscope, rate), failures)?;
    }
    // Update on gravity, unless the NIS says the reading is not gravity alone.
    let accelerometer = gated_update(filter, &models.accelerometer, &readings.acceleration, gate, failures)?;
    // Update on the field direction.
    let magnetometer = surfaced(filter.update(&models.magnetometer, &readings.field), failures)?;
    Ok((accelerometer, magnetometer))
}
// --8<-- [end:epoch]

/// One filter's metrics over every run of a scenario.
#[derive(Debug)]
struct Metrics {
    /// NEES, RMSE and runtime.
    estimate: MonteCarlo,
    /// Accelerometer NIS, of the accepted updates.
    accelerometer: MonteCarlo,
    /// Magnetometer NIS.
    magnetometer: MonteCarlo,
    /// Per run, epoch by epoch: the attitude error $\lVert \hat R \boxminus R \rVert$, in degrees.
    errors: Vec<Vec<f64>>,
    /// Per run, epoch by epoch: the NEES.
    nees: Vec<Vec<f64>>,
    /// Per run, once the gate is armed and outside bursts: accelerometer updates rejected, and
    /// epochs.
    rejections: Vec<(u32, u32)>,
    /// Steps skipped because the sigma-point mean did not converge.
    mean_failures: u32,
}

impl Metrics {
    /// Empty accumulators for `runs` runs of `steps` epochs.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            estimate: MonteCarlo::new(runs, steps),
            accelerometer: MonteCarlo::new(runs, steps),
            magnetometer: MonteCarlo::new(runs, steps),
            errors: Vec::new(),
            nees: Vec::new(),
            rejections: Vec::new(),
            mean_failures: 0,
        }
    }

    /// Per run, the time from which the attitude error stayed under `CONVERGED_DEGREES` to the
    /// end, or `None` if it ended above.
    fn convergence_times(&self) -> Vec<Option<f64>> {
        self.errors
            .iter()
            .map(|run| {
                run.iter().enumerate().fold(None, |since, (step, &error)| {
                    if error < CONVERGED_DEGREES {
                        since.or_else(|| Some(epoch_time(step)))
                    } else {
                        None
                    }
                })
            })
            .collect()
    }

    /// The runs that converged, and the median time they took, in seconds.
    fn convergence(&self) -> (usize, f64) {
        let mut times: Vec<f64> = self.convergence_times().into_iter().flatten().collect();
        times.sort_by(f64::total_cmp);
        (times.len(), times.get(times.len() / 2).copied().unwrap_or(f64::NAN))
    }

    /// Over the runs that converged, from `SETTLED_AFTER` seconds after each converged: the mean
    /// NEES, the RMS attitude error in degrees, and the number of epochs.
    fn settled(&self) -> (f64, f64, usize) {
        let mut sums = (0.0, 0.0, 0_usize);
        for ((errors, nees), converged) in self.errors.iter().zip(&self.nees).zip(self.convergence_times()) {
            let Some(converged) = converged else {
                continue;
            };
            for (step, (error, value)) in errors.iter().zip(nees).enumerate() {
                if epoch_time(step) >= converged + SETTLED_AFTER {
                    sums = (sums.0 + value, error.mul_add(*error, sums.1), sums.2.saturating_add(1));
                }
            }
        }
        let (nees, squared_error, count) = sums;
        let epochs = f64::from(u32::try_from(count).unwrap_or(u32::MAX));
        (nees / epochs, (squared_error / epochs).sqrt(), count)
    }

    /// The fraction of accelerometer updates the gate rejected once armed, outside bursts: in the
    /// runs that did not converge, and in those that did.
    fn gate_rejections(&self) -> (f64, f64) {
        let mut sums = [(0_u32, 0_u32); 2];
        for (&(rejected, epochs), converged) in self.rejections.iter().zip(self.convergence_times()) {
            if let Some((sum_rejected, sum_epochs)) = sums.get_mut(usize::from(converged.is_some())) {
                *sum_rejected = sum_rejected.saturating_add(rejected);
                *sum_epochs = sum_epochs.saturating_add(epochs);
            }
        }
        sums.map(|(rejected, epochs)| f64::from(rejected) / f64::from(epochs))
            .into()
    }

    /// The RMS attitude error over the epochs whose time lies in `window`, over every run, in
    /// degrees.
    fn rms_error(&self, window: &Range<f64>) -> f64 {
        let (sum, count) = self
            .errors
            .iter()
            .flat_map(|run| run.iter().enumerate())
            .filter(|&(step, _)| window.contains(&epoch_time(step)))
            .fold((0.0, 0.0), |(sum, count), (_, error)| {
                (error.mul_add(*error, sum), count + 1.0)
            });
        (sum / count).sqrt()
    }

    /// The run-averaged NEES over the epochs whose time lies in `window`: its mean, and the
    /// fraction of those epochs inside the 95% bounds for `runs` runs.
    fn nees(&self, window: &Range<f64>, runs: u32) -> Result<(f64, f64), FilterError> {
        let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95)?;
        let averages: Vec<f64> = self
            .estimate
            .nees_per_step()
            .into_iter()
            .enumerate()
            .filter(|&(step, average)| window.contains(&epoch_time(step)) && !average.is_nan())
            .map(|(_, average)| average)
            .collect();
        let count = f64::from(u32::try_from(averages.len()).unwrap_or(u32::MAX));
        let inside = averages
            .iter()
            .filter(|average| (lower..=upper).contains(*average))
            .count();
        let inside = f64::from(u32::try_from(inside).unwrap_or(u32::MAX));
        Ok((averages.iter().sum::<f64>() / count, inside / count))
    }

    /// The mean wall-clock time per epoch, in microseconds.
    fn micros_per_epoch(&self) -> f64 {
        self.estimate
            .summary("")
            .runtime_per_step
            .map_or(f64::NAN, |duration| duration.as_secs_f64() * 1e6)
    }
}

/// One filter's run, epoch by epoch, before it is added to its [`Metrics`].
#[derive(Debug, Default)]
struct RunLog {
    /// The estimate, as a body-to-world rotation with the right perturbation.
    estimates: Vec<So3<f64, Right>>,
    /// The attitude error $\lVert \hat R \boxminus R \rVert$, in degrees.
    errors: Vec<f64>,
    /// The NEES.
    nees: Vec<f64>,
    /// Once the gate is armed and outside bursts: accelerometer updates rejected, and epochs.
    rejections: (u32, u32),
}

impl Metrics {
    /// Scores one epoch's posterior against the truth, into the harness metrics and the run's log.
    ///
    /// * `step` - The epoch's index, counted from 0.
    /// * `readings` - The epoch's readings and truth.
    /// * `belief` - The filter's posterior.
    /// * `reports` - The accelerometer's and the magnetometer's update reports, if applied.
    /// * `gate_armed` - Whether the accelerometer gate was armed this epoch.
    /// * `log` - The run's log.
    fn score<P: Perturbation>(
        &mut self,
        step: usize,
        readings: &Readings,
        belief: &Gaussian<So3<f64, P>, Dense<f64, U3>>,
        reports: &Reports,
        gate_armed: bool,
        log: &mut RunLog,
    ) -> Result<(), FilterError> {
        let (accelerometer, magnetometer) = reports;
        // NIS, per sensor.
        if let Some(report) = accelerometer {
            self.accelerometer.record_innovation(step, report);
        }
        if let Some(report) = magnetometer {
            self.magnetometer.record_innovation(step, report);
        }
        // The gate's rejections, where a consistent filter would have none to speak of.
        if gate_armed && !readings.burst {
            log.rejections = (
                log.rejections.0.saturating_add(u32::from(accelerometer.is_none())),
                log.rejections.1.saturating_add(1),
            );
        }
        // NEES, in the filter's own tangent space, so the truth is put on the filter's side.
        let (estimate, covariance, truth) = (*belief.mean(), belief.covariance().dense(), on_side(&readings.truth));
        self.estimate.record_estimate(step, &estimate, &covariance, &truth)?;
        log.nees.push(nees(&estimate, &covariance, &truth)?);
        // The attitude error, always in the body frame, so every filter is comparable.
        log.errors.push(body_error(&estimate, &readings.truth).norm());
        log.estimates.push(on_side(&estimate));
        Ok(())
    }
}

/// Runs `filter` through a whole flight, recording into `metrics`.
///
/// This is the estimation loop, written once for any [`AttitudeFilter`]: each epoch is filtered
/// by [`epoch`] and scored by [`Metrics::score`].
///
/// # Returns
///
/// The estimate at each epoch, as a body-to-world rotation with the right perturbation.
fn track<P: Perturbation, F: AttitudeFilter<P>>(
    mut filter: F,
    flight: &[Readings],
    models: &Models,
    metrics: &mut Metrics,
) -> Result<Vec<So3<f64, Right>>, FilterError> {
    let mut log = RunLog::default();
    for (step, readings) in flight.iter().enumerate() {
        // Until the gate is armed, every accelerometer update is accepted.
        let gate = if readings.time >= GATE_ARMED_AFTER {
            models.gate
        } else {
            f64::INFINITY
        };
        // Filter: one epoch of predictions and updates, timed.
        let failures = &mut metrics.mean_failures;
        let reports = metrics
            .estimate
            .time(|| epoch(&mut filter, readings, models, gate, failures))?;
        // Score: the posterior against the truth.
        metrics.score(step, readings, filter.belief(), &reports, gate.is_finite(), &mut log)?;
    }
    metrics.errors.push(log.errors);
    metrics.nees.push(log.nees);
    metrics.rejections.push(log.rejections);
    Ok(log.estimates)
}

/// The three filters with one perturbation side, over every run of a scenario.
#[derive(Debug)]
struct Side {
    /// The EKF, with its covariance reset.
    extended: Metrics,
    /// The UKF.
    unscented: Metrics,
    /// The UKF with the covariance reset.
    reset: Metrics,
}

impl Side {
    /// Empty accumulators for `runs` runs of `steps` epochs.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            extended: Metrics::new(runs, steps),
            unscented: Metrics::new(runs, steps),
            reset: Metrics::new(runs, steps),
        }
    }

    /// The filters' metrics with their names.
    const fn named(&self) -> [(&'static str, &Metrics); 3] {
        [
            ("EKF", &self.extended),
            ("UKF", &self.unscented),
            ("UKF+reset", &self.reset),
        ]
    }

    /// Every filter's mean failures, summed.
    const fn mean_failures(&self) -> u32 {
        self.extended
            .mean_failures
            .saturating_add(self.unscented.mean_failures)
            .saturating_add(self.reset.mean_failures)
    }

    /// Runs the three filters with perturbation side `P` on one flight, from the same prior.
    ///
    /// # Returns
    ///
    /// Each filter's estimates, in the order of [`Side::named`].
    fn fly<P: Perturbation>(
        &mut self,
        prior: &Matrix3<f64>,
        flight: &[Readings],
        models: &Models,
    ) -> Result<[Vec<So3<f64, Right>>; 3], FilterError>
    where
        Ekf<So3<f64, P>>: AttitudeFilter<P>,
    {
        // --8<-- [start:filters]
        // The same prior for each. The filter type is the only difference between the first two,
        // and the reset the only difference between the last two.
        let extended = Ekf::new(So3::<f64, P>::identity(), Dense::new(*prior)?)?.with_covariance_reset(true);
        let unscented = Ukf::new(So3::<f64, P>::identity(), Dense::new(*prior)?)?;
        let reset = Ukf::new(So3::<f64, P>::identity(), Dense::new(*prior)?)?.with_covariance_reset(true);
        // --8<-- [end:filters]
        Ok([
            track(extended, flight, models, &mut self.extended)?,
            track(unscented, flight, models, &mut self.unscented)?,
            track(reset, flight, models, &mut self.reset)?,
        ])
    }
}

/// Every filter's metrics over every run of one scenario.
#[derive(Debug)]
struct Bank {
    /// The right-perturbation filters.
    right: Side,
    /// The left-perturbation filters, if the scenario ran them.
    left: Option<Side>,
    /// The largest difference between each filter's right and left estimates, in degrees.
    sides_differ: [f64; 3],
}

impl Bank {
    /// Every filter's mean failures, summed.
    fn mean_failures(&self) -> u32 {
        self.right
            .mean_failures()
            .saturating_add(self.left.as_ref().map_or(0, Side::mean_failures))
    }
}

/// The largest angle between two sequences of estimates, in degrees.
fn largest_difference(first: &[So3<f64, Right>], second: &[So3<f64, Right>]) -> f64 {
    first
        .iter()
        .zip(second)
        .map(|(one, other)| body_error(one, other).norm())
        .fold(0.0, f64::max)
}

/// Simulates `runs` flights of `scenario`, each `steps` epochs long, and runs the right-side
/// filters on each, and with `both_sides` the left-side ones too. With `csv`, writes each run's
/// attitude errors to `<csv>-<run>.csv`.
fn run(
    scenario: &Scenario,
    (runs, steps): (u32, u32),
    models: &Models,
    simulator: &mut Simulator,
    (both_sides, csv): (bool, Option<&str>),
) -> Result<Bank, Box<dyn Error>> {
    let prior = scenario.prior();
    let mut bank = Bank {
        right: Side::new(runs, steps),
        left: both_sides.then(|| Side::new(runs, steps)),
        sides_differ: [0.0; 3],
    };
    for run in 0..runs {
        // Simulate the flight once. Every filter below runs on these same readings, so the
        // filters do not disturb the random stream.
        let flight = simulate(scenario, steps, models, simulator)?;
        let right = bank.right.fly::<Right>(&prior, &flight, models)?;
        if let Some(left_side) = &mut bank.left {
            let left = left_side.fly::<Left>(&prior, &flight, models)?;
            for ((largest, right), left) in bank.sides_differ.iter_mut().zip(&right).zip(&left) {
                *largest = largest.max(largest_difference(right, left));
            }
        }
        if let Some(name) = csv {
            write_run(&format!("{name}-{run}.csv"), &bank, &flight)?;
        }
    }
    Ok(bank)
}

/// Writes the last run's attitude errors, one row per epoch.
fn write_run(file: &str, bank: &Bank, flight: &[Readings]) -> Result<(), Box<dyn Error>> {
    let mut csv = Csv::create("attitude_ukf", file, &RUN_COLUMNS)?;
    let columns: Vec<Vec<f64>> = [Some(&bank.right), bank.left.as_ref()]
        .into_iter()
        .flatten()
        .flat_map(Side::named)
        .map(|(_, metrics)| metrics.errors.last().cloned().unwrap_or_default())
        .collect();
    for (step, readings) in flight.iter().enumerate() {
        let mut row = vec![readings.time];
        row.extend((0..RUN_COLUMNS.len().saturating_sub(1)).map(|column| {
            columns
                .get(column)
                .and_then(|errors| errors.get(step))
                .copied()
                .unwrap_or(f64::NAN)
        }));
        csv.row(&row)?;
    }
    csv.finish()?;
    Ok(())
}

/// The CSV columns of a stress-test run, one row per epoch. Errors are in degrees.
const RUN_COLUMNS: [&str; 7] = [
    "time",
    "right_ekf_error",
    "right_ukf_error",
    "right_reset_ukf_error",
    "left_ekf_error",
    "left_ukf_error",
    "left_reset_ukf_error",
];

/// Prints one filter's harness rows from the stress test, then its convergence and how it does
/// once settled.
fn print_harness(name: &str, metrics: &Metrics, runs: u32) {
    println!("{}", metrics.estimate.summary(name));
    println!("{}", metrics.accelerometer.summary("  accelerometer"));
    println!("{}", metrics.magnetometer.summary("  magnetometer"));
    let (converged, median) = metrics.convergence();
    let (nees, error, _) = metrics.settled();
    println!(
        "  converged in {converged} of {runs} runs, median {median:.1} s; settled: NEES {nees:.3}, attitude RMSE \
         {error:.3}°; mean not converged on {} steps",
        metrics.mean_failures,
    );
    let (diverged, converged) = metrics.gate_rejections();
    println!(
        "  gate, armed and outside bursts: rejected {:.1}% of accelerometer updates in the runs that did not converge, \
         {:.2}% in those that did",
        100.0 * diverged,
        100.0 * converged,
    );
}

/// Prints the stress test: every filter's harness rows, and how far the two sides part.
fn print_stress(bank: &Bank, runs: u32) {
    println!(
        "stress test from {STRESS_ERROR_DEGREES}°; converged: error under {CONVERGED_DEGREES}° from then to the end; \
         settled: from {SETTLED_AFTER} s after that"
    );
    println!("{}", Summary::HEADER);
    for (side, filters) in [("right", Some(&bank.right)), ("left", bank.left.as_ref())] {
        for (name, metrics) in filters.into_iter().flat_map(Side::named) {
            print_harness(&format!("{name} {side}"), metrics, runs);
        }
    }
    let [extended, unscented, reset] = bank.sides_differ;
    println!(
        "right and left estimates differ by at most {extended:.2e}° (EKF), {unscented:.1}° (UKF), {reset:.1}° (UKF+reset)"
    );
}

/// One filter at one initial error of the sweep.
#[derive(Clone, Copy, Debug)]
struct SweepCell {
    /// Runs that converged.
    converged: usize,
    /// The median time to converge, in seconds.
    median_time: f64,
    /// The mean run-averaged NEES over the first `SETTLED_AFTER` seconds.
    early_nees: f64,
    /// The mean NEES over the converged runs, once settled.
    settled_nees: f64,
}

impl SweepCell {
    /// The cell for `metrics`.
    fn new(metrics: &Metrics, runs: u32) -> Result<Self, FilterError> {
        let (converged, median_time) = metrics.convergence();
        Ok(Self {
            converged,
            median_time,
            early_nees: metrics.nees(&(0.0..SETTLED_AFTER), runs)?.0,
            settled_nees: metrics.settled().0,
        })
    }
}

/// One initial error of the sweep: the EKF, the UKF and the UKF with the reset.
#[derive(Clone, Debug)]
struct SweepRow {
    /// The initial attitude error, in degrees.
    initial_error: f64,
    /// The filters, in the order of [`Side::named`].
    cells: [SweepCell; 3],
    /// Each filter's run-averaged NEES, epoch by epoch, in the same order.
    nees_per_step: [Vec<f64>; 3],
}

/// Runs the initial-error sweep with the right perturbation.
fn sweep(
    sizes: (u32, u32),
    models: &Models,
    simulator: &mut Simulator,
    mean_failures: &mut u32,
) -> Result<Vec<SweepRow>, Box<dyn Error>> {
    let (runs, _) = sizes;
    let mut rows = Vec::new();
    for initial_error in SWEEP_ERRORS_DEGREES {
        let bank = run(
            &Scenario::from_error(initial_error),
            sizes,
            models,
            simulator,
            (false, None),
        )?;
        *mean_failures = mean_failures.saturating_add(bank.mean_failures());
        let Side {
            extended,
            unscented,
            reset,
        } = &bank.right;
        rows.push(SweepRow {
            initial_error,
            cells: [
                SweepCell::new(extended, runs)?,
                SweepCell::new(unscented, runs)?,
                SweepCell::new(reset, runs)?,
            ],
            nees_per_step: bank.right.named().map(|(_, metrics)| metrics.estimate.nees_per_step()),
        });
    }
    Ok(rows)
}

/// Prints the initial-error sweep and writes it to `sweep.csv`.
fn print_sweep(rows: &[SweepRow], (runs, steps): (u32, u32)) -> Result<(), Box<dyn Error>> {
    println!(
        "initial error sweep, right perturbation, {runs} runs of {:.0} s; NEES: run-averaged over the first \
         {SETTLED_AFTER} s, then over the converged runs once settled",
        f64::from(steps) * epoch_duration()
    );
    println!(
        "         ------------ EKF -------------   ------------ UKF -------------   --------- UKF+reset ----------"
    );
    println!(
        "error    runs  median    NEES early settled  runs  median    NEES early settled  runs  median    NEES early settled"
    );
    let mut csv = Csv::create("attitude_ukf", "sweep.csv", &SWEEP_COLUMNS)?;
    for row in rows {
        print!("{:>4.0}°  ", row.initial_error);
        let mut values = vec![row.initial_error];
        for cell in row.cells {
            print!(
                "{:>6} {:>5.1} s {:>12.3e} {:>7.2}",
                cell.converged, cell.median_time, cell.early_nees, cell.settled_nees
            );
            values.extend([
                f64::from(u32::try_from(cell.converged)?),
                cell.median_time,
                cell.early_nees,
                cell.settled_nees,
            ]);
        }
        println!();
        csv.row(&values)?;
    }
    csv.finish()?;
    Ok(())
}

/// The CSV columns of the initial-error sweep: per filter, the runs that converged, the median
/// time, the early NEES and the settled NEES.
const SWEEP_COLUMNS: [&str; 13] = [
    "initial_error",
    "ekf_converged",
    "ekf_median_time",
    "ekf_early_nees",
    "ekf_settled_nees",
    "ukf_converged",
    "ukf_median_time",
    "ukf_early_nees",
    "ukf_settled_nees",
    "reset_ukf_converged",
    "reset_ukf_median_time",
    "reset_ukf_early_nees",
    "reset_ukf_settled_nees",
];

/// One tumble rate of the rate sweep, for the EKF and the UKF.
#[derive(Clone, Copy, Debug)]
struct RateRow {
    /// The tumble rate $\Omega$, in rad/s.
    rate: f64,
    /// About a fixed axis: the EKF's and the UKF's NEES during the tumble, and the fraction of
    /// tumble epochs inside the bounds.
    fixed: [(f64, f64); 2],
    /// Nutating: the same.
    nutating: [(f64, f64); 2],
    /// Nutating: the EKF's and the UKF's attitude RMSE during the tumble, in degrees.
    nutating_error: [f64; 2],
}

/// Runs the rate sweep with the right perturbation: at each tumble rate, a tumble about a fixed
/// axis and a nutating one.
fn rate_sweep(
    sizes: (u32, u32),
    models: &Models,
    simulator: &mut Simulator,
    mean_failures: &mut u32,
) -> Result<Vec<RateRow>, Box<dyn Error>> {
    let (runs, _) = sizes;
    let (start, duration) = TUMBLE;
    let tumble = start..start + duration;
    let mut rows = Vec::new();
    for turns in TUMBLE_TURNS {
        let mut statistics = [[(0.0, 0.0); 2]; 2];
        let mut nutating_error = [0.0; 2];
        for (nutating, slot) in [false, true].into_iter().zip(&mut statistics) {
            let scenario = Scenario {
                initial_error: RATE_ERROR_DEGREES,
                turns,
                nutating,
            };
            let bank = run(&scenario, sizes, models, simulator, (false, None))?;
            *mean_failures = mean_failures.saturating_add(bank.mean_failures());
            let filters = [&bank.right.extended, &bank.right.unscented];
            let [extended, unscented] = filters;
            *slot = [extended.nees(&tumble, runs)?, unscented.nees(&tumble, runs)?];
            if nutating {
                nutating_error = filters.map(|metrics| metrics.rms_error(&tumble));
            }
        }
        let [fixed, nutating] = statistics;
        rows.push(RateRow {
            rate: tumble_rate(turns),
            fixed,
            nutating,
            nutating_error,
        });
    }
    Ok(rows)
}

/// Prints the rate sweep and writes it to `rates.csv`.
fn print_rates(rows: &[RateRow], runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let (start, duration) = TUMBLE;
    println!(
        "tumble rate sweep, right perturbation, from {RATE_ERROR_DEGREES}°; NEES run-averaged over the tumble ({start} \
         to {} s), 95% bounds [{lower:.3}, {upper:.3}], and % of its epochs in",
        start + duration
    );
    println!("               ------------ fixed axis ------------   ------------- nutating -------------");
    println!(
        "rate (rad/s)       EKF NEES           UKF NEES           EKF NEES           UKF NEES        RMSE EKF, UKF"
    );
    let mut csv = Csv::create("attitude_ukf", "rates.csv", &RATE_COLUMNS)?;
    let cell = |(nees, inside): (f64, f64)| format!("{nees:>11.3} {:>5.1}%", 100.0 * inside);
    for row in rows {
        let [fixed_extended, fixed_unscented] = row.fixed;
        let [nutating_extended, nutating_unscented] = row.nutating;
        let [extended_error, unscented_error] = row.nutating_error;
        println!(
            "{:>12.2}  {}  {}  {}  {}  {extended_error:>6.2}°, {unscented_error:>6.2}°",
            row.rate,
            cell(fixed_extended),
            cell(fixed_unscented),
            cell(nutating_extended),
            cell(nutating_unscented),
        );
        csv.row(&[
            row.rate,
            fixed_extended.0,
            fixed_unscented.0,
            nutating_extended.0,
            nutating_unscented.0,
            extended_error,
            unscented_error,
        ])?;
    }
    csv.finish()?;
    Ok(())
}

/// The CSV columns of the rate sweep.
const RATE_COLUMNS: [&str; 7] = [
    "rate",
    "fixed_ekf_nees",
    "fixed_ukf_nees",
    "nutating_ekf_nees",
    "nutating_ukf_nees",
    "nutating_ekf_error",
    "nutating_ukf_error",
];

/// One gyro step from the same belief through the EKF and the UKF, at the sweep's top rate.
///
/// # Returns
///
/// The angle between the two predicted means, in radians, and the norm of the difference of the
/// predicted covariances relative to the EKF's.
fn propagation_difference<P: Perturbation>(models: &Models) -> Result<(f64, f64), FilterError>
where
    Ekf<So3<f64, P>>: AttitudeFilter<P>,
{
    let [axis, _, _] = tumble_frame();
    let rate = axis * tumble_rate(TUMBLE_TURNS.last().copied().unwrap_or(1.0));
    // About 30° RMS, not aligned with the axes, about a mean away from the identity.
    let covariance = Matrix3::new(0.12, 0.03, -0.02, 0.03, 0.08, 0.01, -0.02, 0.01, 0.07);
    let mean = So3::<f64, P>::from_rotation_vector(&Vector3::new(0.3, -0.2, 0.5));
    let mut extended = Ekf::new(mean, Dense::new(covariance)?)?;
    let mut unscented = Ukf::new(mean, Dense::new(covariance)?)?;
    extended.predict(&models.gyroscope, &rate)?;
    unscented.predict(&models.gyroscope, &rate)?;
    let means = unscented.belief().mean().boxminus(extended.belief().mean()).norm();
    let extended_covariance = extended.belief().covariance().dense();
    let covariances =
        (unscented.belief().covariance().dense() - extended_covariance).norm() / extended_covariance.norm();
    Ok((means, covariances))
}

/// Prints each filter's runtime per epoch in the stress test, and the propagation comparison.
fn print_costs(bank: &Bank, propagation: &[(f64, f64); 2]) {
    let [extended, unscented, reset] = bank.right.named().map(|(_, metrics)| metrics.micros_per_epoch());
    println!(
        "runtime per epoch (10 predictions, up to 2 updates and the gate's clone), right perturbation: EKF {extended:.2} \
         µs, UKF {unscented:.2} µs ({:.1}×), UKF+reset {reset:.2} µs ({:.1}×)",
        unscented / extended,
        reset / extended,
    );
    let top_rate = tumble_rate(TUMBLE_TURNS.last().copied().unwrap_or(1.0));
    for ((means, covariances), side) in propagation.iter().zip(["right", "left"]) {
        println!(
            "one gyro step at {top_rate:.1} rad/s, {side} perturbation: EKF and UKF means differ by {means:.1e} rad, \
             covariances by {covariances:.1e} of their size"
        );
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 31,
        runs: 100,
        steps: 600,
        figure: false,
    })?;
    let models = Models::new()?;
    // One random stream for all three experiments, drawn in this order.
    let mut simulator = Simulator::new(options.seed);
    let runs = options.runs;

    // Experiment 1, the stress test: a 150° initial error, on both perturbation sides.
    let stress_scenario = Scenario::from_error(STRESS_ERROR_DEGREES);
    let stress = run(
        &stress_scenario,
        (runs, options.steps),
        &models,
        &mut simulator,
        (true, Some("stress-run")),
    )?;
    print_stress(&stress, runs);
    let mut mean_failures = stress.mean_failures();
    println!();

    // Experiment 2: the initial error swept from 10° to 170°.
    let sweep_sizes = (runs, options.steps.min(SWEEP_STEPS));
    let rows = sweep(sweep_sizes, &models, &mut simulator, &mut mean_failures)?;
    print_sweep(&rows, sweep_sizes)?;
    println!();

    // Experiment 3: the tumble rate swept, about a fixed axis and nutating.
    let rates = rate_sweep(
        (runs, options.steps.min(RATE_STEPS)),
        &models,
        &mut simulator,
        &mut mean_failures,
    )?;
    print_rates(&rates, runs)?;
    println!();

    // One gyro step through each filter from the same belief, to compare the two predictions
    // directly, then the costs and the checks.
    let propagation = [
        propagation_difference::<Right>(&models)?,
        propagation_difference::<Left>(&models)?,
    ];
    print_costs(&stress, &propagation);
    println!("UKF sigma-point mean: FilterError::NotConverged on {mean_failures} steps, over every filter and run");
    if options.figure {
        for path in figures(&stress, &rows, &rates, runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&stress, &rows, &rates, &propagation, mean_failures, runs)
}

/// The figures: the run-averaged NEES from `NEES_FIGURE_ERROR_DEGREES`, the share of stress-test
/// runs within `CONVERGED_DEGREES` over time, the sweep's converged runs, and the rate sweep's NEES
/// during the tumble.
fn figures(stress: &Bank, rows: &[SweepRow], rates: &[RateRow], runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let names = stress.right.named().map(|(name, _)| name);
    let colors = [Color::Orange, Color::Green, Color::Blue];
    let percent = |count: usize| 100.0 * f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / f64::from(runs);
    let shown = rows
        .iter()
        .find(|row| (row.initial_error - NEES_FIGURE_ERROR_DEGREES).abs() < f64::EPSILON);
    let steps = shown.and_then(|row| row.nees_per_step.first()).map_or(0, Vec::len);
    let mut nees = Figure::new("time (s)", "log₁₀ NEES, averaged over runs").band(
        "95% bounds",
        Color::Grey,
        (0..steps).map(|step| (epoch_time(step), lower.log10(), upper.log10())),
    );
    for (index, (name, color)) in names.into_iter().zip(colors).enumerate() {
        let per_step = shown
            .and_then(|row| row.nees_per_step.get(index))
            .cloned()
            .unwrap_or_default();
        let points = per_step
            .into_iter()
            .enumerate()
            .map(|(step, value)| (epoch_time(step), value.log10()));
        nees = nees.line(name, color, points);
    }
    let mut within = Figure::new("time (s)", format!("runs within {CONVERGED_DEGREES}° (%)").as_str());
    for ((name, metrics), color) in stress.right.named().into_iter().zip(colors) {
        let steps = metrics.errors.first().map_or(0, Vec::len);
        let points = (0..steps).map(|step| {
            let count = metrics
                .errors
                .iter()
                .filter(|run| run.get(step).is_some_and(|&error| error < CONVERGED_DEGREES))
                .count();
            (epoch_time(step), percent(count))
        });
        within = within.line(name, color, points);
    }
    let mut sweep = Figure::new("initial attitude error (deg)", "runs converged (%)").legend(Corner::LowerLeft);
    for (index, (name, color)) in names.into_iter().zip(colors).enumerate() {
        let points = rows.iter().filter_map(|row| {
            row.cells
                .get(index)
                .map(|cell| (row.initial_error, percent(cell.converged)))
        });
        sweep = sweep.line(name, color, points);
    }
    let rate_points = |select: fn(&RateRow) -> f64| -> Vec<(f64, f64)> {
        rates
            .iter()
            .map(|row| (row.rate.log10(), select(row).log10()))
            .collect()
    };
    let rate_figure = Figure::new("log₁₀ tumble rate (rad/s)", "log₁₀ NEES during the tumble")
        .band(
            "95% bounds",
            Color::Grey,
            rates.iter().map(|row| (row.rate.log10(), lower.log10(), upper.log10())),
        )
        .line("EKF, fixed axis", Color::Orange, rate_points(|row| row.fixed[0].0))
        .dots("UKF, fixed axis", Color::Blue, rate_points(|row| row.fixed[1].0))
        .line("EKF, nutating", Color::Red, rate_points(|row| row.nutating[0].0))
        .dots("UKF, nutating", Color::Green, rate_points(|row| row.nutating[1].0));
    Ok(vec![
        nees.legend(Corner::UpperRight).save("attitude_ukf_nees")?,
        within.legend(Corner::LowerRight).save("attitude_ukf_converged")?,
        sweep.save("attitude_ukf_sweep")?,
        rate_figure.save("attitude_ukf_rates")?,
    ])
}

/// Fails if the UKF's sigma-point mean failed to converge, if a filter is inconsistent once it has
/// converged from 10°, if the EKF and the UKF propagate the gyro differently, if a filter's NEES
/// leaves its bounds during a fixed-axis tumble, if the EKF and the UKF part from their bounds at
/// different rates in a nutating tumble, or if the UKF with the reset converges in fewer runs than
/// the EKF anywhere.
fn check(
    stress: &Bank,
    rows: &[SweepRow],
    rates: &[RateRow],
    propagation: &[(f64, f64)],
    mean_failures: u32,
    runs: u32,
) -> Result<(), Box<dyn Error>> {
    if mean_failures > 0 {
        return Err(format!(
            "{} on {mean_failures} steps of the UKF's sigma-point mean",
            FilterError::NotConverged
        )
        .into());
    }
    for side in [Some(&stress.right), stress.left.as_ref()].into_iter().flatten() {
        let (extended, _) = side.extended.convergence();
        let (reset, _) = side.reset.convergence();
        if reset < extended {
            return Err(format!(
                "stress test: the UKF with the reset converged in {reset} runs, the EKF in {extended}"
            )
            .into());
        }
    }
    check_sweep(rows, runs)?;
    for &(means, covariances) in propagation {
        if !(means <= PROPAGATIONS_AGREE && covariances <= PROPAGATIONS_AGREE) {
            return Err(format!("EKF and UKF gyro propagation differ: {means:.1e} rad, {covariances:.1e}").into());
        }
    }
    check_rates(rates, runs)
}

/// Fails if a filter does not converge in every run from 10° or is inconsistent once settled, or if
/// the UKF with the reset converges in fewer runs than the EKF at any initial error.
fn check_sweep(rows: &[SweepRow], runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let runs_count = usize::try_from(runs)?;
    if let Some(smallest) = rows.first() {
        for cell in smallest.cells {
            // A NaN mean (nothing was recorded) fails too.
            if cell.converged < runs_count || !(lower..=upper).contains(&cell.settled_nees) {
                return Err(format!(
                    "from {}°, a filter converged in {} of {runs} runs with settled NEES {:.3}, bounds [{lower:.3}, {upper:.3}]",
                    smallest.initial_error, cell.converged, cell.settled_nees
                )
                .into());
            }
        }
    }
    for row in rows {
        let [extended, _, reset] = row.cells;
        if reset.converged < extended.converged {
            return Err(format!(
                "from {}°, the UKF with the reset converged in {} runs, the EKF in {}",
                row.initial_error, reset.converged, extended.converged
            )
            .into());
        }
    }
    Ok(())
}

/// Fails if a filter's NEES leaves its bounds during a fixed-axis tumble, or if in a nutating tumble
/// the EKF's NEES never leaves them or the UKF's leaves at a different rate.
fn check_rates(rates: &[RateRow], runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let inside = |nees: f64| (lower..=upper).contains(&nees);
    for row in rates {
        for (name, (nees, _)) in ["EKF", "UKF"].into_iter().zip(row.fixed) {
            if !inside(nees) {
                return Err(format!(
                    "{name} NEES {nees:.3} during a fixed-axis tumble at {:.1} rad/s, outside [{lower:.3}, {upper:.3}]",
                    row.rate
                )
                .into());
            }
        }
    }
    let first_out = |filter: usize| {
        rates
            .iter()
            .find(|row| row.nutating.get(filter).is_some_and(|&(nees, _)| !inside(nees)))
            .map(|row| row.rate)
    };
    match (first_out(0), first_out(1)) {
        (Some(extended), Some(unscented)) if (extended - unscented).abs() < f64::EPSILON => Ok(()),
        (extended, unscented) => Err(format!(
            "nutating tumble: EKF NEES first out of bounds at {extended:?} rad/s, UKF at {unscented:?} rad/s"
        )
        .into()),
    }
}
