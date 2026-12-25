//! 2-D navigation: an EKF on the pose manifold $\mathbb{R}^2 \times SO(2)$, against a naive EKF
//! that treats the heading as a real number.
//!
//! A wheeled vehicle weaves westward, so its heading crosses ±π every 10 s. Odometry at 100 Hz
//! drives the prediction; GNSS and a compass correct it at 10 Hz. Both filters get the same data
//! and the same models. The only difference is the state: the manifold EKF uses
//! `estimate_examples::navigation::Pose`, whose ⊟ wraps the heading difference, and the naive
//! EKF uses `Vector3<f64>`, where it is plain subtraction. See `docs/examples/navigation.md`.
//!
//! # The models
//!
//! The state and the three models are defined in `estimate-examples/src/navigation.rs`, where each
//! `impl` block is the code you would write for a model of your own. The naive baseline's models
//! are defined in this file.
//!
//! | Model | What it is | Traits it implements | Defined in |
//! |---|---|---|---|
//! | `Pose` | the state $(p, \theta)$ | `Manifold` (`boxplus`, `boxminus`), so the heading wraps | `src/navigation.rs` |
//! | `Unicycle` | the motion, $f$, $Q$ and $F$, with an `Odometry` reading as its input | `ProcessModel` (the input type), `GaussianProcess` (`transition`, `process_noise`), `LinearizeProcess` (`transition_jacobian`) | `src/navigation.rs` |
//! | `Gnss` | a position fix, $z = p + v$ | `MeasurementModel` (the measurement type), `GaussianMeasurement` (`observe`, `measurement_noise`), `LinearizeMeasurement` (`observation_jacobian`) | `src/navigation.rs` |
//! | `Compass` | a heading, $z = \theta \boxplus v$ on `So2` | the same three as `Gnss` | `src/navigation.rs` |
//! | `Naive<M>` | the same three models with the state a `Vector3<f64>` | the same traits again, for the other state type | this file |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Naive` | the baseline's models: the shared ones, re-declared for a vector state |
//! | `models`, `prior` | build the models and the prior from the constants below |
//! | `Drive` | the simulated vehicle: `Drive::epoch` moves the truth and reads the sensors |
//! | `Navigators` | the two filters; `Navigators::step` is the predict/update recursion |
//! | `Scores`, `Metrics` | NEES, NIS and errors over the runs, and run 0 for the figures |
//! | `drive` | one Monte Carlo run: simulate, filter, record |
//! | `main` | runs every drive, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example navigation`. It prints the harness
//! summary for each filter and sensor, then position and heading errors. It writes one CSV per run
//! under `target/examples/navigation/`, and `--figure` redraws
//! `docs/examples/figures/navigation_*.svg`. It exits with an error if the manifold EKF's mean
//! NEES leaves its bounds, if its NIS leaves its bounds on too many steps, if its compass
//! innovation ever jumps across ±π, or if the naive EKF never meets the wrap-around (so the
//! comparison would show nothing).

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::chi_squared_bounds;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, GaussianReport};
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::navigation::{Compass, Gnss, Odometry, Pose, Unicycle, Weave};
use estimate_examples::{Consistency, Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix1, Matrix1x3, Matrix2, Matrix2x3, Matrix3, U1, U2, Vector1, Vector2, Vector3};

/// Odometry steps per GNSS and compass epoch: 100 Hz against 10 Hz.
const ODOMETRY_STEPS_PER_EPOCH: u32 = 10;
/// Seconds between odometry readings, $\Delta t$.
const ODOMETRY_STEP: f64 = 0.01;
/// Odometry speed noise $\sigma_v$, in m/s.
const SPEED_DEVIATION: f64 = 0.05;
/// Odometry yaw-rate noise $\sigma_\omega$, in rad/s.
const TURN_RATE_DEVIATION: f64 = 0.01;
/// Slip per odometry step, the standard deviations of $Q_0$: position (m) and heading (rad).
///
/// Random walks of 10 cm/√s and 3 mrad/√s, about 2% of the distance driven.
const SLIP_DEVIATION: (f64, f64) = (1e-2, 3e-4);
/// GNSS noise $\sigma_g$, in metres.
const GNSS_DEVIATION: f64 = 2.0;
/// Compass noise $\sigma_c$, in degrees.
const COMPASS_DEVIATION_DEGREES: f64 = 3.0;
/// The drive: 5 m/s, the heading weaving as $\theta(t) = \pi + A \sin(2\pi t / T + \phi)$ with
/// $A = 1.5$ rad and $T = 20$ s, so it crosses ±π twice per period, first at 2 s.
const WEAVE: Weave = Weave {
    speed: 5.0,
    amplitude: 1.5,
    period: 20.0,
    first_crossing: 2.0,
};
/// Prior standard deviations: position (m) and heading (degrees).
const PRIOR_DEVIATION: (f64, f64) = (2.0, 5.0);
/// The fraction of steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// A compass innovation above this, in degrees, has jumped across ±π.
const SPIKE_DEGREES: f64 = 90.0;
/// The wrap figure shows run 0 from this long before the naive EKF's first compass spike to this
/// long after it, in seconds.
const WRAP_WINDOW: (f64, f64) = (1.0, 2.0);
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 3;

/// The CSV columns, one row per epoch.
const COLUMNS: [&str; 13] = [
    "time",
    "true_x",
    "true_y",
    "true_heading",
    "compass",
    "manifold_x",
    "manifold_y",
    "manifold_heading",
    "naive_x",
    "naive_y",
    "naive_heading",
    "manifold_compass_innovation",
    "naive_compass_innovation",
];

/// The naive baseline's state: $(p_x, p_y, \theta) \in \mathbb{R}^3$, the heading a plain number.
fn to_pose(state: &Vector3<f64>) -> Pose {
    Pose {
        position: state.fixed_rows::<2>(0).into_owned(),
        heading: So2::from_radians(state.z),
    }
}

/// A pose as the naive baseline stores it, with the heading wrapped to $(-\pi, \pi]$.
fn to_vector(pose: &Pose) -> Vector3<f64> {
    Vector3::new(pose.position.x, pose.position.y, pose.heading.radians())
}

// --8<-- [start:naive]
/// A model of the naive baseline: the same model on $\mathbb{R}^3$, by converting the state.
///
/// The process wraps the heading to $(-\pi, \pi]$ after each step, as a navigation engineer would.
/// The compass measures a plain number, so the innovation is $z - \theta$ with no wrap.
#[derive(Clone, Copy, Debug)]
struct Naive<M>(M);

// The model traits take the state as a type parameter, so one model can be declared for a second
// state type. Each impl below is the layer for `Vector3<f64>` that `Unicycle`, `Gnss` and `Compass`
// already have for `Pose`, and each forwards to it.

// Layer 1 for the process: the same input, on the vector state.
impl ProcessModel<Vector3<f64>> for Naive<Unicycle> {
    type Input = Odometry;
}

// Layer 2: f and Q, by converting the vector to a pose and back.
impl GaussianProcess<Vector3<f64>> for Naive<Unicycle> {
    fn transition(&self, state: &Vector3<f64>, odometry: &Odometry) -> Vector3<f64> {
        to_vector(&self.0.transition(&to_pose(state), odometry))
    }
    fn process_noise(&self, state: &Vector3<f64>, odometry: &Odometry) -> Matrix3<f64> {
        self.0.process_noise(&to_pose(state), odometry)
    }
}

// Layer 2: F. The tangent coordinates of a pose are (δp, δθ), the same as the vector's, so the
// unicycle's analytic Jacobian carries over unchanged.
impl LinearizeProcess<Vector3<f64>> for Naive<Unicycle> {
    fn transition_jacobian(&self, state: &Vector3<f64>, odometry: &Odometry) -> Result<Matrix3<f64>, FilterError> {
        self.0.transition_jacobian(&to_pose(state), odometry)
    }
}

// GNSS on the vector state: the reading is a position either way.
impl MeasurementModel<Vector3<f64>> for Naive<Gnss> {
    type Z = Vector2<f64>;
}

impl GaussianMeasurement<Vector3<f64>> for Naive<Gnss> {
    fn observe(&self, state: &Vector3<f64>) -> Vector2<f64> {
        self.0.observe(&to_pose(state))
    }
    fn measurement_noise(&self, state: &Vector3<f64>) -> Matrix2<f64> {
        self.0.measurement_noise(&to_pose(state))
    }
}

impl LinearizeMeasurement<Vector3<f64>> for Naive<Gnss> {
    fn observation_jacobian(&self, state: &Vector3<f64>) -> Result<Matrix2x3<f64>, FilterError> {
        self.0.observation_jacobian(&to_pose(state))
    }
}

// The compass on the vector state. This is the one place the baseline differs: the reading is
// declared as a `Vector1`, a plain number, where `Compass` declares an `So2`. The filter computes
// the innovation with the measurement type's ⊟, which for a vector is subtraction.
impl MeasurementModel<Vector3<f64>> for Naive<Compass> {
    type Z = Vector1<f64>;
}

impl GaussianMeasurement<Vector3<f64>> for Naive<Compass> {
    /// $h(x) = \theta$ as a plain number, so the innovation $z - h(x)$ is plain subtraction.
    fn observe(&self, state: &Vector3<f64>) -> Vector1<f64> {
        Vector1::new(state.z)
    }
    fn measurement_noise(&self, state: &Vector3<f64>) -> Matrix1<f64> {
        self.0.measurement_noise(&to_pose(state))
    }
}

impl LinearizeMeasurement<Vector3<f64>> for Naive<Compass> {
    fn observation_jacobian(&self, state: &Vector3<f64>) -> Result<Matrix1x3<f64>, FilterError> {
        self.0.observation_jacobian(&to_pose(state))
    }
}
// --8<-- [end:naive]

/// The models the filters share, and the truth's motion.
#[derive(Clone, Copy, Debug)]
struct Models {
    /// Odometry, with the reading noise and slip in its process noise.
    unicycle: Unicycle,
    /// The truth's motion: the commanded input exactly, up to slip.
    truth_motion: Unicycle,
    /// GNSS position.
    gnss: Gnss,
    /// Compass heading.
    compass: Compass,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// `Unicycle`, `Gnss` and `Compass` are structs with hand-written trait impls in
/// `estimate_examples::navigation`. A model is only its parameters: building one computes nothing.
fn models() -> Models {
    let (slip_position, slip_heading) = SLIP_DEVIATION;
    // Q₀, the slip added on every odometry step, in the tangent space (δp, δθ).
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
    Models {
        unicycle,
        // The odometry noise is in the readings the filters get, not in the truth's motion, so the
        // simulator steps the truth with a copy of the model that has slip only.
        truth_motion: Unicycle {
            speed_deviation: 0.0,
            turn_rate_deviation: 0.0,
            ..unicycle
        },
        gnss: Gnss {
            deviation: GNSS_DEVIATION,
        },
        compass: Compass {
            deviation: COMPASS_DEVIATION_DEGREES.to_radians(),
        },
    }
}
// --8<-- [end:models]

/// The prior $\mathcal{N}(\bar x_0, P_0)$, the same for every run: at the origin, on the weave's
/// initial heading. The covariance is in the tangent space, $(\delta_p, \delta_\theta)$.
fn prior() -> (Pose, Matrix3<f64>) {
    let (position_deviation, heading_deviation) = PRIOR_DEVIATION;
    let covariance = Matrix3::from_diagonal(&Vector3::new(
        position_deviation.powi(2),
        position_deviation.powi(2),
        heading_deviation.to_radians().powi(2),
    ));
    let mean = Pose {
        position: Vector2::zeros(),
        heading: WEAVE.initial_heading(),
    };
    (mean, covariance)
}

/// What the sensors gave the filters over one 10 Hz epoch.
#[derive(Clone, Debug)]
struct Readings {
    /// The odometry readings since the last epoch, oldest first.
    odometry: Vec<Odometry>,
    /// The GNSS fix at the end of the epoch.
    fix: Vector2<f64>,
    /// The compass reading at the end of the epoch.
    heading: So2<f64>,
}

/// The simulated vehicle: the truth, which the filters never see.
#[derive(Clone, Copy, Debug)]
struct Drive {
    /// The true pose.
    truth: Pose,
    /// Seconds since the start.
    time: f64,
}

impl Drive {
    /// Starts a drive from a draw of the prior, so the filters' prior is the right one.
    fn start(prior: &(Pose, Matrix3<f64>), simulator: &mut Simulator) -> Result<Self, FilterError> {
        let (prior_mean, prior_covariance) = prior;
        Ok(Self {
            truth: prior_mean.boxplus(&simulator.tangent_noise(prior_mean, prior_covariance)?),
            time: 0.0,
        })
    }

    /// Drives one epoch and reads the sensors at its end.
    ///
    /// The truth follows the commanded input and picks up slip. Each odometry reading is the
    /// commanded input plus noise, which is what the unicycle's $Q$ describes.
    fn epoch(&mut self, models: &Models, simulator: &mut Simulator) -> Result<Readings, FilterError> {
        let mut odometry = Vec::new();
        for _ in 0..ODOMETRY_STEPS_PER_EPOCH {
            // The command at the middle of the step.
            let commanded = WEAVE.command(self.time + 0.5 * ODOMETRY_STEP);
            self.truth = simulator.advance(&models.truth_motion, &self.truth, &commanded)?;
            odometry.push(Odometry {
                speed: SPEED_DEVIATION.mul_add(simulator.standard_normal(), commanded.speed),
                turn_rate: TURN_RATE_DEVIATION.mul_add(simulator.standard_normal(), commanded.turn_rate),
            });
            self.time += ODOMETRY_STEP;
        }
        // The simulator draws each reading from the same measurement model the filters use.
        let fix = simulator.measure(&models.gnss, &self.truth)?;
        let heading = simulator.measure(&models.compass, &self.truth)?;
        Ok(Readings { odometry, fix, heading })
    }
}

/// The two filters that follow one drive.
struct Navigators {
    /// The EKF on the pose manifold.
    manifold: Ekf<Pose>,
    /// The same filter type on $\mathbb{R}^3$: the baseline.
    naive: Ekf<Vector3<f64>>,
}

/// What one filter's two updates of an epoch reported: innovation, NIS and log-likelihood.
struct Reports {
    /// The GNSS update's report.
    gnss: GaussianReport<f64, U2>,
    /// The compass update's report.
    compass: GaussianReport<f64, U1>,
}

// --8<-- [start:filters]
impl Navigators {
    /// Starts both filters from the same prior. They differ only in their state type.
    fn new(prior: &(Pose, Matrix3<f64>)) -> Result<Self, FilterError> {
        let (prior_mean, prior_covariance) = *prior;
        Ok(Self {
            manifold: Ekf::new(prior_mean, Dense::new(prior_covariance)?)?,
            naive: Ekf::new(to_vector(&prior_mean), Dense::new(prior_covariance)?)?,
        })
    }

    /// One 10 Hz epoch of the recursion for each filter: a prediction per odometry reading, then a
    /// GNSS update and a compass update. Each closure is timed for the runtime column.
    ///
    /// Returns the manifold EKF's reports, then the naive EKF's.
    fn step(
        &mut self,
        models: &Models,
        readings: &Readings,
        scores: &mut Scores,
    ) -> Result<(Reports, Reports), FilterError> {
        let (manifold, naive) = (&mut self.manifold, &mut self.naive);
        let manifold_reports = scores.manifold.estimate.time(|| {
            // Predict: x⁻ = f(x, ũ), P⁻ = F P Fᵀ + Q, once per odometry reading.
            for reading in &readings.odometry {
                manifold.predict(&models.unicycle, reading)?;
            }
            // Update: two sensors at the same time are two updates, one after the other.
            Ok::<_, FilterError>(Reports {
                gnss: manifold.update(&models.gnss, &readings.fix)?,
                compass: manifold.update(&models.compass, &readings.heading)?,
            })
        })?;
        let naive_reports = scores.naive.estimate.time(|| {
            for reading in &readings.odometry {
                naive.predict(&Naive(models.unicycle), reading)?;
            }
            // The baseline is handed the compass reading as a number.
            let heading = Vector1::new(readings.heading.radians());
            Ok::<_, FilterError>(Reports {
                gnss: naive.update(&Naive(models.gnss), &readings.fix)?,
                compass: naive.update(&Naive(models.compass), &heading)?,
            })
        })?;
        Ok((manifold_reports, naive_reports))
    }
}
// --8<-- [end:filters]

/// Accumulators for one filter: the estimate, and each sensor's innovations.
#[derive(Debug)]
struct Metrics {
    /// NEES and RMSE.
    estimate: MonteCarlo,
    /// GNSS NIS.
    gnss: MonteCarlo,
    /// Compass NIS.
    compass: MonteCarlo,
    /// Sum of squared position errors and of squared heading errors, and the count.
    squared_errors: (f64, f64, f64),
    /// The largest heading error, in degrees.
    largest_heading_error: f64,
    /// The number of compass innovations larger than `SPIKE_DEGREES`.
    compass_spikes: u32,
}

impl Metrics {
    /// Empty accumulators.
    fn new(options: &Options) -> Self {
        Self {
            estimate: MonteCarlo::new(options.runs, options.steps),
            gnss: MonteCarlo::new(options.runs, options.steps),
            compass: MonteCarlo::new(options.runs, options.steps),
            squared_errors: (0.0, 0.0, 0.0),
            largest_heading_error: 0.0,
            compass_spikes: 0,
        }
    }

    /// Records the estimate against the truth, with the error taken on the pose manifold.
    fn record(
        &mut self,
        step: usize,
        estimate: &Pose,
        covariance: &Matrix3<f64>,
        truth: &Pose,
    ) -> Result<Vector3<f64>, FilterError> {
        self.estimate.record_estimate(step, estimate, covariance, truth)?;
        let error = truth.boxminus(estimate);
        self.squared_errors.0 += error.fixed_rows::<2>(0).norm_squared();
        self.squared_errors.1 += error.z.powi(2);
        self.squared_errors.2 += 1.0;
        self.largest_heading_error = self.largest_heading_error.max(error.z.abs().to_degrees());
        Ok(error)
    }

    /// Records each sensor's NIS, and counts a compass innovation that jumped across ±π.
    fn record_innovations(&mut self, step: usize, reports: &Reports) {
        self.gnss.record_innovation(step, &reports.gnss);
        self.compass.record_innovation(step, &reports.compass);
        if reports.compass.innovation().x.abs().to_degrees() > SPIKE_DEGREES {
            self.compass_spikes = self.compass_spikes.saturating_add(1);
        }
    }

    /// Prints the harness rows, then position and heading errors.
    fn print(&self, name: &str) {
        println!("{}", self.estimate.summary(name));
        println!("{}", self.gnss.summary("  GNSS"));
        println!("{}", self.compass.summary("  compass"));
        let (position, heading, count) = self.squared_errors;
        println!(
            "  position RMSE {:.3} m, heading RMSE {:.3}°, largest heading error {:.2}°, compass innovations over \
             {SPIKE_DEGREES}°: {}",
            (position / count).sqrt(),
            (heading / count).sqrt().to_degrees(),
            self.largest_heading_error,
            self.compass_spikes,
        );
    }
}

/// One epoch of run 0, for the figures. Angles are in degrees, headings in $(-180, 180]$.
#[derive(Clone, Copy, Debug)]
struct Epoch {
    /// Time, in seconds.
    time: f64,
    /// The true heading.
    true_heading: f64,
    /// The compass reading.
    compass: f64,
    /// The manifold EKF's heading.
    manifold_heading: f64,
    /// The naive EKF's heading.
    naive_heading: f64,
    /// The manifold EKF's heading error and its standard deviation.
    manifold_error: (f64, f64),
    /// The naive EKF's heading error, taken on the manifold.
    naive_error: f64,
    /// The naive EKF's compass innovation.
    naive_innovation: f64,
}

/// Everything accumulated over the Monte Carlo runs.
#[derive(Debug)]
struct Scores {
    /// The manifold EKF's metrics.
    manifold: Metrics,
    /// The naive EKF's metrics.
    naive: Metrics,
    /// Run 0, epoch by epoch, for the figures.
    run_zero: Vec<Epoch>,
}

impl Scores {
    /// Empty scores.
    fn new(options: &Options) -> Self {
        Self {
            manifold: Metrics::new(options),
            naive: Metrics::new(options),
            run_zero: Vec::new(),
        }
    }

    /// Scores both posteriors against the truth after one epoch, and returns the epoch's CSV row.
    ///
    /// `keep` also stores the epoch for the figures.
    fn record(
        &mut self,
        step: usize,
        drive: &Drive,
        readings: &Readings,
        navigators: &Navigators,
        reports: &(Reports, Reports),
        keep: bool,
    ) -> Result<[f64; 13], FilterError> {
        let Drive { truth, time } = *drive;
        let (manifold_reports, naive_reports) = reports;
        self.manifold.record_innovations(step, manifold_reports);
        self.naive.record_innovations(step, naive_reports);
        let manifold_estimate = *navigators.manifold.belief().mean();
        let manifold_covariance = navigators.manifold.belief().covariance().dense();
        // The naive estimate is scored on the manifold too, so the comparison measures the
        // filter, not the metric.
        let naive_estimate = to_pose(navigators.naive.belief().mean());
        let naive_covariance = navigators.naive.belief().covariance().dense();
        let manifold_error = self
            .manifold
            .record(step, &manifold_estimate, &manifold_covariance, &truth)?;
        let naive_error = self.naive.record(step, &naive_estimate, &naive_covariance, &truth)?;
        if keep {
            self.run_zero.push(Epoch {
                time,
                true_heading: truth.heading.degrees(),
                compass: readings.heading.degrees(),
                manifold_heading: manifold_estimate.heading.degrees(),
                naive_heading: naive_estimate.heading.degrees(),
                manifold_error: (
                    manifold_error.z.to_degrees(),
                    manifold_covariance.m33.sqrt().to_degrees(),
                ),
                naive_error: naive_error.z.to_degrees(),
                naive_innovation: naive_reports.compass.innovation().x.to_degrees(),
            });
        }
        Ok([
            time,
            truth.position.x,
            truth.position.y,
            truth.heading.radians(),
            readings.heading.radians(),
            manifold_estimate.position.x,
            manifold_estimate.position.y,
            manifold_estimate.heading.radians(),
            naive_estimate.position.x,
            naive_estimate.position.y,
            naive_estimate.heading.radians(),
            manifold_reports.compass.innovation().x,
            naive_reports.compass.innovation().x,
        ])
    }
}

/// One Monte Carlo run: simulates a drive, follows it with both filters, and writes the run's CSV.
fn drive(
    run: u32,
    steps: usize,
    models: &Models,
    simulator: &mut Simulator,
    scores: &mut Scores,
) -> Result<(), Box<dyn Error>> {
    let prior = prior();
    let mut drive = Drive::start(&prior, simulator)?;
    let mut navigators = Navigators::new(&prior)?;
    let mut csv = Csv::create("navigation", &format!("run-{run}.csv"), &COLUMNS)?;
    for step in 0..steps {
        // Simulate: the truth moves, and the sensors read it.
        let readings = drive.epoch(models, simulator)?;
        // Filter: predict through the odometry, update on the fix and the compass.
        let reports = navigators.step(models, &readings, scores)?;
        // Score: compare both posteriors with the truth.
        let row = scores.record(step, &drive, &readings, &navigators, &reports, run == 0)?;
        csv.row(&row)?;
    }
    csv.finish()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 7,
        runs: 100,
        steps: 600,
        figure: false,
    })?;
    let models = models();
    let steps = usize::try_from(options.steps)?;
    // One random stream for every run, so a seed reproduces the whole experiment.
    let mut simulator = Simulator::new(options.seed);
    let mut scores = Scores::new(&options);
    for run in 0..options.runs {
        drive(run, steps, &models, &mut simulator, &mut scores)?;
    }

    println!("{}", Summary::HEADER);
    scores.manifold.print("EKF R²×SO(2)");
    scores.naive.print("naive EKF R³");
    if options.figure {
        for path in figures(&scores.run_zero, &scores.manifold, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&scores.manifold, &scores.naive)
}

/// The figures: the manifold EKF's run-averaged NEES against its 95% bounds, run 0's heading
/// errors, and run 0's headings around the naive EKF's first compass spike.
fn figures(run_zero: &[Epoch], manifold: &Metrics, runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95)?;
    let times: Vec<f64> = run_zero.iter().map(|epoch| epoch.time).collect();
    let nees = Figure::new("time (s)", "NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            times.iter().map(|&time| (time, lower, upper)),
        )
        .line(
            "EKF on R²×SO(2)",
            Color::Blue,
            times.iter().copied().zip(manifold.estimate.nees_per_step()),
        )
        .save("navigation_nees")?;
    // The true heading crosses ±180° where it jumps by more than half a turn between epochs.
    let crossings = run_zero.windows(2).filter_map(|pair| match pair {
        [before, after] if (after.true_heading - before.true_heading).abs() > 180.0 => Some((after.time, 0.0)),
        _ => None,
    });
    let heading = Figure::new("time (s)", "heading error (deg)")
        .line(
            "naive EKF on R³",
            Color::Orange,
            run_zero.iter().map(|epoch| (epoch.time, epoch.naive_error)),
        )
        .line(
            "EKF on R²×SO(2)",
            Color::Blue,
            run_zero.iter().map(|epoch| (epoch.time, epoch.manifold_error.0)),
        )
        .dots("true heading crosses ±180°", Color::Black, crossings)
        .save("navigation_heading")?;
    let mut paths = vec![nees, heading];
    if let Some(spike) = run_zero
        .iter()
        .find(|epoch| epoch.naive_innovation.abs() > SPIKE_DEGREES)
    {
        let window: Vec<&Epoch> = run_zero
            .iter()
            .filter(|epoch| (spike.time - WRAP_WINDOW.0..=spike.time + WRAP_WINDOW.1).contains(&epoch.time))
            .collect();
        let series = |heading: fn(&Epoch) -> f64| -> Vec<(f64, f64)> {
            window.iter().map(|&epoch| (epoch.time, heading(epoch))).collect()
        };
        let wrap = Figure::new("time (s)", "heading (deg)")
            .dots("compass", Color::Grey, series(|epoch| epoch.compass))
            .line("truth", Color::Black, series(|epoch| epoch.true_heading))
            .line("naive EKF on R³", Color::Orange, series(|epoch| epoch.naive_heading))
            .line("EKF on R²×SO(2)", Color::Blue, series(|epoch| epoch.manifold_heading))
            .save("navigation_wrap")?;
        paths.push(wrap);
    }
    Ok(paths)
}

/// Fails if the manifold EKF is inconsistent or its compass innovation jumped across ±π, or if
/// the naive EKF never met the wrap-around.
///
/// The NIS is close to white, so each sensor's run-averaged NIS must lie inside its 95% bounds on most
/// steps. The estimation error is not: it is correlated over the filter's time constant of several
/// seconds, so on a short horizon the run-averaged NEES wanders in and out of its bounds together
/// for many steps at a time, and the fraction of steps inside is noisy. The NEES check is instead
/// that its mean over every run and step lies inside the bounds for a single step, which a
/// consistent filter meets with at least 95% probability, since the mean averages more samples.
fn check(manifold: &Metrics, naive: &Metrics) -> Result<(), Box<dyn Error>> {
    let nees = manifold.estimate.summary("").nees;
    let (lower, upper) = nees.bounds;
    // A NaN mean (nothing was recorded) fails too.
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!(
            "manifold EKF mean NEES {:.3} outside [{lower:.3}, {upper:.3}]",
            nees.mean
        )
        .into());
    }
    let checks: [(&str, Consistency); 2] = [
        ("manifold EKF GNSS NIS", manifold.gnss.summary("").nis),
        ("manifold EKF compass NIS", manifold.compass.summary("").nis),
    ];
    for (name, statistic) in checks {
        // A NaN fraction (nothing was checked) fails too.
        if statistic.fraction_inside.is_nan() || statistic.fraction_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "{name} inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * statistic.fraction_inside,
                100.0 * MINIMUM_FRACTION_INSIDE
            )
            .into());
        }
    }
    if manifold.compass_spikes > 0 {
        return Err(format!(
            "the manifold EKF's compass innovation jumped across ±π {} times",
            manifold.compass_spikes
        )
        .into());
    }
    if naive.compass_spikes == 0 {
        return Err("the naive EKF never met the ±π wrap-around, so the comparison shows nothing".into());
    }
    Ok(())
}
