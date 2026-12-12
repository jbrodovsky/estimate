//! 2-D navigation: an EKF on the pose manifold $\mathbb{R}^2 \times SO(2)$, against a naive EKF
//! that treats the heading as a real number.
//!
//! A wheeled vehicle weaves westward, so its heading crosses ±π every 10 s. Odometry at 100 Hz
//! drives the prediction; GNSS and a compass correct it at 10 Hz. Both filters get the same data
//! and the same models. The only difference is the state: the manifold EKF uses
//! `estimate_examples::navigation::Pose`, whose ⊟ wraps the heading difference, and the naive
//! EKF uses `Vector3<f64>`, where it is plain subtraction. See `docs/examples/navigation.md`.
//!
//! Run it with `cargo run -p estimate-examples --example navigation`. It prints the harness
//! summary for each filter and sensor, then position and heading errors. It writes one CSV per run
//! under `target/examples/navigation/`, and `--figure` redraws
//! `docs/examples/figures/navigation_*.svg`. It exits with an error if the manifold EKF's mean
//! NEES leaves its bounds, if its NIS leaves its bounds on too many steps, if its compass
//! innovation ever jumps across ±π, or if the naive EKF never meets the wrap-around (so the
//! comparison would show nothing).

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, GaussianReport};
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::navigation::{Compass, Gnss, Odometry, Pose, Unicycle};
use estimate_examples::{Consistency, Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds};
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
/// Vehicle speed, in m/s.
const SPEED: f64 = 5.0;
/// The heading weaves as $\theta(t) = \pi + A \sin(2\pi t / T + \phi)$: amplitude $A$ in radians.
const WEAVE_AMPLITUDE: f64 = 1.5;
/// The weave's period $T$, in seconds; the heading crosses ±π twice per period.
const WEAVE_PERIOD: f64 = 20.0;
/// The time of the first crossing of ±π, in seconds, which sets the phase $\phi$.
const FIRST_CROSSING: f64 = 2.0;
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

impl ProcessModel<Vector3<f64>> for Naive<Unicycle> {
    type Input = Odometry;
}

impl GaussianProcess<Vector3<f64>> for Naive<Unicycle> {
    fn transition(&self, state: &Vector3<f64>, odometry: &Odometry) -> Vector3<f64> {
        to_vector(&self.0.transition(&to_pose(state), odometry))
    }
    fn process_noise(&self, state: &Vector3<f64>, odometry: &Odometry) -> Matrix3<f64> {
        self.0.process_noise(&to_pose(state), odometry)
    }
}

impl LinearizeProcess<Vector3<f64>> for Naive<Unicycle> {
    fn transition_jacobian(&self, state: &Vector3<f64>, odometry: &Odometry) -> Result<Matrix3<f64>, FilterError> {
        self.0.transition_jacobian(&to_pose(state), odometry)
    }
}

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

/// The commanded speed and yaw rate at time $t$: $\omega(t) = \dot\theta(t)$ for the weave.
fn command(time: f64) -> Odometry {
    let frequency = 2.0 * PI / WEAVE_PERIOD;
    Odometry {
        speed: SPEED,
        turn_rate: WEAVE_AMPLITUDE * frequency * frequency.mul_add(time, phase()).cos(),
    }
}

/// The weave's phase $\phi$, so that $\theta(t) = \pi$ first at `FIRST_CROSSING`.
fn phase() -> f64 {
    -2.0 * PI * FIRST_CROSSING / WEAVE_PERIOD
}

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
    fn record_innovations(&mut self, step: usize, gnss: &GaussianReport<f64, U2>, compass: &GaussianReport<f64, U1>) {
        self.gnss.record_innovation(step, gnss);
        self.compass.record_innovation(step, compass);
        if compass.innovation().x.abs().to_degrees() > SPIKE_DEGREES {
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

impl Models {
    /// The scenario's models.
    fn new() -> Self {
        // --8<-- [start:models]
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
        let gnss = Gnss {
            deviation: GNSS_DEVIATION,
        };
        let compass = Compass {
            deviation: COMPASS_DEVIATION_DEGREES.to_radians(),
        };
        // --8<-- [end:models]
        // The odometry noise is in the readings the filters get, not in the truth's motion.
        let truth_motion = Unicycle {
            speed_deviation: 0.0,
            turn_rate_deviation: 0.0,
            ..unicycle
        };
        Self {
            unicycle,
            truth_motion,
            gnss,
            compass,
        }
    }
}

/// Everything the Monte Carlo runs share: the models, the prior, the random stream and the
/// accumulators.
#[derive(Debug)]
struct Experiment {
    /// The models.
    models: Models,
    /// The prior mean and covariance, the same for every run; each run's truth is drawn from it.
    prior: (Pose, Matrix3<f64>),
    /// Epochs per run.
    steps: usize,
    /// The random stream.
    simulator: Simulator,
    /// The manifold EKF's metrics.
    manifold: Metrics,
    /// The naive EKF's metrics.
    naive: Metrics,
    /// Run 0, epoch by epoch, for the figures.
    run_zero: Vec<Epoch>,
}

impl Experiment {
    /// Runs both filters on one simulated drive, recording into the metrics and the run's CSV.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let Models {
            unicycle,
            truth_motion,
            gnss,
            compass,
        } = self.models;
        let (prior_mean, prior_covariance) = self.prior;
        let mut truth = prior_mean.boxplus(&self.simulator.tangent_noise(&prior_mean, &prior_covariance)?);
        // --8<-- [start:filters]
        let mut manifold = Ekf::new(prior_mean, Dense::new(prior_covariance)?)?;
        let mut naive = Ekf::new(to_vector(&prior_mean), Dense::new(prior_covariance)?)?;
        // --8<-- [end:filters]
        let mut csv = Csv::create("navigation", &format!("run-{run}.csv"), &COLUMNS)?;
        let mut time = 0.0;
        let mut readings = Vec::new();
        for step in 0..self.steps {
            readings.clear();
            for _ in 0..ODOMETRY_STEPS_PER_EPOCH {
                let commanded = command(time + 0.5 * ODOMETRY_STEP);
                truth = self.simulator.advance(&truth_motion, &truth, &commanded)?;
                readings.push(Odometry {
                    speed: SPEED_DEVIATION.mul_add(self.simulator.standard_normal(), commanded.speed),
                    turn_rate: TURN_RATE_DEVIATION.mul_add(self.simulator.standard_normal(), commanded.turn_rate),
                });
                time += ODOMETRY_STEP;
            }
            let fix = self.simulator.measure(&gnss, &truth)?;
            let heading = self.simulator.measure(&compass, &truth)?;
            // --8<-- [start:updates]
            let (manifold_gnss, manifold_compass) = self.manifold.estimate.time(|| {
                for reading in &readings {
                    manifold.predict(&unicycle, reading)?;
                }
                Ok::<_, FilterError>((manifold.update(&gnss, &fix)?, manifold.update(&compass, &heading)?))
            })?;
            let (naive_gnss, naive_compass) = self.naive.estimate.time(|| {
                for reading in &readings {
                    naive.predict(&Naive(unicycle), reading)?;
                }
                let heading = Vector1::new(heading.radians());
                Ok::<_, FilterError>((
                    naive.update(&Naive(gnss), &fix)?,
                    naive.update(&Naive(compass), &heading)?,
                ))
            })?;
            // --8<-- [end:updates]

            self.manifold
                .record_innovations(step, &manifold_gnss, &manifold_compass);
            self.naive.record_innovations(step, &naive_gnss, &naive_compass);
            let manifold_estimate = *manifold.belief().mean();
            let manifold_covariance = manifold.belief().covariance().dense();
            // The naive estimate is scored on the manifold too, so the comparison measures the
            // filter, not the metric.
            let naive_estimate = to_pose(naive.belief().mean());
            let naive_covariance = naive.belief().covariance().dense();
            let manifold_error = self
                .manifold
                .record(step, &manifold_estimate, &manifold_covariance, &truth)?;
            let naive_error = self.naive.record(step, &naive_estimate, &naive_covariance, &truth)?;
            csv.row(&[
                time,
                truth.position.x,
                truth.position.y,
                truth.heading.radians(),
                heading.radians(),
                manifold_estimate.position.x,
                manifold_estimate.position.y,
                manifold_estimate.heading.radians(),
                naive_estimate.position.x,
                naive_estimate.position.y,
                naive_estimate.heading.radians(),
                manifold_compass.innovation().x,
                naive_compass.innovation().x,
            ])?;
            if run == 0 {
                self.run_zero.push(Epoch {
                    time,
                    true_heading: truth.heading.degrees(),
                    compass: heading.degrees(),
                    manifold_heading: manifold_estimate.heading.degrees(),
                    naive_heading: naive_estimate.heading.degrees(),
                    manifold_error: (
                        manifold_error.z.to_degrees(),
                        manifold_covariance.m33.sqrt().to_degrees(),
                    ),
                    naive_error: naive_error.z.to_degrees(),
                    naive_innovation: naive_compass.innovation().x.to_degrees(),
                });
            }
        }
        csv.finish()?;
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 7,
        runs: 100,
        steps: 600,
        figure: false,
    })?;
    let (position_deviation, heading_deviation) = PRIOR_DEVIATION;
    let prior_covariance = Matrix3::from_diagonal(&Vector3::new(
        position_deviation.powi(2),
        position_deviation.powi(2),
        heading_deviation.to_radians().powi(2),
    ));
    let prior_mean = Pose {
        position: Vector2::zeros(),
        heading: So2::from_radians(WEAVE_AMPLITUDE.mul_add(phase().sin(), PI)),
    };
    let mut experiment = Experiment {
        models: Models::new(),
        prior: (prior_mean, prior_covariance),
        steps: usize::try_from(options.steps)?,
        simulator: Simulator::new(options.seed),
        manifold: Metrics::new(&options),
        naive: Metrics::new(&options),
        run_zero: Vec::new(),
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }

    println!("{}", Summary::HEADER);
    experiment.manifold.print("EKF R²×SO(2)");
    experiment.naive.print("naive EKF R³");
    if options.figure {
        for path in figures(&experiment.run_zero, &experiment.manifold, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment.manifold, &experiment.naive)
}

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

/// The figures: the manifold EKF's run-averaged NEES against its 95% bounds, run 0's heading
/// errors, and run 0's headings around the naive EKF's first compass spike.
fn figures(run_zero: &[Epoch], manifold: &Metrics, runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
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
/// The NIS is white, so each sensor's run-averaged NIS must lie inside its 95% bounds on most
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
