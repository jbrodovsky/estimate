//! 2-D navigation with landmarks: a UKF on the pose manifold $\mathbb{R}^2 \times SO(2)$, beside an
//! EKF on the same models.
//!
//! The vehicle drives the v0.1 weave (westward at 5 m/s, crossing ±π every 10 s) through a field
//! of known landmarks. Odometry at 100 Hz drives the prediction; at 10 Hz the vehicle measures the
//! range and bearing to every landmark within 25 m, with known correspondences. The UKF moves its
//! sigma points with ⊞ and averages them with ⊟ on the hand-written `Pose` manifold, and needs no
//! Jacobian; the EKF linearizes the landmark model by central differences. Both use the
//! `Unicycle` and `Landmark` models of `estimate_examples::navigation` unchanged. See
//! `docs/examples/navigation.md`.
//!
//! # The models
//!
//! All of them are defined in `estimate-examples/src/navigation.rs`. This file writes no model
//! code: it builds the models and hands them to two filters.
//!
//! | Model | What it is | Traits it implements | Which filter calls what |
//! |---|---|---|---|
//! | `Pose` | the state $(p, \theta)$ | `Manifold` (`boxplus`, `boxminus`) | both; the UKF builds and averages its sigma points with them |
//! | `Unicycle` | the motion, with an `Odometry` reading as its input | `ProcessModel`, `GaussianProcess` (`transition`, `process_noise`), `LinearizeProcess` (`transition_jacobian`) | the UKF calls $f$ and $Q$; the EKF also calls $F$ |
//! | `Landmark` | range and bearing to a known point, $z = h(x) \boxplus v$ | `MeasurementModel`, `GaussianMeasurement` (`observe`, `measurement_noise`), `LinearizeMeasurement` (empty: the finite-difference default) | the UKF calls $h$ and $R$; the EKF also calls $H$ |
//! | `RangeBearing` | the landmark's measurement space | `Manifold`, so the bearing wraps | both, for the innovation $z \boxminus h(x)$ |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `landmarks`, `visible` | the landmark field, and which landmarks are in range of a position |
//! | `models`, `prior` | build the models and the prior from the constants below |
//! | `Drive` | the simulated vehicle: `Drive::epoch` moves the truth and measures the landmarks |
//! | `Navigators`, `follow` | the two filters; `follow` is the predict/update recursion, the same for both |
//! | `Scores`, `Metrics` | NEES, NIS and errors over the runs, and run 0 for the figures |
//! | `drive` | one Monte Carlo run: simulate, filter, record |
//! | `main` | runs every drive, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example navigation_ukf`. It prints the harness
//! summary for each filter, with the NIS of the nearest landmark, then position and heading
//! errors. It writes one CSV per run under `target/examples/navigation_ukf/`, and `--figure`
//! redraws `docs/examples/figures/navigation_ukf_*.svg`. It exits with an error if the UKF's mean
//! NEES leaves its bounds, or its landmark NIS leaves its bounds on too many steps.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::chi_squared_bounds;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, GaussianReport, Ukf};
use estimate::manifold::Manifold;
use estimate_examples::figure::{Color, Figure};
use estimate_examples::navigation::{Landmark, Odometry, Pose, RangeBearing, Unicycle, Weave};
use estimate_examples::{Consistency, Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, U2, Vector2, Vector3};

/// Odometry steps per landmark epoch: 100 Hz against 10 Hz.
const ODOMETRY_STEPS_PER_EPOCH: u32 = 10;
/// Seconds between odometry readings, $\Delta t$.
const ODOMETRY_STEP: f64 = 0.01;
/// Odometry speed noise $\sigma_v$, in m/s.
const SPEED_DEVIATION: f64 = 0.05;
/// Odometry yaw-rate noise $\sigma_\omega$, in rad/s.
const TURN_RATE_DEVIATION: f64 = 0.01;
/// Slip per odometry step, the standard deviations of $Q_0$: position (m) and heading (rad).
const SLIP_DEVIATION: (f64, f64) = (1e-2, 3e-4);
/// Landmark range noise $\sigma_r$, in metres.
const RANGE_DEVIATION: f64 = 0.3;
/// Landmark bearing noise $\sigma_b$, in degrees.
const BEARING_DEVIATION_DEGREES: f64 = 2.0;
/// Landmarks closer than this, in metres, are measured.
const LANDMARK_RANGE: f64 = 25.0;
/// The landmark field: a grid with this spacing, in metres.
const LANDMARK_SPACING: f64 = 20.0;
/// The grid's columns run west from $x = 20$ m, and its rows from $y = -60$ m to 60 m.
const LANDMARK_GRID: (u32, u32) = (12, 7);
/// The v0.1 drive: 5 m/s, weaving about due west with amplitude 1.5 rad and period 20 s.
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
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 3;

/// The CSV columns, one row per epoch.
const COLUMNS: [&str; 11] = [
    "time",
    "true_x",
    "true_y",
    "true_heading",
    "ukf_x",
    "ukf_y",
    "ukf_heading",
    "ekf_x",
    "ekf_y",
    "ekf_heading",
    "landmarks_seen",
];

/// The landmark field, ordered by column then row.
///
/// Every landmark is its own measurement model: a `Landmark` holds one landmark's position and
/// the sensor's noise, so the field is a list of models.
fn landmarks() -> Vec<Landmark> {
    let (columns, rows) = LANDMARK_GRID;
    (0..columns)
        .flat_map(|column| {
            (0..rows).map(move |row| Landmark {
                position: Vector2::new(
                    LANDMARK_SPACING.mul_add(-f64::from(column), 20.0),
                    LANDMARK_SPACING.mul_add(f64::from(row), -60.0),
                ),
                range_deviation: RANGE_DEVIATION,
                bearing_deviation: BEARING_DEVIATION_DEGREES.to_radians(),
            })
        })
        .collect()
}

/// The landmarks within `LANDMARK_RANGE` of a position, nearest first.
fn visible(landmarks: &[Landmark], position: &Vector2<f64>) -> Vec<Landmark> {
    let mut near: Vec<(f64, Landmark)> = landmarks
        .iter()
        .map(|landmark| ((landmark.position - position).norm(), *landmark))
        .filter(|(distance, _)| *distance < LANDMARK_RANGE)
        .collect();
    near.sort_by(|first, second| first.0.total_cmp(&second.0));
    near.into_iter().map(|(_, landmark)| landmark).collect()
}

/// The models the filters share, and the truth's motion.
#[derive(Clone, Debug)]
struct Models {
    /// Odometry, with the reading noise and slip in its process noise.
    unicycle: Unicycle,
    /// The truth's motion: the commanded input exactly, up to slip.
    truth_motion: Unicycle,
    /// The landmark field: one measurement model per landmark.
    landmarks: Vec<Landmark>,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants: the v0.1 odometry model and the landmark field.
fn models() -> Models {
    let (slip_position, slip_heading) = SLIP_DEVIATION;
    let unicycle = Unicycle {
        time_step: ODOMETRY_STEP,
        speed_deviation: SPEED_DEVIATION,
        turn_rate_deviation: TURN_RATE_DEVIATION,
        // Q₀, the slip added on every odometry step, in the tangent space (δp, δθ).
        slip: Matrix3::from_diagonal(&Vector3::new(
            slip_position.powi(2),
            slip_position.powi(2),
            slip_heading.powi(2),
        )),
    };
    Models {
        unicycle,
        // The odometry noise is in the readings the filters get, not in the truth's motion.
        truth_motion: Unicycle {
            speed_deviation: 0.0,
            turn_rate_deviation: 0.0,
            ..unicycle
        },
        landmarks: landmarks(),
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
    /// The landmarks in range, nearest first, each with its measured range and bearing. The
    /// correspondence is known: a sighting comes with the model of the landmark it is of.
    sightings: Vec<(Landmark, RangeBearing)>,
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

    /// Drives one epoch, then measures every landmark in range of the true position.
    fn epoch(&mut self, models: &Models, simulator: &mut Simulator) -> Result<Readings, FilterError> {
        let mut odometry = Vec::new();
        for _ in 0..ODOMETRY_STEPS_PER_EPOCH {
            // The truth follows the command at the middle of the step, and picks up slip.
            let commanded = WEAVE.command(self.time + 0.5 * ODOMETRY_STEP);
            self.truth = simulator.advance(&models.truth_motion, &self.truth, &commanded)?;
            // The reading is the command plus the noise the unicycle's Q describes.
            odometry.push(Odometry {
                speed: SPEED_DEVIATION.mul_add(simulator.standard_normal(), commanded.speed),
                turn_rate: TURN_RATE_DEVIATION.mul_add(simulator.standard_normal(), commanded.turn_rate),
            });
            self.time += ODOMETRY_STEP;
        }
        let seen = visible(&models.landmarks, &self.truth.position);
        let mut sightings = Vec::with_capacity(seen.len());
        for landmark in seen {
            // The simulator draws each sighting from the landmark's own measurement model.
            sightings.push((landmark, simulator.measure(&landmark, &self.truth)?));
        }
        Ok(Readings { odometry, sightings })
    }
}

/// The two filters that follow one drive.
struct Navigators {
    /// The UKF: sigma points through $f$ and $h$, no Jacobians.
    unscented: Ukf<Pose>,
    /// The EKF, on the same models and the same prior.
    extended: Ekf<Pose>,
}

// --8<-- [start:filters]
impl Navigators {
    /// Starts both filters from the same prior. They differ only in type.
    fn new(prior: &(Pose, Matrix3<f64>)) -> Result<Self, FilterError> {
        let (prior_mean, prior_covariance) = *prior;
        Ok(Self {
            unscented: Ukf::new(prior_mean, Dense::new(prior_covariance)?)?,
            extended: Ekf::new(prior_mean, Dense::new(prior_covariance)?)?,
        })
    }
}

/// One 10 Hz epoch of the recursion: a prediction per odometry reading, then one update per
/// landmark sighting, nearest first.
///
/// The function is generic over the filter. Its bounds are the whole of what it asks: a filter of
/// poses that can predict with a `Unicycle` and update with a `Landmark`. The UKF meets them
/// through the models' `GaussianProcess` and `GaussianMeasurement` impls, and the EKF through
/// those and the two linearization impls.
///
/// Returns the report of the first update, the nearest landmark's, if any landmark was in range.
fn follow<F>(
    filter: &mut F,
    models: &Models,
    readings: &Readings,
) -> Result<Option<GaussianReport<f64, U2>>, FilterError>
where
    F: Filter<State = Pose> + Predict<Unicycle> + Update<Landmark, Report = GaussianReport<f64, U2>>,
{
    for reading in &readings.odometry {
        filter.predict(&models.unicycle, reading)?;
    }
    let mut nearest = None;
    for (landmark, sighting) in &readings.sightings {
        // Each landmark is its own measurement model, so the update is told which one it saw.
        let report = filter.update(landmark, sighting)?;
        nearest.get_or_insert(report);
    }
    Ok(nearest)
}
// --8<-- [end:filters]

/// Accumulators for one filter.
#[derive(Debug)]
struct Metrics {
    /// NEES and RMSE.
    estimate: MonteCarlo,
    /// The NIS of each epoch's first update, the nearest landmark.
    nearest: MonteCarlo,
    /// Sum of squared position errors and of squared heading errors, and the count.
    squared_errors: (f64, f64, f64),
    /// The largest heading error, in degrees.
    largest_heading_error: f64,
}

impl Metrics {
    /// Empty accumulators.
    fn new(options: &Options) -> Self {
        Self {
            estimate: MonteCarlo::new(options.runs, options.steps),
            nearest: MonteCarlo::new(options.runs, options.steps),
            squared_errors: (0.0, 0.0, 0.0),
            largest_heading_error: 0.0,
        }
    }

    /// Records the estimate against the truth, and the nearest landmark's NIS.
    fn record(
        &mut self,
        step: usize,
        estimate: &Pose,
        covariance: &Matrix3<f64>,
        truth: &Pose,
        nearest: Option<&GaussianReport<f64, U2>>,
    ) -> Result<Vector3<f64>, FilterError> {
        self.estimate.record_estimate(step, estimate, covariance, truth)?;
        if let Some(report) = nearest {
            self.nearest.record_innovation(step, report);
        }
        let error = truth.boxminus(estimate);
        self.squared_errors.0 += error.fixed_rows::<2>(0).norm_squared();
        self.squared_errors.1 += error.z.powi(2);
        self.squared_errors.2 += 1.0;
        self.largest_heading_error = self.largest_heading_error.max(error.z.abs().to_degrees());
        Ok(error)
    }

    /// Prints the harness rows, then position and heading errors.
    fn print(&self, name: &str) {
        println!("{}", self.estimate.summary(name));
        println!("{}", self.nearest.summary("  landmark"));
        let (position, heading, count) = self.squared_errors;
        println!(
            "  position RMSE {:.3} m, heading RMSE {:.3}°, largest heading error {:.2}°",
            (position / count).sqrt(),
            (heading / count).sqrt().to_degrees(),
            self.largest_heading_error,
        );
    }
}

/// One epoch of run 0, for the figures.
#[derive(Clone, Copy, Debug)]
struct Epoch {
    /// Time, in seconds.
    time: f64,
    /// The true position.
    truth: Vector2<f64>,
    /// The UKF's position.
    unscented: Vector2<f64>,
    /// The UKF's heading error and its standard deviation, in degrees.
    unscented_heading: (f64, f64),
    /// The EKF's heading error, in degrees.
    extended_heading: f64,
}

/// What each filter's nearest-landmark update reported in one epoch: the UKF's, then the EKF's.
type Reports = (Option<GaussianReport<f64, U2>>, Option<GaussianReport<f64, U2>>);

/// Everything accumulated over the Monte Carlo runs.
#[derive(Debug)]
struct Scores {
    /// The UKF's metrics.
    unscented: Metrics,
    /// The EKF's metrics.
    extended: Metrics,
    /// The largest number of landmarks measured in one epoch, and the smallest.
    landmarks_seen: (usize, usize),
    /// Run 0, epoch by epoch, for the figures.
    run_zero: Vec<Epoch>,
}

impl Scores {
    /// Empty scores.
    fn new(options: &Options) -> Self {
        Self {
            unscented: Metrics::new(options),
            extended: Metrics::new(options),
            landmarks_seen: (0, usize::MAX),
            run_zero: Vec::new(),
        }
    }

    /// One epoch of both filters, each timed for the runtime column.
    fn step(
        &mut self,
        navigators: &mut Navigators,
        models: &Models,
        readings: &Readings,
    ) -> Result<Reports, FilterError> {
        let sightings = readings.sightings.len();
        self.landmarks_seen = (
            self.landmarks_seen.0.max(sightings),
            self.landmarks_seen.1.min(sightings),
        );
        // --8<-- [start:updates]
        // The same recursion for both filters; only the filter's type differs.
        let unscented = self
            .unscented
            .estimate
            .time(|| follow(&mut navigators.unscented, models, readings))?;
        let extended = self
            .extended
            .estimate
            .time(|| follow(&mut navigators.extended, models, readings))?;
        // --8<-- [end:updates]
        Ok((unscented, extended))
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
        reports: &Reports,
        keep: bool,
    ) -> Result<[f64; 11], Box<dyn Error>> {
        let Drive { truth, time } = *drive;
        let (unscented_nearest, extended_nearest) = reports;
        let unscented_estimate = *navigators.unscented.belief().mean();
        let unscented_covariance = navigators.unscented.belief().covariance().dense();
        let extended_estimate = *navigators.extended.belief().mean();
        let extended_covariance = navigators.extended.belief().covariance().dense();
        let unscented_error = self.unscented.record(
            step,
            &unscented_estimate,
            &unscented_covariance,
            &truth,
            unscented_nearest.as_ref(),
        )?;
        let extended_error = self.extended.record(
            step,
            &extended_estimate,
            &extended_covariance,
            &truth,
            extended_nearest.as_ref(),
        )?;
        if keep {
            self.run_zero.push(Epoch {
                time,
                truth: truth.position,
                unscented: unscented_estimate.position,
                unscented_heading: (
                    unscented_error.z.to_degrees(),
                    unscented_covariance.m33.sqrt().to_degrees(),
                ),
                extended_heading: extended_error.z.to_degrees(),
            });
        }
        Ok([
            time,
            truth.position.x,
            truth.position.y,
            truth.heading.radians(),
            unscented_estimate.position.x,
            unscented_estimate.position.y,
            unscented_estimate.heading.radians(),
            extended_estimate.position.x,
            extended_estimate.position.y,
            extended_estimate.heading.radians(),
            f64::from(u32::try_from(readings.sightings.len())?),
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
    let mut csv = Csv::create("navigation_ukf", &format!("run-{run}.csv"), &COLUMNS)?;
    for step in 0..steps {
        // Simulate: the truth moves, and the landmarks in range are measured.
        let readings = drive.epoch(models, simulator)?;
        // Filter: predict through the odometry, update on each sighting.
        let reports = scores.step(&mut navigators, models, &readings)?;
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
    scores.unscented.print("UKF R²×SO(2)");
    scores.extended.print("EKF R²×SO(2)");
    println!(
        "landmarks measured per epoch: {} to {}",
        scores.landmarks_seen.1, scores.landmarks_seen.0
    );
    if options.figure {
        for path in figures(&scores, &models.landmarks, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&scores.unscented)
}

/// The figures: both filters' run-averaged NEES against the 95% bounds, run 0's heading errors,
/// and run 0's track through the landmark field.
fn figures(scores: &Scores, landmarks: &[Landmark], runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let run_zero = &scores.run_zero;
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let times: Vec<f64> = run_zero.iter().map(|epoch| epoch.time).collect();
    // On a log scale: the EKF's first epochs are thousands of times too confident.
    let log_nees = |metrics: &Metrics| -> Vec<(f64, f64)> {
        times
            .iter()
            .copied()
            .zip(metrics.estimate.nees_per_step().into_iter().map(f64::log10))
            .collect()
    };
    let nees = Figure::new("time (s)", "log10 NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            times.iter().map(|&time| (time, lower.log10(), upper.log10())),
        )
        .line("EKF", Color::Orange, log_nees(&scores.extended))
        .line("UKF", Color::Blue, log_nees(&scores.unscented))
        .save("navigation_ukf_nees")?;
    let heading = Figure::new("time (s)", "heading error (deg)")
        .band(
            "UKF ±2σ",
            Color::Blue,
            run_zero.iter().map(|epoch| {
                let (_, deviation) = epoch.unscented_heading;
                (epoch.time, -2.0 * deviation, 2.0 * deviation)
            }),
        )
        .line(
            "EKF",
            Color::Orange,
            run_zero.iter().map(|epoch| (epoch.time, epoch.extended_heading)),
        )
        .line(
            "UKF",
            Color::Blue,
            run_zero.iter().map(|epoch| (epoch.time, epoch.unscented_heading.0)),
        )
        .save("navigation_ukf_heading")?;
    // Only the landmarks near the track, so the drive fills the frame.
    let (west, east) = run_zero
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(west, east), epoch| {
            (west.min(epoch.truth.x), east.max(epoch.truth.x))
        });
    let (south, north) = run_zero
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(south, north), epoch| {
            (south.min(epoch.truth.y), north.max(epoch.truth.y))
        });
    let near_track = landmarks.iter().filter(|landmark| {
        let position = landmark.position;
        (west - LANDMARK_SPACING..=east + LANDMARK_SPACING).contains(&position.x)
            && (south - LANDMARK_SPACING..=north + LANDMARK_SPACING).contains(&position.y)
    });
    let track = Figure::new("east (m)", "north (m)")
        .dots(
            "landmarks",
            Color::Grey,
            near_track.map(|landmark| (landmark.position.x, landmark.position.y)),
        )
        .line(
            "truth",
            Color::Black,
            run_zero.iter().map(|epoch| (epoch.truth.x, epoch.truth.y)),
        )
        .line(
            "UKF",
            Color::Blue,
            run_zero.iter().map(|epoch| (epoch.unscented.x, epoch.unscented.y)),
        )
        .save("navigation_ukf_track")?;
    Ok(vec![nees, heading, track])
}

/// Fails if the UKF is inconsistent.
///
/// The EKF is not checked: its first landmark update, linearized about a prior up to several
/// metres off, leaves it overconfident, which is the comparison the example shows. As in the v0.1
/// example, the estimation error is correlated over the filter's time constant, so
/// the NEES check is on its mean over every run and step, against the bounds for a single step,
/// and the nearest landmark's NIS, which is close to white, must lie inside its bounds on most steps.
fn check(metrics: &Metrics) -> Result<(), Box<dyn Error>> {
    let nees = metrics.estimate.summary("").nees;
    let (lower, upper) = nees.bounds;
    // A NaN mean (nothing was recorded) fails too.
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!("UKF mean NEES {:.3} outside [{lower:.3}, {upper:.3}]", nees.mean).into());
    }
    let statistic: Consistency = metrics.nearest.summary("").nis;
    // A NaN fraction (nothing was checked) fails too.
    if statistic.fraction_inside.is_nan() || statistic.fraction_inside < MINIMUM_FRACTION_INSIDE {
        return Err(format!(
            "UKF landmark NIS inside its bounds on {:.1}% of steps, below {:.0}%",
            100.0 * statistic.fraction_inside,
            100.0 * MINIMUM_FRACTION_INSIDE
        )
        .into());
    }
    Ok(())
}
