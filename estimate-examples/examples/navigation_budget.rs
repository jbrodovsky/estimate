//! Where the uncertainty of the navigation filter comes from: its error budget through a gap in GNSS.
//!
//! The same drive as in `navigation_smoothed`: 90 s with odometry, a compass, and GNSS that is missing for the middle
//! third. An `ErrorBudget` runs beside the EKF and says how much of the position's variance is due to each of
//! six sources. See `docs/examples/navigation.md`.
//!
//! # The models
//!
//! All from `estimate_examples::navigation`: `Pose` is the state, `Unicycle` the motion with an `Odometry`
//! reading as its input, `Gnss` and `Compass` the sensors. The process noise of `Unicycle` is a sum of three
//! parts, and `motion_noises` gives them one by one.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Models`, `prior` | the scenario |
//! | `Drive` | the simulated vehicle: moves the truth and reads the odometry |
//! | `motion_noises` | the process noise, by source |
//! | `Tracker` | the filter with its budget beside it |
//! | `Results` | the position variance per source and second, averaged over the runs |
//! | `main` | runs all, prints the table, draws the figure and checks the result |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example navigation_budget`. Add `--figure`
//! to redraw `docs/examples/figures/navigation_budget.svg`. It exits with an error if the shares don't add up
//! to the filter's covariance, or if the filter is inconsistent.

use std::error::Error;

use estimate::FilterError;
use estimate::budget::ErrorBudget;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Ekf;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::GaussianMeasurement;
use estimate_examples::figure::{Color, Figure};
use estimate_examples::navigation::{Compass, Gnss, Odometry, Pose, Unicycle, Weave};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, U3, Vector2, Vector3};

/// Seconds between odometry readings, $\Delta t$.
const TIME_STEP: f64 = 0.1;
/// Odometry readings per GNSS fix and compass reading, which come once a second.
const READINGS_PER_SECOND: u32 = 10;
/// Odometry noise: speed (m/s) and yaw rate (rad/s).
const ODOMETRY_DEVIATION: (f64, f64) = (0.2, 0.02);
/// Slip per odometry step: position (m) and heading (rad).
const SLIP_DEVIATION: (f64, f64) = (0.05, 2e-3);
/// GNSS noise, in metres.
const GNSS_DEVIATION: f64 = 1.0;
/// Compass noise, in degrees.
const COMPASS_DEVIATION_DEGREES: f64 = 3.0;
/// Prior standard deviations: position (m) and heading (degrees).
const PRIOR_DEVIATION: (f64, f64) = (2.0, 5.0);
/// The drive of the `navigation` example, whose heading crosses ±π twice per period.
const WEAVE: Weave = Weave {
    speed: 5.0,
    amplitude: 1.5,
    period: 20.0,
    first_crossing: 2.0,
};

/// The sources of error, in the order in which the figure stacks them.
const SOURCES: [&str; 6] = ["start", "GNSS", "compass", "slip", "speed", "turn rate"];
/// The budget of the filter.
type Budget = ErrorBudget<f64, U3, 6>;

/// The models of the scenario.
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

/// Builds the models from the scenario's constants.
fn models() -> Models {
    let (slip_position, slip_heading) = SLIP_DEVIATION;
    let (speed_deviation, turn_rate_deviation) = ODOMETRY_DEVIATION;
    let unicycle = Unicycle {
        time_step: TIME_STEP,
        speed_deviation,
        turn_rate_deviation,
        slip: diagonal(slip_position, slip_heading),
    };
    Models {
        unicycle,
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

/// A covariance in the tangent space of a pose, from standard deviations in metres and radians.
fn diagonal(position: f64, heading: f64) -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(position, position, heading).map(|deviation| deviation.powi(2)))
}

/// The prior, the same for every run.
fn prior() -> (Pose, Matrix3<f64>) {
    let (position, heading) = PRIOR_DEVIATION;
    let mean = Pose {
        position: Vector2::zeros(),
        heading: WEAVE.initial_heading(),
    };
    (mean, diagonal(position, heading.to_radians()))
}

/// The simulated vehicle.
struct Drive {
    /// The true pose.
    truth: Pose,
    /// Seconds since the start.
    time: f64,
}

impl Drive {
    /// Moves the truth by one time step, and returns the noisy odometry reading of it.
    fn step(&mut self, models: &Models, simulator: &mut Simulator) -> Result<Odometry, FilterError> {
        let commanded = WEAVE.command(0.5f64.mul_add(TIME_STEP, self.time));
        self.truth = simulator.advance(&models.truth_motion, &self.truth, &commanded)?;
        self.time += TIME_STEP;
        let (speed_deviation, turn_rate_deviation) = ODOMETRY_DEVIATION;
        Ok(Odometry {
            speed: speed_deviation.mul_add(simulator.standard_normal(), commanded.speed),
            turn_rate: turn_rate_deviation.mul_add(simulator.standard_normal(), commanded.turn_rate),
        })
    }
}

/// The seconds without GNSS: the middle third.
const fn gap(steps: u32) -> std::ops::Range<u32> {
    let third = steps / 3;
    third..steps.saturating_sub(third)
}

// --8<-- [start:noises]
/// The process noise of the unicycle by its sources: the two odometry readings and the slip.
fn motion_noises(model: &Unicycle, state: &Pose) -> [(&'static str, Matrix3<f64>); 3] {
    let effect = model.input_jacobian(state);
    let by_reading = |column: usize, deviation: f64| {
        let error = effect.column(column) * deviation;
        error * error.transpose()
    };
    [
        ("speed", by_reading(0, model.speed_deviation)),
        ("turn rate", by_reading(1, model.turn_rate_deviation)),
        ("slip", model.slip),
    ]
}

/// The filter with its budget beside it.
struct Tracker {
    /// The filter, which knows nothing of the budget.
    filter: Ekf<Pose>,
    /// Where its covariance comes from.
    budget: Budget,
}

impl Tracker {
    /// Predicts with an odometry reading.
    fn predict(&mut self, model: &Unicycle, reading: &Odometry) -> Result<(), FilterError> {
        let noises = motion_noises(model, self.filter.belief().mean());
        self.budget.predict(&self.filter, model, reading, noises)?;
        self.filter.predict(model, reading)
    }

    /// Updates with a GNSS fix.
    fn update_position(&mut self, gnss: Gnss, fix: &Vector2<f64>) -> Result<(), FilterError> {
        let before = self.filter.clone();
        self.filter.update(&gnss, fix)?;
        let noise = gnss.measurement_noise(before.belief().mean());
        self.budget.update(&before, &self.filter, &gnss, [("GNSS", noise)])
    }
    // --8<-- [end:noises]

    /// Updates with a compass reading.
    fn update_heading(&mut self, compass: Compass, reading: &So2<f64>) -> Result<(), FilterError> {
        let before = self.filter.clone();
        self.filter.update(&compass, reading)?;
        let noise = compass.measurement_noise(before.belief().mean());
        self.budget
            .update(&before, &self.filter, &compass, [("compass", noise)])
    }

    /// How far the sum of the shares is from the filter's covariance, relative to it.
    fn difference(&self) -> f64 {
        let covariance = self.filter.belief().covariance().dense();
        (self.budget.total() - covariance).norm() / covariance.norm()
    }
}

/// The variance of the position, east and north together, in a covariance of the pose.
fn position_variance(covariance: &Matrix3<f64>) -> f64 {
    covariance.m11 + covariance.m22
}

/// The position at the end of one second, averaged over the runs.
#[derive(Clone, Default)]
struct Second {
    /// The variance that each of the [`SOURCES`] causes, in m².
    shares: [f64; SOURCES.len()],
    /// The squared error, in m².
    squared_error: f64,
}

/// What the runs showed.
struct Results {
    /// The seconds of the drive.
    seconds: Vec<Second>,
    /// RMSE and NEES of the filter.
    metrics: MonteCarlo,
    /// The largest [`Tracker::difference`].
    difference: f64,
}

impl Results {
    /// Adds what is known at the end of one second.
    fn record(&mut self, second: usize, tracker: &Tracker, truth: &Pose, runs: u32) -> Result<(), FilterError> {
        let belief = tracker.filter.belief();
        self.metrics
            .record_estimate(second, belief.mean(), &belief.covariance().dense(), truth)?;
        self.difference = self.difference.max(tracker.difference());
        let Some(average) = self.seconds.get_mut(second) else {
            return Ok(());
        };
        average.squared_error += (truth.position - belief.mean().position).norm_squared() / f64::from(runs);
        for (mean, source) in average.shares.iter_mut().zip(SOURCES) {
            *mean += tracker.budget.share(source).map_or(0.0, position_variance) / f64::from(runs);
        }
        Ok(())
    }
}

/// One Monte Carlo run: drive and filter, and record at the end of every second.
fn drive(
    models: &Models,
    simulator: &mut Simulator,
    options: &Options,
    results: &mut Results,
) -> Result<(), Box<dyn Error>> {
    let (mean, covariance) = prior();
    let mut vehicle = Drive {
        truth: mean.boxplus(&simulator.tangent_noise(&mean, &covariance)?),
        time: 0.0,
    };
    let mut tracker = Tracker {
        filter: Ekf::new(mean, Dense::new(covariance)?)?,
        budget: Budget::new([("start", covariance)])?,
    };
    for second in 0..options.steps {
        for _ in 0..READINGS_PER_SECOND {
            let reading = vehicle.step(models, simulator)?;
            tracker.predict(&models.unicycle, &reading)?;
        }
        if !gap(options.steps).contains(&second) {
            let fix = simulator.measure(&models.gnss, &vehicle.truth)?;
            tracker.update_position(models.gnss, &fix)?;
        }
        let reading = simulator.measure(&models.compass, &vehicle.truth)?;
        tracker.update_heading(models.compass, &reading)?;
        results.record(usize::try_from(second)?, &tracker, &vehicle.truth, options.runs)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 165,
        runs: 100,
        steps: 90,
        figure: false,
    })?;
    let models = models();
    let mut simulator = Simulator::new(options.seed);
    let mut results = Results {
        seconds: vec![Second::default(); usize::try_from(options.steps)?],
        metrics: MonteCarlo::new(options.runs, options.steps),
        difference: 0.0,
    };
    for _ in 0..options.runs {
        drive(&models, &mut simulator, &options, &mut results)?;
    }
    println!("{}", Summary::HEADER);
    println!("{}", results.metrics.summary("EKF"));
    println!("largest difference of the shares' sum: {:.1e}", results.difference);
    report(&results, gap(options.steps))?;
    if options.figure {
        let path = figure(&results).save("navigation_budget")?;
        println!("figure: {}", path.display());
    }
    check(&results)
}

/// Prints the budget before the gap, at its end and at the end of the drive, and writes all of it to a file.
fn report(results: &Results, missing: std::ops::Range<u32>) -> Result<(), Box<dyn Error>> {
    let mut columns = vec!["time"];
    columns.extend(SOURCES);
    columns.push("squared_error");
    let mut csv = Csv::create("navigation_budget", "budget.csv", &columns)?;
    println!("variance of the position (m²) by source, and the squared error of the runs");
    println!("time (s) | {} | sum | error", SOURCES.join(" | "));
    let last = results.seconds.len().try_into()?;
    for (time, second) in (1..).zip(&results.seconds) {
        let mut row = vec![f64::from(time)];
        row.extend(second.shares);
        row.push(second.squared_error);
        csv.row(&row)?;
        if [missing.start, missing.end, last].contains(&time) {
            let shares: Vec<String> = second.shares.iter().map(|share| format!("{share:.3}")).collect();
            let sum: f64 = second.shares.iter().sum();
            println!(
                "{time} | {} | {sum:.3} | {:.3}",
                shares.join(" | "),
                second.squared_error
            );
        }
    }
    csv.finish()?;
    Ok(())
}

/// The shares stacked on each other, so that the upper edge is the filter's variance, and the error of the runs.
fn figure(results: &Results) -> Figure {
    let colors = [
        Color::Black,
        Color::Blue,
        Color::Green,
        Color::Grey,
        Color::Orange,
        Color::Red,
    ];
    let times = || std::iter::successors(Some(1.0), |time| Some(time + 1.0));
    let mut figure = Figure::new("time (s)", "variance of the position (m²)");
    for (index, (source, color)) in SOURCES.into_iter().zip(colors).enumerate() {
        let bounds = times().zip(&results.seconds).map(|(time, second)| {
            let below: f64 = second.shares.iter().take(index).sum();
            (time, below, below + second.shares.get(index).unwrap_or(&0.0))
        });
        figure = figure.band(source, color, bounds);
    }
    let squared_errors = results.seconds.iter().map(|second| second.squared_error);
    figure.dots("squared error of the runs", Color::Black, times().zip(squared_errors))
}

/// Fails unless the shares add up and the filter is consistent.
fn check(results: &Results) -> Result<(), Box<dyn Error>> {
    // A NaN fails both.
    if results.difference.is_nan() || results.difference > 1e-10 {
        return Err(format!("the shares don't add up: {:.1e}", results.difference).into());
    }
    let nees = results.metrics.summary("EKF").nees;
    let (lower, upper) = nees.bounds;
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!("the filter is inconsistent: mean NEES {:.2}", nees.mean).into());
    }
    Ok(())
}
