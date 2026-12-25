//! A drive with a gap in GNSS, looked back on: a Rauch–Tung–Striebel smoother over the pose EKF.
//!
//! The vehicle of the `navigation` example loses GNSS for the middle third of its drive and goes on with
//! odometry and a compass. The filter's error grows until GNSS is back. The smoother runs back over the
//! recording once the drive is over, so its estimate inside the gap knows the fixes from both sides. See
//! `docs/examples/navigation.md`.
//!
//! # The models
//!
//! All from `estimate_examples::navigation`, as in the `navigation` example: `Pose` is the state,
//! `Unicycle` the motion with an `Odometry` reading as its input, `Gnss` and `Compass` the sensors.
//! Smoothing needs nothing more of them.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Models`, `prior` | the scenario |
//! | `Drive` | the simulated vehicle: moves the truth and reads the odometry |
//! | `Recording` | what the filter leaves behind for the smoother |
//! | `smooth` | the backward pass |
//! | `Score` | RMSE per second and NEES of one way to estimate |
//! | `main` | runs all, prints the table, draws the figure and checks the result |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example navigation_smoothed`. Add `--figure`
//! to redraw `docs/examples/figures/navigation_smoothed_error.svg`. It exits with an error if the
//! smoother is inconsistent, or no better than the filter.

use std::error::Error;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, Gaussian};
use estimate::manifold::Manifold;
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

/// A belief of the filter or the smoother.
type Belief = Gaussian<Pose, Dense<f64, U3>>;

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

// --8<-- [start:smooth]
/// What the smoother needs from the drive: for each prediction, the belief before it and its input.
#[derive(Default)]
struct Recording {
    /// The steps, oldest first.
    steps: Vec<(Belief, Odometry)>,
}

impl Recording {
    /// Predicts, and records the step first.
    fn predict(&mut self, filter: &mut Ekf<Pose>, model: &Unicycle, reading: Odometry) -> Result<(), FilterError> {
        self.steps.push((filter.belief().clone(), reading));
        filter.predict(model, &reading)
    }

    /// The smoothed beliefs, one per step, from the filter's belief at the end back to the start.
    fn smooth(&self, model: &Unicycle, last: &Belief) -> Result<Vec<Belief>, FilterError> {
        let mut next = last.clone();
        let mut smoothed = Vec::with_capacity(self.steps.len());
        for (belief, reading) in self.steps.iter().rev() {
            next = belief.smooth(model, reading, &next)?;
            smoothed.push(next.clone());
        }
        smoothed.reverse();
        Ok(smoothed)
    }
}
// --8<-- [end:smooth]

/// How well one of the two did.
struct Score {
    /// The name in the table.
    name: &'static str,
    /// RMSE and NEES against their bounds.
    metrics: MonteCarlo,
    /// The sum over runs of the squared position error, for each second.
    squared_errors: Vec<f64>,
}

impl Score {
    /// Empty scores.
    fn new(name: &'static str, options: &Options) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            name,
            metrics: MonteCarlo::new(options.runs, options.steps),
            squared_errors: vec![0.0; usize::try_from(options.steps)?],
        })
    }

    /// Scores one run, one belief per second.
    fn record<'a>(
        &mut self,
        beliefs: impl Iterator<Item = &'a Belief>,
        truths: &[Pose],
    ) -> Result<Vec<f64>, FilterError> {
        let mut distances = Vec::new();
        for (second, ((belief, truth), sum)) in beliefs.zip(truths).zip(&mut self.squared_errors).enumerate() {
            let covariance = belief.covariance().dense();
            self.metrics
                .record_estimate(second, belief.mean(), &covariance, truth)?;
            let distance = (truth.position - belief.mean().position).norm();
            *sum += distance.powi(2);
            distances.push(distance);
        }
        Ok(distances)
    }

    /// The position RMSE over the runs at each second, as points for a figure.
    fn position_errors(&self, runs: u32) -> Vec<(f64, f64)> {
        let seconds = std::iter::successors(Some(0.0), |second| Some(second + 1.0));
        seconds
            .zip(self.squared_errors.iter().map(|sum| (sum / f64::from(runs)).sqrt()))
            .collect()
    }
}

/// The seconds without GNSS: the middle third.
const fn gap(steps: u32) -> std::ops::Range<u32> {
    let third = steps / 3;
    third..steps.saturating_sub(third)
}

/// One Monte Carlo run: drive and filter, then smooth, and score both at every full second.
fn drive(
    run: u32,
    models: &Models,
    simulator: &mut Simulator,
    steps: u32,
    [filtered, smoothed]: &mut [Score; 2],
) -> Result<(), Box<dyn Error>> {
    let (mean, covariance) = prior();
    let mut vehicle = Drive {
        truth: mean.boxplus(&simulator.tangent_noise(&mean, &covariance)?),
        time: 0.0,
    };
    let mut filter = Ekf::new(mean, Dense::new(covariance)?)?;
    let mut recording = Recording::default();
    let mut truths = Vec::new();
    for second in 0..steps {
        truths.push(vehicle.truth);
        for _ in 0..READINGS_PER_SECOND {
            let reading = vehicle.step(models, simulator)?;
            recording.predict(&mut filter, &models.unicycle, reading)?;
        }
        if !gap(steps).contains(&second) {
            filter.update(&models.gnss, &simulator.measure(&models.gnss, &vehicle.truth)?)?;
        }
        filter.update(&models.compass, &simulator.measure(&models.compass, &vehicle.truth)?)?;
    }
    let looked_back = recording.smooth(&models.unicycle, filter.belief())?;
    let every_second = usize::try_from(READINGS_PER_SECOND)?;
    let beliefs = recording.steps.iter().map(|(belief, _)| belief);
    let filter_errors = filtered.record(beliefs.step_by(every_second), &truths)?;
    let smoother_errors = smoothed.record(looked_back.iter().step_by(every_second), &truths)?;

    let columns = ["time", "filter_error", "smoother_error"];
    let mut csv = Csv::create("navigation_smoothed", &format!("run-{run}.csv"), &columns)?;
    for (second, (filter_error, smoother_error)) in (0..steps).zip(filter_errors.iter().zip(&smoother_errors)) {
        csv.row(&[f64::from(second), *filter_error, *smoother_error])?;
    }
    csv.finish()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 151,
        runs: 100,
        steps: 90,
        figure: false,
    })?;
    let models = models();
    let mut simulator = Simulator::new(options.seed);
    let mut scores = [Score::new("filter", &options)?, Score::new("smoother", &options)?];
    for run in 0..options.runs {
        drive(run, &models, &mut simulator, options.steps, &mut scores)?;
    }
    println!("{}", Summary::HEADER);
    for score in &scores {
        println!("{}", score.metrics.summary(score.name));
    }
    let missing = gap(options.steps);
    println!("without GNSS from {} to {} s", missing.start, missing.end);
    for score in &scores {
        let errors = score.position_errors(options.runs);
        let worst = errors.iter().skip(1).map(|(_, error)| *error).fold(0.0, f64::max);
        println!("{}: largest position RMSE after the start {worst:.2} m", score.name);
    }
    if options.figure {
        let path = figure(&scores, &options).save("navigation_smoothed_error")?;
        println!("figure: {}", path.display());
    }
    check(&scores)
}

/// The position RMSE over the runs, second by second, with the gap shaded.
fn figure([filtered, smoothed]: &[Score; 2], options: &Options) -> Figure {
    let filtered = filtered.position_errors(options.runs);
    let top = filtered.iter().map(|(_, error)| *error).fold(0.0, f64::max);
    let missing = gap(options.steps);
    let shaded = [missing.start, missing.end].map(|second| (f64::from(second), 0.0, top));
    Figure::new("time (s)", "position RMSE over runs (m)")
        .band("no GNSS", Color::Grey, shaded)
        .line("filter", Color::Orange, filtered)
        .line("smoother", Color::Blue, smoothed.position_errors(options.runs))
}

/// Fails unless the smoother is consistent and beats the filter.
fn check(scores: &[Score; 2]) -> Result<(), Box<dyn Error>> {
    let [filtered, smoothed] = scores.each_ref().map(|score| score.metrics.summary(score.name));
    let (lower, upper) = smoothed.nees.bounds;
    // A NaN mean (nothing was recorded) fails both.
    if !(lower..=upper).contains(&smoothed.nees.mean) {
        return Err(format!("the smoother is inconsistent: mean NEES {:.2}", smoothed.nees.mean).into());
    }
    if smoothed.rmse.is_nan() || smoothed.rmse >= filtered.rmse {
        return Err(format!(
            "smoothing did not help: RMSE {:.3} against {:.3}",
            smoothed.rmse, filtered.rmse
        )
        .into());
    }
    Ok(())
}
