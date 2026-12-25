//! Two trackers of one target that send each other their estimates, and how to fuse those without
//! becoming too sure.
//!
//! Each tracker runs its own Kalman filter on its own sensor: one is precise along $x$, the other
//! along $y$. After every reading they exchange beliefs. The two share errors: the target's
//! accelerations, which neither knows, and everything they told each other before. Three ways to deal
//! with that are compared, all on the same readings:
//!
//! - **alone**: they don't exchange anything
//! - **as independent**: the other's estimate is used like a measurement, with its covariance as the noise
//! - **intersect**: covariance intersection, `KalmanFilter::intersect`
//!
//! A single filter that gets both sensors is the best that can be reached. See
//! `docs/examples/tracking.md`.
//!
//! # The models
//!
//! | Model | What it is | Traits it implements | Where |
//! |---|---|---|---|
//! | `constant_velocity` | the target, $f(x) = F x$ and $Q$ | none by hand: the library's `LinearProcess` | `estimate_examples::tracking` |
//! | `position_sensor` | $z = p + v$ with another precision along each axis | none by hand: the library's `LinearMeasurement` | this file |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Models` | the target and the two sensors |
//! | `fuse_as_independent`, `fuse_by_intersection` | one exchange, wrong and right |
//! | `Pair` | two trackers that exchange estimates in one of the three ways |
//! | `track` | one Monte Carlo run |
//! | `main` | runs all, prints the table, draws the figure and checks the result |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example tracking_shared`. Add `--figure` to
//! redraw `docs/examples/figures/tracking_shared_nees.svg`. It exits with an error if covariance
//! intersection is overconfident, or if treating the estimates as independent is not.

use std::error::Error;

use estimate::FilterError;
use estimate::consistency::{chi_squared_bounds, nees};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Gaussian, Kf};
use estimate::model::{LinearMeasurement, LinearProcess};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::tracking::constant_velocity;
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix2, Matrix2x4, Matrix4, SVector, U0, U2, U4, Vector2, Vector4};

/// Seconds between readings.
const TIME_STEP: f64 = 1.0;
/// The target's acceleration noise density $\tilde q$, in m²/s³.
const ACCELERATION_DENSITY: f64 = 0.5;
/// Each sensor's noise along its precise and its poor axis, in metres.
const DEVIATIONS: (f64, f64) = (10.0, 50.0);
/// Prior standard deviations of position (m) and velocity (m/s).
const PRIOR_DEVIATION: (f64, f64) = (50.0, 5.0);
/// The state dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 4;

/// The belief that one tracker sends to the other.
type Belief = Gaussian<Vector4<f64>, Dense<f64, U4>>;
/// A sensor that reads the position.
type PositionSensor = LinearMeasurement<f64, U2, U4>;

/// The models of the scenario.
struct Models {
    /// How the target moves.
    motion: LinearProcess<f64, U4, U0>,
    /// The two trackers' sensors.
    sensors: [PositionSensor; 2],
}

/// Builds the models from the scenario's constants.
fn models() -> Result<Models, FilterError> {
    let (precise, poor) = DEVIATIONS;
    Ok(Models {
        motion: constant_velocity(TIME_STEP, ACCELERATION_DENSITY)?,
        sensors: [
            position_sensor(Vector2::new(precise, poor))?,
            position_sensor(Vector2::new(poor, precise))?,
        ],
    })
}

/// $z = p + v$, with a standard deviation for each axis.
fn position_sensor(deviations: Vector2<f64>) -> Result<PositionSensor, FilterError> {
    LinearMeasurement::new(
        Matrix2x4::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        Matrix2::from_diagonal(&deviations.map(|deviation| deviation.powi(2))),
    )
}

// --8<-- [start:exchange]
/// Takes the other's estimate for a measurement of the whole state: $H = I$ and $R = P_b$. That is
/// right only if the two share no error, and here they do.
fn fuse_as_independent(filter: &mut Kf<Vector4<f64>>, received: &Belief) -> Result<(), FilterError> {
    let estimate_as_sensor = LinearMeasurement::new(Matrix4::identity(), received.covariance().dense())?;
    filter.update(&estimate_as_sensor, received.mean())?;
    Ok(())
}

/// Covariance intersection: safe whatever the two share.
fn fuse_by_intersection(filter: &mut Kf<Vector4<f64>>, received: &Belief) -> Result<(), FilterError> {
    filter.intersect(received)
}
// --8<-- [end:exchange]

/// How a tracker uses the other's estimate.
type Fusion = fn(&mut Kf<Vector4<f64>>, &Belief) -> Result<(), FilterError>;

/// Two trackers, and how they fuse what they send each other.
struct Pair {
    /// The trackers, one per sensor.
    trackers: [Kf<Vector4<f64>>; 2],
    /// What to do with a received estimate; `None` sends nothing.
    fusion: Option<Fusion>,
}

impl Pair {
    /// One step: each tracker predicts and uses its own reading, then the two exchange beliefs.
    fn step(&mut self, models: &Models, readings: &[Vector2<f64>; 2]) -> Result<(), FilterError> {
        for ((tracker, sensor), reading) in self.trackers.iter_mut().zip(&models.sensors).zip(readings) {
            tracker.predict(&models.motion, &SVector::zeros())?;
            tracker.update(sensor, reading)?;
        }
        let Some(fuse) = self.fusion else { return Ok(()) };
        let [first, second] = &mut self.trackers;
        // Both send before either fuses.
        let sent = first.belief().clone();
        fuse(first, second.belief())?;
        fuse(second, &sent)
    }
}

/// The scores of one way to track.
struct Score {
    /// The name in the table.
    name: &'static str,
    /// RMSE and NEES against their bounds.
    metrics: MonteCarlo,
}

impl Score {
    /// Empty scores.
    fn new(name: &'static str, options: &Options) -> Self {
        Self {
            name,
            metrics: MonteCarlo::new(options.runs, options.steps),
        }
    }

    /// Scores a posterior at one step, and returns its NEES.
    fn record(&mut self, step: usize, belief: &Belief, truth: &Vector4<f64>) -> Result<f64, FilterError> {
        let covariance = belief.covariance().dense();
        self.metrics.record_estimate(step, belief.mean(), &covariance, truth)?;
        nees(belief.mean(), &covariance, truth)
    }
}

/// One Monte Carlo run of all four, on the same truth and readings. Scores the first tracker of each
/// pair, and writes the run's CSV.
fn track(
    run: u32,
    models: &Models,
    simulator: &mut Simulator,
    steps: u32,
    scores: &mut [Score; 4],
) -> Result<(), Box<dyn Error>> {
    let (position, velocity) = PRIOR_DEVIATION;
    let prior = Matrix4::from_diagonal(&Vector4::new(position, position, velocity, velocity).map(|d| d.powi(2)));
    let start = Vector4::new(0.0, 0.0, 20.0, 0.0);
    let mut truth = start + simulator.tangent_noise(&start, &prior)?;
    let filter = Kf::new(start, Dense::new(prior)?)?;
    let mut central = filter.clone();
    let (as_independent, by_intersection): (Fusion, Fusion) = (fuse_as_independent, fuse_by_intersection);
    let mut pairs = [None, Some(as_independent), Some(by_intersection)].map(|fusion| Pair {
        trackers: [filter.clone(), filter.clone()],
        fusion,
    });
    let columns = [
        "time",
        "central_nees",
        "alone_nees",
        "independent_nees",
        "intersect_nees",
    ];
    let mut csv = Csv::create("tracking_shared", &format!("run-{run}.csv"), &columns)?;
    for step in 0..usize::try_from(steps)? {
        truth = simulator.advance(&models.motion, &truth, &SVector::zeros())?;
        let [first, second] = &models.sensors;
        let readings = [simulator.measure(first, &truth)?, simulator.measure(second, &truth)?];
        central.predict(&models.motion, &SVector::zeros())?;
        for (sensor, reading) in models.sensors.iter().zip(&readings) {
            central.update(sensor, reading)?;
        }
        for pair in &mut pairs {
            pair.step(models, &readings)?;
        }
        let [alone, independent, intersected] = &pairs;
        let beliefs = [
            &central,
            &alone.trackers[0],
            &independent.trackers[0],
            &intersected.trackers[0],
        ];
        let mut row = [f64::from(u32::try_from(step)?) * TIME_STEP, 0.0, 0.0, 0.0, 0.0];
        for ((score, filter), cell) in scores.iter_mut().zip(beliefs).zip(row.iter_mut().skip(1)) {
            *cell = score.record(step, filter.belief(), &truth)?;
        }
        csv.row(&row)?;
    }
    csv.finish()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 150,
        runs: 100,
        steps: 100,
        figure: false,
    })?;
    let models = models()?;
    let mut simulator = Simulator::new(options.seed);
    let mut scores = [
        Score::new("one filter", &options),
        Score::new("alone", &options),
        Score::new("as independent", &options),
        Score::new("intersect", &options),
    ];
    for run in 0..options.runs {
        track(run, &models, &mut simulator, options.steps, &mut scores)?;
    }
    println!("{}", Summary::HEADER);
    for score in &scores {
        println!("{}", score.metrics.summary(score.name));
    }
    if options.figure {
        let path = figure(&scores, options.runs)?.save("tracking_shared_nees")?;
        println!("figure: {}", path.display());
    }
    check(&scores)
}

/// The run-averaged NEES of the first tracker for each way to fuse, against the 95% bounds. The scale is
/// logarithmic, because fusing as if independent has no limit.
fn figure(scores: &[Score; 4], runs: u32) -> Result<Figure, Box<dyn Error>> {
    let (lower, upper): (f64, f64) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95)?;
    let average = |score: &Score| -> Vec<(f64, f64)> {
        let times = std::iter::successors(Some(0.0), |time| Some(time + TIME_STEP));
        times
            .zip(score.metrics.nees_per_step().into_iter().map(f64::log10))
            .collect()
    };
    let [_, alone, independent, intersected] = scores;
    let bounds = average(alone)
        .into_iter()
        .map(|(time, _)| (time, lower.log10(), upper.log10()));
    Ok(Figure::new("time (s)", "log10 of the NEES, averaged over runs")
        .band("95% bounds", Color::Grey, bounds)
        .line("as independent", Color::Orange, average(independent))
        .line("alone", Color::Green, average(alone))
        .line("intersect", Color::Blue, average(intersected)))
}

/// Fails unless intersection stays at or under the NEES of a consistent filter, and fusing as if
/// independent goes well over it.
fn check(scores: &[Score; 4]) -> Result<(), Box<dyn Error>> {
    let [_, _, independent, intersected] = scores.each_ref().map(|score| score.metrics.summary(score.name).nees);
    let (_, upper) = intersected.bounds;
    // A NaN mean (nothing was recorded) fails too.
    if intersected.mean.is_nan() || intersected.mean > upper {
        return Err(format!(
            "covariance intersection is overconfident: mean NEES {:.2}",
            intersected.mean
        )
        .into());
    }
    if independent.mean.is_nan() || independent.mean <= upper {
        return Err(format!(
            "fusing as independent looks consistent: mean NEES {:.2}",
            independent.mean
        )
        .into());
    }
    Ok(())
}
