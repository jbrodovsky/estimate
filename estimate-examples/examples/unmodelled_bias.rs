//! How wrong a filter with a wrong model really is: a cart whose accelerometer has a bias that its filter lacks.
//!
//! The filter of a cart on a rail knows its position and velocity. It is told that position fixes are good to 1 m,
//! and nothing of a bias. In truth the fixes are good to 1.5 m, and the accelerometer has a bias. A
//! `TrueCovariance` works out the error that the filter makes, and a Monte Carlo run checks it. See
//! `docs/concepts/filters.md`.
//!
//! # The models
//!
//! `Filtered` is the state of the filter, with the block `Motion`. `Truth` has the block `Bias` beside it. `Rail` moves
//! both, and `PositionFix` measures both, with the noise that the filter is told or the true one.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Motion`, `Bias`, `Filtered`, `Truth` | the two states |
//! | `Rail`, `PositionFix` | the models of both |
//! | `Run` | one simulated cart with its filter and the real covariance |
//! | `Second` | what the runs showed at one second |
//! | `main` | runs all, prints the table, draws the figure and checks the result |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example unmodelled_bias`. Add `--figure` to redraw
//! `docs/examples/figures/unmodelled_bias.svg`. It exits with an error if the errors of the runs don't fit the real
//! covariance.

use std::error::Error;

use estimate::FilterError;
use estimate::blocks::{Block, Component, Joined, Label};
use estimate::budget::TrueCovariance;
use estimate::consistency::{RunningMean, chi_squared_bounds, nees};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Ekf;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::{Csv, Options, Simulator};
use nalgebra::{Matrix1, Matrix2, Matrix3, Vector1, Vector2, Vector3};

/// Seconds between accelerometer readings, $\Delta t$.
const TIME_STEP: f64 = 0.1;
/// Accelerometer readings per position fix.
const READINGS_PER_FIX: u32 = 10;
/// The noise of one accelerometer reading, in m/s².
const ACCELEROMETER_DEVIATION: f64 = 0.1;
/// The bias of the accelerometer from one cart to the next, in m/s².
const BIAS_DEVIATION: f64 = 0.03;
/// The noise of a position fix that the filter is told, in metres.
const BELIEVED_FIX_DEVIATION: f64 = 1.0;
/// The noise that a position fix has, in metres.
const TRUE_FIX_DEVIATION: f64 = 1.5;
/// Standard deviations at the start: position (m) and velocity (m/s).
const START_DEVIATION: (f64, f64) = (3.0, 0.5);

// --8<-- [start:states]
/// Where the cart is and how fast.
struct Motion;
impl Label for Motion {
    const NAME: &'static str = "motion";
    const COMPONENTS: &'static [Component] = &[Component::new("position", "m"), Component::new("velocity", "m/s")];
}

/// What the accelerometer reads at rest.
struct Bias;
impl Label for Bias {
    const NAME: &'static str = "accelerometer bias";
    const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s²")];
}

/// The state of the filter.
type Filtered = Block<Motion, Vector2<f64>>;
/// The true state.
type Truth = Joined<Filtered, Block<Bias, Vector1<f64>>>;
/// The error that the filter really makes, with room for four sources.
type RealError = TrueCovariance<Filtered, Truth, 4>;
// --8<-- [end:states]

/// The motion after one time step.
fn accelerate(motion: &Vector2<f64>, acceleration: f64) -> Filtered {
    Block::new(Vector2::new(
        motion.y.mul_add(TIME_STEP, motion.x),
        acceleration.mul_add(TIME_STEP, motion.y),
    ))
}

/// The motion of the cart. Its input is the accelerometer reading.
struct Rail;

/// The variance that the noise of a reading adds to the velocity.
fn velocity_noise() -> f64 {
    (ACCELEROMETER_DEVIATION * TIME_STEP).powi(2)
}

impl ProcessModel<Filtered> for Rail {
    type Input = f64;
}
impl GaussianProcess<Filtered> for Rail {
    fn transition(&self, state: &Filtered, reading: &f64) -> Filtered {
        accelerate(state.value(), *reading)
    }
    fn process_noise(&self, _state: &Filtered, _reading: &f64) -> Matrix2<f64> {
        Matrix2::from_diagonal(&Vector2::new(0.0, velocity_noise()))
    }
}
impl LinearizeProcess<Filtered> for Rail {}

impl ProcessModel<Truth> for Rail {
    type Input = f64;
}
impl GaussianProcess<Truth> for Rail {
    fn transition(&self, state: &Truth, reading: &f64) -> Truth {
        let bias = state.block::<Bias, _>();
        Joined::new(
            accelerate(state.block::<Motion, _>(), reading - bias.x),
            Block::new(*bias),
        )
    }
    fn process_noise(&self, _state: &Truth, _reading: &f64) -> Matrix3<f64> {
        Matrix3::from_diagonal(&Vector3::new(0.0, velocity_noise(), 0.0))
    }
}
impl LinearizeProcess<Truth> for Rail {}

/// A fix of the position with this standard deviation in metres.
struct PositionFix(f64);

impl MeasurementModel<Filtered> for PositionFix {
    type Z = Vector1<f64>;
}
impl GaussianMeasurement<Filtered> for PositionFix {
    fn observe(&self, state: &Filtered) -> Vector1<f64> {
        Vector1::new(state.value().x)
    }
    fn measurement_noise(&self, _state: &Filtered) -> Matrix1<f64> {
        Matrix1::new(self.0.powi(2))
    }
}
impl LinearizeMeasurement<Filtered> for PositionFix {}

impl MeasurementModel<Truth> for PositionFix {
    type Z = Vector1<f64>;
}
impl GaussianMeasurement<Truth> for PositionFix {
    fn observe(&self, state: &Truth) -> Vector1<f64> {
        Vector1::new(state.block::<Motion, _>().x)
    }
    fn measurement_noise(&self, _state: &Truth) -> Matrix1<f64> {
        Matrix1::new(self.0.powi(2))
    }
}
impl LinearizeMeasurement<Truth> for PositionFix {}

/// The covariance of the motion at the start.
fn start_covariance() -> Matrix2<f64> {
    let (position, velocity) = START_DEVIATION;
    Matrix2::from_diagonal(&Vector2::new(position, velocity).map(|deviation| deviation.powi(2)))
}

/// One simulated cart.
struct Run {
    /// The cart.
    truth: Truth,
    /// Its filter.
    filter: Ekf<Filtered>,
    /// The error that the filter makes.
    real: RealError,
}

// --8<-- [start:run]
impl Run {
    /// A cart at rest, more or less, with a bias of its own.
    fn new(simulator: &mut Simulator) -> Result<Self, FilterError> {
        let (position, velocity) = START_DEVIATION;
        let motion = Vector2::new(
            position * simulator.standard_normal(),
            velocity * simulator.standard_normal(),
        );
        let bias = Vector1::new(BIAS_DEVIATION * simulator.standard_normal());
        let motion_start = Matrix3::from_diagonal(&Vector3::new(position.powi(2), velocity.powi(2), 0.0));
        let bias_start = Matrix3::from_diagonal(&Vector3::new(0.0, 0.0, BIAS_DEVIATION.powi(2)));
        Ok(Self {
            truth: Joined::new(Block::new(motion), Block::new(bias)),
            filter: Ekf::new(Block::new(Vector2::zeros()), Dense::new(start_covariance())?)?,
            real: RealError::new([("start", motion_start), ("bias", bias_start)])?,
        })
    }

    /// One accelerometer reading of a cart that nothing pushes.
    fn predict(&mut self, simulator: &mut Simulator) -> Result<(), FilterError> {
        let noise = ACCELEROMETER_DEVIATION * simulator.standard_normal();
        let reading = self.truth.block::<Bias, _>().x + noise;
        let noises = [("accelerometer", Rail.process_noise(&self.truth, &reading))];
        self.real.predict(&self.truth, &Rail, &reading, noises)?;
        self.filter.predict(&Rail, &reading)?;
        *self.truth.block_mut::<Motion, _>() = *accelerate(self.truth.block::<Motion, _>(), 0.0).value();
        Ok(())
    }

    /// One position fix, worse than the filter thinks.
    fn update(&mut self, simulator: &mut Simulator) -> Result<(), FilterError> {
        let (believed, actual) = (PositionFix(BELIEVED_FIX_DEVIATION), PositionFix(TRUE_FIX_DEVIATION));
        let noise = Vector1::new(TRUE_FIX_DEVIATION * simulator.standard_normal());
        let before = self.filter.clone();
        self.filter.update(&believed, &(actual.observe(&self.truth) + noise))?;
        let noises = [("fixes", actual.measurement_noise(&self.truth))];
        self.real
            .update((&before, &self.filter, &believed), (&self.truth, &actual), noises)
    }
}
// --8<-- [end:run]

/// What the runs showed at the end of one second. The covariances are the same in every run.
#[derive(Clone, Default)]
struct Second {
    /// The variance of the position that the filter believes in, in m².
    believed: f64,
    /// The variance of the position that it really has, in m².
    real: f64,
    /// The part of it that is due to the bias, in m².
    due_to_bias: f64,
    /// The mean squared error of the position over the runs, in m².
    squared_error: f64,
    /// The mean NEES with the covariance of the filter.
    believed_nees: RunningMean<f64>,
    /// The mean NEES with the real covariance.
    real_nees: RunningMean<f64>,
}

impl Second {
    /// Adds one run.
    fn record(&mut self, run: &Run, runs: u32) -> Result<(), FilterError> {
        let (mean, truth) = (run.filter.belief().mean().value(), run.truth.block::<Motion, _>());
        let (believed, real) = (run.filter.belief().covariance().dense(), run.real.covariance());
        self.believed = believed.m11;
        self.real = real.m11;
        self.due_to_bias = run.real.budget().share("bias").map_or(0.0, |share| share.m11);
        self.squared_error += (truth.x - mean.x).powi(2) / f64::from(runs);
        self.believed_nees.update(nees(mean, &believed, truth)?)?;
        self.real_nees.update(nees(mean, &real, truth)?)?;
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 166,
        runs: 500,
        steps: 120,
        figure: false,
    })?;
    let mut simulator = Simulator::new(options.seed);
    let mut seconds = vec![Second::default(); usize::try_from(options.steps)?];
    for _ in 0..options.runs {
        let mut run = Run::new(&mut simulator)?;
        for second in &mut seconds {
            for _ in 0..READINGS_PER_FIX {
                run.predict(&mut simulator)?;
            }
            run.update(&mut simulator)?;
            second.record(&run, options.runs)?;
        }
    }
    for block in RealError::missing() {
        println!("the filter lacks: {}", block.name);
    }
    report(&seconds)?;
    if options.figure {
        let path = figure(&seconds).save("unmodelled_bias")?;
        println!("figure: {}", path.display());
    }
    check(&seconds, options.runs)
}

/// Prints the last second, and writes all of them to a file.
fn report(seconds: &[Second]) -> Result<(), Box<dyn Error>> {
    let columns = ["time", "believed", "real", "due_to_bias", "squared_error"];
    let mut csv = Csv::create("unmodelled_bias", "position_variance.csv", &columns)?;
    for (time, second) in (1..).zip(seconds) {
        let variances = [second.believed, second.real, second.due_to_bias, second.squared_error];
        let [believed, real, due_to_bias, squared_error] = variances;
        csv.row(&[f64::from(time), believed, real, due_to_bias, squared_error])?;
    }
    csv.finish()?;
    let last = seconds.last().ok_or("no steps")?;
    println!("standard deviation of the position at the end:");
    println!("  the filter believes  {:.2} m", last.believed.sqrt());
    println!("  it really is         {:.2} m", last.real.sqrt());
    println!("  due to the bias      {:.2} m", last.due_to_bias.sqrt());
    println!("  RMSE over the runs   {:.2} m", last.squared_error.sqrt());
    let mean = |nees: &RunningMean<f64>| nees.mean().unwrap_or(f64::NAN);
    println!(
        "NEES (2 if consistent): {:.2} with the filter's covariance, {:.2} with the real one",
        mean(&last.believed_nees),
        mean(&last.real_nees)
    );
    Ok(())
}

/// The standard deviation of the position that the filter believes in and the real one, with the RMSE of the runs.
fn figure(seconds: &[Second]) -> Figure {
    let times = || std::iter::successors(Some(1.0), |time| Some(time + 1.0));
    let curve = |variance: fn(&Second) -> f64| times().zip(seconds.iter().map(move |second| variance(second).sqrt()));
    Figure::new("time (s)", "deviation of the position (m)")
        .legend(Corner::LowerRight)
        .line("the filter believes", Color::Orange, curve(|second| second.believed))
        .line("it really is", Color::Blue, curve(|second| second.real))
        .line("due to the bias", Color::Green, curve(|second| second.due_to_bias))
        .dots("RMSE of the runs", Color::Black, curve(|second| second.squared_error))
}

/// Fails unless the errors of the runs at the end fit the real covariance.
///
/// Runs are independent and the models linear, so the bounds hold exactly.
fn check(seconds: &[Second], runs: u32) -> Result<(), Box<dyn Error>> {
    let last = seconds.last().ok_or("no steps")?;
    let mean = last.real_nees.mean().ok_or("no runs")?;
    let (lower, upper) = chi_squared_bounds(runs, 2, 0.999)?;
    // A NaN fails.
    if (lower..=upper).contains(&mean) {
        Ok(())
    } else {
        Err(format!("the runs don't fit: mean NEES {mean:.2}, not in {lower:.2} to {upper:.2}").into())
    }
}
