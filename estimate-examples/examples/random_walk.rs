//! A 1-D random walk tracked by a Kalman filter: the harness's smoke test, and the template for
//! writing an example.
//!
//! The state is a position that drifts by white noise each step, and a sensor measures it
//! directly:
//!
//! ```math
//! \begin{aligned}
//! x_k &= x_{k-1} + w_k, & w_k &\sim \mathcal{N}(0,\ 0.1) \\
//! z_k &= x_k + v_k, & v_k &\sim \mathcal{N}(0,\ 1)
//! \end{aligned}
//! ```
//!
//! Both models are linear with Gaussian noise, so the Kalman filter is exact and its NEES and NIS
//! must sit inside their bounds. See `docs/examples/harness.md`.
//!
//! # The models
//!
//! Both models are defined in this file. The process is written out trait by trait, which is the
//! code you would write for a model of your own. The sensor uses the library's ready-made linear
//! model, which is all a model with fixed matrices needs.
//!
//! | Model | What it is | Traits it implements | Where |
//! |---|---|---|---|
//! | `RandomWalk` | the drift, $f(x) = x$ and $Q$ | `ProcessModel` (no input, `()`), `GaussianProcess` (`transition`, `process_noise`), `LinearizeProcess` (`transition_jacobian`) | this file |
//! | `position_sensor` | $z = H x + v$ with $H = 1$ | none by hand: the library's `LinearMeasurement`, from $H$ and $R$ | this file |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `RandomWalk` and its three `impl`s | the process model |
//! | `models` | builds the process and the sensor from the constants below |
//! | `filter_step` | one predict and one update of the Kalman filter, timed |
//! | `track_walk` | one Monte Carlo run: simulate, filter, score, write the CSV |
//! | `main` | runs every walk, prints the summary, draws the figure and checks the result |
//! | `figure`, `check` | run 0's chart, and the pass or fail test on NEES and NIS |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example random_walk -- --runs 50 --steps 200`.
//! It prints the harness summary and writes one CSV per run under `target/examples/random_walk/`.
//! Add `--figure` to redraw `docs/examples/figures/random_walk.svg` from run 0.
//! It exits with an error if NEES or NIS falls outside its bounds on too many steps.

use std::error::Error;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{GaussianReport, Kf};
use estimate::model::{GaussianProcess, LinearMeasurement, LinearizeProcess, ProcessModel};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Record, Simulator, Summary};
use nalgebra::{Matrix1, U1, Vector1};

/// Variance of the per-step drift.
const DRIFT_VARIANCE: f64 = 0.1;
/// Variance of the sensor noise.
const SENSOR_VARIANCE: f64 = 1.0;
/// Seconds between steps.
const TIME_STEP: f64 = 1.0;
/// The fraction of steps whose NEES and NIS must lie in their 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;

// --8<-- [start:random_walk]
/// The random walk: the position stays where it is, plus white noise.
///
/// ```math
/// x_k = x_{k-1} + w_k, \qquad w_k \sim \mathcal{N}(0, q)
/// ```
///
/// The struct holds the model's one parameter.
struct RandomWalk {
    /// The variance $q$ of the drift over one step.
    drift_variance: f64,
}

// Layer 1, what the model is: a process on a one-element state. Nothing drives it, so its input
// is `()`.
impl ProcessModel<Vector1<f64>> for RandomWalk {
    type Input = ();
}

// Layer 2, what it can compute for a Gaussian filter: the mean f(x) and the covariance Q. The
// filter's `predict` calls both, and so does the simulator that draws the truth.
impl GaussianProcess<Vector1<f64>> for RandomWalk {
    /// $f(x) = x$. The noise is not added here: it is described by $Q$.
    fn transition(&self, position: &Vector1<f64>, _input: &()) -> Vector1<f64> {
        *position
    }

    /// $Q = q$.
    fn process_noise(&self, _position: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
        Matrix1::new(self.drift_variance)
    }
}

// What the Kalman filter also needs: the Jacobian F, to move its covariance, P⁻ = F P Fᵀ + Q.
// An empty impl would compute it by finite differences; here it is exactly 1.
impl LinearizeProcess<Vector1<f64>> for RandomWalk {
    /// $F = 1$.
    fn transition_jacobian(&self, _position: &Vector1<f64>, _input: &()) -> Result<Matrix1<f64>, FilterError> {
        Ok(Matrix1::new(1.0))
    }
}
// --8<-- [end:random_walk]

// --8<-- [start:position_sensor]
/// The sensor: $z = H x + v$ with $H = 1$ and $v \sim \mathcal{N}(0, r)$.
///
/// A model whose $H$ and $R$ are fixed matrices needs no trait impls of its own. The library's
/// `LinearMeasurement` implements `MeasurementModel`, `GaussianMeasurement` and
/// `LinearizeMeasurement` from the two matrices.
fn position_sensor(variance: f64) -> Result<LinearMeasurement<f64, U1, U1>, FilterError> {
    LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(variance))
}
// --8<-- [end:position_sensor]

/// The models of the scenario.
struct Models {
    /// How the position moves: $f$ and $Q$.
    drift: RandomWalk,
    /// What the sensor reads: $H$ and $R$.
    sensor: LinearMeasurement<f64, U1, U1>,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
fn models() -> Result<Models, FilterError> {
    Ok(Models {
        drift: RandomWalk {
            drift_variance: DRIFT_VARIANCE,
        },
        sensor: position_sensor(SENSOR_VARIANCE)?,
    })
}
// --8<-- [end:models]

/// One step of one run: a row of the CSV and, for run 0, a point of the figure.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Time, in seconds.
    time: f64,
    /// The true position.
    truth: f64,
    /// The sensor's reading.
    measurement: f64,
    /// The filter's posterior mean.
    estimate: f64,
    /// The filter's posterior standard deviation, $\sqrt{P}$.
    deviation: f64,
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 5] = ["time", "truth", "measurement", "estimate", "standard_deviation"];

    /// The CSV row.
    const fn row(&self) -> [f64; 5] {
        [self.time, self.truth, self.measurement, self.estimate, self.deviation]
    }
}

// --8<-- [start:step]
/// One step of the Kalman filter, timed by the harness.
///
/// `predict` moves the belief through the process model: it calls `transition`, `process_noise`
/// and `transition_jacobian`. `update` then corrects it with the reading: it calls the sensor's
/// `observe`, `measurement_noise` and `observation_jacobian`. The report carries the innovation
/// and its covariance, from which the harness computes the NIS.
fn filter_step(
    filter: &mut Kf<Vector1<f64>>,
    models: &Models,
    record: &Record<Vector1<f64>, (), Vector1<f64>>,
    metrics: &mut MonteCarlo,
) -> Result<GaussianReport<f64, U1>, FilterError> {
    metrics.time(|| {
        filter.predict(&models.drift, &record.input)?;
        filter.update(&models.sensor, &record.measurement)
    })
}
// --8<-- [end:step]

// --8<-- [start:run]
/// One Monte Carlo run: simulates a walk, tracks it, scores every step and writes the run's CSV.
///
/// Returns the run's steps, for the figure.
fn track_walk(
    run: u32,
    models: &Models,
    inputs: &[()],
    simulator: &mut Simulator,
    metrics: &mut MonteCarlo,
) -> Result<Vec<Step>, Box<dyn Error>> {
    // The simulator draws the truth and the readings from the same two models the filter uses,
    // so the filter's model is exactly right. The truth starts at 0, and the filter knows it
    // exactly: its prior covariance is zero.
    let truth = simulator.simulate(&models.drift, &models.sensor, Vector1::new(0.0), inputs)?;
    let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(0.0))?)?;
    let mut csv = Csv::create("random_walk", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let mut steps = Vec::with_capacity(truth.len());
    for (index, record) in truth.iter().enumerate() {
        let report = filter_step(&mut filter, models, record, metrics)?;
        // Score the posterior against the truth (RMSE, NEES) and the innovation (NIS).
        let belief = filter.belief();
        let covariance = belief.covariance().dense();
        metrics.record(index, belief.mean(), &covariance, &record.truth, &report)?;
        let step = Step {
            time: record.time * TIME_STEP,
            truth: record.truth.x,
            measurement: record.measurement.x,
            estimate: belief.mean().x,
            deviation: covariance.x.sqrt(),
        };
        csv.row(&step.row())?;
        steps.push(step);
    }
    csv.finish()?;
    Ok(steps)
}
// --8<-- [end:run]

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 50,
        steps: 200,
        figure: false,
    })?;
    let models = models()?;
    // The process has no input, so every step is handed `()`.
    let inputs = vec![(); usize::try_from(options.steps)?];

    // One seeded simulator and one set of metrics serve every run, so the same seed reproduces
    // the same table.
    let mut simulator = Simulator::new(options.seed);
    let mut metrics = MonteCarlo::new(options.runs, options.steps);
    for run in 0..options.runs {
        let steps = track_walk(run, &models, &inputs, &mut simulator, &mut metrics)?;
        if run == 0 && options.figure {
            let path = figure(&steps).save("random_walk")?;
            println!("figure: {}", path.display());
        }
    }

    let summary = metrics.summary("KF");
    println!("{}\n{summary}", Summary::HEADER);
    check(&summary)
}

/// Truth, measurements and the KF estimate with its 2-sigma band, for one run.
fn figure(steps: &[Step]) -> Figure {
    Figure::new("step", "position")
        .dots(
            "measurement",
            Color::Grey,
            steps.iter().map(|step| (step.time, step.measurement)),
        )
        .band(
            "estimate ± 2σ",
            Color::Blue,
            steps.iter().map(|step| {
                (
                    step.time,
                    step.estimate - 2.0 * step.deviation,
                    step.estimate + 2.0 * step.deviation,
                )
            }),
        )
        .line("truth", Color::Black, steps.iter().map(|step| (step.time, step.truth)))
        .line(
            "estimate",
            Color::Blue,
            steps.iter().map(|step| (step.time, step.estimate)),
        )
}

/// Fails if NEES or NIS is outside its bounds on too many steps.
fn check(summary: &Summary) -> Result<(), Box<dyn Error>> {
    for (name, statistic) in [("NEES", &summary.nees), ("NIS", &summary.nis)] {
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
    Ok(())
}
