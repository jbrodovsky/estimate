//! A 1-D random walk tracked by a Kalman filter: the harness's smoke test.
//!
//! The state is a position that drifts by white noise each step, and a sensor measures it
//! directly:
//!
//! ```text
//! position[k] = position[k-1] + process noise,   process noise ~ N(0, 0.1)
//! reading[k]  = position[k]   + sensor noise,    sensor noise  ~ N(0, 1)
//! ```
//!
//! Run it with `cargo run -p estimate-examples --example random_walk -- --runs 50 --steps 200`.
//! It prints the harness summary and writes one CSV per run under `target/examples/random_walk/`.
//! It exits with an error if NEES or NIS falls outside its bounds on too many steps.

use std::error::Error;

use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Kf;
use estimate::model::{LinearMeasurement, LinearProcess};
use estimate::nalgebra::{Matrix1, SMatrix, SVector, Vector1};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};

/// Variance of the per-step drift.
const DRIFT_VARIANCE: f64 = 0.1;
/// Variance of the sensor noise.
const SENSOR_VARIANCE: f64 = 1.0;
/// Seconds between steps.
const TIME_STEP: f64 = 1.0;
/// The fraction of steps whose NEES and NIS must lie in their 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 50,
        steps: 200,
    })?;
    let drift = LinearProcess::new(
        Matrix1::new(1.0),
        SMatrix::<f64, 1, 0>::zeros(),
        Matrix1::new(DRIFT_VARIANCE),
    )?;
    let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(SENSOR_VARIANCE))?;
    let inputs = vec![SVector::<f64, 0>::zeros(); usize::try_from(options.steps)?];

    let mut simulator = Simulator::new(options.seed);
    let mut metrics = MonteCarlo::new(options.runs, options.steps);
    for run in 0..options.runs {
        // The truth starts at 0, and the filter knows it exactly.
        let truth = simulator.simulate(&drift, &sensor, Vector1::new(0.0), &inputs)?;
        let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(0.0))?)?;
        let mut csv = Csv::create(
            "random_walk",
            &format!("run-{run}.csv"),
            &["time", "truth", "measurement", "estimate", "standard_deviation"],
        )?;
        for (step, record) in truth.iter().enumerate() {
            let report = metrics.time(|| {
                filter.predict(&drift, &record.input)?;
                filter.update(&sensor, &record.measurement)
            })?;
            let belief = filter.belief();
            let covariance = belief.covariance().dense();
            metrics.record(step, belief.mean(), &covariance, &record.truth, &report)?;
            csv.row(&[
                record.time * TIME_STEP,
                record.truth.x,
                record.measurement.x,
                belief.mean().x,
                covariance.x.sqrt(),
            ])?;
        }
        csv.finish()?;
    }

    let summary = metrics.summary("KF");
    println!("{}\n{summary}", Summary::HEADER);
    check(&summary)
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
