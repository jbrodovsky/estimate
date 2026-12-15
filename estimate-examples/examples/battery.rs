//! Battery state of charge with an EKF: the desktop half of the notebook-to-microcontroller
//! example.
//!
//! A simulated 3 Ah cell follows a pulse discharge, then a drive cycle. The `estimate-battery`
//! crate's [`SocEstimator`] tracks its state of charge from the measured current and terminal
//! voltage, from a wrong initial guess, and is compared with coulomb counting. The same estimator
//! runs in `f64` and in `f32` on every run, which measures what the microcontroller's single
//! precision costs. See `docs/examples/battery.md`.
//!
//! Run it with `cargo run -p estimate-examples --example battery`. It prints the harness summary,
//! then the error after settling, the convergence time, the drift of coulomb counting and the
//! `f32`–`f64` difference. It writes one CSV per run under `target/examples/battery/`, and
//! `--figure` redraws `docs/examples/figures/battery_*.svg` and rewrites the firmware's input,
//! `estimate-battery/data/drive.bin`, from run 0. It exits with an error if the mean NEES leaves
//! its bounds after settling, if the NIS leaves its bounds on too many steps, if a run does not
//! converge, or if the `f32` estimate strays from the `f64` one.

use std::error::Error;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use estimate::FilterError;
use estimate::model::GaussianProcess;
use estimate_battery::{Cell, Estimate, Sample, Sensors, SocEstimator, process};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds};
use nalgebra::{Matrix2, Vector1, Vector2};

/// The true initial state of charge.
const TRUE_INITIAL_SOC: f64 = 0.9;
/// The filter's initial guess, and its standard deviation.
const GUESS: (f64, f64) = (0.6, 0.3);
/// The current sensor's bias, in amperes: uncompensated, so it is model error to the filter.
const CURRENT_BIAS: f64 = 0.020;
/// The pulse phase: this many blocks of this many seconds, then the drive cycle.
const PULSE_BLOCKS: (u32, f64) = (4, 600.0);
/// A run has converged once its SoC error stays within this.
const CONVERGED_WITHIN: f64 = 0.01;
/// The EKF is overconfident while it converges from the guess; NEES, NIS and the error are judged
/// from this time on, in seconds.
const SETTLED_AFTER: f64 = 30.0;
/// The fraction of settled steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// The largest allowed difference between the `f32` and the `f64` SoC estimates.
const PRECISION_TOLERANCE: f64 = 1e-3;
/// The state dimension, $(\text{SoC}, V_1)$.
const STATE_DIMENSION: u32 = 2;

// --8<-- [start:profile]
/// The true current at `time`, in amperes, positive on discharge.
///
/// First an HPPC-style pulse phase: in each 600 s block, a 10 s 1C discharge pulse, 40 s of rest, a
/// 10 s 0.75C charge pulse, 40 s of rest, 6 minutes at 1C (10% of the charge), then rest. Then a
/// drive cycle: three sinusoids on a 0.7 A mean, peaking at 4.5 A and regenerating at up to 3.1 A.
fn true_current(time: f64) -> f64 {
    let (blocks, block) = PULSE_BLOCKS;
    if time < f64::from(blocks) * block {
        match time % block {
            t if t < 10.0 => 3.0,
            t if t < 50.0 => 0.0,
            t if t < 60.0 => -2.25,
            t if t < 100.0 => 0.0,
            t if t < 460.0 => 3.0,
            _ => 0.0,
        }
    } else {
        let t = time - f64::from(blocks) * block;
        0.7 + 2.0 * (2.0 * PI * t / 120.0).sin()
            + 1.2 * (2.0 * PI * t / 37.0 + 1.0).sin()
            + 0.6 * (2.0 * PI * t / 11.0 + 2.0).sin()
    }
}
// --8<-- [end:profile]

/// The columns of each run's CSV.
const CSV_COLUMNS: [&str; 15] = [
    "time",
    "true_current",
    "current",
    "voltage",
    "true_soc",
    "true_v1",
    "soc",
    "v1",
    "soc_sd",
    "v1_sd",
    "nis",
    "soc_f32",
    "soc_unallowed",
    "counted_from_guess",
    "counted_from_truth",
];

/// One sample of run 0: what the figures and the recording need.
#[derive(Clone, Copy, Debug)]
struct Row {
    /// Time, in seconds.
    time: f64,
    /// The truth, $(\text{SoC}, V_1)$.
    truth: Vector2<f64>,
    /// The measured current and voltage.
    measured: (f64, f64),
    /// The `f64` estimate.
    estimate: Estimate<f64>,
    /// Coulomb counting from the guess and from the true initial SoC.
    counted: (f64, f64),
}

/// One estimator's scores, accumulated over the runs.
#[derive(Debug)]
struct Scores {
    /// NEES, NIS and runtime.
    metrics: MonteCarlo,
    /// The SoC error after settling: sum of squares, count and largest magnitude.
    settled: (f64, f64, f64),
}

impl Scores {
    /// No runs yet.
    fn new(options: &Options) -> Self {
        Self {
            metrics: MonteCarlo::new(options.runs, options.steps),
            settled: (0.0, 0.0, 0.0),
        }
    }

    /// Scores one estimate against the truth.
    fn record(
        &mut self,
        index: usize,
        time: f64,
        estimate: &Estimate<f64>,
        truth: &Vector2<f64>,
    ) -> Result<(), FilterError> {
        let mean = Vector2::new(estimate.soc, estimate.polarization);
        self.metrics
            .record_estimate(index, &mean, &estimate.covariance, truth)?;
        self.metrics.record_nis(index, estimate.nis, 1);
        if time >= SETTLED_AFTER {
            let error = estimate.soc - truth.x;
            self.settled = (
                self.settled.0 + error * error,
                self.settled.1 + 1.0,
                self.settled.2.max(error.abs()),
            );
        }
        Ok(())
    }

    /// The SoC RMSE after settling.
    fn rmse(&self) -> f64 {
        (self.settled.0 / self.settled.1).sqrt()
    }
}

/// An `f32` estimate, widened to `f64` for scoring.
fn widen(estimate: &Estimate<f32>) -> Estimate<f64> {
    Estimate {
        soc: f64::from(estimate.soc),
        polarization: f64::from(estimate.polarization),
        covariance: estimate.covariance.map(f64::from),
        nis: f64::from(estimate.nis),
    }
}

/// Everything accumulated over the runs.
#[derive(Debug)]
struct Experiment {
    /// The cell.
    cell: Cell<f64>,
    /// The sensors.
    sensors: Sensors<f64>,
    /// Samples per run.
    steps: u32,
    /// The noise.
    simulator: Simulator,
    /// The `f64` estimator, its `f32` twin, and the `f64` estimator with no allowance for the
    /// bias in $Q_0$.
    scores: (Scores, Scores, Scores),
    /// Each run's convergence time, in seconds.
    convergence: Vec<f64>,
    /// The largest $\lvert \text{SoC}_{32} - \text{SoC}_{64} \rvert$, over all steps and after settling.
    precision: (f64, f64),
    /// Coulomb counting from the true initial SoC: the largest final error over the runs.
    counting_drift: f64,
    /// Run 0, sample by sample.
    run_zero: Vec<Row>,
}

impl Experiment {
    /// Simulates one run and runs every estimator on it.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let (cell, sensors) = (&self.cell, &self.sensors);
        let truth_process = process(cell, sensors)?;
        // --8<-- [start:estimators]
        let mut estimator = SocEstimator::<f64>::new(cell.clone(), sensors, GUESS.0, GUESS.1)?;
        let mut single = SocEstimator::<f32>::new(
            Cell::nmc_3ah()?,
            &Sensors::nominal(),
            nalgebra::convert(GUESS.0),
            nalgebra::convert(GUESS.1),
        )?;
        let unallowed_sensors = Sensors {
            model_error: Matrix2::zeros(),
            ..*sensors
        };
        let mut unallowed = SocEstimator::<f64>::new(cell.clone(), &unallowed_sensors, GUESS.0, GUESS.1)?;
        // --8<-- [end:estimators]
        let mut truth = Vector2::new(TRUE_INITIAL_SOC, 0.0);
        let mut counted = (GUESS.0, TRUE_INITIAL_SOC);
        let mut last_unconverged = None;
        let mut csv = Csv::create("battery", &format!("run_{run:03}.csv"), &CSV_COLUMNS)?;
        for step in 0..self.steps {
            let index = usize::try_from(step)?;
            let time = f64::from(step) * sensors.time_step;
            let current = true_current(time);
            // --8<-- [start:sensors]
            let measured_current =
                current + CURRENT_BIAS + sensors.current_deviation * self.simulator.standard_normal();
            let voltage = cell.ocv.voltage(truth.x) - truth.y - cell.series_resistance * current
                + sensors.voltage_deviation * self.simulator.standard_normal();
            // --8<-- [end:sensors]
            // --8<-- [start:step]
            let estimate = self
                .scores
                .0
                .metrics
                .time(|| estimator.step(measured_current, voltage))?;
            let single_estimate = self
                .scores
                .1
                .metrics
                .time(|| single.step(nalgebra::convert(measured_current), nalgebra::convert(voltage)))?;
            let single_estimate = widen(&single_estimate);
            // --8<-- [end:step]
            let unallowed_estimate = unallowed.step(measured_current, voltage)?;
            self.scores.0.record(index, time, &estimate, &truth)?;
            self.scores.1.record(index, time, &single_estimate, &truth)?;
            self.scores.2.record(index, time, &unallowed_estimate, &truth)?;

            if (estimate.soc - truth.x).abs() > CONVERGED_WITHIN {
                last_unconverged = Some(time);
            }
            let difference = (single_estimate.soc - estimate.soc).abs();
            self.precision.0 = self.precision.0.max(difference);
            if time >= SETTLED_AFTER {
                self.precision.1 = self.precision.1.max(difference);
            }
            csv.row(&[
                time,
                current,
                measured_current,
                voltage,
                truth.x,
                truth.y,
                estimate.soc,
                estimate.polarization,
                estimate.soc_deviation(),
                estimate.covariance.m22.sqrt(),
                estimate.nis,
                single_estimate.soc,
                unallowed_estimate.soc,
                counted.0,
                counted.1,
            ])?;
            if run == 0 {
                self.run_zero.push(Row {
                    time,
                    truth,
                    measured: (measured_current, voltage),
                    estimate,
                    counted,
                });
            }

            // --8<-- [start:counting]
            // Coulomb counting integrates the measured current, bias and all.
            let drain = sensors.time_step * measured_current / cell.capacity;
            counted = (counted.0 - drain, counted.1 - drain);
            // --8<-- [end:counting]
            truth = truth_process.transition(&truth, &Vector1::new(current));
        }
        csv.finish()?;
        self.convergence
            .push(last_unconverged.map_or(0.0, |time| time + sensors.time_step));
        self.counting_drift = self.counting_drift.max((counted.1 - truth.x).abs());
        Ok(())
    }
}

// --8<-- [start:main]
fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 26,
        runs: 100,
        steps: 7200,
        figure: false,
    })?;
    let mut experiment = Experiment {
        cell: Cell::nmc_3ah()?,
        sensors: Sensors::nominal(),
        steps: options.steps,
        simulator: Simulator::new(options.seed),
        scores: (Scores::new(&options), Scores::new(&options), Scores::new(&options)),
        convergence: Vec::new(),
        precision: (0.0, 0.0),
        counting_drift: 0.0,
        run_zero: Vec::new(),
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }
    // --8<-- [end:main]
    report(&experiment, options.runs);
    if options.figure {
        for path in figures(&experiment, options.runs)? {
            println!("figure: {}", path.display());
        }
        println!("recording: {}", record(&experiment.run_zero)?.display());
    }
    check(&experiment, options.runs)
}

/// Prints the harness summary, then the settled statistics.
fn report(experiment: &Experiment, runs: u32) {
    println!("{}", Summary::HEADER);
    let (double, single, unallowed) = &experiment.scores;
    let estimators = [("EKF f64", double), ("EKF f32", single), ("  no bias in Q0", unallowed)];
    for (name, scores) in estimators {
        println!("{}", scores.metrics.summary(name));
    }
    println!("after {SETTLED_AFTER} s:");
    for (name, scores) in estimators {
        let (nees, nees_inside) = settled(&scores.metrics.nees_per_step(), runs, STATE_DIMENSION);
        let (nis, nis_inside) = settled(&scores.metrics.nis_per_step(), runs, 1);
        println!(
            "  {name:<16} NEES {nees:6.3} ({:4.1}% in), NIS {nis:.3} ({:.1}% in), SoC RMSE {:.3}%, largest {:.3}%",
            100.0 * nees_inside,
            100.0 * nis_inside,
            100.0 * scores.rmse(),
            100.0 * scores.settled.2,
        );
    }
    let mut convergence = experiment.convergence.clone();
    convergence.sort_by(f64::total_cmp);
    let median = convergence.get(convergence.len() / 2).copied().unwrap_or(f64::NAN);
    let slowest = convergence.last().copied().unwrap_or(f64::NAN);
    println!(
        "within {:.0}% of the true SoC for good after {median:.0} s (median over runs), {slowest:.0} s at worst; \
         coulomb counting from the true SoC drifts {:.3}% at most",
        100.0 * CONVERGED_WITHIN,
        100.0 * experiment.counting_drift,
    );
    println!(
        "f32 and f64 SoC estimates differ by at most {:.2e} ({:.2e} after {SETTLED_AFTER} s)",
        experiment.precision.0, experiment.precision.1,
    );
}

/// A statistic after the filter settled: the mean of its run averages from `SETTLED_AFTER` on, and
/// the fraction of those steps inside its 95% bounds for `runs` runs and `dof` degrees of freedom.
fn settled(per_step: &[f64], runs: u32, dof: u32) -> (f64, f64) {
    let (lower, upper) = chi_squared_bounds(runs, dof);
    let averages: Vec<f64> = per_step
        .iter()
        .zip(0_u32..)
        .filter(|&(average, step)| f64::from(step) >= SETTLED_AFTER && !average.is_nan())
        .map(|(&average, _)| average)
        .collect();
    let count = f64::from(u32::try_from(averages.len()).unwrap_or(u32::MAX));
    let inside = averages
        .iter()
        .filter(|average| (lower..=upper).contains(*average))
        .count();
    let inside = f64::from(u32::try_from(inside).unwrap_or(u32::MAX));
    (averages.iter().sum::<f64>() / count, inside / count)
}

/// The figures: run 0's SoC against the truth and coulomb counting, its SoC error with the
/// $\pm 3\sigma$ envelope, and the run-averaged NEES against its 95% bounds.
fn figures(experiment: &Experiment, runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let run_zero = &experiment.run_zero;
    let minutes = |row: &Row| row.time / 60.0;
    let soc = Figure::new("time (min)", "state of charge (%)")
        .line(
            "truth",
            Color::Black,
            run_zero.iter().map(|row| (minutes(row), 100.0 * row.truth.x)),
        )
        .line(
            "coulomb counting from the guess",
            Color::Orange,
            run_zero.iter().map(|row| (minutes(row), 100.0 * row.counted.0)),
        )
        .line(
            "EKF",
            Color::Blue,
            run_zero.iter().map(|row| (minutes(row), 100.0 * row.estimate.soc)),
        )
        .save("battery_soc")?;
    let settled_rows = || run_zero.iter().filter(|row| row.time >= SETTLED_AFTER);
    let error = Figure::new("time (min)", "SoC error (%)")
        .band(
            "EKF ±3σ",
            Color::Grey,
            settled_rows().map(|row| {
                let bound = 300.0 * row.estimate.soc_deviation();
                (minutes(row), -bound, bound)
            }),
        )
        .line(
            "coulomb counting from the true SoC",
            Color::Orange,
            settled_rows().map(|row| (minutes(row), 100.0 * (row.counted.1 - row.truth.x))),
        )
        .line(
            "EKF",
            Color::Blue,
            settled_rows().map(|row| (minutes(row), 100.0 * (row.estimate.soc - row.truth.x))),
        )
        .save("battery_error")?;
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    let nees = experiment.scores.0.metrics.nees_per_step();
    let unallowed_nees = experiment.scores.2.metrics.nees_per_step();
    let nees = Figure::new("time (min)", "log₁₀ NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            run_zero.iter().map(|row| (minutes(row), lower.log10(), upper.log10())),
        )
        .line(
            "EKF, no bias in Q0",
            Color::Orange,
            run_zero
                .iter()
                .map(minutes)
                .zip(unallowed_nees.into_iter().map(f64::log10)),
        )
        .line(
            "EKF",
            Color::Blue,
            run_zero.iter().map(minutes).zip(nees.into_iter().map(f64::log10)),
        )
        .save("battery_nees")?;
    Ok(vec![soc, error, nees])
}

/// Writes run 0's measurements and true SoC as the firmware's input, in `f32`.
fn record(run_zero: &[Row]) -> Result<PathBuf, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../estimate-battery/data/drive.bin");
    let bytes: Vec<u8> = run_zero
        .iter()
        .flat_map(|row| {
            Sample {
                current: nalgebra::convert(row.measured.0),
                voltage: nalgebra::convert(row.measured.1),
                true_soc: nalgebra::convert(row.truth.x),
            }
            .to_le_bytes()
        })
        .collect();
    fs::write(&path, bytes)?;
    Ok(path)
}

/// Fails if the filter is inconsistent after settling, a run never converges, or single precision
/// costs more than `PRECISION_TOLERANCE`.
fn check(experiment: &Experiment, runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    for (name, metrics) in [
        ("f64", &experiment.scores.0.metrics),
        ("f32", &experiment.scores.1.metrics),
    ] {
        let (nees, _) = settled(&metrics.nees_per_step(), runs, STATE_DIMENSION);
        if !(lower..=upper).contains(&nees) {
            return Err(format!(
                "EKF {name} mean NEES after {SETTLED_AFTER} s {nees:.3} outside [{lower:.3}, {upper:.3}]"
            )
            .into());
        }
        let (_, nis_inside) = settled(&metrics.nis_per_step(), runs, 1);
        if nis_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "EKF {name} NIS after {SETTLED_AFTER} s inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * nis_inside,
                100.0 * MINIMUM_FRACTION_INSIDE,
            )
            .into());
        }
    }
    let duration = experiment.run_zero.last().map_or(0.0, |row| row.time);
    if let Some(slowest) = experiment.convergence.iter().copied().reduce(f64::max)
        && slowest > duration.min(SETTLED_AFTER)
    {
        return Err(format!("a run took {slowest:.0} s to converge, longer than {SETTLED_AFTER} s").into());
    }
    if experiment.precision.0 > PRECISION_TOLERANCE {
        return Err(format!(
            "f32 and f64 SoC estimates differ by {:.2e}, more than {PRECISION_TOLERANCE:.0e}",
            experiment.precision.0
        )
        .into());
    }
    Ok(())
}
