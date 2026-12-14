//! Battery state of charge in the flat part of the OCV curve: the UKF beside the EKF.
//!
//! The v0.1 cell (`cargo run -p estimate-examples --example battery`) runs a charge-sustaining
//! hybrid cycle that keeps its state of charge between 32% and 48%, where the OCV curve is
//! flattest and the voltage says least about SoC. Two estimators track it from the same wrong
//! guess with the same `estimate-battery` process and measurement `impl`s; only the filter type
//! changes. `SocEstimator<f64, Ekf<_>>` linearizes the OCV curve at its estimate, and
//! `SocEstimator<f64, Ukf<_>>` pushes sigma points through it. A third, the UKF in `f32`, measures
//! what single precision costs. The truth has no current bias and the filters no $Q_0$, so the
//! linearization is the only approximation. See `docs/examples/battery.md`.
//!
//! Run it with `cargo run -p estimate-examples --example battery_ukf`. It prints the harness
//! summary, then the NEES while the filters converge and after, the convergence time, the error
//! after settling and the `f32`–`f64` difference. It writes one CSV per run under
//! `target/examples/battery_ukf/`, and `--figure` redraws `docs/examples/figures/battery_ukf_*.svg`.
//! It exits with an error if the UKF's mean NEES over the whole run, or the EKF's after three
//! minutes, leaves its bounds, if the NIS leaves its bounds on too many steps, if a run does not
//! converge, or if the `f32` UKF strays from the `f64` one.

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::gaussian::{Ekf, Ukf};
use estimate::model::GaussianProcess;
use estimate_battery::{Cell, Estimate, Sensors, SocEstimator, process};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds};
use nalgebra::{Matrix2, Vector1, Vector2};

/// The true initial state of charge, at rest in the flat part of the OCV curve.
const TRUE_INITIAL_SOC: f64 = 0.40;
/// The filters' initial guess and its standard deviation, as in the v0.1 example.
const GUESS: (f64, f64) = (0.6, 0.3);
/// The hybrid cycle's slow swing: its SoC amplitude and its period, in seconds.
const SOC_SWING: (f64, f64) = (0.08, 2400.0);
/// The flattest part of the OCV curve, where the whole run stays.
const FLAT_REGION: (f64, f64) = (0.3, 0.5);
/// A run has converged once its SoC error stays within this.
const CONVERGED_WITHIN: f64 = 0.01;
/// The EKF is overconfident while it converges from the guess; its NEES and NIS, and both
/// filters' errors, are judged from this time on, in seconds.
const SETTLED_AFTER: f64 = 60.0;
/// The EKF's run-averaged NEES stays above its bounds for about two and a half minutes after the
/// wrong guess. Its consistency is judged from this time on, in seconds, in runs that last as long.
const EKF_CONSISTENT_AFTER: f64 = 180.0;
/// The fraction of settled steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// The largest allowed difference between the `f32` and the `f64` UKF's SoC estimates.
const PRECISION_TOLERANCE: f64 = 1e-3;
/// The state dimension, $(\text{SoC}, V_1)$.
const STATE_DIMENSION: u32 = 2;
/// The figures that span the run plot one sample in this many.
const FIGURE_EVERY: usize = 10;

// --8<-- [start:profile]
/// The true current at `time`, in amperes, positive on discharge: a charge-sustaining hybrid
/// cycle for a cell of `capacity` ampere-seconds.
///
/// A slow swing of 8% SoC either way about the starting 40%, with a 40-minute period, is the pack
/// buffering the engine's energy. On top of it ride the v0.1 drive cycle's three sinusoids, at
/// zero mean. The current peaks at about 6 A (2C) each way.
fn true_current(capacity: f64, time: f64) -> f64 {
    let (amplitude, period) = SOC_SWING;
    let swing = 2.0 * PI / period;
    -amplitude * capacity * swing * (swing * time).cos()
        + 2.0 * (2.0 * PI * time / 120.0).sin()
        + 1.2 * (2.0 * PI * time / 37.0 + 1.0).sin()
        + 0.6 * (2.0 * PI * time / 11.0 + 2.0).sin()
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
    "ekf_soc",
    "ekf_v1",
    "ekf_soc_sd",
    "ekf_nis",
    "ukf_soc",
    "ukf_v1",
    "ukf_soc_sd",
    "ukf_nis",
    "ukf_f32_soc",
];

/// One sample of run 0, for the figures.
#[derive(Clone, Copy, Debug)]
struct Row {
    /// Time, in seconds.
    time: f64,
    /// The true SoC.
    truth: f64,
    /// The EKF's estimate.
    extended: Estimate<f64>,
    /// The UKF's estimate.
    unscented: Estimate<f64>,
}

/// One estimator's scores, accumulated over the runs.
#[derive(Debug)]
struct Scores {
    /// NEES, NIS and runtime.
    metrics: MonteCarlo,
    /// The SoC error after settling: sum of squares, count and largest magnitude.
    settled: (f64, f64, f64),
    /// Each run's convergence time, in seconds.
    convergence: Vec<f64>,
}

impl Scores {
    /// No runs yet.
    fn new(options: &Options) -> Self {
        Self {
            metrics: MonteCarlo::new(options.runs, options.steps),
            settled: (0.0, 0.0, 0.0),
            convergence: Vec::new(),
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

    /// The median and the slowest convergence time over the runs.
    fn convergence(&self) -> (f64, f64) {
        let mut times = self.convergence.clone();
        times.sort_by(f64::total_cmp);
        let median = times.get(times.len() / 2).copied().unwrap_or(f64::NAN);
        (median, times.last().copied().unwrap_or(f64::NAN))
    }
}

/// When a run's SoC error last exceeded [`CONVERGED_WITHIN`], one per estimator.
#[derive(Clone, Copy, Debug, Default)]
struct Unconverged(Option<f64>);

impl Unconverged {
    /// Notes the error at `time`.
    fn note(&mut self, time: f64, estimate: &Estimate<f64>, truth: f64) {
        if (estimate.soc - truth).abs() > CONVERGED_WITHIN {
            self.0 = Some(time);
        }
    }

    /// The convergence time: the sample after the last one outside [`CONVERGED_WITHIN`].
    fn time(self, time_step: f64) -> f64 {
        self.0.map_or(0.0, |time| time + time_step)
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
    /// The sensors: v0.1's, with no $Q_0$.
    sensors: Sensors<f64>,
    /// Samples per run.
    steps: u32,
    /// The noise.
    simulator: Simulator,
    /// The EKF, the UKF and the UKF in `f32`.
    scores: (Scores, Scores, Scores),
    /// The largest $\lvert \text{SoC}_{32} - \text{SoC}_{64} \rvert$ of the UKF.
    precision: f64,
    /// The lowest and highest true SoC over every run.
    soc_range: (f64, f64),
    /// Run 0, sample by sample.
    run_zero: Vec<Row>,
}

impl Experiment {
    /// Simulates one run and runs every estimator on it.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let (cell, sensors) = (&self.cell, &self.sensors);
        let truth_process = process(cell, sensors)?;
        // --8<-- [start:estimators]
        let mut extended = SocEstimator::<f64, Ekf<_>>::new(cell.clone(), sensors, GUESS.0, GUESS.1)?;
        let mut unscented = SocEstimator::<f64, Ukf<_>>::new(cell.clone(), sensors, GUESS.0, GUESS.1)?;
        let single_sensors = Sensors {
            model_error: Matrix2::zeros(),
            ..Sensors::nominal()
        };
        let mut single = SocEstimator::<f32, Ukf<_>>::new(
            Cell::nmc_3ah()?,
            &single_sensors,
            nalgebra::convert(GUESS.0),
            nalgebra::convert(GUESS.1),
        )?;
        // --8<-- [end:estimators]
        let mut truth = Vector2::new(TRUE_INITIAL_SOC, 0.0);
        let mut unconverged = (Unconverged::default(), Unconverged::default(), Unconverged::default());
        let mut csv = Csv::create("battery_ukf", &format!("run_{run:03}.csv"), &CSV_COLUMNS)?;
        for step in 0..self.steps {
            let index = usize::try_from(step)?;
            let time = f64::from(step) * sensors.time_step;
            let current = true_current(cell.capacity, time);
            let measured_current = current + sensors.current_deviation * self.simulator.standard_normal();
            let voltage = cell.ocv.voltage(truth.x) - truth.y - cell.series_resistance * current
                + sensors.voltage_deviation * self.simulator.standard_normal();
            // --8<-- [start:step]
            let extended_estimate = self
                .scores
                .0
                .metrics
                .time(|| extended.step(measured_current, voltage))?;
            let unscented_estimate = self
                .scores
                .1
                .metrics
                .time(|| unscented.step(measured_current, voltage))?;
            // --8<-- [end:step]
            let single_estimate = self
                .scores
                .2
                .metrics
                .time(|| single.step(nalgebra::convert(measured_current), nalgebra::convert(voltage)))?;
            let single_estimate = widen(&single_estimate);
            self.scores.0.record(index, time, &extended_estimate, &truth)?;
            self.scores.1.record(index, time, &unscented_estimate, &truth)?;
            self.scores.2.record(index, time, &single_estimate, &truth)?;
            unconverged.0.note(time, &extended_estimate, truth.x);
            unconverged.1.note(time, &unscented_estimate, truth.x);
            unconverged.2.note(time, &single_estimate, truth.x);
            self.precision = self.precision.max((single_estimate.soc - unscented_estimate.soc).abs());
            self.soc_range = (self.soc_range.0.min(truth.x), self.soc_range.1.max(truth.x));
            csv.row(&[
                time,
                current,
                measured_current,
                voltage,
                truth.x,
                truth.y,
                extended_estimate.soc,
                extended_estimate.polarization,
                extended_estimate.soc_deviation(),
                extended_estimate.nis,
                unscented_estimate.soc,
                unscented_estimate.polarization,
                unscented_estimate.soc_deviation(),
                unscented_estimate.nis,
                single_estimate.soc,
            ])?;
            if run == 0 {
                self.run_zero.push(Row {
                    time,
                    truth: truth.x,
                    extended: extended_estimate,
                    unscented: unscented_estimate,
                });
            }
            truth = truth_process.transition(&truth, &Vector1::new(current));
        }
        csv.finish()?;
        self.scores.0.convergence.push(unconverged.0.time(sensors.time_step));
        self.scores.1.convergence.push(unconverged.1.time(sensors.time_step));
        self.scores.2.convergence.push(unconverged.2.time(sensors.time_step));
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 34,
        runs: 100,
        steps: 7200,
        figure: false,
    })?;
    // --8<-- [start:sensors]
    // No current bias in the truth, so no Q0 in the filters: the linearization is the only
    // approximation left.
    let sensors = Sensors {
        model_error: Matrix2::zeros(),
        ..Sensors::nominal()
    };
    // --8<-- [end:sensors]
    let mut experiment = Experiment {
        cell: Cell::nmc_3ah()?,
        sensors,
        steps: options.steps,
        simulator: Simulator::new(options.seed),
        scores: (Scores::new(&options), Scores::new(&options), Scores::new(&options)),
        precision: 0.0,
        soc_range: (f64::INFINITY, f64::NEG_INFINITY),
        run_zero: Vec::new(),
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }
    report(&experiment, options.runs);
    if options.figure {
        for path in figures(&experiment, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, options.runs)
}

/// Which steps a statistic is averaged over.
#[derive(Clone, Copy, Debug)]
enum Window {
    /// Before [`SETTLED_AFTER`], while the filters converge.
    Converging,
    /// From [`SETTLED_AFTER`] on.
    Settled,
    /// From [`EKF_CONSISTENT_AFTER`] on.
    Consistent,
    /// Every step.
    Whole,
}

impl Window {
    /// Whether the step at `time` is in the window.
    fn contains(self, time: f64) -> bool {
        match self {
            Self::Converging => time < SETTLED_AFTER,
            Self::Settled => time >= SETTLED_AFTER,
            Self::Consistent => time >= EKF_CONSISTENT_AFTER,
            Self::Whole => true,
        }
    }
}

/// A statistic over a window of steps: the mean of its run averages there, and the fraction of
/// those steps inside its 95% bounds for `runs` runs and `dof` degrees of freedom.
fn windowed(per_step: &[f64], window: Window, runs: u32, dof: u32) -> (f64, f64) {
    let (lower, upper) = chi_squared_bounds(runs, dof);
    let averages: Vec<f64> = per_step
        .iter()
        .zip(0_u32..)
        .filter(|&(average, step)| window.contains(f64::from(step)) && !average.is_nan())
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

/// Prints the harness summary, then NEES, NIS and error by window, and convergence.
fn report(experiment: &Experiment, runs: u32) {
    println!("{}", Summary::HEADER);
    let (extended, unscented, single) = &experiment.scores;
    let estimators = [("EKF", extended), ("UKF", unscented), ("UKF f32", single)];
    for (name, scores) in estimators {
        println!("{}", scores.metrics.summary(name));
    }
    println!(
        "true SoC between {:.1}% and {:.1}%; the flat region is {:.0}% to {:.0}%",
        100.0 * experiment.soc_range.0,
        100.0 * experiment.soc_range.1,
        100.0 * FLAT_REGION.0,
        100.0 * FLAT_REGION.1,
    );
    println!("first {SETTLED_AFTER} s:");
    for (name, scores) in estimators {
        let (nees, nees_inside) = windowed(
            &scores.metrics.nees_per_step(),
            Window::Converging,
            runs,
            STATE_DIMENSION,
        );
        println!("  {name:<8} NEES {nees:8.3} ({:5.1}% in)", 100.0 * nees_inside);
    }
    println!("after {SETTLED_AFTER} s:");
    for (name, scores) in estimators {
        let (nees, nees_inside) = windowed(&scores.metrics.nees_per_step(), Window::Settled, runs, STATE_DIMENSION);
        let (nis, nis_inside) = windowed(&scores.metrics.nis_per_step(), Window::Settled, runs, 1);
        println!(
            "  {name:<8} NEES {nees:8.3} ({:5.1}% in), NIS {nis:.3} ({:.1}% in), SoC RMSE {:.3}%, largest {:.3}%",
            100.0 * nees_inside,
            100.0 * nis_inside,
            100.0 * scores.rmse(),
            100.0 * scores.settled.2,
        );
    }
    let (nees, nees_inside) = windowed(
        &extended.metrics.nees_per_step(),
        Window::Consistent,
        runs,
        STATE_DIMENSION,
    );
    if nees.is_nan() {
        println!("EKF after {EKF_CONSISTENT_AFTER} s: none, the run is shorter");
    } else {
        println!(
            "EKF after {EKF_CONSISTENT_AFTER} s: NEES {nees:.3} ({:.1}% in)",
            100.0 * nees_inside
        );
    }
    println!(
        "within {:.0}% of the true SoC for good after:",
        100.0 * CONVERGED_WITHIN
    );
    for (name, scores) in estimators {
        let (median, slowest) = scores.convergence();
        println!("  {name:<8} {median:.0} s (median over runs), {slowest:.0} s at worst");
    }
    println!(
        "f32 and f64 UKF SoC estimates differ by at most {:.2e}",
        experiment.precision
    );
}

/// The figures: run 0's SoC, its first minutes' SoC error with each filter's $\pm 3\sigma$
/// envelope, the settled error over the run, and the run-averaged NEES against its bounds.
fn figures(experiment: &Experiment, runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (soc, convergence) = run_figures(&experiment.run_zero)?;
    let (error, nees) = consistency_figures(experiment, runs)?;
    Ok(vec![soc, convergence, error, nees])
}

/// Run 0's time in minutes.
fn minutes(row: &Row) -> f64 {
    row.time / 60.0
}

/// Run 0's SoC over the run, and its SoC error with $\pm 3\sigma$ while the filters converge,
/// from the second sample on.
fn run_figures(run_zero: &[Row]) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let soc = Figure::new("time (min)", "state of charge (%)")
        .line(
            "truth",
            Color::Black,
            run_zero
                .iter()
                .step_by(FIGURE_EVERY)
                .map(|row| (minutes(row), 100.0 * row.truth)),
        )
        .line(
            "EKF",
            Color::Orange,
            run_zero
                .iter()
                .step_by(FIGURE_EVERY)
                .map(|row| (minutes(row), 100.0 * row.extended.soc)),
        )
        .line(
            "UKF",
            Color::Blue,
            run_zero
                .iter()
                .step_by(FIGURE_EVERY)
                .map(|row| (minutes(row), 100.0 * row.unscented.soc)),
        )
        .legend(Corner::UpperRight)
        .save("battery_ukf_soc")?;
    // From the second sample: after the first update the UKF's ±3σ spans ±31%, which would
    // flatten everything after it.
    let early = || {
        run_zero
            .iter()
            .filter(|row| row.time >= 1.0 && row.time <= 2.0 * SETTLED_AFTER)
    };
    let envelope = |estimate: &Estimate<f64>, truth: f64| {
        let (error, bound) = (100.0 * (estimate.soc - truth), 300.0 * estimate.soc_deviation());
        (error - bound, error + bound)
    };
    let convergence = Figure::new("time (s)", "SoC error (%)")
        .band(
            "EKF ±3σ",
            Color::Orange,
            early().map(|row| {
                let (lower, upper) = envelope(&row.extended, row.truth);
                (row.time, lower, upper)
            }),
        )
        .band(
            "UKF ±3σ",
            Color::Blue,
            early().map(|row| {
                let (lower, upper) = envelope(&row.unscented, row.truth);
                (row.time, lower, upper)
            }),
        )
        .line("zero", Color::Black, early().map(|row| (row.time, 0.0)))
        .line(
            "EKF",
            Color::Orange,
            early().map(|row| (row.time, 100.0 * (row.extended.soc - row.truth))),
        )
        .line(
            "UKF",
            Color::Blue,
            early().map(|row| (row.time, 100.0 * (row.unscented.soc - row.truth))),
        )
        .legend(Corner::UpperRight)
        .save("battery_ukf_convergence")?;
    Ok((soc, convergence))
}

/// Run 0's settled SoC error with $\pm 3\sigma$, and the run-averaged NEES against its bounds.
fn consistency_figures(experiment: &Experiment, runs: u32) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let run_zero = &experiment.run_zero;
    let settled = || {
        run_zero
            .iter()
            .step_by(FIGURE_EVERY)
            .filter(|row| row.time >= SETTLED_AFTER)
    };
    let error = Figure::new("time (min)", "SoC error (%)")
        .band(
            "EKF ±3σ",
            Color::Orange,
            settled().map(|row| {
                let bound = 300.0 * row.extended.soc_deviation();
                (minutes(row), -bound, bound)
            }),
        )
        .band(
            "UKF ±3σ",
            Color::Blue,
            settled().map(|row| {
                let bound = 300.0 * row.unscented.soc_deviation();
                (minutes(row), -bound, bound)
            }),
        )
        .line(
            "EKF",
            Color::Orange,
            settled().map(|row| (minutes(row), 100.0 * (row.extended.soc - row.truth))),
        )
        .line(
            "UKF",
            Color::Blue,
            settled().map(|row| (minutes(row), 100.0 * (row.unscented.soc - row.truth))),
        )
        .legend(Corner::UpperRight)
        .save("battery_ukf_error")?;
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    let first_minutes = || run_zero.iter().filter(|row| row.time <= 10.0 * SETTLED_AFTER);
    let log_nees = |scores: &Scores| -> Vec<(f64, f64)> {
        first_minutes()
            .map(|row| row.time)
            .zip(scores.metrics.nees_per_step().into_iter().map(f64::log10))
            .collect()
    };
    let nees = Figure::new("time (s)", "log₁₀ NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            first_minutes().map(|row| (row.time, lower.log10(), upper.log10())),
        )
        .line("EKF", Color::Orange, log_nees(&experiment.scores.0))
        .line("UKF", Color::Blue, log_nees(&experiment.scores.1))
        .legend(Corner::UpperRight)
        .save("battery_ukf_nees")?;
    Ok((error, nees))
}

/// Fails if the UKF is inconsistent over the run, the EKF once it has converged, the NIS of either
/// after settling, a run never converges, or single precision costs more than
/// `PRECISION_TOLERANCE`.
fn check(experiment: &Experiment, runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    let (extended, unscented, single) = &experiment.scores;
    let judged = [
        ("UKF", unscented, Window::Whole),
        ("UKF f32", single, Window::Whole),
        ("EKF", extended, Window::Consistent),
    ];
    let duration = experiment.run_zero.last().map_or(0.0, |row| row.time);
    for (name, scores, window) in judged {
        let (nees, _) = windowed(&scores.metrics.nees_per_step(), window, runs, STATE_DIMENSION);
        let long_enough = !matches!(window, Window::Consistent) || duration >= EKF_CONSISTENT_AFTER;
        if long_enough && !(lower..=upper).contains(&nees) {
            return Err(format!("{name} mean NEES ({window:?}) {nees:.3} outside [{lower:.3}, {upper:.3}]").into());
        }
        let (_, nis_inside) = windowed(&scores.metrics.nis_per_step(), Window::Settled, runs, 1);
        if nis_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "{name} NIS after {SETTLED_AFTER} s inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * nis_inside,
                100.0 * MINIMUM_FRACTION_INSIDE,
            )
            .into());
        }
        let (_, slowest) = scores.convergence();
        if slowest > duration.min(SETTLED_AFTER) {
            return Err(format!("an {name} run took {slowest:.0} s to converge, longer than {SETTLED_AFTER} s").into());
        }
    }
    if experiment.precision > PRECISION_TOLERANCE {
        return Err(format!(
            "f32 and f64 UKF SoC estimates differ by {:.2e}, more than {PRECISION_TOLERANCE:.0e}",
            experiment.precision
        )
        .into());
    }
    Ok(())
}
