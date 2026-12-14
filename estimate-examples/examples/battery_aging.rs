//! Battery aging: SoC with the cell's capacity and series resistance in the state, tracked as the
//! cell wears.
//!
//! A simulated 3 Ah cell cycles between 90% and 20% state of charge for 17 hours, a dozen
//! cycles, while it loses 20% of its capacity and gains 50% in series resistance $R_0$. The
//! `estimate-battery` crate's [`AgingEstimator`] tracks $x = (\text{SoC}, V_1, R_0, c)$, with
//! $c = 1/C_{\mathrm{cap}}$ and both parameters as slow random walks, under the EKF and the UKF,
//! and the UKF again in `f32`. The v0.1 [`SocEstimator`], which trusts the datasheet's capacity
//! and $R_0$, runs beside them. Each run's cell starts off the datasheet by the spread the filter
//! assumes. See `docs/examples/battery.md`.
//!
//! Run it with `cargo run -p estimate-examples --example battery_aging`. It prints the harness
//! summary, then the SoC, $R_0$ and capacity errors after settling, and the parameter errors at the
//! end of the run. It writes one CSV per run under `target/examples/battery_aging/`, a row every
//! 10 s, and `--figure` redraws `docs/examples/figures/battery_aging_*.svg`. It exits with an
//! error if an augmented
//! filter's mean NEES leaves its bounds after settling, if its NIS leaves its bounds on too many
//! steps, if a full-length run ends with the capacity or $R_0$ off by more than a set tolerance,
//! or if the `f32` UKF strays from the `f64` one.

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::gaussian::{Ekf, Ukf};
use estimate::model::GaussianProcess;
use estimate_battery::{Aging, AgingEstimate, AgingEstimator, AgingProcess, Cell, Estimate, Sensors, SocEstimator};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds};
use nalgebra::{Vector1, Vector2, Vector4};

/// The run's length, in seconds: 17 hours, a dozen cycles. The aging below is spread over it,
/// whatever `--steps` says.
const AGING_DURATION: f64 = 17.0 * 3600.0;
/// The capacity lost over [`AGING_DURATION`], as a fraction of the cell's initial capacity.
const CAPACITY_FADE: f64 = 0.20;
/// The growth of $R_0$ over [`AGING_DURATION`], as a fraction of its initial value.
const RESISTANCE_GROWTH: f64 = 0.50;
/// The true initial state of charge.
const TRUE_INITIAL_SOC: f64 = 0.9;
/// The filters' initial SoC guess and its standard deviation, as in the v0.1 example.
const GUESS: (f64, f64) = (0.6, 0.3);
/// The current sensor's bias, in amperes, as in the v0.1 example: the filters do not model it.
const CURRENT_BIAS: f64 = 0.020;
/// The cycler discharges down to the first SoC and charges up to the second.
const SOC_LIMITS: (f64, f64) = (0.2, 0.9);
/// The discharge's mean current and the charge current, in amperes: 1C each.
const CYCLE_CURRENT: (f64, f64) = (3.0, 3.0);
/// The rest after each discharge and each charge, in seconds.
const REST: f64 = 600.0;
/// The filters converge from the SoC guess before this time, in seconds; NEES, NIS and errors are
/// judged from it on.
const SETTLED_AFTER: f64 = 60.0;
/// The fraction of settled steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// At the end of a full-length run, the largest RMS capacity error over runs, as a fraction.
const CAPACITY_TOLERANCE: f64 = 0.03;
/// At the end of a full-length run, the largest RMS $R_0$ error over runs, in ohms: a tenth of
/// the growth.
const RESISTANCE_TOLERANCE: f64 = 0.0015;
/// The largest allowed difference between the `f32` and the `f64` UKF's SoC estimates.
const PRECISION_TOLERANCE: f64 = 1e-3;
/// The augmented state dimension, $(\text{SoC}, V_1, R_0, c)$.
const STATE_DIMENSION: u32 = 4;
/// The v0.1 state dimension, $(\text{SoC}, V_1)$.
const SOC_STATE_DIMENSION: u32 = 2;
/// The figures plot one sample in this many: one a minute.
const FIGURE_EVERY: usize = 60;
/// The CSVs keep one sample in this many: one every 10 s, so 100 runs fit in about 100 MB.
const CSV_EVERY: u32 = 10;

/// What the cycler is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Discharging on the drive cycle, down to the lower SoC limit.
    Discharge,
    /// Resting after a discharge.
    RestEmpty,
    /// Charging at constant current, up to the upper SoC limit.
    Charge,
    /// Resting after a charge.
    RestFull,
}

// --8<-- [start:profile]
/// A battery cycler: discharge on the v0.1 drive cycle to 20%, rest, charge at 1C to 90%, rest,
/// and again. It switches on the true SoC, as a cycler switches on voltage limits, so the cycles
/// shorten as the capacity fades.
#[derive(Clone, Copy, Debug)]
struct Cycler {
    /// The current phase.
    phase: Phase,
    /// When it began, in seconds.
    since: f64,
    /// Discharges begun.
    cycles: u32,
}

impl Cycler {
    /// The true current at `time`, in amperes, positive on discharge.
    fn current(&self, time: f64) -> f64 {
        let t = time - self.since;
        match self.phase {
            Phase::Discharge => {
                CYCLE_CURRENT.0
                    + 2.0 * (2.0 * PI * t / 120.0).sin()
                    + 1.2 * (2.0 * PI * t / 37.0 + 1.0).sin()
                    + 0.6 * (2.0 * PI * t / 11.0 + 2.0).sin()
            }
            Phase::Charge => -CYCLE_CURRENT.1,
            Phase::RestEmpty | Phase::RestFull => 0.0,
        }
    }

    /// Moves to the next phase if the one running is done at `time`, with the true SoC `soc`.
    fn advance(&mut self, time: f64, soc: f64) {
        let rested = time - self.since >= REST;
        let next = match self.phase {
            Phase::Discharge if soc <= SOC_LIMITS.0 => Phase::RestEmpty,
            Phase::RestEmpty if rested => Phase::Charge,
            Phase::Charge if soc >= SOC_LIMITS.1 => Phase::RestFull,
            Phase::RestFull if rested => Phase::Discharge,
            phase => phase,
        };
        if next != self.phase {
            if next == Phase::Discharge {
                self.cycles = self.cycles.saturating_add(1);
            }
            self.phase = next;
            self.since = time;
        }
    }
}
// --8<-- [end:profile]

// --8<-- [start:aging]
/// The cell's true $R_0$ and $c = 1/C_{\mathrm{cap}}$ at `time`, from their initial values: the
/// capacity fades and the resistance grows linearly over [`AGING_DURATION`].
fn aged(initial: (f64, f64), time: f64) -> (f64, f64) {
    let (series_resistance, inverse_capacity) = initial;
    let worn = time / AGING_DURATION;
    (
        series_resistance * (1.0 + RESISTANCE_GROWTH * worn),
        inverse_capacity / (1.0 - CAPACITY_FADE * worn),
    )
}
// --8<-- [end:aging]

/// The columns of each run's CSV.
const CSV_COLUMNS: [&str; 16] = [
    "time",
    "true_current",
    "current",
    "voltage",
    "true_soc",
    "true_r0",
    "true_capacity",
    "soc",
    "soc_sd",
    "r0",
    "r0_sd",
    "capacity",
    "capacity_sd",
    "nis",
    "fixed_soc",
    "fixed_soc_sd",
];

/// One sample: a CSV row, and for run 0 a point of the figures.
#[derive(Clone, Copy, Debug)]
struct Row {
    /// Time, in seconds.
    time: f64,
    /// The true current, in amperes.
    current: f64,
    /// The measured current and voltage.
    measured: (f64, f64),
    /// The truth, $(\text{SoC}, V_1, R_0, c)$.
    truth: Vector4<f64>,
    /// The augmented UKF's estimate.
    augmented: AgingEstimate<f64>,
    /// The v0.1 EKF's estimate, with the datasheet's parameters.
    fixed: Estimate<f64>,
}

impl Row {
    /// The values of [`CSV_COLUMNS`].
    fn values(&self) -> [f64; 16] {
        let (augmented, fixed) = (&self.augmented, &self.fixed);
        [
            self.time,
            self.current,
            self.measured.0,
            self.measured.1,
            self.truth.x,
            self.truth.z,
            1.0 / self.truth.w,
            augmented.soc,
            augmented.soc_deviation(),
            augmented.series_resistance,
            augmented.series_resistance_deviation(),
            augmented.capacity(),
            augmented.capacity_deviation(),
            augmented.nis,
            fixed.soc,
            fixed.soc_deviation(),
        ]
    }
}

/// One augmented estimator's scores, accumulated over the runs.
#[derive(Debug)]
struct Scores {
    /// NEES, NIS and runtime.
    metrics: MonteCarlo,
    /// After settling, sums of squared errors in SoC, $R_0$ and relative capacity, and the count.
    settled: (f64, f64, f64, f64),
    /// At the end of each run, sums of squared errors in relative capacity and $R_0$, and the
    /// count.
    last: (f64, f64, f64),
    /// The last estimate of the current run and the truth there.
    latest: Option<(AgingEstimate<f64>, Vector4<f64>)>,
}

impl Scores {
    /// No runs yet.
    fn new(options: &Options) -> Self {
        Self {
            metrics: MonteCarlo::new(options.runs, options.steps),
            settled: (0.0, 0.0, 0.0, 0.0),
            last: (0.0, 0.0, 0.0),
            latest: None,
        }
    }

    /// Scores one estimate against the truth.
    fn record(
        &mut self,
        index: usize,
        time: f64,
        estimate: &AgingEstimate<f64>,
        truth: &Vector4<f64>,
    ) -> Result<(), FilterError> {
        let mean = Vector4::new(
            estimate.soc,
            estimate.polarization,
            estimate.series_resistance,
            estimate.inverse_capacity,
        );
        self.metrics
            .record_estimate(index, &mean, &estimate.covariance, truth)?;
        self.metrics.record_nis(index, estimate.nis, 1);
        if time >= SETTLED_AFTER {
            let (soc, resistance, capacity) = errors(estimate, truth);
            self.settled = (
                self.settled.0 + soc * soc,
                self.settled.1 + resistance * resistance,
                self.settled.2 + capacity * capacity,
                self.settled.3 + 1.0,
            );
        }
        self.latest = Some((*estimate, *truth));
        Ok(())
    }

    /// Scores the end of a run.
    fn finish_run(&mut self) {
        if let Some((estimate, truth)) = self.latest.take() {
            let (_, resistance, capacity) = errors(&estimate, &truth);
            self.last = (
                self.last.0 + capacity * capacity,
                self.last.1 + resistance * resistance,
                self.last.2 + 1.0,
            );
        }
    }

    /// The RMS errors after settling: SoC, $R_0$ in ohms and capacity as a fraction.
    fn settled_rmse(&self) -> (f64, f64, f64) {
        let (soc, resistance, capacity, count) = self.settled;
        (
            (soc / count).sqrt(),
            (resistance / count).sqrt(),
            (capacity / count).sqrt(),
        )
    }

    /// The RMS over runs of the final errors: capacity as a fraction and $R_0$ in ohms.
    fn final_rmse(&self) -> (f64, f64) {
        let (capacity, resistance, count) = self.last;
        ((capacity / count).sqrt(), (resistance / count).sqrt())
    }
}

/// The v0.1 EKF's scores, against the truth's SoC and $V_1$.
#[derive(Debug)]
struct FixedScores {
    /// NEES, NIS and runtime.
    metrics: MonteCarlo,
    /// The SoC error after settling: sum of squares, count and largest magnitude.
    settled: (f64, f64, f64),
}

impl FixedScores {
    /// Scores one estimate against the truth.
    fn record(
        &mut self,
        index: usize,
        time: f64,
        estimate: &Estimate<f64>,
        truth: &Vector4<f64>,
    ) -> Result<(), FilterError> {
        let mean = Vector2::new(estimate.soc, estimate.polarization);
        self.metrics
            .record_estimate(index, &mean, &estimate.covariance, &Vector2::new(truth.x, truth.y))?;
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

/// An estimate's errors: SoC, $R_0$ in ohms, and capacity as a fraction of the truth.
fn errors(estimate: &AgingEstimate<f64>, truth: &Vector4<f64>) -> (f64, f64, f64) {
    (
        estimate.soc - truth.x,
        estimate.series_resistance - truth.z,
        estimate.capacity() * truth.w - 1.0,
    )
}

/// An `f32` estimate, widened to `f64` for scoring.
fn widen(estimate: &AgingEstimate<f32>) -> AgingEstimate<f64> {
    AgingEstimate {
        soc: f64::from(estimate.soc),
        polarization: f64::from(estimate.polarization),
        series_resistance: f64::from(estimate.series_resistance),
        inverse_capacity: f64::from(estimate.inverse_capacity),
        covariance: estimate.covariance.map(f64::from),
        nis: f64::from(estimate.nis),
    }
}

/// Everything accumulated over the runs.
#[derive(Debug)]
struct Experiment {
    /// The cell as its datasheet gives it.
    cell: Cell<f64>,
    /// The sensors.
    sensors: Sensors<f64>,
    /// The aging assumptions, which also give the spread of each run's cell about the datasheet.
    aging: Aging<f64>,
    /// Samples per run.
    steps: u32,
    /// The noise.
    simulator: Simulator,
    /// The augmented EKF, the augmented UKF and the augmented UKF in `f32`.
    scores: (Scores, Scores, Scores),
    /// The v0.1 EKF, with the datasheet's capacity and $R_0$.
    fixed: FixedScores,
    /// The largest $\lvert \text{SoC}_{32} - \text{SoC}_{64} \rvert$ of the augmented UKF, and of
    /// its capacity as a fraction.
    precision: (f64, f64),
    /// Run 0's cycles.
    cycles: u32,
    /// Run 0, sample by sample.
    run_zero: Vec<Row>,
}

impl Experiment {
    /// Simulates one run and runs every estimator on it.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let (cell, sensors, aging) = (&self.cell, &self.sensors, &self.aging);
        // --8<-- [start:estimators]
        let mut extended = AgingEstimator::<f64, Ekf<_>>::new(cell.clone(), sensors, aging, GUESS.0, GUESS.1)?;
        let mut unscented = AgingEstimator::<f64, Ukf<_>>::new(cell.clone(), sensors, aging, GUESS.0, GUESS.1)?;
        let mut single = AgingEstimator::<f32, Ukf<_>>::new(
            Cell::nmc_3ah()?,
            &Sensors::nominal(),
            &Aging::nominal(),
            nalgebra::convert(GUESS.0),
            nalgebra::convert(GUESS.1),
        )?;
        let mut fixed = SocEstimator::<f64>::new(cell.clone(), sensors, GUESS.0, GUESS.1)?;
        // --8<-- [end:estimators]
        // --8<-- [start:truth]
        // This cell's parameters differ from the datasheet's by the spread the filters assume.
        let initial = (
            cell.series_resistance + aging.series_resistance_deviation * self.simulator.standard_normal(),
            1.0 / cell.capacity + aging.inverse_capacity_deviation * self.simulator.standard_normal(),
        );
        let truth_process = AgingProcess::new(cell, sensors, aging)?;
        let mut truth = Vector4::new(TRUE_INITIAL_SOC, 0.0, initial.0, initial.1);
        // --8<-- [end:truth]
        let mut cycler = Cycler {
            phase: Phase::Discharge,
            since: 0.0,
            cycles: 1,
        };
        let mut csv = Csv::create("battery_aging", &format!("run_{run:03}.csv"), &CSV_COLUMNS)?;
        for step in 0..self.steps {
            let index = usize::try_from(step)?;
            let time = f64::from(step) * sensors.time_step;
            let current = cycler.current(time);
            let measured_current =
                current + CURRENT_BIAS + sensors.current_deviation * self.simulator.standard_normal();
            let voltage = cell.ocv.voltage(truth.x) - truth.y - truth.z * current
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
            let fixed_estimate = self.fixed.metrics.time(|| fixed.step(measured_current, voltage))?;
            self.scores.0.record(index, time, &extended_estimate, &truth)?;
            self.scores.1.record(index, time, &unscented_estimate, &truth)?;
            self.scores.2.record(index, time, &single_estimate, &truth)?;
            self.fixed.record(index, time, &fixed_estimate, &truth)?;
            self.precision = (
                self.precision
                    .0
                    .max((single_estimate.soc - unscented_estimate.soc).abs()),
                self.precision
                    .1
                    .max((single_estimate.capacity() / unscented_estimate.capacity() - 1.0).abs()),
            );
            let row = Row {
                time,
                current,
                measured: (measured_current, voltage),
                truth,
                augmented: unscented_estimate,
                fixed: fixed_estimate,
            };
            if step.is_multiple_of(CSV_EVERY) {
                csv.row(&row.values())?;
            }
            if run == 0 {
                self.run_zero.push(row);
            }
            // --8<-- [start:advance]
            // The cell moves on with the true current, then wears.
            let next_time = time + sensors.time_step;
            truth = truth_process.transition(&truth, &Vector1::new(current));
            (truth.z, truth.w) = aged(initial, next_time);
            cycler.advance(next_time, truth.x);
            // --8<-- [end:advance]
        }
        csv.finish()?;
        self.scores.0.finish_run();
        self.scores.1.finish_run();
        self.scores.2.finish_run();
        if run == 0 {
            self.cycles = cycler.cycles;
        }
        Ok(())
    }
}

// --8<-- [start:main]
fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 34,
        runs: 100,
        steps: 61_200,
        figure: false,
    })?;
    let mut experiment = Experiment {
        cell: Cell::nmc_3ah()?,
        sensors: Sensors::nominal(),
        aging: Aging::nominal(),
        steps: options.steps,
        simulator: Simulator::new(options.seed),
        scores: (Scores::new(&options), Scores::new(&options), Scores::new(&options)),
        fixed: FixedScores {
            metrics: MonteCarlo::new(options.runs, options.steps),
            settled: (0.0, 0.0, 0.0),
        },
        precision: (0.0, 0.0),
        cycles: 0,
        run_zero: Vec::new(),
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }
    // --8<-- [end:main]
    report(&experiment, options.runs);
    if options.figure {
        for path in figures(&experiment)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, options.runs)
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

/// Whether the run lasted long enough for the aging to be judged.
fn full_length(experiment: &Experiment) -> bool {
    experiment
        .run_zero
        .last()
        .is_some_and(|row| row.time + experiment.sensors.time_step >= AGING_DURATION)
}

/// Prints the harness summary, the settled errors and the parameter errors at the end.
fn report(experiment: &Experiment, runs: u32) {
    println!("{}", Summary::HEADER);
    let (extended, unscented, single) = &experiment.scores;
    let augmented = [
        ("EKF aug.", extended),
        ("UKF aug.", unscented),
        ("UKF aug. f32", single),
    ];
    for (name, scores) in augmented {
        println!("{}", scores.metrics.summary(name));
    }
    let fixed = &experiment.fixed;
    println!("{}", fixed.metrics.summary("EKF datasheet"));
    if let Some(last) = experiment.run_zero.last() {
        println!(
            "run 0: {} cycles in {:.1} h; capacity {:.3} Ah to {:.3} Ah, R0 {:.1} mΩ to {:.1} mΩ",
            experiment.cycles,
            (last.time + experiment.sensors.time_step) / 3600.0,
            1.0 / experiment.run_zero.first().map_or(f64::NAN, |row| row.truth.w) / 3600.0,
            1.0 / last.truth.w / 3600.0,
            1000.0 * experiment.run_zero.first().map_or(f64::NAN, |row| row.truth.z),
            1000.0 * last.truth.z,
        );
    }
    println!("after {SETTLED_AFTER} s:");
    for (name, scores) in augmented {
        let (nees, nees_inside) = settled(&scores.metrics.nees_per_step(), runs, STATE_DIMENSION);
        let (nis, nis_inside) = settled(&scores.metrics.nis_per_step(), runs, 1);
        let (soc, resistance, capacity) = scores.settled_rmse();
        println!(
            "  {name:<14} NEES {nees:6.3} ({:4.1}% in), NIS {nis:.3} ({:.1}% in), RMSE: SoC {:.3}%, R0 {:.3} mΩ, capacity {:.2}%",
            100.0 * nees_inside,
            100.0 * nis_inside,
            100.0 * soc,
            1000.0 * resistance,
            100.0 * capacity,
        );
    }
    let (nees, nees_inside) = settled(&fixed.metrics.nees_per_step(), runs, SOC_STATE_DIMENSION);
    let (nis, nis_inside) = settled(&fixed.metrics.nis_per_step(), runs, 1);
    println!(
        "  {:<14} NEES {nees:6.1} ({:4.1}% in), NIS {nis:.3} ({:.1}% in), RMSE: SoC {:.3}%, largest {:.3}%",
        "EKF datasheet",
        100.0 * nees_inside,
        100.0 * nis_inside,
        100.0 * fixed.rmse(),
        100.0 * fixed.settled.2,
    );
    println!("at the end of the run, RMS over runs:");
    for (name, scores) in augmented {
        let (capacity, resistance) = scores.final_rmse();
        println!(
            "  {name:<14} capacity {:.2}%, R0 {:.3} mΩ",
            100.0 * capacity,
            1000.0 * resistance
        );
    }
    println!(
        "f32 and f64 augmented UKF differ by at most {:.2e} in SoC and {:.2e} in capacity",
        experiment.precision.0, experiment.precision.1,
    );
}

/// The figures, from run 0, one sample a minute.
fn figures(experiment: &Experiment) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (capacity, resistance) = parameter_figures(experiment)?;
    let (error, soc) = error_figures(experiment)?;
    Ok(vec![capacity, resistance, error, soc])
}

/// Run 0's time in hours.
fn hours(row: &Row) -> f64 {
    row.time / 3600.0
}

/// The capacity and $R_0$ estimates against the truth and the datasheet, with $\pm 3\sigma$.
fn parameter_figures(experiment: &Experiment) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let rows = || experiment.run_zero.iter().step_by(FIGURE_EVERY);
    let datasheet = &experiment.cell;
    let capacity = Figure::new("time (h)", "capacity (Ah)")
        .band(
            "UKF ±3σ",
            Color::Blue,
            rows().map(|row| {
                let (estimate, bound) = (row.augmented.capacity(), 3.0 * row.augmented.capacity_deviation());
                (hours(row), (estimate - bound) / 3600.0, (estimate + bound) / 3600.0)
            }),
        )
        .line(
            "datasheet",
            Color::Grey,
            rows().map(|row| (hours(row), datasheet.capacity / 3600.0)),
        )
        .line(
            "truth",
            Color::Black,
            rows().map(|row| (hours(row), 1.0 / row.truth.w / 3600.0)),
        )
        .line(
            "UKF",
            Color::Blue,
            rows().map(|row| (hours(row), row.augmented.capacity() / 3600.0)),
        )
        .legend(Corner::LowerLeft)
        .save("battery_aging_capacity")?;
    let resistance = Figure::new("time (h)", "series resistance R₀ (mΩ)")
        .band(
            "UKF ±3σ",
            Color::Blue,
            rows().map(|row| {
                let (estimate, bound) = (
                    row.augmented.series_resistance,
                    3.0 * row.augmented.series_resistance_deviation(),
                );
                (hours(row), 1000.0 * (estimate - bound), 1000.0 * (estimate + bound))
            }),
        )
        .line(
            "datasheet",
            Color::Grey,
            rows().map(|row| (hours(row), 1000.0 * datasheet.series_resistance)),
        )
        .line(
            "truth",
            Color::Black,
            rows().map(|row| (hours(row), 1000.0 * row.truth.z)),
        )
        .line(
            "UKF",
            Color::Blue,
            rows().map(|row| (hours(row), 1000.0 * row.augmented.series_resistance)),
        )
        .legend(Corner::UpperLeft)
        .save("battery_aging_resistance")?;
    Ok((capacity, resistance))
}

/// The parameter errors as a percentage of the truth, with $\pm 3\sigma$, and the SoC error
/// against the v0.1 EKF's.
fn error_figures(experiment: &Experiment) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let rows = || experiment.run_zero.iter().step_by(FIGURE_EVERY);
    let settled_rows = || rows().filter(|row| row.time >= SETTLED_AFTER);
    let error = Figure::new("time (h)", "error, % of the true value")
        .band(
            "capacity ±3σ",
            Color::Blue,
            settled_rows().map(|row| {
                let bound = 300.0 * row.augmented.capacity_deviation() * row.truth.w;
                (hours(row), -bound, bound)
            }),
        )
        .band(
            "R₀ ±3σ",
            Color::Orange,
            settled_rows().map(|row| {
                let bound = 300.0 * row.augmented.series_resistance_deviation() / row.truth.z;
                (hours(row), -bound, bound)
            }),
        )
        .line(
            "capacity",
            Color::Blue,
            settled_rows().map(|row| (hours(row), 100.0 * errors(&row.augmented, &row.truth).2)),
        )
        .line(
            "R₀",
            Color::Orange,
            settled_rows().map(|row| (hours(row), 100.0 * errors(&row.augmented, &row.truth).1 / row.truth.z)),
        )
        .legend(Corner::UpperRight)
        .save("battery_aging_error")?;
    let soc = Figure::new("time (h)", "SoC error (%)")
        .band(
            "UKF ±3σ",
            Color::Blue,
            settled_rows().map(|row| {
                let bound = 300.0 * row.augmented.soc_deviation();
                (hours(row), -bound, bound)
            }),
        )
        .line(
            "EKF with datasheet capacity and R₀",
            Color::Orange,
            settled_rows().map(|row| (hours(row), 100.0 * (row.fixed.soc - row.truth.x))),
        )
        .line(
            "UKF, augmented",
            Color::Blue,
            settled_rows().map(|row| (hours(row), 100.0 * (row.augmented.soc - row.truth.x))),
        )
        .legend(Corner::LowerLeft)
        .save("battery_aging_soc")?;
    Ok((error, soc))
}

/// Fails if an augmented filter is inconsistent after settling, a full-length run ends with the
/// parameters off by more than the tolerances, or single precision costs more than
/// `PRECISION_TOLERANCE`.
fn check(experiment: &Experiment, runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    let (extended, unscented, single) = &experiment.scores;
    for (name, scores) in [("EKF", extended), ("UKF", unscented), ("UKF f32", single)] {
        let (nees, _) = settled(&scores.metrics.nees_per_step(), runs, STATE_DIMENSION);
        if !(lower..=upper).contains(&nees) {
            return Err(format!(
                "augmented {name} mean NEES after {SETTLED_AFTER} s {nees:.3} outside [{lower:.3}, {upper:.3}]"
            )
            .into());
        }
        let (_, nis_inside) = settled(&scores.metrics.nis_per_step(), runs, 1);
        if nis_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "augmented {name} NIS after {SETTLED_AFTER} s inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * nis_inside,
                100.0 * MINIMUM_FRACTION_INSIDE,
            )
            .into());
        }
        let (capacity, resistance) = scores.final_rmse();
        if full_length(experiment) && (capacity > CAPACITY_TOLERANCE || resistance > RESISTANCE_TOLERANCE) {
            return Err(format!(
                "augmented {name} ends {:.2}% off in capacity and {:.3} mΩ off in R0, more than {:.0}% or {:.1} mΩ",
                100.0 * capacity,
                1000.0 * resistance,
                100.0 * CAPACITY_TOLERANCE,
                1000.0 * RESISTANCE_TOLERANCE,
            )
            .into());
        }
    }
    if experiment.precision.0 > PRECISION_TOLERANCE {
        return Err(format!(
            "f32 and f64 augmented UKF SoC estimates differ by {:.2e}, more than {PRECISION_TOLERANCE:.0e}",
            experiment.precision.0
        )
        .into());
    }
    Ok(())
}
