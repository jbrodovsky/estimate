//! Battery aging: SoC with the cell's capacity and series resistance in the state, tracked as the
//! cell wears.
//!
//! A simulated 3 Ah cell cycles between 90% and 20% state of charge for 17 hours, a dozen
//! cycles, while it loses 20% of its capacity and gains 50% in series resistance $R_0$. The
//! `battery` module's [`AgingEstimator`] tracks $x = (\text{SoC}, V_1, R_0, c)$, with
//! $c = 1/C_{\mathrm{cap}}$ and both parameters as slow random walks, under the EKF and the UKF,
//! and the UKF again in `f32`. The v0.1 [`SocEstimator`], which trusts the datasheet's capacity
//! and $R_0$, runs beside them. Each run's cell starts off the datasheet by the spread the filter
//! assumes. See `docs/examples/battery.md`.
//!
//! # The models
//!
//! The models are defined in `estimate-examples/src/battery.rs`. Putting two parameters in the state
//! makes the process nonlinear, so it is written out trait by trait, where the two-state process
//! was a ready-made `LinearProcess`.
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `AgingProcess` | the cell's dynamics on $(\text{SoC}, V_1, R_0, c)$, with the measured current as its input | `ProcessModel` (the input type), `GaussianProcess` (`transition`, `process_noise`), `LinearizeProcess` (`transition_jacobian`) |
//! | `AgingVoltage` | the terminal voltage, with $R_0$ read from the state | `MeasurementModel` (the measurement type), `GaussianMeasurement` (`observe`, `measurement_noise`), `LinearizeMeasurement` (`observation_jacobian`) |
//! | `process`, `TerminalVoltage` | the two-state models of the `battery` example, inside the datasheet estimator | as in `battery.rs` |
//! | `Cell`, `Sensors`, `Aging` | the parameters the models are built from | plain structs, no traits |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Cycler` | the current profile: discharge, rest, charge, rest, switching on the true SoC |
//! | `aged` | the true $R_0$ and $c$ as the cell wears |
//! | `models` | the datasheet cell, the sensors, the aging assumptions and the process that advances the truth |
//! | `TrueCell` | the simulated cell: its state, its readings (`measure`) and its step (`advance`) |
//! | `Estimators` | the four estimators; `Estimators::step` gives each the same reading |
//! | `Scores`, `FixedScores`, `Results` | NEES, NIS and errors per estimator, and what else the runs accumulate |
//! | `drive` | one Monte Carlo run: simulate the cell, estimate, score, write the CSV |
//! | `main` | runs every drive, then reports, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example battery_aging`. It prints the harness
//! summary, then the SoC, $R_0$ and capacity errors after settling, and the parameter errors at the
//! end of the run. It writes one CSV per run under `target/examples/battery_aging/`, a row every
//! 10 s, and `--figure` redraws `docs/examples/figures/battery_aging_*.svg`. It exits with an
//! error if an augmented filter's mean NEES leaves its bounds after settling, if its NIS leaves
//! its bounds on too many steps, if a full-length run ends with the capacity or $R_0$ off by more
//! than a set tolerance, or if the `f32` UKF strays from the `f64` one.

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::chi_squared_bounds;
use estimate::gaussian::{Ekf, Ukf};
use estimate::model::GaussianProcess;
use estimate_examples::battery::{
    Aging, AgingEstimate, AgingEstimator, AgingProcess, Cell, Estimate, Sensors, SocEstimator,
};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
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

/// The models of the scenario: the cell as the filters believe it, and how they assume it ages.
struct Models {
    /// The cell as its datasheet gives it. Each run's true cell differs from it.
    cell: Cell<f64>,
    /// The sample period, the sensors' noise and the model error $Q_0$.
    sensors: Sensors<f64>,
    /// The aging assumptions, which also give the spread of each run's cell about the datasheet.
    aging: Aging<f64>,
    /// The augmented dynamics, used here to advance the truth's SoC and $V_1$. Each augmented
    /// estimator builds its own.
    process: AgingProcess<f64>,
}

// --8<-- [start:models]
/// Builds the datasheet cell, its sensors, the aging assumptions and the augmented process.
fn models() -> Result<Models, Box<dyn Error>> {
    let cell = Cell::nmc_3ah()?;
    let sensors = Sensors::nominal();
    let aging = Aging::nominal();
    let process = AgingProcess::new(&cell, &sensors, &aging)?;
    Ok(Models {
        cell,
        sensors,
        aging,
        process,
    })
}
// --8<-- [end:models]

/// One sample from the simulated sensors.
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// The measured current $\tilde I_k$, in amperes.
    current: f64,
    /// The measured terminal voltage $z_k$, in volts.
    voltage: f64,
}

/// The simulated cell of one run.
struct TrueCell {
    /// Its $R_0$ and $c$ when new.
    initial: (f64, f64),
    /// Its state now, $(\text{SoC}, V_1, R_0, c)$.
    state: Vector4<f64>,
    /// The cycler that sets its current.
    cycler: Cycler,
}

impl TrueCell {
    // --8<-- [start:truth]
    /// A new cell at the true initial SoC, rested, about to be discharged.
    ///
    /// Its parameters differ from the datasheet's by the spread the filters assume, so the
    /// filters' prior on $R_0$ and $c$ is the right one.
    fn new(models: &Models, simulator: &mut Simulator) -> Self {
        let (cell, aging) = (&models.cell, &models.aging);
        let initial = (
            cell.series_resistance + aging.series_resistance_deviation * simulator.standard_normal(),
            1.0 / cell.capacity + aging.inverse_capacity_deviation * simulator.standard_normal(),
        );
        Self {
            initial,
            state: Vector4::new(TRUE_INITIAL_SOC, 0.0, initial.0, initial.1),
            cycler: Cycler {
                phase: Phase::Discharge,
                since: 0.0,
                cycles: 1,
            },
        }
    }
    // --8<-- [end:truth]

    /// Reads the simulated sensors at the true current: the current with its bias and noise, and
    /// the terminal voltage through the cell's true $R_0$.
    fn measure(&self, models: &Models, current: f64, simulator: &mut Simulator) -> Reading {
        let (cell, sensors, truth) = (&models.cell, &models.sensors, &self.state);
        let measured_current = current + CURRENT_BIAS + sensors.current_deviation * simulator.standard_normal();
        let voltage = cell.ocv.voltage(truth.x) - truth.y - truth.z * current
            + sensors.voltage_deviation * simulator.standard_normal();
        Reading {
            current: measured_current,
            voltage,
        }
    }

    // --8<-- [start:advance]
    /// Moves the cell from `time` to the next sample: it carries the true current, then wears,
    /// and the cycler changes phase if the SoC has reached a limit.
    fn advance(&mut self, models: &Models, time: f64, current: f64) {
        let next_time = time + models.sensors.time_step;
        // `AgingProcess::transition` moves the SoC and V1 with the cell's own c, and leaves R0
        // and c as they are. The wear is then set from the aging schedule.
        self.state = models.process.transition(&self.state, &Vector1::new(current));
        (self.state.z, self.state.w) = aged(self.initial, next_time);
        self.cycler.advance(next_time, self.state.x);
    }
    // --8<-- [end:advance]
}

/// The four estimators that follow one drive.
struct Estimators {
    /// The EKF on the augmented state.
    extended: AgingEstimator<f64, Ekf<Vector4<f64>>>,
    /// The UKF on the augmented state.
    unscented: AgingEstimator<f64, Ukf<Vector4<f64>>>,
    /// The augmented UKF in `f32`, as the microcontroller runs it.
    single: AgingEstimator<f32, Ukf<Vector4<f32>>>,
    /// The v0.1 EKF on $(\text{SoC}, V_1)$, which believes the datasheet's capacity and $R_0$.
    fixed: SocEstimator<f64>,
}

/// The four estimates of one sample, all in `f64` for scoring.
struct Estimates {
    /// The augmented EKF's.
    extended: AgingEstimate<f64>,
    /// The augmented UKF's.
    unscented: AgingEstimate<f64>,
    /// The `f32` augmented UKF's, widened.
    single: AgingEstimate<f64>,
    /// The datasheet EKF's.
    fixed: Estimate<f64>,
}

impl Estimators {
    // --8<-- [start:estimators]
    /// Starts all four from the same wrong guess of the state of charge.
    ///
    /// The augmented estimators start their $R_0$ and $c$ at the datasheet's values, with the
    /// deviations in `Aging`. The second type parameter picks the filter. The datasheet estimator
    /// has no parameters in its state: it uses the datasheet's values as constants.
    fn new(models: &Models) -> Result<Self, Box<dyn Error>> {
        let (cell, sensors, aging) = (&models.cell, &models.sensors, &models.aging);
        let extended = AgingEstimator::<f64, Ekf<_>>::new(cell.clone(), sensors, aging, GUESS.0, GUESS.1)?;
        let unscented = AgingEstimator::<f64, Ukf<_>>::new(cell.clone(), sensors, aging, GUESS.0, GUESS.1)?;
        let single = AgingEstimator::<f32, Ukf<_>>::new(
            Cell::nmc_3ah()?,
            &Sensors::nominal(),
            &Aging::nominal(),
            nalgebra::convert(GUESS.0),
            nalgebra::convert(GUESS.1),
        )?;
        let fixed = SocEstimator::<f64>::new(cell.clone(), sensors, GUESS.0, GUESS.1)?;
        Ok(Self {
            extended,
            unscented,
            single,
            fixed,
        })
    }
    // --8<-- [end:estimators]

    // --8<-- [start:step]
    /// Gives one reading to each estimator, timed by the harness.
    ///
    /// Each `step` updates on the voltage, then predicts to the next sample with the current
    /// held. The augmented estimators do so through `AgingVoltage` and `AgingProcess`, the
    /// datasheet one through `TerminalVoltage` and the linear `process`.
    fn step(&mut self, reading: Reading, scores: &mut ScoreSet) -> Result<Estimates, FilterError> {
        let (extended, unscented, single, fixed) = (
            &mut self.extended,
            &mut self.unscented,
            &mut self.single,
            &mut self.fixed,
        );
        let extended_estimate = scores
            .extended
            .metrics
            .time(|| extended.step(reading.current, reading.voltage))?;
        let unscented_estimate = scores
            .unscented
            .metrics
            .time(|| unscented.step(reading.current, reading.voltage))?;
        let single_estimate = scores
            .single
            .metrics
            .time(|| single.step(nalgebra::convert(reading.current), nalgebra::convert(reading.voltage)))?;
        let fixed_estimate = scores
            .fixed
            .metrics
            .time(|| fixed.step(reading.current, reading.voltage))?;
        Ok(Estimates {
            extended: extended_estimate,
            unscented: unscented_estimate,
            single: widen(&single_estimate),
            fixed: fixed_estimate,
        })
    }
    // --8<-- [end:step]
}

/// The four estimators' scores.
#[derive(Debug)]
struct ScoreSet {
    /// The augmented EKF's.
    extended: Scores,
    /// The augmented UKF's.
    unscented: Scores,
    /// The `f32` augmented UKF's.
    single: Scores,
    /// The datasheet EKF's, against the truth's SoC and $V_1$.
    fixed: FixedScores,
}

/// Everything accumulated over the runs.
#[derive(Debug)]
struct Results {
    /// NEES, NIS, runtime and errors, per estimator.
    scores: ScoreSet,
    /// The largest $\lvert \text{SoC}_{32} - \text{SoC}_{64} \rvert$ of the augmented UKF, and of
    /// its capacity as a fraction.
    precision: (f64, f64),
    /// Run 0's cycles.
    cycles: u32,
    /// Run 0, sample by sample.
    run_zero: Vec<Row>,
}

impl Results {
    /// No runs yet.
    fn new(options: &Options) -> Self {
        Self {
            scores: ScoreSet {
                extended: Scores::new(options),
                unscented: Scores::new(options),
                single: Scores::new(options),
                fixed: FixedScores {
                    metrics: MonteCarlo::new(options.runs, options.steps),
                    settled: (0.0, 0.0, 0.0),
                },
            },
            precision: (0.0, 0.0),
            cycles: 0,
            run_zero: Vec::new(),
        }
    }
}

/// One Monte Carlo run: cycles a simulated cell as it wears, runs every estimator on its
/// readings, scores them and writes the run's CSV.
fn drive(
    run: u32,
    models: &Models,
    steps: u32,
    simulator: &mut Simulator,
    results: &mut Results,
) -> Result<(), Box<dyn Error>> {
    let mut estimators = Estimators::new(models)?;
    let mut cell = TrueCell::new(models, simulator);
    let mut csv = Csv::create("battery_aging", &format!("run_{run:03}.csv"), &CSV_COLUMNS)?;
    for step in 0..steps {
        let index = usize::try_from(step)?;
        let time = f64::from(step) * models.sensors.time_step;
        // Simulate: the current the cycler asks for now, and what the sensors read.
        let current = cell.cycler.current(time);
        let reading = cell.measure(models, current, simulator);
        // Estimate: each estimator updates on the voltage and predicts to the next sample.
        let estimates = estimators.step(reading, &mut results.scores)?;
        // Score: each estimate against the truth at this sample, parameters included.
        let (scores, truth) = (&mut results.scores, cell.state);
        scores.extended.record(index, time, &estimates.extended, &truth)?;
        scores.unscented.record(index, time, &estimates.unscented, &truth)?;
        scores.single.record(index, time, &estimates.single, &truth)?;
        scores.fixed.record(index, time, &estimates.fixed, &truth)?;
        results.precision = (
            results
                .precision
                .0
                .max((estimates.single.soc - estimates.unscented.soc).abs()),
            results
                .precision
                .1
                .max((estimates.single.capacity() / estimates.unscented.capacity() - 1.0).abs()),
        );
        let row = Row {
            time,
            current,
            measured: (reading.current, reading.voltage),
            truth,
            augmented: estimates.unscented,
            fixed: estimates.fixed,
        };
        if step.is_multiple_of(CSV_EVERY) {
            csv.row(&row.values())?;
        }
        if run == 0 {
            results.run_zero.push(row);
        }
        // Advance: the true cell moves on with the true current, then wears.
        cell.advance(models, time, current);
    }
    csv.finish()?;
    results.scores.extended.finish_run();
    results.scores.unscented.finish_run();
    results.scores.single.finish_run();
    if run == 0 {
        results.cycles = cell.cycler.cycles;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 34,
        runs: 100,
        steps: 61_200,
        figure: false,
    })?;
    let models = models()?;
    // One seeded simulator serves every run, so the same seed reproduces the same table.
    let mut simulator = Simulator::new(options.seed);
    let mut results = Results::new(&options);
    for run in 0..options.runs {
        drive(run, &models, options.steps, &mut simulator, &mut results)?;
    }
    report(&models, &results, options.runs)?;
    if options.figure {
        for path in figures(&models, &results)? {
            println!("figure: {}", path.display());
        }
    }
    check(&models, &results, options.runs)
}

/// A statistic after the filter settled: the mean of its run averages from `SETTLED_AFTER` on, and
/// the fraction of those steps inside its 95% bounds for `runs` runs and `dof` degrees of freedom.
fn settled(per_step: &[f64], runs: u32, dof: u32) -> Result<(f64, f64), FilterError> {
    let (lower, upper) = chi_squared_bounds(runs, dof, 0.95)?;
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
    Ok((averages.iter().sum::<f64>() / count, inside / count))
}

/// Whether the run lasted long enough for the aging to be judged.
fn full_length(models: &Models, results: &Results) -> bool {
    results
        .run_zero
        .last()
        .is_some_and(|row| row.time + models.sensors.time_step >= AGING_DURATION)
}

/// Prints the harness summary, the settled errors and the parameter errors at the end.
fn report(models: &Models, results: &Results, runs: u32) -> Result<(), FilterError> {
    println!("{}", Summary::HEADER);
    let ScoreSet {
        extended,
        unscented,
        single,
        fixed,
    } = &results.scores;
    let augmented = [
        ("EKF aug.", extended),
        ("UKF aug.", unscented),
        ("UKF aug. f32", single),
    ];
    for (name, scores) in augmented {
        println!("{}", scores.metrics.summary(name));
    }
    println!("{}", fixed.metrics.summary("EKF datasheet"));
    if let Some(last) = results.run_zero.last() {
        println!(
            "run 0: {} cycles in {:.1} h; capacity {:.3} Ah to {:.3} Ah, R0 {:.1} mΩ to {:.1} mΩ",
            results.cycles,
            (last.time + models.sensors.time_step) / 3600.0,
            1.0 / results.run_zero.first().map_or(f64::NAN, |row| row.truth.w) / 3600.0,
            1.0 / last.truth.w / 3600.0,
            1000.0 * results.run_zero.first().map_or(f64::NAN, |row| row.truth.z),
            1000.0 * last.truth.z,
        );
    }
    println!("after {SETTLED_AFTER} s:");
    for (name, scores) in augmented {
        let (nees, nees_inside) = settled(&scores.metrics.nees_per_step(), runs, STATE_DIMENSION)?;
        let (nis, nis_inside) = settled(&scores.metrics.nis_per_step(), runs, 1)?;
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
    let (nees, nees_inside) = settled(&fixed.metrics.nees_per_step(), runs, SOC_STATE_DIMENSION)?;
    let (nis, nis_inside) = settled(&fixed.metrics.nis_per_step(), runs, 1)?;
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
        results.precision.0, results.precision.1,
    );
    Ok(())
}

/// The figures, from run 0, one sample a minute.
fn figures(models: &Models, results: &Results) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (capacity, resistance) = parameter_figures(models, results)?;
    let (error, soc) = error_figures(results)?;
    Ok(vec![capacity, resistance, error, soc])
}

/// Run 0's time in hours.
fn hours(row: &Row) -> f64 {
    row.time / 3600.0
}

/// The capacity and $R_0$ estimates against the truth and the datasheet, with $\pm 3\sigma$.
fn parameter_figures(models: &Models, results: &Results) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let rows = || results.run_zero.iter().step_by(FIGURE_EVERY);
    let datasheet = &models.cell;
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
fn error_figures(results: &Results) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let rows = || results.run_zero.iter().step_by(FIGURE_EVERY);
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
fn check(models: &Models, results: &Results, runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95)?;
    let ScoreSet {
        extended,
        unscented,
        single,
        ..
    } = &results.scores;
    for (name, scores) in [("EKF", extended), ("UKF", unscented), ("UKF f32", single)] {
        let (nees, _) = settled(&scores.metrics.nees_per_step(), runs, STATE_DIMENSION)?;
        if !(lower..=upper).contains(&nees) {
            return Err(format!(
                "augmented {name} mean NEES after {SETTLED_AFTER} s {nees:.3} outside [{lower:.3}, {upper:.3}]"
            )
            .into());
        }
        let (_, nis_inside) = settled(&scores.metrics.nis_per_step(), runs, 1)?;
        if nis_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "augmented {name} NIS after {SETTLED_AFTER} s inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * nis_inside,
                100.0 * MINIMUM_FRACTION_INSIDE,
            )
            .into());
        }
        let (capacity, resistance) = scores.final_rmse();
        if full_length(models, results) && (capacity > CAPACITY_TOLERANCE || resistance > RESISTANCE_TOLERANCE) {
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
    if results.precision.0 > PRECISION_TOLERANCE {
        return Err(format!(
            "f32 and f64 augmented UKF SoC estimates differ by {:.2e}, more than {PRECISION_TOLERANCE:.0e}",
            results.precision.0
        )
        .into());
    }
    Ok(())
}
