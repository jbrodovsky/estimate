//! Machine health monitoring with the histogram filter: exact discrete Bayes over three modes.
//!
//! A machine is healthy, worn or faulty. It only degrades, and a repair returns it to healthy.
//! Each hour an inspection reads the RMS vibration, whose log is Gaussian at a level set by the
//! mode; the levels overlap, so one reading is ambiguous. The histogram filter keeps the exact
//! posterior over the three modes, in a fixed-size array with no allocation, and an alarm goes up
//! when $p(m_k = \mathrm{F}) > \tau$. See `docs/examples/machine-health.md` for the model.
//!
//! # The models
//!
//! The state is one of three modes, stored as a cell index. Such a state has no mean, no
//! covariance and no Jacobian, so neither model has a Gaussian description. Each implements its
//! base trait and one density capability, and that is all the histogram filter asks for. The
//! models are defined in `estimate-examples/src/machine_health.rs`, where each `impl` block is
//! the code you would write for a model of your own:
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `Degradation` | the mode's transition matrix $\Pi(u)$ | `ProcessModel<usize>` (the input type, `Maintenance`), `TransitionDensity<usize>` (`log_transition`), `Neighbourhood` (the default: every cell) |
//! | `VibrationLevels` | the reading's density given the mode, $\mathcal{N}(\mu_m, s_m^2)$ | `MeasurementModel<usize>` (the measurement type, `f64`), `Likelihood<usize>` (`log_likelihood`) |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the two models from the constants below |
//! | `new_filter`, `inspect` | the filter at its prior, and one predict/update step with the belief read out |
//! | `Scores` | runtime, calibration and the alarm sweep over the runs |
//! | `simulate` | draws one machine history: modes, repairs and readings |
//! | `monitor_machine` | one Monte Carlo run: simulate, filter, score, write the CSV |
//! | `main` | runs every machine, then reports, draws the figures and checks the results |
//! | `report`, `print_timeline`, `figures`, `check` | the printed tables, run 0's belief around its first fault, the charts, and the pass or fail test |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example machine_health`. It prints the harness
//! summary (only the runtime applies to a discrete state), the classification accuracy and the
//! calibration of the mode probabilities, the detection delay against false alarms per 1000 hours
//! as $\tau$ varies, and run 0's belief around its first fault. It writes one CSV per run under
//! `target/examples/machine_health/`, and `--figure` redraws
//! `docs/examples/figures/machine_health_*.svg`. It exits with an error if the mode probabilities
//! are miscalibrated or the MAP mode is wrong too often.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::discrete::{HistogramArray, HistogramFilter};
use estimate::filter::{Predict, Update};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::machine_health::{
    AlarmSweep, Calibration, Degradation, FAULTY, HEALTHY, MODE_COUNT, MODE_NAMES, Maintenance, VibrationLevels, WORN,
};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Hours between inspections, $\Delta t$.
const TIME_STEP: f64 = 1.0;
/// $p_{\mathrm{HW}}$, per hour.
const HEALTHY_TO_WORN: f64 = 1e-3;
/// $p_{\mathrm{WF}}$, per hour.
const WORN_TO_FAULTY: f64 = 5e-3;
/// $p_{\mathrm{HF}}$, per hour.
const HEALTHY_TO_FAULTY: f64 = 1e-5;
/// The log-RMS levels $\mu_{\mathrm{H}}, \mu_{\mathrm{W}}, \mu_{\mathrm{F}}$.
const LEVEL_MEANS: [f64; MODE_COUNT] = [0.0, 0.4, 1.0];
/// The spread $s_m$ of the log RMS about its level, the same in every mode.
const LEVEL_DEVIATION: f64 = 0.25;
/// Hours a faulty machine runs before it breaks down and is repaired.
const BREAKDOWN_HOURS: u32 = 48;
/// The alarm thresholds $\tau$ swept.
const THRESHOLDS: [f64; 9] = [0.05, 0.1, 0.2, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999];
/// The threshold whose alarms the run-0 timeline shows.
const DISPLAY_THRESHOLD: f64 = 0.9;
/// The false-alarm rate, per 1000 hours, at which the fastest detection is reported.
const FALSE_ALARM_BUDGET: f64 = 1.0;
/// The largest expected calibration error accepted.
const MAXIMUM_CALIBRATION_ERROR: f64 = 0.03;
/// The smallest classification accuracy accepted.
const MINIMUM_ACCURACY: f64 = 0.9;
/// Hours of run 0 shown before and after its first fault, in the timeline and figures.
const WINDOW_HOURS: (f64, f64) = (250.0, 60.0);
/// Offset between the seeds of the measurement noise and the mode jumps, so they differ.
const MODE_SEED_OFFSET: u64 = 0x9e37_79b9_7f4a_7c15;

/// One hourly inspection of the simulated machine.
#[derive(Clone, Copy, Debug)]
struct Inspection {
    /// The input $u_k$ that moved the machine from $m_{k-1}$ to $m_k$.
    maintenance: Maintenance,
    /// The true mode $m_k$.
    mode: usize,
    /// The reading $y_k = \log z_k$.
    log_rms: f64,
}

/// One step of one run: what the CSV, the timeline and the figures need.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Time, in hours.
    time: f64,
    /// The inspection.
    inspection: Inspection,
    /// The posterior $p(m_k = j \mid y_{1:k})$ for each mode.
    probabilities: [f64; MODE_COUNT],
    /// The MAP mode.
    map: usize,
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 8] = [
        "time",
        "repair",
        "true_mode",
        "log_rms",
        "probability_healthy",
        "probability_worn",
        "probability_faulty",
        "map_mode",
    ];

    /// The CSV row.
    fn row(&self) -> [f64; 8] {
        let [healthy, worn, faulty] = self.probabilities;
        [
            self.time,
            f64::from(u8::from(self.inspection.maintenance == Maintenance::Repair)),
            mode_number(self.inspection.mode),
            self.inspection.log_rms,
            healthy,
            worn,
            faulty,
            mode_number(self.map),
        ]
    }
}

/// The models of the scenario: how the mode moves, and what a reading says about it.
struct Models {
    /// The mode's transition probabilities $\Pi(u)$: the process model.
    degradation: Degradation,
    /// The reading's density given the mode: the measurement model.
    levels: VibrationLevels,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// Both are defined in `estimate_examples::machine_health`. `Degradation::new` checks that the
/// probabilities are valid; `VibrationLevels` is a plain struct of means and deviations.
fn models() -> Result<Models, FilterError> {
    Ok(Models {
        degradation: Degradation::new(HEALTHY_TO_WORN, WORN_TO_FAULTY, HEALTHY_TO_FAULTY)?,
        levels: VibrationLevels {
            means: LEVEL_MEANS,
            deviations: [LEVEL_DEVIATION; MODE_COUNT],
        },
    })
}
// --8<-- [end:models]

/// The filter: three cells of $\log p(m_k = j)$ in a fixed-size array, so no allocator.
type HealthFilter = HistogramFilter<f64, HistogramArray<f64, MODE_COUNT>>;

/// The filter's posterior after one inspection.
#[derive(Clone, Copy, Debug)]
struct Belief {
    /// $p(m_k = j \mid y_{1:k})$ for each mode.
    probabilities: [f64; MODE_COUNT],
    /// The most probable mode.
    map: usize,
}

// --8<-- [start:filter]
/// The filter for a new machine: certainly healthy.
///
/// The belief is stored as log-probabilities, one per mode, so certainty is $\log 1 = 0$ for
/// healthy and $\log 0 = -\infty$ for the other two.
fn new_filter() -> Result<HealthFilter, FilterError> {
    HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])
}

/// One inspection: predict through the hour, update on the reading, and read out the belief.
///
/// `predict` sums over the previous modes, $\sum_i \Pi_{ij}(u)\, p(m_{k-1} = i)$, calling
/// `Degradation::log_transition` for each pair. `update` multiplies each mode's probability by
/// the reading's likelihood, calling `VibrationLevels::log_likelihood` for each mode, and
/// normalizes. The harness times the two calls together.
fn inspect(
    filter: &mut HealthFilter,
    models: &Models,
    inspection: &Inspection,
    metrics: &mut MonteCarlo,
) -> Result<Belief, FilterError> {
    metrics.time(|| {
        filter.predict(&models.degradation, &inspection.maintenance)?;
        filter.update(&models.levels, &inspection.log_rms)
    })?;
    Ok(Belief {
        probabilities: [
            filter.probability(HEALTHY)?,
            filter.probability(WORN)?,
            filter.probability(FAULTY)?,
        ],
        map: filter.most_probable_cell(),
    })
}
// --8<-- [end:filter]

/// Everything accumulated over the Monte Carlo runs.
struct Scores {
    /// The filter's runtime. RMSE, NEES and NIS do not apply to a discrete mode.
    metrics: MonteCarlo,
    /// How often the MAP mode is right, and whether the probabilities mean what they say.
    calibration: Calibration,
    /// Detection delay against false alarms, for each alarm threshold.
    sweep: AlarmSweep,
}

impl Scores {
    /// Empty scores for `runs` runs of `steps` steps.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            metrics: MonteCarlo::new(runs, steps),
            calibration: Calibration::default(),
            sweep: AlarmSweep::new(&THRESHOLDS),
        }
    }
}

/// The two random streams of the simulation, seeded apart so that the noise on the readings and
/// the mode jumps are independent.
struct Randomness {
    /// The noise on the readings.
    noise: Simulator,
    /// The uniform draws that decide the mode jumps.
    modes: StdRng,
}

impl Randomness {
    /// Both streams, from the example's seed.
    fn new(seed: u64) -> Self {
        Self {
            noise: Simulator::new(seed),
            modes: StdRng::seed_from_u64(seed ^ MODE_SEED_OFFSET),
        }
    }
}

/// One Monte Carlo run: simulates a machine's history, filters it, scores every inspection and
/// writes the run's CSV.
///
/// Returns the run's steps, for the timeline and the figures.
fn monitor_machine(
    run: u32,
    models: &Models,
    steps: u32,
    randomness: &mut Randomness,
    scores: &mut Scores,
) -> Result<Vec<Step>, Box<dyn Error>> {
    // The truth comes from the same two models the filter is given, so the filter is exact.
    let history = simulate(models, steps, randomness)?;
    let mut csv = Csv::create("machine_health", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let mut filter = new_filter()?;
    let mut recorded = Vec::with_capacity(history.len());
    // The true mode and the filter's p(F) at every step, for the alarm sweep.
    let mut truth = Vec::with_capacity(history.len());
    let mut fault_probability = Vec::with_capacity(history.len());
    for (index, inspection) in history.iter().enumerate() {
        let belief = inspect(&mut filter, models, inspection, &mut scores.metrics)?;
        // Score the probabilities against the true mode.
        scores.calibration.record(&belief.probabilities, inspection.mode)?;
        truth.push(inspection.mode);
        let [_, _, faulty] = belief.probabilities;
        fault_probability.push(faulty);
        let step = Step {
            time: hours(index)?,
            inspection: *inspection,
            probabilities: belief.probabilities,
            map: belief.map,
        };
        csv.row(&step.row())?;
        recorded.push(step);
    }
    // The alarm at every threshold is a function of p(F), so one pass of the filter serves all
    // of them.
    scores.sweep.record_run(&truth, &fault_probability, TIME_STEP)?;
    csv.finish()?;
    Ok(recorded)
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 36,
        runs: 50,
        steps: 5000,
        figure: false,
    })?;
    let models = models()?;

    let mut randomness = Randomness::new(options.seed);
    let mut scores = Scores::new(options.runs, options.steps);
    let mut run_zero = Vec::new();
    for run in 0..options.runs {
        let steps = monitor_machine(run, &models, options.steps, &mut randomness, &mut scores)?;
        if run == 0 {
            run_zero = steps;
        }
    }

    report(&scores, options);
    print_timeline(&run_zero);
    if options.figure {
        for path in figures(&run_zero, &scores.sweep, &scores.calibration)? {
            println!("figure: {}", path.display());
        }
    }
    check(&scores.calibration)
}

/// Prints the harness summary, the calibration of the mode probabilities and the detection
/// trade-off, with the fastest detection inside the false-alarm budget.
fn report(scores: &Scores, options: Options) {
    let summary = scores.metrics.summary("histogram");
    println!("{}\n{summary}", Summary::HEADER);
    println!("(RMSE, NEES and NIS do not apply to a discrete mode; calibration and detection below)");
    println!(
        "\nmode probabilities over {} runs of {} hours:",
        options.runs, options.steps
    );
    print!("{}", scores.calibration);
    println!(
        "\ndetection of F: {} fault episodes, alarm when p(F) > threshold",
        scores.sweep.episodes()
    );
    print!("{}", scores.sweep);
    match scores.sweep.at_false_alarm_rate(FALSE_ALARM_BUDGET) {
        Some(best) => println!(
            "fastest detection at <= {FALSE_ALARM_BUDGET} false alarm per 1000 h: threshold {}, mean delay {:.1} h, \
             {:.2} false alarms per 1000 h",
            best.threshold, best.mean_delay, best.false_alarms_per_1000_hours
        ),
        None => {
            println!("no threshold stays within {FALSE_ALARM_BUDGET} false alarm per 1000 h with a fault to detect");
        }
    }
}

/// Simulates one machine history: the mode jumps by $\Pi$, and a faulty machine breaks down after
/// `BREAKDOWN_HOURS` and is repaired, a known input. The alarm never triggers the repair, so one
/// history serves every threshold.
fn simulate(models: &Models, steps: u32, randomness: &mut Randomness) -> Result<Vec<Inspection>, Box<dyn Error>> {
    let mut history = Vec::with_capacity(usize::try_from(steps)?);
    let mut mode = HEALTHY;
    let mut faulty_hours = 0_u32;
    for _ in 0..steps {
        // The input: a machine that has been faulty for `BREAKDOWN_HOURS` is repaired.
        let maintenance = if faulty_hours >= BREAKDOWN_HOURS {
            Maintenance::Repair
        } else {
            Maintenance::Run
        };
        // The process: the next mode is a draw from the current mode's row of Π(u).
        mode = models
            .degradation
            .sample(mode, maintenance, randomness.modes.random::<f64>())?;
        faulty_hours = if mode == FAULTY {
            faulty_hours.saturating_add(1)
        } else {
            0
        };
        // The measurement: the log RMS is Gaussian about the new mode's level.
        let level = LEVEL_MEANS.get(mode).ok_or("mode out of range")?;
        let deviation = models.levels.deviations.get(mode).ok_or("mode out of range")?;
        history.push(Inspection {
            maintenance,
            mode,
            log_rms: level + deviation * randomness.noise.standard_normal(),
        });
    }
    Ok(history)
}

/// The time of step `index`, in hours from the first inspection (at $\Delta t$).
fn hours(index: usize) -> Result<f64, Box<dyn Error>> {
    Ok(f64::from(u32::try_from(index)?.saturating_add(1)) * TIME_STEP)
}

/// A mode as a number, for the CSV and figures.
fn mode_number(mode: usize) -> f64 {
    f64::from(u32::try_from(mode).unwrap_or(u32::MAX))
}

/// The steps of run 0 around its first fault: from `WINDOW_HOURS.0` before its onset to
/// `WINDOW_HOURS.1` after the repair. The first 500 hours if there is no fault.
fn window(run_zero: &[Step]) -> &[Step] {
    let onset = run_zero.iter().position(|step| step.inspection.mode == FAULTY);
    let Some(onset) = onset else {
        return run_zero.get(..500.min(run_zero.len())).unwrap_or(run_zero);
    };
    let onset_time = run_zero.get(onset).map_or(0.0, |step| step.time);
    let repair_time = run_zero
        .iter()
        .skip(onset)
        .find(|step| step.inspection.mode != FAULTY)
        .map_or(f64::INFINITY, |step| step.time);
    let start = run_zero
        .iter()
        .position(|step| step.time >= onset_time - WINDOW_HOURS.0)
        .unwrap_or(0);
    let end = run_zero
        .iter()
        .position(|step| step.time > repair_time + WINDOW_HOURS.1)
        .unwrap_or(run_zero.len());
    run_zero.get(start..end).unwrap_or(run_zero)
}

/// Prints run 0's belief every few hours around its first fault, with the alarm at
/// `DISPLAY_THRESHOLD`.
fn print_timeline(run_zero: &[Step]) {
    let Some(onset) = run_zero.iter().find(|step| step.inspection.mode == FAULTY) else {
        println!("\nrun 0 has no fault in {} hours", run_zero.len());
        return;
    };
    println!(
        "\nrun 0 around its first fault (onset at {} h), alarm when p(F) > {DISPLAY_THRESHOLD}:",
        onset.time
    );
    println!("  time (h)  log RMS   p(H)    p(W)    p(F)   MAP  true  alarm");
    let shown = run_zero.iter().filter(|step| {
        let since_onset = step.time - onset.time;
        let breakdown = f64::from(BREAKDOWN_HOURS);
        let around_onset = (-8.0..=12.0).contains(&since_onset) && since_onset.rem_euclid(2.0) == 0.0;
        around_onset || (breakdown - 1.0..=breakdown + 1.0).contains(&since_onset)
    });
    for step in shown {
        let [healthy, worn, faulty] = step.probabilities;
        let name = |mode: usize| MODE_NAMES.get(mode).copied().unwrap_or("?");
        println!(
            "  {:>8}  {:>7.3}  {healthy:.3}  {worn:.3}  {faulty:.3}    {}     {}  {}",
            step.time,
            step.inspection.log_rms,
            name(step.map),
            name(step.inspection.mode),
            if faulty > DISPLAY_THRESHOLD { "ALARM" } else { "" }
        );
    }
}

/// The figures: run 0's readings and belief around its first fault, the detection trade-off, and
/// the reliability diagram.
fn figures(run_zero: &[Step], sweep: &AlarmSweep, calibration: &Calibration) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let shown = window(run_zero);
    let level = |mode: usize| LEVEL_MEANS.get(mode).copied().unwrap_or(f64::NAN);
    let readings = Figure::new("time (h)", "log RMS vibration")
        .dots(
            "reading",
            Color::Grey,
            shown.iter().map(|step| (step.time, step.inspection.log_rms)),
        )
        .line(
            "true mode's level",
            Color::Black,
            shown.iter().map(|step| (step.time, level(step.inspection.mode))),
        )
        .line(
            "MAP mode's level",
            Color::Blue,
            shown.iter().map(|step| (step.time, level(step.map))),
        )
        .save("machine_health_readings")?;
    let probability = |mode: usize| {
        shown
            .iter()
            .map(move |step| (step.time, step.probabilities.get(mode).copied().unwrap_or(f64::NAN)))
    };
    let belief = Figure::new("time (h)", "posterior probability")
        .band(
            "truly faulty",
            Color::Grey,
            shown
                .iter()
                .map(|step| (step.time, 0.0, if step.inspection.mode == FAULTY { 1.0 } else { 0.0 })),
        )
        .line("p(H)", Color::Green, probability(HEALTHY))
        .line("p(W)", Color::Orange, probability(WORN))
        .line("p(F)", Color::Red, probability(FAULTY))
        .save("machine_health_belief")?;
    let points = sweep.points();
    let trade_off = Figure::new("false alarms per 1000 h", "mean detection delay (h)")
        .line(
            "histogram filter, threshold swept",
            Color::Blue,
            points
                .iter()
                .map(|point| (point.false_alarms_per_1000_hours, point.mean_delay)),
        )
        .dots(
            "thresholds",
            Color::Blue,
            points
                .iter()
                .map(|point| (point.false_alarms_per_1000_hours, point.mean_delay)),
        )
        .save("machine_health_tradeoff")?;
    let reliability = calibration.reliability();
    let diagram = Figure::new("predicted probability", "observed frequency")
        .line("perfect calibration", Color::Black, [(0.0, 0.0), (1.0, 1.0)])
        .line(
            "histogram filter",
            Color::Blue,
            reliability
                .iter()
                .map(|(predicted, observed, _)| (*predicted, *observed)),
        )
        .dots(
            "bins",
            Color::Blue,
            reliability
                .iter()
                .map(|(predicted, observed, _)| (*predicted, *observed)),
        )
        .save("machine_health_calibration")?;
    Ok(vec![readings, belief, trade_off, diagram])
}

/// Fails if the mode probabilities are miscalibrated or the MAP mode is wrong too often.
fn check(calibration: &Calibration) -> Result<(), Box<dyn Error>> {
    let error = calibration.expected_calibration_error();
    // A NaN (nothing recorded) fails too.
    if error.is_nan() || error > MAXIMUM_CALIBRATION_ERROR {
        return Err(format!("expected calibration error {error:.4}, above {MAXIMUM_CALIBRATION_ERROR}").into());
    }
    let accuracy = calibration.accuracy();
    if accuracy.is_nan() || accuracy < MINIMUM_ACCURACY {
        return Err(format!(
            "MAP mode right on {:.1}% of steps, below {:.0}%",
            100.0 * accuracy,
            100.0 * MINIMUM_ACCURACY
        )
        .into());
    }
    Ok(())
}
