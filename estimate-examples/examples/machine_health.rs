//! Machine health monitoring with the histogram filter: exact discrete Bayes over three modes.
//!
//! A machine is healthy, worn or faulty. It only degrades, and a repair returns it to healthy.
//! Each hour an inspection reads the RMS vibration, whose log is Gaussian at a level set by the
//! mode; the levels overlap, so one reading is ambiguous. The histogram filter keeps the exact
//! posterior over the three modes, in a fixed-size array with no allocation, and an alarm goes up
//! when $p(m_k = \mathrm{F}) > \tau$. See `docs/examples/machine-health.md` for the model.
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

/// The filter: three cells of $\log p(m_k = j)$ in a fixed-size array, so no allocator.
type HealthFilter = HistogramFilter<f64, HistogramArray<f64, MODE_COUNT>>;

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

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 36,
        runs: 50,
        steps: 5000,
        figure: false,
    })?;
    // --8<-- [start:models]
    let degradation = Degradation::new(HEALTHY_TO_WORN, WORN_TO_FAULTY, HEALTHY_TO_FAULTY)?;
    let levels = VibrationLevels {
        means: LEVEL_MEANS,
        deviations: [LEVEL_DEVIATION; MODE_COUNT],
    };
    // --8<-- [end:models]

    let mut simulator = Simulator::new(options.seed);
    let mut mode_generator = StdRng::seed_from_u64(options.seed ^ MODE_SEED_OFFSET);
    let mut metrics = MonteCarlo::new(options.runs, options.steps);
    let mut calibration = Calibration::default();
    let mut sweep = AlarmSweep::new(&THRESHOLDS);
    let mut run_zero = Vec::new();
    for run in 0..options.runs {
        let history = simulate(
            &degradation,
            &levels,
            options.steps,
            &mut simulator,
            &mut mode_generator,
        )?;
        let mut csv = Csv::create("machine_health", &format!("run-{run}.csv"), &Step::COLUMNS)?;
        let mut truth = Vec::with_capacity(history.len());
        let mut fault_probability = Vec::with_capacity(history.len());
        // --8<-- [start:filter]
        // A new machine: certainly healthy.
        let mut filter: HealthFilter = HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])?;
        for (index, inspection) in history.iter().enumerate() {
            metrics.time(|| {
                filter.predict(&degradation, &inspection.maintenance)?;
                filter.update(&levels, &inspection.log_rms)
            })?;
            let probabilities = [
                filter.probability(HEALTHY)?,
                filter.probability(WORN)?,
                filter.probability(FAULTY)?,
            ];
            let map = filter.most_probable_cell();
            // --8<-- [end:filter]
            calibration.record(&probabilities, inspection.mode)?;
            truth.push(inspection.mode);
            let [_, _, faulty] = probabilities;
            fault_probability.push(faulty);
            let step = Step {
                time: hours(index)?,
                inspection: *inspection,
                probabilities,
                map,
            };
            csv.row(&step.row())?;
            if run == 0 {
                run_zero.push(step);
            }
        }
        sweep.record_run(&truth, &fault_probability, TIME_STEP)?;
        csv.finish()?;
    }

    let summary = metrics.summary("histogram");
    println!("{}\n{summary}", Summary::HEADER);
    println!("(RMSE, NEES and NIS do not apply to a discrete mode; calibration and detection below)");
    println!(
        "\nmode probabilities over {} runs of {} hours:",
        options.runs, options.steps
    );
    print!("{calibration}");
    println!(
        "\ndetection of F: {} fault episodes, alarm when p(F) > threshold",
        sweep.episodes()
    );
    print!("{sweep}");
    match sweep.at_false_alarm_rate(FALSE_ALARM_BUDGET) {
        Some(best) => println!(
            "fastest detection at <= {FALSE_ALARM_BUDGET} false alarm per 1000 h: threshold {}, mean delay {:.1} h, \
             {:.2} false alarms per 1000 h",
            best.threshold, best.mean_delay, best.false_alarms_per_1000_hours
        ),
        None => {
            println!("no threshold stays within {FALSE_ALARM_BUDGET} false alarm per 1000 h with a fault to detect");
        }
    }
    print_timeline(&run_zero);
    if options.figure {
        for path in figures(&run_zero, &sweep, &calibration)? {
            println!("figure: {}", path.display());
        }
    }
    check(&calibration)
}

/// Simulates one machine history: the mode jumps by $\Pi$, and a faulty machine breaks down after
/// `BREAKDOWN_HOURS` and is repaired, a known input. The alarm never triggers the repair, so one
/// history serves every threshold.
fn simulate(
    degradation: &Degradation,
    levels: &VibrationLevels,
    steps: u32,
    simulator: &mut Simulator,
    mode_generator: &mut StdRng,
) -> Result<Vec<Inspection>, Box<dyn Error>> {
    let mut history = Vec::with_capacity(usize::try_from(steps)?);
    let mut mode = HEALTHY;
    let mut faulty_hours = 0_u32;
    for _ in 0..steps {
        let maintenance = if faulty_hours >= BREAKDOWN_HOURS {
            Maintenance::Repair
        } else {
            Maintenance::Run
        };
        mode = degradation.sample(mode, maintenance, mode_generator.random::<f64>())?;
        faulty_hours = if mode == FAULTY {
            faulty_hours.saturating_add(1)
        } else {
            0
        };
        let level = LEVEL_MEANS.get(mode).ok_or("mode out of range")?;
        let deviation = levels.deviations.get(mode).ok_or("mode out of range")?;
        history.push(Inspection {
            maintenance,
            mode,
            log_rms: level + deviation * simulator.standard_normal(),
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
