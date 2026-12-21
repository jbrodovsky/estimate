//! The battery SoC estimators on a Cortex-M4F: replays a recorded drive and reports over
//! semihosting.
//!
//! The recording is run 0 of the desktop example (`cargo run -p estimate-examples --example
//! battery -- --figure` rewrites it): one sample per second of measured current, measured voltage
//! and true SoC, in `f32`, embedded with `include_bytes!`. The binary steps four estimators through
//! it, all in `f32`: [`SocEstimator`] under the EKF (`ekf`) and the UKF (`ukf`), and the augmented
//! [`AgingEstimator`], which also tracks $R_0$ and the capacity, under both (`aging-ekf`,
//! `aging-ukf`). For each it prints a `row` line every minute of recording, then the error against
//! the true SoC, the estimator's size and, on the target, its cost per step.
//!
//! Built for `thumbv7em-none-eabihf` it is `no_std` and `no_main`, with cortex-m-rt and
//! semihosting, and runs under `qemu-system-arm -machine mps2-an386`. Built for the host it replays
//! the same recording with std and prints the same rows. `--compare FILE` then checks a target run's
//! output against them, which is what CI does.
//!
//! Built with `ESTIMATE_BATTERY_FILTER` set to one estimator's name, the binary runs that one alone,
//! so that each estimator's flash footprint can be measured (`just firmware-footprint`).

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

use core::fmt::{self, Write};

use estimate::FilterError;
use estimate::filter::{Predict, Update};
use estimate::gaussian::{GaussianReport, Ukf};
use estimate::model::LinearProcess;
use estimate_examples::battery::{
    Aging, AgingEstimate, AgingEstimator, AgingProcess, AgingVoltage, Cell, Estimate, GaussianFilter, OcvError,
    Sensors, SocEstimator, TerminalVoltage, samples,
};
use nalgebra::{ComplexField, U1, U2, Vector2, Vector4};

/// The recording: run 0 of the desktop example, [`estimate_examples::battery::SAMPLE_BYTES`] per second.
static RECORDING: &[u8] = include_bytes!("../../data/drive.bin");

/// The initial guess and its standard deviation, as in the desktop example: the cell is at 0.90.
const GUESS: (f32, f32) = (0.6, 0.3);
/// One `row` line every this many samples.
const ROW_EVERY: usize = 60;
/// The error counts toward the settled statistics from this sample on, as in the desktop example.
const SETTLED_AFTER: usize = 30;
/// The largest difference allowed between a target run's rows and the host's, relative to the
/// value where it exceeds 1.
#[cfg(not(target_os = "none"))]
const TOLERANCE: f32 = 1e-5;

/// The one estimator to build, if `ESTIMATE_BATTERY_FILTER` names one at build time.
const SELECTED: Option<&str> = option_env!("ESTIMATE_BATTERY_FILTER");
/// The estimators' names, in the order they run.
const NAMES: [&str; 4] = ["ekf", "ukf", "aging-ekf", "aging-ukf"];

/// Whether two byte strings are equal, in a `const` context.
const fn equal(first: &[u8], second: &[u8]) -> bool {
    match (first.split_first(), second.split_first()) {
        (None, None) => true,
        (Some((head, rest)), Some((other_head, other_rest))) => *head == *other_head && equal(rest, other_rest),
        _ => false,
    }
}

/// Whether the estimator called `name` is built: every one, unless one is selected.
const fn built(name: &str) -> bool {
    match SELECTED {
        None => true,
        Some(selected) => equal(selected.as_bytes(), name.as_bytes()),
    }
}

/// Why a replay stopped.
#[derive(Debug)]
enum Failure {
    /// The cell's OCV table was rejected.
    Cell(OcvError),
    /// A filter step failed.
    Filter(usize, FilterError),
    /// Writing the report failed.
    Output,
    /// The recording holds no samples.
    Empty,
    /// `ESTIMATE_BATTERY_FILTER` names no estimator.
    UnknownFilter,
}

impl From<OcvError> for Failure {
    fn from(error: OcvError) -> Self {
        Self::Cell(error)
    }
}

impl From<fmt::Error> for Failure {
    fn from(_: fmt::Error) -> Self {
        Self::Output
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cell(error) => write!(formatter, "cell: {error}"),
            Self::Filter(index, error) => write!(formatter, "sample {index}: {error}"),
            Self::Output => formatter.write_str("could not write the report"),
            Self::Empty => formatter.write_str("the recording is empty"),
            Self::UnknownFilter => {
                formatter.write_str("ESTIMATE_BATTERY_FILTER must be ekf, ukf, aging-ekf or aging-ukf")
            }
        }
    }
}

/// A free-running timer, for the cost per step.
trait Clock {
    /// The current timestamp.
    fn now(&mut self) -> u32;
    /// The ticks from `start` to `end`.
    fn ticks(&self, start: u32, end: u32) -> u32;
}

/// What one step of an estimator reports.
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// The state of charge.
    soc: f32,
    /// Its standard deviation.
    soc_deviation: f32,
    /// $R_0$ in ohms and the capacity in ampere-hours, from an estimator that tracks them.
    parameters: Option<(f32, f32)>,
}

/// An estimator the firmware replays the recording through.
trait Replayed: Sized {
    /// What one step returns.
    type Estimate: Copy;
    /// Starts it from the guess.
    fn start() -> Result<Self, Failure>;
    /// Takes one sample: the work that is timed.
    fn step(&mut self, current: f32, voltage: f32) -> Result<Self::Estimate, FilterError>;
    /// The state of charge in an estimate.
    fn soc(estimate: &Self::Estimate) -> f32;
    /// What is reported of an estimate, outside the timed step.
    fn reading(estimate: &Self::Estimate) -> Reading;
}

impl<F> Replayed for SocEstimator<f32, F>
where
    F: GaussianFilter<Vector2<f32>>
        + Predict<LinearProcess<f32, U2, U1>>
        + for<'a> Update<TerminalVoltage<'a, f32>, Report = GaussianReport<f32, U1>>,
{
    type Estimate = Estimate<f32>;

    fn start() -> Result<Self, Failure> {
        Self::new(Cell::nmc_3ah()?, &Sensors::nominal(), GUESS.0, GUESS.1).map_err(|error| Failure::Filter(0, error))
    }

    fn step(&mut self, current: f32, voltage: f32) -> Result<Self::Estimate, FilterError> {
        Self::step(self, current, voltage)
    }

    fn soc(estimate: &Self::Estimate) -> f32 {
        estimate.soc
    }

    fn reading(estimate: &Self::Estimate) -> Reading {
        Reading {
            soc: estimate.soc,
            soc_deviation: estimate.soc_deviation(),
            parameters: None,
        }
    }
}

impl<F> Replayed for AgingEstimator<f32, F>
where
    F: GaussianFilter<Vector4<f32>>
        + Predict<AgingProcess<f32>>
        + for<'a> Update<AgingVoltage<'a, f32>, Report = GaussianReport<f32, U1>>,
{
    type Estimate = AgingEstimate<f32>;

    fn start() -> Result<Self, Failure> {
        Self::new(
            Cell::nmc_3ah()?,
            &Sensors::nominal(),
            &Aging::nominal(),
            GUESS.0,
            GUESS.1,
        )
        .map_err(|error| Failure::Filter(0, error))
    }

    fn step(&mut self, current: f32, voltage: f32) -> Result<Self::Estimate, FilterError> {
        Self::step(self, current, voltage)
    }

    fn soc(estimate: &Self::Estimate) -> f32 {
        estimate.soc
    }

    fn reading(estimate: &Self::Estimate) -> Reading {
        Reading {
            soc: estimate.soc,
            soc_deviation: estimate.soc_deviation(),
            parameters: Some((estimate.series_resistance, estimate.capacity() / 3600.0)),
        }
    }
}

/// What a replay accumulates.
#[derive(Clone, Copy, Debug)]
struct Totals {
    /// The estimator's name.
    name: &'static str,
    /// Its size in bytes.
    state_bytes: usize,
    /// Samples replayed.
    samples: u32,
    /// The settled SoC errors: sum of squares and count, in `f64` so the sum does not lose them.
    settled: (f64, f64),
    /// The largest settled error magnitude.
    largest: f32,
    /// The last reading and the true SoC there.
    last: Option<(Reading, f32)>,
    /// Clock ticks spent in the estimator's step, summed in `f64`: exact below $2^{53}$.
    ticks: f64,
}

// --8<-- [start:replay]
/// Replays the recording through one estimator, writing a `row` line (name, sample, SoC, its
/// standard deviation, and $R_0$ and the capacity if it tracks them) every [`ROW_EVERY`] samples.
fn replay<E: Replayed>(name: &'static str, out: &mut impl Write, clock: &mut impl Clock) -> Result<Totals, Failure> {
    let mut estimator = E::start()?;
    let mut totals = Totals {
        name,
        state_bytes: core::mem::size_of::<E>(),
        samples: 0,
        settled: (0.0, 0.0),
        largest: 0.0,
        last: None,
        ticks: 0.0,
    };
    let mut last = None;
    for (index, sample) in samples(RECORDING).enumerate() {
        let start = clock.now();
        let estimate = estimator.step(sample.current, sample.voltage);
        let end = clock.now();
        let estimate = estimate.map_err(|error| Failure::Filter(index, error))?;
        totals.samples = totals.samples.saturating_add(1);
        totals.ticks += f64::from(clock.ticks(start, end));
        last = Some((estimate, sample.true_soc));
        if index >= SETTLED_AFTER {
            let error = E::soc(&estimate) - sample.true_soc;
            totals.settled.0 += f64::from(error) * f64::from(error);
            totals.settled.1 += 1.0;
            totals.largest = totals.largest.max(error.abs());
        }
        if index.is_multiple_of(ROW_EVERY) {
            let reading = E::reading(&estimate);
            write!(out, "row {name} {index} {} {}", reading.soc, reading.soc_deviation)?;
            if let Some((series_resistance, capacity)) = reading.parameters {
                write!(out, " {series_resistance} {capacity}")?;
            }
            writeln!(out)?;
        }
    }
    totals.last = last.map(|(estimate, true_soc)| (E::reading(&estimate), true_soc));
    Ok(totals)
}
// --8<-- [end:replay]

/// Writes one estimator's summary after its rows.
fn summarize(out: &mut impl Write, totals: &Totals) -> Result<(), Failure> {
    let name = totals.name;
    let (reading, true_soc) = totals.last.ok_or(Failure::Empty)?;
    let (squares, count) = totals.settled;
    writeln!(out, "{name}: samples {}", totals.samples)?;
    writeln!(
        out,
        "{name}: settled from sample {SETTLED_AFTER}: SoC RMSE {:.4}%, largest error {:.4}%",
        100.0 * ComplexField::sqrt(squares / count),
        100.0 * totals.largest,
    )?;
    write!(
        out,
        "{name}: final SoC {:.4} +/- {:.4}, true {true_soc:.4}",
        reading.soc, reading.soc_deviation
    )?;
    if let Some((series_resistance, capacity)) = reading.parameters {
        write!(
            out,
            "; R0 {:.2} mOhm, capacity {capacity:.3} Ah",
            1000.0 * series_resistance
        )?;
    }
    writeln!(out)?;
    writeln!(out, "{name}: estimator state {} bytes", totals.state_bytes)?;
    Ok(())
}

/// Replays and summarizes one estimator.
fn report<E: Replayed>(name: &'static str, out: &mut impl Write, clock: &mut impl Clock) -> Result<Totals, Failure> {
    let totals = replay::<E>(name, out, clock)?;
    summarize(out, &totals)?;
    Ok(totals)
}

// --8<-- [start:estimators]
/// Replays the recording through every estimator built, one after another.
fn replay_all(out: &mut impl Write, clock: &mut impl Clock) -> Result<[Option<Totals>; 4], Failure> {
    let [ekf, ukf, aging_ekf, aging_ukf] = NAMES;
    let extended = if built(ekf) {
        Some(report::<SocEstimator<f32>>(ekf, out, clock)?)
    } else {
        None
    };
    let unscented = if built(ukf) {
        Some(report::<SocEstimator<f32, Ukf<Vector2<f32>>>>(ukf, out, clock)?)
    } else {
        None
    };
    let aging_extended = if built(aging_ekf) {
        Some(report::<AgingEstimator<f32>>(aging_ekf, out, clock)?)
    } else {
        None
    };
    let aging_unscented = if built(aging_ukf) {
        Some(report::<AgingEstimator<f32, Ukf<Vector4<f32>>>>(aging_ukf, out, clock)?)
    } else {
        None
    };
    let totals = [extended, unscented, aging_extended, aging_unscented];
    if totals.iter().all(Option::is_none) {
        return Err(Failure::UnknownFilter);
    }
    Ok(totals)
}
// --8<-- [end:estimators]

/// The bare-metal entry point, timer and output.
#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m::peripheral::SYST;
    use cortex_m::peripheral::syst::SystClkSource;
    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::{Clock, Failure, replay_all};

    /// The SysTick reload: its counter is 24 bits wide.
    const RELOAD: u32 = 0x00FF_FFFF;
    /// Iterations of the calibration delay loop.
    const CALIBRATION: u32 = 10_000_000;
    /// Instructions in one iteration of `cortex_m::asm::delay`: a `subs` and a `bne`.
    const INSTRUCTIONS_PER_ITERATION: f64 = 2.0;

    /// SysTick, counting down from [`RELOAD`] at the core clock.
    struct SysTick;

    impl Clock for SysTick {
        fn now(&mut self) -> u32 {
            SYST::get_current()
        }

        fn ticks(&self, start: u32, end: u32) -> u32 {
            start.wrapping_sub(end) & RELOAD
        }
    }

    #[entry]
    fn main() -> ! {
        let status = match run() {
            Ok(()) => debug::EXIT_SUCCESS,
            Err(failure) => {
                if let Ok(mut out) = hio::hstderr() {
                    let _ = writeln!(out, "error: {failure}");
                }
                debug::EXIT_FAILURE
            }
        };
        debug::exit(status);
        loop {
            cortex_m::asm::wfi();
        }
    }

    // --8<-- [start:target]
    /// Replays the recording through each estimator, then measures their cost per step against a
    /// delay loop of known length.
    fn run() -> Result<(), Failure> {
        let mut out = hio::hstdout().map_err(|()| Failure::Output)?;
        let peripherals = cortex_m::Peripherals::take().ok_or(Failure::Output)?;
        let mut systick = peripherals.SYST;
        systick.set_clock_source(SystClkSource::Core);
        systick.set_reload(RELOAD);
        systick.clear_current();
        systick.enable_counter();
        writeln!(out, "estimate-battery firmware: SoC estimators in f32 on a Cortex-M4F")?;
        let mut clock = SysTick;
        let reports = replay_all(&mut out, &mut clock)?;
        // `delay(n)` runs n iterations of a two-instruction loop. Under QEMU's `-icount`,
        // SysTick advances in proportion to instructions executed, so the ratio of tick counts
        // is a ratio of instruction counts. On hardware it would be a ratio of cycles to the
        // delay loop's, which is not one instruction per cycle.
        let start = clock.now();
        cortex_m::asm::delay(CALIBRATION);
        let end = clock.now();
        let calibration = clock.ticks(start, end);
        writeln!(out, "SysTick: {calibration} ticks for the delay loop")?;
        for totals in reports.iter().flatten() {
            let instructions_per_tick = INSTRUCTIONS_PER_ITERATION * f64::from(CALIBRATION) / f64::from(calibration);
            let per_step = instructions_per_tick * totals.ticks / f64::from(totals.samples);
            writeln!(
                out,
                "{}: {:.0} ticks for {} steps, instructions per step (QEMU -icount): {per_step:.0}",
                totals.name, totals.ticks, totals.samples
            )?;
        }
        Ok(())
    }
    // --8<-- [end:target]
}

/// The host build: replays the recording with std and optionally compares a target run's rows.
#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// No timer on the host; the desktop examples report runtime.
    struct NoClock;

    impl Clock for NoClock {
        fn now(&mut self) -> u32 {
            0
        }

        fn ticks(&self, _start: u32, _end: u32) -> u32 {
            0
        }
    }

    let mut report = String::new();
    replay_all(&mut report, &mut NoClock).map_err(|failure| failure.to_string())?;
    print!("{report}");
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, path] = arguments.as_slice()
        && flag == "--compare"
    {
        let target = std::fs::read_to_string(path)?;
        compare(&report, &target)?;
    } else if !arguments.is_empty() {
        return Err("usage: estimate-battery-firmware [--compare FILE]".into());
    }
    Ok(())
}

/// A `row` line: estimator, sample, then SoC, its standard deviation and any parameters.
#[cfg(not(target_os = "none"))]
type Row = (String, usize, Vec<f32>);

/// The `row` lines of a report.
#[cfg(not(target_os = "none"))]
fn rows(report: &str) -> Result<Vec<Row>, Box<dyn std::error::Error>> {
    report
        .lines()
        .filter_map(|line| line.strip_prefix("row "))
        .map(|row| {
            let fields: Vec<&str> = row.split_whitespace().collect();
            match fields.as_slice() {
                [name, index, values @ ..] if !values.is_empty() => Ok((
                    (*name).to_owned(),
                    index.parse()?,
                    values.iter().map(|value| value.parse()).collect::<Result<_, _>>()?,
                )),
                _ => Err(format!("malformed row: {row}").into()),
            }
        })
        .collect()
}

/// Fails unless the target's rows match the host's to [`TOLERANCE`], relative to values above 1.
#[cfg(not(target_os = "none"))]
fn compare(host: &str, target: &str) -> Result<(), Box<dyn std::error::Error>> {
    let (host, target) = (rows(host)?, rows(target)?);
    if host.len() != target.len() {
        return Err(format!("{} rows on the host, {} from the target", host.len(), target.len()).into());
    }
    let mut largest = 0.0_f32;
    for ((name, index, values), (target_name, target_index, target_values)) in host.iter().zip(&target) {
        let same_row = name == target_name && index == target_index;
        if !same_row || values.len() != target_values.len() {
            return Err(format!(
                "{name} row for sample {index} on the host, {target_name} {target_index} from the target"
            )
            .into());
        }
        for (value, target_value) in values.iter().zip(target_values) {
            largest = largest.max((value - target_value).abs() / value.abs().max(1.0));
        }
    }
    println!(
        "target matches host on {} rows: largest difference {largest:.1e} (tolerance {TOLERANCE:.0e})",
        host.len(),
    );
    if largest > TOLERANCE {
        return Err("the target's estimates differ from the host's".into());
    }
    Ok(())
}
