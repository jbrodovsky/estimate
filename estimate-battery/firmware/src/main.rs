//! The battery SoC estimator on a Cortex-M4F: replays a recorded drive and reports over
//! semihosting.
//!
//! The recording is run 0 of the desktop example (`cargo run -p estimate-examples --example
//! battery -- --figure` rewrites it): one sample per second of measured current, measured voltage
//! and true SoC, in `f32`, embedded with `include_bytes!`. The binary steps
//! [`SocEstimator<f32>`](estimate_battery::SocEstimator) through it and prints a `row` line every
//! minute of recording, then the error against the true SoC, the estimator's size and, on the
//! target, its cost per step.
//!
//! Built for `thumbv7em-none-eabihf` it is `no_std` and `no_main`, with cortex-m-rt and
//! semihosting, and runs under `qemu-system-arm -machine mps2-an386`. Built for the host it replays
//! the same recording with std and prints the same rows. `--compare FILE` then checks a target run's
//! output against them, which is what CI does.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

use core::fmt::{self, Write};

use estimate::FilterError;
use estimate_battery::{Cell, Estimate, OcvError, Sensors, SocEstimator, samples};
use nalgebra::ComplexField;

/// The recording: run 0 of the desktop example, [`estimate_battery::SAMPLE_BYTES`] per second.
static RECORDING: &[u8] = include_bytes!("../../data/drive.bin");

/// The initial guess and its standard deviation, as in the desktop example: the cell is at 0.90.
const GUESS: (f32, f32) = (0.6, 0.3);
/// One `row` line every this many samples.
const ROW_EVERY: usize = 60;
/// The error counts toward the settled statistics from this sample on, as in the desktop example.
const SETTLED_AFTER: usize = 30;
/// The largest difference allowed between a target run's rows and the host's, in SoC and in its
/// standard deviation.
#[cfg(not(target_os = "none"))]
const TOLERANCE: f32 = 1e-5;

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

/// What a replay accumulates.
#[derive(Clone, Copy, Debug)]
struct Totals {
    /// Samples replayed.
    samples: u32,
    /// The settled SoC errors: sum of squares and count, in `f64` so the sum does not lose them.
    settled: (f64, f64),
    /// The largest settled error magnitude.
    largest: f32,
    /// The last estimate and the true SoC there.
    last: Option<(Estimate<f32>, f32)>,
    /// Clock ticks spent in [`SocEstimator::step`], summed in `f64`: exact below $2^{53}$.
    ticks: f64,
}

// --8<-- [start:replay]
/// Replays the recording through the estimator, writing a `row` line (sample, SoC, its standard
/// deviation) every [`ROW_EVERY`] samples.
fn replay(out: &mut impl Write, clock: &mut impl Clock) -> Result<Totals, Failure> {
    let mut estimator = SocEstimator::<f32>::new(Cell::nmc_3ah()?, &Sensors::nominal(), GUESS.0, GUESS.1)
        .map_err(|error| Failure::Filter(0, error))?;
    let mut totals = Totals {
        samples: 0,
        settled: (0.0, 0.0),
        largest: 0.0,
        last: None,
        ticks: 0.0,
    };
    for (index, sample) in samples(RECORDING).enumerate() {
        let start = clock.now();
        let estimate = estimator.step(sample.current, sample.voltage);
        let end = clock.now();
        let estimate = estimate.map_err(|error| Failure::Filter(index, error))?;
        totals.samples = totals.samples.saturating_add(1);
        totals.ticks += f64::from(clock.ticks(start, end));
        totals.last = Some((estimate, sample.true_soc));
        if index >= SETTLED_AFTER {
            let error = estimate.soc - sample.true_soc;
            totals.settled.0 += f64::from(error) * f64::from(error);
            totals.settled.1 += 1.0;
            totals.largest = totals.largest.max(error.abs());
        }
        if index.is_multiple_of(ROW_EVERY) {
            writeln!(out, "row {index} {} {}", estimate.soc, estimate.soc_deviation())?;
        }
    }
    Ok(totals)
}
// --8<-- [end:replay]

/// Writes the summary after the rows.
fn summarize(out: &mut impl Write, totals: &Totals) -> Result<(), Failure> {
    let (estimate, true_soc) = totals.last.ok_or(Failure::Empty)?;
    let (squares, count) = totals.settled;
    writeln!(out, "samples {}", totals.samples)?;
    writeln!(
        out,
        "settled from sample {SETTLED_AFTER}: SoC RMSE {:.4}%, largest error {:.4}%",
        100.0 * ComplexField::sqrt(squares / count),
        100.0 * totals.largest,
    )?;
    writeln!(
        out,
        "final SoC {:.4} +/- {:.4}, true {true_soc:.4}",
        estimate.soc,
        estimate.soc_deviation()
    )?;
    writeln!(
        out,
        "estimator state {} bytes",
        core::mem::size_of::<SocEstimator<f32>>()
    )?;
    Ok(())
}

/// The bare-metal entry point, timer and output.
#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m::peripheral::SYST;
    use cortex_m::peripheral::syst::SystClkSource;
    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::{Clock, Failure, replay, summarize};

    /// The SysTick reload: its counter is 24 bits wide.
    const RELOAD: u32 = 0x00FF_FFFF;
    /// Instructions in the calibration delay loop.
    const CALIBRATION: u32 = 10_000_000;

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
    /// Replays the recording, then measures the cost per step against a delay loop of known
    /// length.
    fn run() -> Result<(), Failure> {
        let mut out = hio::hstdout().map_err(|()| Failure::Output)?;
        let peripherals = cortex_m::Peripherals::take().ok_or(Failure::Output)?;
        let mut systick = peripherals.SYST;
        systick.set_clock_source(SystClkSource::Core);
        systick.set_reload(RELOAD);
        systick.clear_current();
        systick.enable_counter();
        writeln!(out, "estimate-battery firmware: SoC EKF in f32 on a Cortex-M4F")?;
        let mut clock = SysTick;
        let totals = replay(&mut out, &mut clock)?;
        summarize(&mut out, &totals)?;
        // `delay(n)` runs n / 2 iterations of a two-instruction loop. Under QEMU's `-icount`,
        // SysTick advances in proportion to instructions executed, so the ratio of tick counts
        // is a ratio of instruction counts. On hardware it would be a ratio of cycles to the
        // delay loop's, which is not one instruction per cycle.
        let start = clock.now();
        cortex_m::asm::delay(CALIBRATION);
        let end = clock.now();
        let calibration = clock.ticks(start, end);
        let per_step = f64::from(CALIBRATION) * totals.ticks / (f64::from(calibration) * f64::from(totals.samples));
        writeln!(
            out,
            "SysTick: {:.0} ticks for {} steps, {calibration} for the delay loop",
            totals.ticks, totals.samples
        )?;
        writeln!(out, "instructions per step (QEMU -icount): {per_step:.0}")?;
        Ok(())
    }
    // --8<-- [end:target]
}

/// The host build: replays the recording with std and optionally compares a target run's rows.
#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// No timer on the host; the desktop example reports runtime.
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
    let totals = replay(&mut report, &mut NoClock).map_err(|failure| failure.to_string())?;
    summarize(&mut report, &totals).map_err(|failure| failure.to_string())?;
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

/// A `row` line: sample, SoC and its standard deviation.
#[cfg(not(target_os = "none"))]
type Row = (usize, f32, f32);

/// The `row` lines of a report.
#[cfg(not(target_os = "none"))]
fn rows(report: &str) -> Result<Vec<Row>, Box<dyn std::error::Error>> {
    report
        .lines()
        .filter_map(|line| line.strip_prefix("row "))
        .map(|row| {
            let fields: Vec<&str> = row.split_whitespace().collect();
            match fields.as_slice() {
                [index, soc, deviation] => Ok((index.parse()?, soc.parse()?, deviation.parse()?)),
                _ => Err(format!("malformed row: {row}").into()),
            }
        })
        .collect()
}

/// Fails unless the target's rows match the host's to [`TOLERANCE`].
#[cfg(not(target_os = "none"))]
fn compare(host: &str, target: &str) -> Result<(), Box<dyn std::error::Error>> {
    let (host, target) = (rows(host)?, rows(target)?);
    if host.len() != target.len() {
        return Err(format!("{} rows on the host, {} from the target", host.len(), target.len()).into());
    }
    let mut largest = (0.0_f32, 0.0_f32);
    for (&(index, soc, deviation), &(target_index, target_soc, target_deviation)) in host.iter().zip(&target) {
        if index != target_index {
            return Err(format!("row for sample {index} on the host, {target_index} from the target").into());
        }
        largest = (
            largest.0.max((soc - target_soc).abs()),
            largest.1.max((deviation - target_deviation).abs()),
        );
    }
    println!(
        "target matches host on {} rows: SoC within {:.1e}, deviation within {:.1e} (tolerance {TOLERANCE:.0e})",
        host.len(),
        largest.0,
        largest.1,
    );
    if largest.0 > TOLERANCE || largest.1 > TOLERANCE {
        return Err("the target's estimates differ from the host's".into());
    }
    Ok(())
}
