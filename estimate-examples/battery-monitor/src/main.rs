//! The battery charge monitor on a Nucleo-F446RE.
//!
//! Once a second it reads an INA226 over I2C, steps the estimator, and prints the state of charge
//! on the board's USB serial port at 115200 baud. A watchdog restarts the chip if a second goes by
//! too slowly, or if anything fails that the monitor cannot carry on from.
//!
//! Built for the host, the binary prints what the firmware should print for the recorded drive in
//! `estimate-examples/data/drive.bin`. `--silent FROM TO` disconnects the sensor between those two
//! seconds, and `--compare FILE` checks a saved serial log against the result.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

/// The firmware: pins, timer, watchdog and serial port.
#[cfg(target_os = "none")]
mod target {
    use core::fmt::{self, Write};
    use core::panic::PanicInfo;

    use battery_monitor::{Ina226, Monitor, SHUNT_RESISTANCE};
    use cortex_m_rt::entry;
    use embassy_executor::Executor;
    use embassy_stm32::i2c::{self, I2c};
    use embassy_stm32::mode::Blocking;
    use embassy_stm32::usart::{self, UartTx};
    use embassy_stm32::wdg::IndependentWatchdog;
    use embassy_time::{Duration, Ticker};
    use static_cell::StaticCell;

    /// The watchdog restarts the chip after this long without a completed second, in microseconds.
    const WATCHDOG_TIMEOUT: u32 = 4_000_000;

    /// The serial port, as somewhere to `write!` to.
    struct Serial(UartTx<'static, Blocking>);

    impl Write for Serial {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            self.0.blocking_write(text.as_bytes()).map_err(|_| fmt::Error)
        }
    }

    /// A panic restarts the chip.
    #[panic_handler]
    fn panic(_: &PanicInfo<'_>) -> ! {
        cortex_m::peripheral::SCB::sys_reset()
    }

    // --8<-- [start:firmware]
    /// Starts Embassy's executor, which sleeps the core whenever the monitor is waiting.
    ///
    /// `#[embassy_executor::main]` writes this function for you. It is spelled out because the
    /// macro's output does not pass this workspace's lints.
    #[entry]
    fn main() -> ! {
        static EXECUTOR: StaticCell<Executor> = StaticCell::new();
        EXECUTOR.init(Executor::new()).run(|spawner| {
            if let Ok(task) = monitor_battery() {
                spawner.spawn(task);
            }
        })
    }

    /// Reads, estimates and reports, once a second.
    #[embassy_executor::task]
    async fn monitor_battery() {
        let board = embassy_stm32::init(embassy_stm32::Config::default());
        let mut watchdog = IndependentWatchdog::new(board.IWDG, WATCHDOG_TIMEOUT);
        watchdog.unleash();

        // USART2 goes to the ST-LINK, which is the USB serial port on the computer.
        let Ok(transmitter) = UartTx::new_blocking(board.USART2, board.PA2, usart::Config::default()) else {
            return;
        };
        let mut serial = Serial(transmitter);

        // The INA226 on the Arduino header: SCL on D15 (PB8), SDA on D14 (PB9).
        let mut settings = i2c::Config::default();
        settings.timeout = Duration::from_millis(100);
        let bus = I2c::new_blocking(board.I2C1, board.PB8, board.PB9, settings);
        let mut sensor = Ina226::new(bus, SHUNT_RESISTANCE);

        let mut monitor = match Monitor::new() {
            Ok(monitor) => monitor,
            Err(error) => {
                let _ = writeln!(serial, "error: {error}");
                return;
            }
        };
        let _ = writeln!(serial, "estimate battery monitor");

        // Start the sensor measuring. If it does not answer now, the loop tries again.
        let _ = sensor.read();
        let mut every_second = Ticker::every(Duration::from_secs(1));
        loop {
            every_second.next().await;
            match monitor.step(sensor.read().ok()) {
                Ok(report) => {
                    let _ = writeln!(serial, "{report}");
                    // Only a completed second keeps the watchdog away.
                    watchdog.pet();
                }
                Err(error) => {
                    let _ = writeln!(serial, "error: {error}");
                }
            }
        }
    }
    // --8<-- [end:firmware]
}

/// The reference: what the firmware should print for the recorded drive.
#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use battery_monitor::{Ina226, Monitor, Reading, SHUNT_RESISTANCE, SimulatedIna226};
    use estimate_examples::battery::samples;

    const USAGE: &str = "usage: estimate-battery-monitor [--silent FROM TO] [--compare FILE]";
    let mut silent = 0..0;
    let mut log = None;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--silent" => {
                silent = arguments.next().ok_or(USAGE)?.parse::<usize>()?..arguments.next().ok_or(USAGE)?.parse()?;
            }
            "--compare" => log = Some(std::fs::read_to_string(arguments.next().ok_or(USAGE)?)?),
            _ => return Err(USAGE.into()),
        }
    }

    let mut monitor = Monitor::new()?;
    let resting = Reading {
        current: 0.0,
        voltage: 0.0,
    };
    let mut sensor = Ina226::new(SimulatedIna226::new(resting, SHUNT_RESISTANCE), SHUNT_RESISTANCE);
    // Start the sensor measuring, as the firmware does.
    let _ = sensor.read();
    let mut expected = Vec::new();
    for (second, sample) in samples(include_bytes!("../../data/drive.bin")).enumerate() {
        sensor.bus_mut().connected = !silent.contains(&second);
        sensor.bus_mut().measure(Reading {
            current: sample.current,
            voltage: sample.voltage,
        });
        let report = monitor.step(sensor.read().ok())?;
        expected.push(report.to_string());
    }

    let Some(log) = log else {
        for line in expected {
            println!("{line}");
        }
        return Ok(());
    };
    let printed: Vec<&str> = log.lines().filter(|line| line.starts_with("soc ")).collect();
    if printed.is_empty() || printed.len() > expected.len() {
        return Err(format!(
            "the log has {} seconds, expected 1 to {}",
            printed.len(),
            expected.len()
        )
        .into());
    }
    for (second, (printed, expected)) in printed.iter().zip(&expected).enumerate() {
        if printed != expected {
            return Err(format!("second {second}: the firmware printed `{printed}`, expected `{expected}`").into());
        }
    }
    println!("the firmware matches the host on all {} seconds", printed.len());
    Ok(())
}
