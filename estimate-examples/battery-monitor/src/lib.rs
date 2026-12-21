//! A battery charge monitor: an INA226 sensor and the SoC estimator, once a second.
//!
//! Everything here runs on any chip and on the host. The board is in `main.rs`: which pins, which
//! timer, and where the report goes.
//!
//! - [`Ina226`] reads current and voltage over any [`embedded_hal::i2c::I2c`] bus.
//! - [`Monitor`] steps the estimator, and carries on when the sensor does not answer.
//! - [`SimulatedIna226`] stands in for the bus and the sensor on the host.
//!
//! # Examples
//!
//! ```
//! use battery_monitor::{Ina226, Monitor, Reading, SHUNT_RESISTANCE, SimulatedIna226};
//!
//! let bus = SimulatedIna226::new(Reading { current: 1.5, voltage: 3.9 }, SHUNT_RESISTANCE);
//! let mut sensor = Ina226::new(bus, SHUNT_RESISTANCE);
//! // The first call starts the sensor measuring; readings come from then on.
//! assert!(sensor.read().is_err());
//! sensor.bus_mut().measure(Reading { current: 1.5, voltage: 3.9 });
//! let mut monitor = Monitor::new()?;
//! let report = monitor.step(sensor.read().ok())?;
//! assert!(report.soc > 0.0 && report.soc < 1.0);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```

#![cfg_attr(not(test), no_std)]

use core::fmt;

use embedded_hal::i2c::{ErrorKind, ErrorType, I2c, NoAcknowledgeSource, Operation};
use estimate::FilterError;
use estimate::covariance::Covariance;
use estimate::gaussian::Ukf;
use estimate_examples::battery::{Cell, OcvError, Sensors, SocEstimator};
use nalgebra::{ComplexField, Vector2};

/// The shunt resistor, in ohms: 10 mΩ, which measures up to 8.19 A.
pub const SHUNT_RESISTANCE: f32 = 0.010;

/// The INA226's bus address with both address pins tied to ground.
const ADDRESS: u8 = 0x40;
/// The register that sets averaging, conversion times and mode.
const CONFIGURATION_REGISTER: u8 = 0x00;
/// The voltage across the shunt, signed, 2.5 µV per bit.
const SHUNT_VOLTAGE_REGISTER: u8 = 0x01;
/// The voltage at the battery, 1.25 mV per bit.
const BUS_VOLTAGE_REGISTER: u8 = 0x02;
/// Alert settings and flags.
const ALERT_REGISTER: u8 = 0x06;
/// Set in the alert register by a new pair of voltages, and cleared by reading it.
const CONVERSION_READY: u16 = 1 << 3;
/// Reads [`MANUFACTURER`].
const MANUFACTURER_REGISTER: u8 = 0xFE;
/// Reads [`DIE`], apart from its lowest four bits.
const DIE_REGISTER: u8 = 0xFF;
/// "TI" in ASCII.
const MANUFACTURER: u16 = 0x5449;
/// The INA226. The lowest four bits vary with the die's origin and revision.
const DIE: u16 = 0x2260;
/// The part of the die register that names the chip.
const DIE_MASK: u16 = 0xFFF0;
/// Continuous conversion of both voltages, 1.1 ms each, averaged 256 times: a new pair every
/// 0.56 s, so each reading averages over about half of the sample period.
const CONFIGURATION: u16 = 0x4000 | (0b101 << 9) | (0b100 << 6) | (0b100 << 3) | 0b111;
/// Volts per bit of the shunt voltage register.
const SHUNT_VOLTAGE_STEP: f32 = 2.5e-6;
/// Volts per bit of the bus voltage register.
const BUS_VOLTAGE_STEP: f32 = 1.25e-3;

/// The state of charge assumed at power-on, and its standard deviation: almost no information.
const INITIAL_SOC: (f32, f32) = (0.6, 0.3);
/// How far the load may move from the last current measured while the sensor is silent, in amperes.
const HELD_CURRENT_DEVIATION: f32 = 2.0;

/// The battery's current and terminal voltage at one instant.
///
/// # Examples
///
/// ```
/// let resting = battery_monitor::Reading { current: 0.0, voltage: 3.7 };
/// assert!(resting.current.abs() < f32::EPSILON);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// The current, in amperes, positive on discharge.
    pub current: f32,
    /// The terminal voltage, in volts.
    pub voltage: f32,
}

/// Why the sensor gave no reading.
///
/// # Examples
///
/// ```
/// use battery_monitor::SensorError;
/// use embedded_hal::i2c::ErrorKind;
///
/// let error: SensorError<ErrorKind> = SensorError::WrongChip;
/// assert_eq!(error.to_string(), "the chip at this address is not an INA226");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorError<E> {
    /// The bus failed, or nothing answered.
    Bus(E),
    /// Another chip answered at the INA226's address.
    WrongChip,
    /// The chip answers, but has measured nothing new since the last reading.
    NotReady,
}

impl<E: fmt::Debug> fmt::Display for SensorError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bus(error) => write!(formatter, "I2C: {error:?}"),
            Self::WrongChip => formatter.write_str("the chip at this address is not an INA226"),
            Self::NotReady => formatter.write_str("no new measurement yet"),
        }
    }
}

impl<E: fmt::Debug> core::error::Error for SensorError<E> {}

/// An INA226 current and voltage monitor on an I2C bus.
///
/// The current is the shunt's voltage over its resistance, by Ohm's law, so the chip's own
/// calibration register is not used.
///
/// # Examples
///
/// ```
/// use battery_monitor::{Ina226, Reading, SensorError, SimulatedIna226};
///
/// let bus = SimulatedIna226::new(Reading { current: -2.0, voltage: 4.0 }, 0.010);
/// let mut sensor = Ina226::new(bus, 0.010);
/// assert_eq!(sensor.read(), Err(SensorError::NotReady));
/// sensor.bus_mut().measure(Reading { current: -2.0, voltage: 4.0 });
/// let reading = sensor.read()?;
/// assert!((reading.current + 2.0).abs() < 1e-3);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Ina226<B> {
    bus: B,
    shunt_resistance: f32,
    configured: bool,
}

impl<B: I2c> Ina226<B> {
    /// The sensor at address `0x40`, not yet contacted.
    ///
    /// # Arguments
    ///
    /// * `bus` - The I2C bus it is on.
    /// * `shunt_resistance` - The shunt resistor, in ohms.
    ///
    /// # Returns
    ///
    /// The driver. The first [`Ina226::read`] configures the chip.
    ///
    /// # Examples
    ///
    /// ```
    /// use battery_monitor::{Ina226, Reading, SensorError, SimulatedIna226};
    ///
    /// let bus = SimulatedIna226::new(Reading { current: 0.0, voltage: 3.7 }, 0.010);
    /// assert_eq!(Ina226::new(bus, 0.010).read(), Err(SensorError::NotReady));
    /// ```
    pub const fn new(bus: B, shunt_resistance: f32) -> Self {
        Self {
            bus,
            shunt_resistance,
            configured: false,
        }
    }

    /// The bus the sensor is on.
    ///
    /// # Returns
    ///
    /// The bus, for another device on it, or to change a simulated one.
    ///
    /// # Examples
    ///
    /// ```
    /// use battery_monitor::{Ina226, Reading, SimulatedIna226};
    ///
    /// let resting = Reading { current: 0.0, voltage: 3.7 };
    /// let mut sensor = Ina226::new(SimulatedIna226::new(resting, 0.010), 0.010);
    /// assert!(sensor.bus_mut().connected);
    /// ```
    pub const fn bus_mut(&mut self) -> &mut B {
        &mut self.bus
    }

    /// Reads the latest averaged current and voltage.
    ///
    /// The first call, and the first after a failure, checks and configures the chip instead: one
    /// that lost power comes back with its default settings. Its first measurement is ready 0.56 s
    /// later.
    ///
    /// # Returns
    ///
    /// The reading.
    ///
    /// # Errors
    ///
    /// [`SensorError::Bus`] if the bus fails, [`SensorError::WrongChip`] if the chip that answers
    /// is not an INA226, and [`SensorError::NotReady`] if it has not measured since the last call.
    ///
    /// # Examples
    ///
    /// ```
    /// use battery_monitor::{Ina226, Reading, SensorError, SimulatedIna226};
    ///
    /// let mut bus = SimulatedIna226::new(Reading { current: 0.0, voltage: 3.7 }, 0.010);
    /// bus.connected = false;
    /// assert!(matches!(Ina226::new(bus, 0.010).read(), Err(SensorError::Bus(_))));
    /// ```
    pub fn read(&mut self) -> Result<Reading, SensorError<B::Error>> {
        let reading = self.try_read();
        self.configured = matches!(reading, Ok(_) | Err(SensorError::NotReady));
        reading
    }

    // --8<-- [start:sensor]
    /// One attempt at a reading.
    fn try_read(&mut self) -> Result<Reading, SensorError<B::Error>> {
        if !self.configured {
            self.configure()?;
            return Err(SensorError::NotReady);
        }
        if u16::from_be_bytes(self.register(ALERT_REGISTER)?) & CONVERSION_READY == 0 {
            return Err(SensorError::NotReady);
        }
        let shunt = i16::from_be_bytes(self.register(SHUNT_VOLTAGE_REGISTER)?);
        let bus = u16::from_be_bytes(self.register(BUS_VOLTAGE_REGISTER)?);
        Ok(Reading {
            current: f32::from(shunt) * SHUNT_VOLTAGE_STEP / self.shunt_resistance,
            voltage: f32::from(bus) * BUS_VOLTAGE_STEP,
        })
    }

    /// Checks that the chip is an INA226 and starts continuous conversions.
    fn configure(&mut self) -> Result<(), SensorError<B::Error>> {
        let manufacturer = u16::from_be_bytes(self.register(MANUFACTURER_REGISTER)?);
        let die = u16::from_be_bytes(self.register(DIE_REGISTER)?);
        if manufacturer != MANUFACTURER || die & DIE_MASK != DIE {
            return Err(SensorError::WrongChip);
        }
        let [high, low] = CONFIGURATION.to_be_bytes();
        self.bus
            .write(ADDRESS, &[CONFIGURATION_REGISTER, high, low])
            .map_err(SensorError::Bus)
    }

    /// The two bytes of a register, most significant first.
    fn register(&mut self, register: u8) -> Result<[u8; 2], SensorError<B::Error>> {
        let mut bytes = [0; 2];
        self.bus
            .write_read(ADDRESS, &[register], &mut bytes)
            .map_err(SensorError::Bus)?;
        Ok(bytes)
    }
    // --8<-- [end:sensor]
}

/// The state of charge after one second, as the firmware prints it.
///
/// # Examples
///
/// ```
/// let report = battery_monitor::Report { soc: 0.9, soc_deviation: 0.001, nis: Some(0.5), missed: 0 };
/// assert_eq!(report.to_string(), "soc 0.9000 +/- 0.0010 nis 0.50");
/// let silent = battery_monitor::Report { nis: None, missed: 3, ..report };
/// assert_eq!(silent.to_string(), "soc 0.9000 +/- 0.0010 no reading for 3 s");
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    /// The state of charge.
    pub soc: f32,
    /// Its standard deviation.
    pub soc_deviation: f32,
    /// The voltage innovation's NIS, or `None` without a reading.
    ///
    /// Near 1 on average when the model fits the battery.
    pub nis: Option<f32>,
    /// The seconds in a row without a reading.
    pub missed: u32,
}

impl fmt::Display for Report {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "soc {:.4} +/- {:.4} ", self.soc, self.soc_deviation)?;
        match self.nis {
            Some(nis) => write!(formatter, "nis {nis:.2}"),
            None => write!(formatter, "no reading for {} s", self.missed),
        }
    }
}

/// The charge monitor: the SoC estimator under the UKF, and what to do without a reading.
///
/// The UKF, because the charge is unknown at power-on: from a wrong guess in the flat part of the
/// OCV curve it converges sooner than the EKF and stays consistent.
///
/// # Examples
///
/// ```
/// use battery_monitor::{Monitor, Reading};
///
/// let mut monitor = Monitor::new()?;
/// let first = monitor.step(Some(Reading { current: 0.0, voltage: 4.0 }))?;
/// assert_eq!(first.missed, 0);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Monitor {
    estimator: SocEstimator<f32, Ukf<Vector2<f32>>>,
    last_current: f32,
    missed: u32,
}

impl Monitor {
    /// The monitor at power-on, with the charge unknown.
    ///
    /// # Returns
    ///
    /// The monitor, before its first second.
    ///
    /// # Errors
    ///
    /// [`MonitorError`] if the cell's parameters are not valid.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(battery_monitor::Monitor::new().is_ok());
    /// ```
    pub fn new() -> Result<Self, MonitorError> {
        let (soc, soc_deviation) = INITIAL_SOC;
        Ok(Self {
            estimator: SocEstimator::new(Cell::nmc_3ah()?, &Sensors::nominal(), soc, soc_deviation)?,
            last_current: 0.0,
            missed: 0,
        })
    }

    /// Takes one second: a reading, or none if the sensor did not answer.
    ///
    /// Without a reading the last current is assumed to continue, with a standard deviation of
    /// 2 A, so the estimate goes on and its uncertainty grows.
    ///
    /// # Arguments
    ///
    /// * `reading` - What the sensor measured, if it answered.
    ///
    /// # Returns
    ///
    /// The state of charge at this second.
    ///
    /// # Errors
    ///
    /// [`FilterError`] from the filter. The estimate is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut monitor = battery_monitor::Monitor::new()?;
    /// let report = monitor.step(None)?;
    /// assert_eq!((report.nis, report.missed), (None, 1));
    /// # Ok::<(), Box<dyn core::error::Error>>(())
    /// ```
    // --8<-- [start:monitor]
    pub fn step(&mut self, reading: Option<Reading>) -> Result<Report, FilterError> {
        let Some(Reading { current, voltage }) = reading else {
            let belief = self.estimator.coast(self.last_current, HELD_CURRENT_DEVIATION)?;
            self.missed = self.missed.saturating_add(1);
            return Ok(Report {
                soc: belief.mean().x,
                soc_deviation: belief.covariance().dense().m11.sqrt(),
                nis: None,
                missed: self.missed,
            });
        };
        let estimate = self.estimator.step(current, voltage)?;
        self.last_current = current;
        self.missed = 0;
        Ok(Report {
            soc: estimate.soc,
            soc_deviation: estimate.soc_deviation(),
            nis: Some(estimate.nis),
            missed: 0,
        })
    }
    // --8<-- [end:monitor]
}

/// Why the monitor could not start.
///
/// # Examples
///
/// ```
/// use battery_monitor::MonitorError;
/// use estimate::FilterError;
///
/// let error = MonitorError::from(FilterError::NonFinite);
/// assert_eq!(error, MonitorError::Filter(FilterError::NonFinite));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitorError {
    /// The cell's OCV table was rejected.
    Cell(OcvError),
    /// The prior was rejected.
    Filter(FilterError),
}

impl From<OcvError> for MonitorError {
    fn from(error: OcvError) -> Self {
        Self::Cell(error)
    }
}

impl From<FilterError> for MonitorError {
    fn from(error: FilterError) -> Self {
        Self::Filter(error)
    }
}

impl fmt::Display for MonitorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cell(error) => write!(formatter, "cell: {error}"),
            Self::Filter(error) => write!(formatter, "filter: {error}"),
        }
    }
}

impl core::error::Error for MonitorError {}

/// An I2C bus with one INA226 on it, for running the driver without hardware.
///
/// It holds the readings at the chip's resolution: 2.5 µV across the shunt and 1.25 mV at the
/// battery.
///
/// # Examples
///
/// ```
/// use battery_monitor::{Ina226, Reading, SimulatedIna226};
///
/// let mut sensor = Ina226::new(SimulatedIna226::new(Reading { current: 0.0, voltage: 0.0 }, 0.010), 0.010);
/// assert!(sensor.read().is_err());
/// // 3.7004 V is not a multiple of 1.25 mV, so the chip reports 3.7 V.
/// sensor.bus_mut().measure(Reading { current: 0.0, voltage: 3.7004 });
/// assert!((sensor.read()?.voltage - 3.7).abs() < 1e-6);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct SimulatedIna226 {
    /// Whether the chip answers.
    pub connected: bool,
    /// What the die ID register reads.
    pub die: u16,
    /// What was last written to the configuration register.
    pub configuration: u16,
    reading: Reading,
    ready: bool,
    shunt_resistance: f32,
    pointer: u8,
}

impl SimulatedIna226 {
    /// A connected sensor that has just measured `reading`.
    ///
    /// # Arguments
    ///
    /// * `reading` - What the battery is doing.
    /// * `shunt_resistance` - The shunt resistor, in ohms.
    ///
    /// # Returns
    ///
    /// The simulated bus.
    ///
    /// # Examples
    ///
    /// ```
    /// use battery_monitor::{Reading, SimulatedIna226};
    ///
    /// let bus = SimulatedIna226::new(Reading { current: 0.0, voltage: 3.7 }, 0.010);
    /// assert!(bus.connected);
    /// ```
    pub const fn new(reading: Reading, shunt_resistance: f32) -> Self {
        Self {
            reading,
            connected: true,
            die: DIE,
            configuration: 0x4127,
            ready: true,
            shunt_resistance,
            pointer: 0,
        }
    }

    /// Completes a measurement.
    ///
    /// # Arguments
    ///
    /// * `reading` - What the battery is doing.
    ///
    /// # Examples
    ///
    /// ```
    /// use battery_monitor::{Ina226, Reading, SimulatedIna226};
    ///
    /// let resting = Reading { current: 0.0, voltage: 3.7 };
    /// let mut sensor = Ina226::new(SimulatedIna226::new(resting, 0.010), 0.010);
    /// assert!(sensor.read().is_err());
    /// sensor.bus_mut().measure(resting);
    /// assert!(sensor.read().is_ok());
    /// ```
    pub const fn measure(&mut self, reading: Reading) {
        self.reading = reading;
        self.ready = true;
    }

    /// The register the pointer selects.
    fn register(&mut self) -> [u8; 2] {
        let steps = |value: f32, step: f32| ComplexField::round(value / step);
        match self.pointer {
            CONFIGURATION_REGISTER => self.configuration.to_be_bytes(),
            SHUNT_VOLTAGE_REGISTER => {
                integer(steps(self.reading.current * self.shunt_resistance, SHUNT_VOLTAGE_STEP)).to_be_bytes()
            }
            BUS_VOLTAGE_REGISTER => integer(steps(self.reading.voltage, BUS_VOLTAGE_STEP)).to_be_bytes(),
            ALERT_REGISTER => {
                let flags = if self.ready { CONVERSION_READY } else { 0 };
                self.ready = false;
                flags.to_be_bytes()
            }
            MANUFACTURER_REGISTER => MANUFACTURER.to_be_bytes(),
            DIE_REGISTER => self.die.to_be_bytes(),
            _ => [0; 2],
        }
    }
}

/// A whole number as the chip stores it: 16 bits, stopping at the ends of the range.
fn integer(value: f32) -> i16 {
    let within_range = value.clamp(f32::from(i16::MIN), f32::from(i16::MAX));
    nalgebra::try_convert(within_range).unwrap_or(0)
}

impl ErrorType for SimulatedIna226 {
    type Error = ErrorKind;
}

impl I2c for SimulatedIna226 {
    fn transaction(&mut self, address: u8, operations: &mut [Operation<'_>]) -> Result<(), ErrorKind> {
        if !self.connected || address != ADDRESS {
            return Err(ErrorKind::NoAcknowledge(NoAcknowledgeSource::Address));
        }
        for operation in operations {
            match operation {
                Operation::Write([pointer]) => self.pointer = *pointer,
                Operation::Write([CONFIGURATION_REGISTER, high, low]) => {
                    self.configuration = u16::from_be_bytes([*high, *low]);
                    self.ready = false;
                }
                Operation::Write(_) => return Err(ErrorKind::NoAcknowledge(NoAcknowledgeSource::Data)),
                Operation::Read(bytes) => {
                    for (byte, value) in bytes.iter_mut().zip(self.register()) {
                        *byte = value;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use estimate_examples::battery::samples;

    use super::{
        CONFIGURATION, Ina226, Monitor, Reading, Report, SHUNT_RESISTANCE, SensorError, SimulatedIna226, integer,
    };

    /// Run 0 of the desktop example, one sample per second.
    static RECORDING: &[u8] = include_bytes!("../../data/drive.bin");
    /// The seconds the monitor gets to converge from its guess, as on the user guide's page.
    const SETTLED_AFTER: usize = 30;
    /// The battery with no load.
    const RESTING: Reading = Reading {
        current: 0.0,
        voltage: 3.7,
    };

    /// A connected sensor, already configured.
    fn started(bus: SimulatedIna226) -> Ina226<SimulatedIna226> {
        let mut sensor = Ina226::new(bus, SHUNT_RESISTANCE);
        assert_eq!(sensor.read(), Err(SensorError::NotReady));
        sensor
    }

    /// The simulated sensor on a battery at rest.
    const fn resting() -> SimulatedIna226 {
        SimulatedIna226::new(RESTING, SHUNT_RESISTANCE)
    }

    /// Every second's report and true SoC, with the sensor disconnected while `silent` says so.
    fn drive(silent: impl Fn(usize) -> bool) -> Vec<(Report, f32)> {
        let mut sensor = started(resting());
        let mut monitor = Monitor::new().expect("a valid cell and prior");
        samples(RECORDING)
            .enumerate()
            .map(|(second, sample)| {
                sensor.bus.connected = !silent(second);
                sensor.bus.measure(Reading {
                    current: sample.current,
                    voltage: sample.voltage,
                });
                let report = monitor.step(sensor.read().ok()).expect("finite readings");
                (report, sample.true_soc)
            })
            .collect()
    }

    #[test]
    fn registers_convert_to_amperes_and_volts() {
        let mut sensor = started(resting());
        for current in [-8.0_f32, -0.001, 0.0, 0.25, 4.51, 8.0] {
            sensor.bus.measure(Reading { current, voltage: 3.75 });
            let reading = sensor.read().expect("a new measurement");
            // Half a step: 1.25 µV over 10 mΩ.
            assert!((reading.current - current).abs() < 1.3e-4, "{current}: {reading:?}");
            assert!((reading.voltage - 3.75).abs() < 1e-6);
        }
    }

    #[test]
    fn a_measurement_is_read_once() {
        let mut sensor = started(resting());
        sensor.bus.measure(RESTING);
        assert!(sensor.read().is_ok());
        assert_eq!(sensor.read(), Err(SensorError::NotReady));
        // Waiting does not start over: the next measurement is read without configuring again.
        sensor.bus.measure(RESTING);
        assert!(sensor.read().is_ok());
    }

    #[test]
    fn whole_numbers_convert_exactly_and_saturate() {
        for value in [i16::MIN, -1, 0, 1, 3000, i16::MAX] {
            assert_eq!(integer(f32::from(value)), value);
        }
        assert_eq!((integer(-1e6), integer(1e6)), (i16::MIN, i16::MAX));
    }

    #[test]
    fn another_chip_is_refused() {
        // The same chip from another fab is accepted.
        let mut bus = resting();
        bus.die = 0x2261;
        started(bus.clone());
        bus.die = 0x2270;
        assert_eq!(Ina226::new(bus, SHUNT_RESISTANCE).read(), Err(SensorError::WrongChip));
    }

    #[test]
    fn a_sensor_that_lost_power_is_configured_again() {
        let mut sensor = started(resting());
        assert_eq!(sensor.bus.configuration, CONFIGURATION);
        sensor.bus.connected = false;
        assert!(matches!(sensor.read(), Err(SensorError::Bus(_))));
        sensor.bus.connected = true;
        sensor.bus.configuration = 0x4127;
        assert_eq!(sensor.read(), Err(SensorError::NotReady));
        assert_eq!(sensor.bus.configuration, CONFIGURATION);
        sensor.bus.measure(RESTING);
        assert!(sensor.read().is_ok());
    }

    #[test]
    fn the_whole_drive_stays_within_one_percent() {
        let reports = drive(|_| false);
        assert_eq!(reports.len(), 7200);
        let errors: Vec<f32> = reports
            .iter()
            .skip(SETTLED_AFTER)
            .map(|(report, truth)| report.soc - truth)
            .collect();
        let count = f32::from(u16::try_from(errors.len()).expect("a short recording"));
        let rmse = (errors.iter().map(|error| error * error).sum::<f32>() / count).sqrt();
        let largest = errors.iter().fold(0.0_f32, |largest, error| largest.max(error.abs()));
        assert!(rmse < 0.0025, "RMSE {rmse}");
        assert!(largest < 0.01, "largest error {largest}");
    }

    #[test]
    fn a_silent_sensor_widens_the_estimate_and_it_recovers() {
        // Silent for 60 s, and one more to configure the sensor again.
        let reports = drive(|second| (3000..3060).contains(&second));
        let during = &reports[3000..=3060];
        for (pair, missed) in during.windows(2).zip(2_u32..) {
            assert!(pair[1].0.soc_deviation > pair[0].0.soc_deviation);
            assert_eq!((pair[1].0.nis, pair[1].0.missed), (None, missed));
        }
        let (last, truth) = during[60];
        assert!(
            (last.soc - truth).abs() < 3.0 * last.soc_deviation,
            "{last} against {truth}"
        );
        assert_eq!(reports[3061].0.missed, 0);
        let (after, truth) = reports[3090];
        assert!((after.soc - truth).abs() < 0.01, "{after} against {truth}");
    }
}
