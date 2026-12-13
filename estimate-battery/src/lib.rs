//! Battery state of charge with an EKF, on the desktop and on microcontrollers.
//!
//! A first-order Thevenin cell model and the filter that tracks it. The crate is `no_std`, allocates nothing, uses `Const` dimensions only, and is generic over the
//! scalar, so the same code runs as `f64` in a desktop example and as `f32` on a Cortex-M4F. Every
//! step returns a `Result` and nothing panics.
//!
//! | Item | What it is |
//! |---|---|
//! | [`Ocv`] | the open-circuit voltage curve: a monotone piecewise cubic through a table, with its exact derivative |
//! | [`Cell`] | the cell: capacity, $R_0$, the RC pair $(R_1, C_1)$, coulombic efficiency and OCV |
//! | [`Sensors`] | the sample period and the current and voltage sensors' noise |
//! | [`process`] | the exact zero-order-hold discretization, a linear process in $x = (\text{SoC}, V_1)$ |
//! | [`TerminalVoltage`] | the measurement, $z = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 \tilde I$ |
//! | [`SocEstimator`] | the EKF, stepped once per sample with the measured current and voltage |
//! | [`Sample`], [`samples`] | the recording format the desktop example writes and the firmware replays |
//!
//! See `docs/examples/battery.md` for the model and the results.
//!
//! # Examples
//!
//! One hour of a constant 1.5 A discharge, from a filter that starts 0.3 off:
//!
//! ```
//! use estimate::FilterError;
//! use estimate_battery::{Cell, Sensors, SocEstimator};
//!
//! let cell = Cell::<f32>::nmc_3ah()?;
//! let sensors = Sensors::<f32>::nominal();
//! let mut estimator = SocEstimator::new(cell.clone(), &sensors, 0.6, 0.3)?;
//! let mut true_soc = 0.9_f32;
//! let mut estimate = None;
//! for _ in 0..3600 {
//!     // At rest after a long constant current, V1 = R1 I.
//!     let voltage = cell.ocv.voltage(true_soc) - (cell.series_resistance + cell.polarization_resistance) * 1.5;
//!     estimate = Some(estimator.step(1.5, voltage)?);
//!     true_soc -= 1.5 / cell.capacity;
//! }
//! let estimate = estimate.ok_or(FilterError::Degenerate)?;
//! assert!((estimate.soc - 0.4).abs() < 0.01);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```

#![no_std]

use core::fmt;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Ekf;
use estimate::model::{GaussianMeasurement, LinearProcess, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, Matrix1x2, Matrix2, RealField, U1, U2, Vector1, Vector2};

/// Why an OCV table was rejected.
///
/// # Examples
///
/// ```
/// use estimate_battery::{Ocv, OcvError};
///
/// let backwards = Ocv::new([(0.0_f64, 3.0), (1.0, 2.9)]);
/// assert_eq!(backwards.err(), Some(OcvError::NotMonotone));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcvError {
    /// Fewer than two points.
    TooFewPoints,
    /// A state of charge or voltage is NaN or $\pm\infty$.
    NonFinite,
    /// The states of charge do not strictly increase.
    NotIncreasing,
    /// The voltage decreases somewhere.
    NotMonotone,
}

impl fmt::Display for OcvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reason = match self {
            Self::TooFewPoints => "an OCV table needs at least two points",
            Self::NonFinite => "an OCV table entry is not finite",
            Self::NotIncreasing => "the OCV table's states of charge do not strictly increase",
            Self::NotMonotone => "the OCV table's voltage decreases",
        };
        formatter.write_str(reason)
    }
}

impl core::error::Error for OcvError {}

/// One point of the OCV curve, with the curve's slope there.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Knot<T> {
    /// State of charge.
    soc: T,
    /// Open-circuit voltage, in volts.
    voltage: T,
    /// $d\operatorname{OCV} / d\text{SoC}$, in volts.
    slope: T,
}

// --8<-- [start:ocv]
/// The open-circuit voltage curve: a monotone piecewise cubic through tabulated points.
///
/// $\operatorname{OCV}(\text{SoC})$ passes through `N` points. Between points it is the cubic Hermite interpolant with the slopes of Fritsch and Butland
/// (PCHIP): at an interior point, the weighted harmonic mean of the two neighbouring secants
/// $\delta_{k-1}, \delta_k$, or zero where they differ in sign; at an end point, the end secant.
/// That keeps a monotone table monotone, without the overshoot of a cubic spline.
///
/// ```math
/// d_k = \frac{w_1 + w_2}{w_1 / \delta_{k-1} + w_2 / \delta_k},
/// \qquad w_1 = 2 h_k + h_{k-1}, \quad w_2 = h_k + 2 h_{k-1}
/// ```
///
/// where $h_k$ is the width of interval $k$. Outside the table the curve is extended linearly with
/// the end slopes, so the filter can treat SoC as a real number. The derivative is exact, so the
/// EKF's Jacobian is too.
///
/// # Examples
///
/// ```
/// use estimate_battery::Ocv;
///
/// let ocv = Ocv::new([(0.0_f64, 3.0), (0.5, 3.7), (1.0, 4.2)])?;
/// assert!((ocv.voltage(0.5) - 3.7).abs() < 1e-12);
/// assert!(ocv.slope(0.25) > 0.0);
/// // Linear beyond full: the end slope, 1.0 V per unit SoC.
/// assert!((ocv.voltage(1.1) - 4.3).abs() < 1e-12);
/// # Ok::<(), estimate_battery::OcvError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Ocv<T, const N: usize> {
    /// The points, in increasing SoC, with their slopes.
    knots: [Knot<T>; N],
}

impl<T: RealField + Copy, const N: usize> Ocv<T, N> {
    /// Fits the curve through a table of (SoC, voltage) points.
    ///
    /// # Arguments
    ///
    /// * `table` - The points $(\text{SoC}_k, \operatorname{OCV}_k)$, in strictly increasing SoC,
    ///   with voltages that never decrease.
    ///
    /// # Returns
    ///
    /// The monotone piecewise-cubic curve through the points.
    ///
    /// # Errors
    ///
    /// [`OcvError`] if the table has fewer than two points, an entry is not finite, the SoC does
    /// not strictly increase, or the voltage decreases.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::{Ocv, OcvError};
    ///
    /// let ocv = Ocv::new([(0.0_f32, 3.0), (1.0, 4.2)])?;
    /// assert!((ocv.slope(0.5) - 1.2).abs() < 1e-6);
    /// assert_eq!(Ocv::new([(0.0_f32, 3.0)]).err(), Some(OcvError::TooFewPoints));
    /// # Ok::<(), OcvError>(())
    /// ```
    pub fn new(table: [(T, T); N]) -> Result<Self, OcvError> {
        if N < 2 {
            return Err(OcvError::TooFewPoints);
        }
        if !table
            .iter()
            .all(|(soc, voltage)| soc.is_finite() && voltage.is_finite())
        {
            return Err(OcvError::NonFinite);
        }
        for pair in table.windows(2) {
            if let [(soc, voltage), (next_soc, next_voltage)] = pair {
                if next_soc <= soc {
                    return Err(OcvError::NotIncreasing);
                }
                if next_voltage < voltage {
                    return Err(OcvError::NotMonotone);
                }
            }
        }
        let secant =
            |(soc, voltage): (T, T), (next_soc, next_voltage): (T, T)| (next_voltage - voltage) / (next_soc - soc);
        let mut knots = table.map(|(soc, voltage)| Knot {
            soc,
            voltage,
            slope: T::zero(),
        });
        // Interior points: the weighted harmonic mean of the neighbouring secants.
        for (knot, triple) in knots.iter_mut().skip(1).zip(table.windows(3)) {
            if let [previous, point, next] = *triple {
                let (left, right) = (secant(previous, point), secant(point, next));
                let (left_width, right_width) = (point.0 - previous.0, next.0 - point.0);
                knot.slope = if left * right <= T::zero() {
                    T::zero()
                } else {
                    let two = T::one() + T::one();
                    let (first, second) = (two * right_width + left_width, right_width + two * left_width);
                    (first + second) / (first / left + second / right)
                };
            }
        }
        // End points: the end secants.
        if let (Some(knot), Some([point, next])) = (knots.first_mut(), table.first_chunk::<2>()) {
            knot.slope = secant(*point, *next);
        }
        if let (Some(knot), Some([previous, point])) = (knots.last_mut(), table.last_chunk::<2>()) {
            knot.slope = secant(*previous, *point);
        }
        Ok(Self { knots })
    }

    /// The voltage and slope at `soc`: the Hermite cubic inside the table, linear outside.
    fn evaluate(&self, soc: T) -> (T, T) {
        let (Some(first), Some(last)) = (self.knots.first(), self.knots.last()) else {
            return (T::zero(), T::zero());
        };
        if soc <= first.soc {
            return (first.voltage + first.slope * (soc - first.soc), first.slope);
        }
        if soc >= last.soc {
            return (last.voltage + last.slope * (soc - last.soc), last.slope);
        }
        for pair in self.knots.windows(2) {
            if let [left, right] = pair
                && soc <= right.soc
            {
                let width = right.soc - left.soc;
                let t = (soc - left.soc) / width;
                let (t2, t3) = (t * t, t * t * t);
                let (two, three) = (T::one() + T::one(), T::one() + T::one() + T::one());
                let six = two * three;
                // The cubic Hermite basis and its derivative with respect to t.
                let h00 = two * t3 - three * t2 + T::one();
                let h10 = t3 - two * t2 + t;
                let h01 = three * t2 - two * t3;
                let h11 = t3 - t2;
                let voltage =
                    h00 * left.voltage + h10 * width * left.slope + h01 * right.voltage + h11 * width * right.slope;
                let dh00 = six * t2 - six * t;
                let dh10 = three * t2 - two * two * t + T::one();
                let dh01 = six * t - six * t2;
                let dh11 = three * t2 - two * t;
                let slope =
                    (dh00 * left.voltage + dh01 * right.voltage) / width + dh10 * left.slope + dh11 * right.slope;
                return (voltage, slope);
            }
        }
        (last.voltage, last.slope)
    }

    /// The open-circuit voltage $\operatorname{OCV}(\text{SoC})$.
    ///
    /// # Arguments
    ///
    /// * `soc` - The state of charge, any real number.
    ///
    /// # Returns
    ///
    /// The voltage, in the units of the table.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::Ocv;
    ///
    /// let ocv = Ocv::new([(0.0_f64, 3.0), (1.0, 4.0)])?;
    /// assert!((ocv.voltage(0.25) - 3.25).abs() < 1e-12);
    /// # Ok::<(), estimate_battery::OcvError>(())
    /// ```
    pub fn voltage(&self, soc: T) -> T {
        self.evaluate(soc).0
    }

    /// The slope $\operatorname{OCV}'(\text{SoC})$, exact.
    ///
    /// # Arguments
    ///
    /// * `soc` - The state of charge, any real number.
    ///
    /// # Returns
    ///
    /// $d\operatorname{OCV} / d\text{SoC}$, in volts per unit SoC.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::Ocv;
    ///
    /// let ocv = Ocv::new([(0.0_f64, 3.0), (1.0, 4.0)])?;
    /// assert!((ocv.slope(0.25) - 1.0).abs() < 1e-12);
    /// # Ok::<(), estimate_battery::OcvError>(())
    /// ```
    pub fn slope(&self, soc: T) -> T {
        self.evaluate(soc).1
    }
}
// --8<-- [end:ocv]

/// The number of points in [`Cell::nmc_3ah`]'s OCV table.
pub const NMC_POINTS: usize = 11;

/// A lithium-ion cell as a first-order Thevenin circuit.
///
/// An open-circuit voltage source $\operatorname{OCV}(\text{SoC})$, a series resistance $R_0$ and
/// one RC pair $(R_1, C_1)$. The current $I$ is positive on discharge.
///
/// ```math
/// \frac{d\,\text{SoC}}{dt} = -\frac{\eta\, I}{C_{\mathrm{cap}}}, \qquad
/// \frac{dV_1}{dt} = -\frac{V_1}{R_1 C_1} + \frac{I}{C_1}, \qquad
/// V = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 I
/// ```
///
/// # Examples
///
/// ```
/// use estimate_battery::Cell;
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// // R1 C1, the polarization time constant: 30 s.
/// assert!((cell.polarization_resistance * cell.polarization_capacitance - 30.0).abs() < 1e-9);
/// # Ok::<(), estimate_battery::OcvError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Cell<T> {
    /// Capacity $C_{\mathrm{cap}}$, in ampere-seconds.
    pub capacity: T,
    /// Series resistance $R_0$, in ohms.
    pub series_resistance: T,
    /// Polarization resistance $R_1$, in ohms.
    pub polarization_resistance: T,
    /// Polarization capacitance $C_1$, in farads.
    pub polarization_capacitance: T,
    /// Coulombic efficiency $\eta$.
    pub coulombic_efficiency: T,
    /// The open-circuit voltage curve.
    pub ocv: Ocv<T, NMC_POINTS>,
}

impl<T: RealField + Copy> Cell<T> {
    /// A representative 3 Ah cylindrical NMC cell.
    ///
    /// $C_{\mathrm{cap}} = 10{,}800$ A·s, $R_0 = 30$ mΩ, $R_1 = 15$ mΩ, $C_1 = 2000$ F
    /// ($\tau = 30$ s), $\eta = 1$, and an OCV table from 3.0 V empty to 4.18 V full, flattest
    /// between 30% and 50%.
    ///
    /// # Returns
    ///
    /// The cell.
    ///
    /// # Errors
    ///
    /// None in practice; the table is checked like any other, so this returns its [`OcvError`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::Cell;
    ///
    /// let cell = Cell::<f32>::nmc_3ah()?;
    /// assert!((cell.ocv.voltage(1.0) - 4.18).abs() < 1e-6);
    /// # Ok::<(), estimate_battery::OcvError>(())
    /// ```
    pub fn nmc_3ah() -> Result<Self, OcvError> {
        const TABLE: [(f64, f64); NMC_POINTS] = [
            (0.0, 3.00),
            (0.1, 3.45),
            (0.2, 3.55),
            (0.3, 3.62),
            (0.4, 3.66),
            (0.5, 3.70),
            (0.6, 3.77),
            (0.7, 3.85),
            (0.8, 3.94),
            (0.9, 4.05),
            (1.0, 4.18),
        ];
        Ok(Self {
            capacity: nalgebra::convert(3.0 * 3600.0),
            series_resistance: nalgebra::convert(0.030),
            polarization_resistance: nalgebra::convert(0.015),
            polarization_capacitance: nalgebra::convert(2000.0),
            coulombic_efficiency: T::one(),
            ocv: Ocv::new(TABLE.map(|(soc, voltage)| (nalgebra::convert(soc), nalgebra::convert(voltage))))?,
        })
    }
}

/// The sample period and the sensors' noise.
///
/// # Examples
///
/// ```
/// use estimate_battery::Sensors;
///
/// let sensors = Sensors::<f64>::nominal();
/// assert_eq!(sensors.time_step, 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sensors<T: RealField> {
    /// Sample period $\Delta t$, in seconds.
    pub time_step: T,
    /// Current-sensor noise $\sigma_I$, in amperes.
    pub current_deviation: T,
    /// Voltage-sensor noise $\sigma_V$, in volts.
    pub voltage_deviation: T,
    /// Additive process noise $Q_0$ per step, for model error, on $(\text{SoC}, V_1)$.
    pub model_error: Matrix2<T>,
}

impl<T: RealField + Copy> Sensors<T> {
    /// The scenario's sensors: 1 s samples, $\sigma_I = 10$ mA, $\sigma_V = 5$ mV.
    ///
    /// $Q_0 = \operatorname{diag}(3 \times 10^{-8}, 10^{-8})$: a SoC random walk of 0.017% per
    /// $\sqrt{\text{s}}$ and 0.1 mV per $\sqrt{\text{s}}$ on $V_1$. The model has no current
    /// bias, and this is sized so that a 20 mA one stays inside the filter's covariance; with
    /// $Q_0 = 0$ the filter trusts its coulomb counting, its SoC variance collapses and it drifts
    /// with the bias.
    ///
    /// # Returns
    ///
    /// The sensors.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::Sensors;
    ///
    /// assert!((Sensors::<f32>::nominal().voltage_deviation - 0.005).abs() < 1e-9);
    /// ```
    pub fn nominal() -> Self {
        Self {
            time_step: T::one(),
            current_deviation: nalgebra::convert(0.010),
            voltage_deviation: nalgebra::convert(0.005),
            model_error: Matrix2::new(nalgebra::convert(3e-8), T::zero(), T::zero(), nalgebra::convert(1e-8)),
        }
    }
}

// --8<-- [start:process]
/// The cell's dynamics, discretized exactly under a zero-order hold on the current.
///
/// ```math
/// x_{k+1} = A x_k + B \tilde I_k + w_k, \qquad
/// A = \begin{bmatrix} 1 & 0 \\ 0 & a \end{bmatrix}, \qquad
/// B = \begin{bmatrix} -\eta\, \Delta t / C_{\mathrm{cap}} \\ R_1 (1 - a) \end{bmatrix}, \qquad
/// a = e^{-\Delta t / (R_1 C_1)}
/// ```
///
/// The current-sensor noise enters through $B$, so $Q = \sigma_I^2 B B^\top + Q_0$.
///
/// # Arguments
///
/// * `cell` - The cell.
/// * `sensors` - The sample period, the current noise and $Q_0$.
///
/// # Returns
///
/// The process, with the measured current as its one-element input.
///
/// # Errors
///
/// [`FilterError::NonFinite`] if a parameter makes $A$, $B$ or $Q$ non-finite, such as a zero
/// capacity.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianProcess;
/// use estimate_battery::{Cell, Sensors, process};
/// use nalgebra::{Vector1, Vector2};
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let model = process(&cell, &Sensors::nominal())?;
/// // An hour at 3 A empties the 3 Ah cell.
/// let mut state = Vector2::new(1.0, 0.0);
/// for _ in 0..3600 {
///     state = model.transition(&state, &Vector1::new(3.0));
/// }
/// assert!(state.x.abs() < 1e-9);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
pub fn process<T: RealField + Copy>(
    cell: &Cell<T>,
    sensors: &Sensors<T>,
) -> Result<LinearProcess<T, U2, U1>, FilterError> {
    let decay = (-sensors.time_step / (cell.polarization_resistance * cell.polarization_capacitance)).exp();
    let transition = Matrix2::new(T::one(), T::zero(), T::zero(), decay);
    let input = Vector2::new(
        -cell.coulombic_efficiency * sensors.time_step / cell.capacity,
        cell.polarization_resistance * (T::one() - decay),
    );
    let noise =
        input * input.transpose() * (sensors.current_deviation * sensors.current_deviation) + sensors.model_error;
    LinearProcess::new(transition, input, noise)
}
// --8<-- [end:process]

// --8<-- [start:terminal_voltage]
/// The terminal voltage at the measured current $\tilde I$.
///
/// ```math
/// h(x) = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 \tilde I, \qquad
/// H = \begin{bmatrix} \operatorname{OCV}'(\text{SoC}) & -1 \end{bmatrix}, \qquad
/// R = \sigma_V^2 + R_0^2 \sigma_I^2
/// ```
///
/// The current noise reaches the voltage through $R_0$, which is why it is in $R$. The only
/// nonlinearity is the OCV curve, and its derivative is exact.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianMeasurement;
/// use estimate_battery::{Cell, Sensors, TerminalVoltage};
/// use nalgebra::Vector2;
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let sensors = Sensors::nominal();
/// let sensor = TerminalVoltage { cell: &cell, sensors: &sensors, current: 2.0 };
/// // Full, polarized by 10 mV, at 2 A: 4.18 - 0.01 - 0.06.
/// let voltage = sensor.observe(&Vector2::new(1.0, 0.01));
/// assert!((voltage.x - 4.11).abs() < 1e-9);
/// # Ok::<(), estimate_battery::OcvError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TerminalVoltage<'a, T: RealField> {
    /// The cell.
    pub cell: &'a Cell<T>,
    /// The sensors' noise.
    pub sensors: &'a Sensors<T>,
    /// The measured current $\tilde I$ at the same instant, in amperes, positive on discharge.
    pub current: T,
}

impl<T: RealField + Copy> MeasurementModel<Vector2<T>> for TerminalVoltage<'_, T> {
    type Z = Vector1<T>;
}

impl<T: RealField + Copy> GaussianMeasurement<Vector2<T>> for TerminalVoltage<'_, T> {
    /// $h(x) = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 \tilde I$.
    fn observe(&self, state: &Vector2<T>) -> Vector1<T> {
        Vector1::new(self.cell.ocv.voltage(state.x) - state.y - self.cell.series_resistance * self.current)
    }

    /// $R = \sigma_V^2 + R_0^2 \sigma_I^2$.
    fn measurement_noise(&self, _state: &Vector2<T>) -> Matrix1<T> {
        let current_part = self.cell.series_resistance * self.sensors.current_deviation;
        Matrix1::new(self.sensors.voltage_deviation * self.sensors.voltage_deviation + current_part * current_part)
    }
}

impl<T: RealField + Copy> LinearizeMeasurement<Vector2<T>> for TerminalVoltage<'_, T> {
    /// $H = [\operatorname{OCV}'(\text{SoC}) \quad -1]$.
    fn observation_jacobian(&self, state: &Vector2<T>) -> Result<Matrix1x2<T>, FilterError> {
        Ok(Matrix1x2::new(self.cell.ocv.slope(state.x), -T::one()))
    }
}
// --8<-- [end:terminal_voltage]

/// One sample's estimate.
///
/// # Examples
///
/// ```
/// use estimate_battery::{Cell, Sensors, SocEstimator};
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let mut estimator = SocEstimator::new(cell, &Sensors::nominal(), 0.5, 0.1)?;
/// let estimate = estimator.step(0.0, 3.70)?;
/// assert!(estimate.soc_deviation() < 0.1);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Estimate<T: RealField> {
    /// The state of charge.
    pub soc: T,
    /// The polarization voltage $V_1$, in volts.
    pub polarization: T,
    /// The covariance of $(\text{SoC}, V_1)$.
    pub covariance: Matrix2<T>,
    /// The voltage innovation's NIS.
    pub nis: T,
}

impl<T: RealField + Copy> Estimate<T> {
    /// The SoC standard deviation, $\sqrt{P_{11}}$.
    ///
    /// # Returns
    ///
    /// $\sigma_{\text{SoC}}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::Estimate;
    /// use nalgebra::Matrix2;
    ///
    /// let estimate = Estimate { soc: 0.5_f64, polarization: 0.0, covariance: Matrix2::new(0.04, 0.0, 0.0, 1.0), nis: 1.0 };
    /// assert!((estimate.soc_deviation() - 0.2).abs() < 1e-12);
    /// ```
    pub fn soc_deviation(&self) -> T {
        self.covariance.m11.sqrt()
    }
}

// --8<-- [start:estimator]
/// The SoC EKF: the cell, its process, and the filter, stepped once per sample.
///
/// Each step updates on the voltage $z_k$ at the current $\tilde I_k$, then predicts to the next
/// sample with $\tilde I_k$ held. It allocates nothing and returns a `Result` from every step.
///
/// # Examples
///
/// ```
/// use estimate_battery::{Cell, Sensors, SocEstimator};
///
/// let cell = Cell::<f32>::nmc_3ah()?;
/// let mut estimator = SocEstimator::new(cell, &Sensors::nominal(), 0.6, 0.3)?;
/// // A rested cell reading 4.05 V is at 90%. The first reading moves the guess most of the way;
/// // what the linearization leaves over sits in V1 and decays with R1 C1 = 30 s.
/// let mut soc = 0.0;
/// for _ in 0..120 {
///     soc = estimator.step(0.0, 4.05)?.soc;
/// }
/// assert!((soc - 0.9).abs() < 0.01);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct SocEstimator<T: RealField> {
    /// The cell.
    cell: Cell<T>,
    /// The sensors.
    sensors: Sensors<T>,
    /// The discretized process.
    process: LinearProcess<T, U2, U1>,
    /// The EKF on $(\text{SoC}, V_1)$.
    filter: Ekf<Vector2<T>>,
}

impl<T: RealField + Copy> SocEstimator<T> {
    /// A filter at an initial SoC guess, with the cell rested ($V_1 = 0 \pm 2$ mV).
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell.
    /// * `sensors` - The sample period and the sensors' noise.
    /// * `soc` - The initial SoC guess.
    /// * `soc_deviation` - Its standard deviation.
    ///
    /// # Returns
    ///
    /// The estimator, before its first sample.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a cell parameter, `soc` or `soc_deviation` is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::{Cell, Sensors, SocEstimator};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let unknown = SocEstimator::new(cell, &Sensors::nominal(), f64::NAN, 0.1);
    /// assert_eq!(unknown.err(), Some(estimate::FilterError::NonFinite));
    /// # Ok::<(), estimate_battery::OcvError>(())
    /// ```
    pub fn new(cell: Cell<T>, sensors: &Sensors<T>, soc: T, soc_deviation: T) -> Result<Self, FilterError> {
        let polarization_deviation: T = nalgebra::convert(0.002);
        let covariance = Matrix2::new(
            soc_deviation * soc_deviation,
            T::zero(),
            T::zero(),
            polarization_deviation * polarization_deviation,
        );
        Ok(Self {
            process: process(&cell, sensors)?,
            filter: Ekf::new(Vector2::new(soc, T::zero()), Dense::new(covariance)?)?,
            cell,
            sensors: *sensors,
        })
    }

    /// Takes one sample: updates on the voltage, then predicts to the next sample.
    ///
    /// # Arguments
    ///
    /// * `current` - The measured current $\tilde I_k$, in amperes, positive on discharge.
    /// * `voltage` - The measured terminal voltage $z_k$, in volts.
    ///
    /// # Returns
    ///
    /// The estimate at this sample, after the update.
    ///
    /// # Errors
    ///
    /// A [`FilterError`] from the update or the prediction, such as
    /// [`FilterError::NonFinite`] for a NaN reading. The filter is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_battery::{Cell, Sensors, SocEstimator};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let mut estimator = SocEstimator::new(cell, &Sensors::nominal(), 0.5, 0.1)?;
    /// assert_eq!(estimator.step(1.0, f64::NAN).err(), Some(FilterError::NonFinite));
    /// # Ok::<(), Box<dyn core::error::Error>>(())
    /// ```
    pub fn step(&mut self, current: T, voltage: T) -> Result<Estimate<T>, FilterError> {
        let sensor = TerminalVoltage {
            cell: &self.cell,
            sensors: &self.sensors,
            current,
        };
        let mut filter = self.filter.clone();
        let report = filter.update(&sensor, &Vector1::new(voltage))?;
        let estimate = Estimate {
            soc: filter.belief().mean().x,
            polarization: filter.belief().mean().y,
            covariance: filter.belief().covariance().dense(),
            nis: report.nis(),
        };
        filter.predict(&self.process, &Vector1::new(current))?;
        self.filter = filter;
        Ok(estimate)
    }
}
// --8<-- [end:estimator]

/// The bytes of one [`Sample`] in a recording: three little-endian `f32`.
pub const SAMPLE_BYTES: usize = 12;

/// One recorded sample: what the sensors measured, and the simulation's true SoC.
///
/// A recording is a byte string of samples, [`SAMPLE_BYTES`] each: the measured current, the
/// measured voltage and the true SoC as little-endian `f32`. The desktop example writes one from
/// its simulation, and the firmware embeds it with `include_bytes!` and replays it.
///
/// # Examples
///
/// ```
/// use estimate_battery::{Sample, samples};
///
/// let sample = Sample { current: 1.5, voltage: 3.9, true_soc: 0.75 };
/// let recording = [sample.to_le_bytes(), sample.to_le_bytes()].concat();
/// assert_eq!(samples(&recording).count(), 2);
/// assert_eq!(samples(&recording).next(), Some(sample));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// The measured current $\tilde I_k$, in amperes, positive on discharge.
    pub current: f32,
    /// The measured terminal voltage $z_k$, in volts.
    pub voltage: f32,
    /// The true state of charge, for scoring the estimate.
    pub true_soc: f32,
}

impl Sample {
    /// The sample's bytes in a recording.
    ///
    /// # Returns
    ///
    /// The current, voltage and true SoC as little-endian `f32`.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_battery::{SAMPLE_BYTES, Sample};
    ///
    /// let bytes = Sample { current: 0.0, voltage: 0.0, true_soc: 1.0 }.to_le_bytes();
    /// assert_eq!(bytes.len(), SAMPLE_BYTES);
    /// assert_eq!(bytes[8..], 1.0_f32.to_le_bytes());
    /// ```
    pub fn to_le_bytes(&self) -> [u8; SAMPLE_BYTES] {
        let mut bytes = [0; SAMPLE_BYTES];
        let fields = [self.current, self.voltage, self.true_soc];
        for (chunk, field) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(fields) {
            *chunk = field.to_le_bytes();
        }
        bytes
    }
}

/// The samples of a recording, in order.
///
/// A trailing partial sample is ignored.
///
/// # Arguments
///
/// * `recording` - The recording's bytes, [`SAMPLE_BYTES`] per sample.
///
/// # Returns
///
/// An iterator over the samples.
///
/// # Examples
///
/// ```
/// use estimate_battery::{Sample, samples};
///
/// let mut recording = Sample { current: 2.0, voltage: 3.7, true_soc: 0.5 }.to_le_bytes().to_vec();
/// recording.push(0);
/// let currents: Vec<f32> = samples(&recording).map(|sample| sample.current).collect();
/// assert_eq!(currents, [2.0]);
/// ```
pub fn samples(recording: &[u8]) -> impl Iterator<Item = Sample> + '_ {
    recording.as_chunks::<SAMPLE_BYTES>().0.iter().filter_map(|record| {
        let [current, voltage, true_soc] = record.as_chunks::<4>().0 else {
            return None;
        };
        Some(Sample {
            current: f32::from_le_bytes(*current),
            voltage: f32::from_le_bytes(*voltage),
            true_soc: f32::from_le_bytes(*true_soc),
        })
    })
}

#[cfg(test)]
mod tests {
    extern crate std;

    use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    use nalgebra::{Matrix1, Matrix1x2, Vector1, Vector2};
    use proptest::prelude::*;

    use super::{Cell, Ocv, Sensors, TerminalVoltage};

    /// The voltage sensor, with the central-difference default Jacobian.
    struct Numeric<'a>(TerminalVoltage<'a, f64>);

    impl MeasurementModel<Vector2<f64>> for Numeric<'_> {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector2<f64>> for Numeric<'_> {
        fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
            self.0.observe(state)
        }
        fn measurement_noise(&self, state: &Vector2<f64>) -> Matrix1<f64> {
            self.0.measurement_noise(state)
        }
    }

    impl LinearizeMeasurement<Vector2<f64>> for Numeric<'_> {}

    proptest! {
        /// The analytic $H$ matches central differences to $10^{-6}$, inside and outside the
        /// table, except within $10^{-4}$ of a table point, where the cubic's second derivative
        /// jumps.
        #[test]
        fn jacobian_matches_finite_differences(soc in -0.5..1.5_f64, polarization in -0.1..0.1_f64, current in -5.0..5.0_f64) {
            let near_point = ((soc * 10.0).round() / 10.0 - soc).abs() < 1e-4;
            prop_assume!(!near_point);
            let cell = Cell::nmc_3ah()?;
            let sensors = Sensors::nominal();
            let sensor = TerminalVoltage { cell: &cell, sensors: &sensors, current };
            let state = Vector2::new(soc, polarization);
            let analytic: Matrix1x2<f64> = sensor.observation_jacobian(&state)?;
            let numeric = Numeric(sensor).observation_jacobian(&state)?;
            prop_assert!((analytic - numeric).norm() < 1e-6, "{analytic} vs {numeric}");
        }

        /// The curve never decreases, and it passes through every table point.
        #[test]
        fn ocv_is_monotone(soc in -0.5..1.5_f64, step in 0.0..0.2_f64) {
            let cell = Cell::<f64>::nmc_3ah()?;
            prop_assert!(cell.ocv.voltage(soc + step) >= cell.ocv.voltage(soc));
            prop_assert!(cell.ocv.slope(soc) >= 0.0);
        }
    }

    #[test]
    fn ocv_interpolates_its_table() {
        let table = [(0.0_f64, 3.0), (0.2, 3.5), (0.5, 3.6), (1.0, 4.2)];
        let ocv = Ocv::new(table).expect("a valid table");
        for (soc, voltage) in table {
            assert!((ocv.voltage(soc) - voltage).abs() < 1e-12);
        }
        // A flat stretch stays flat: no overshoot between equal voltages.
        let flat = Ocv::new([(0.0_f64, 3.0), (0.4, 3.6), (0.6, 3.6), (1.0, 4.2)]).expect("a valid table");
        assert!((flat.voltage(0.5) - 3.6).abs() < 1e-12);
    }
}
