//! Battery state of charge with an EKF or a UKF, on the desktop and on microcontrollers.
//!
//! A first-order Thevenin cell model and the filters that track it, with and without the cell's
//! $R_0$ and capacity in the state. The module is `no_std`, allocates nothing, uses `Const`
//! dimensions only, and is generic over the scalar, so the same code runs as `f64` in a desktop
//! example and as `f32` on a Cortex-M4F. Every step returns a `Result` and nothing panics.
//!
//! | Item | What it is |
//! |---|---|
//! | [`Ocv`] | the open-circuit voltage curve: a monotone piecewise cubic through a table, with its exact derivative |
//! | [`Cell`] | the cell: capacity, $R_0$, the RC pair $(R_1, C_1)$, coulombic efficiency and OCV |
//! | [`Sensors`] | the sample period and the current and voltage sensors' noise |
//! | [`process`] | the exact zero-order-hold discretization, a linear process in $x = (\text{SoC}, V_1)$ |
//! | [`TerminalVoltage`] | the measurement, $z = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 \tilde I$ |
//! | [`GaussianFilter`] | a Gaussian filter that starts from a mean and covariance: `Ekf` or `Ukf` |
//! | [`SocEstimator`] | the filter, EKF by default, stepped once per sample with the measured current and voltage |
//! | [`Aging`], [`AgingProcess`], [`AgingVoltage`] | the model with $R_0$ and $c = 1/C_{\mathrm{cap}}$ in the state, as random walks |
//! | [`AgingEstimator`], [`AgingEstimate`] | the augmented filter of $x = (\text{SoC}, V_1, R_0, c)$, and what it reports |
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
//! use estimate_examples::battery::{Cell, Sensors, SocEstimator};
//!
//! let cell = Cell::<f32>::nmc_3ah()?;
//! let sensors = Sensors::<f32>::nominal();
//! let mut estimator = SocEstimator::<f32>::new(cell.clone(), &sensors, 0.6, 0.3)?;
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

use core::fmt;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, Gaussian, GaussianReport, Ukf};
use estimate::manifold::Manifold;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel,
    ProcessModel,
};
use nalgebra::allocator::Allocator;
use nalgebra::{
    DefaultAllocator, Matrix1, Matrix1x2, Matrix1x4, Matrix2, Matrix4, RealField, U1, U2, Vector1, Vector2, Vector4,
};

/// Why an OCV table was rejected.
///
/// # Examples
///
/// ```
/// use estimate_examples::battery::{Ocv, OcvError};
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
/// use estimate_examples::battery::Ocv;
///
/// let ocv = Ocv::new([(0.0_f64, 3.0), (0.5, 3.7), (1.0, 4.2)])?;
/// assert!((ocv.voltage(0.5) - 3.7).abs() < 1e-12);
/// assert!(ocv.slope(0.25) > 0.0);
/// // Linear beyond full: the end slope, 1.0 V per unit SoC.
/// assert!((ocv.voltage(1.1) - 4.3).abs() < 1e-12);
/// # Ok::<(), estimate_examples::battery::OcvError>(())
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
    /// use estimate_examples::battery::{Ocv, OcvError};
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
    /// use estimate_examples::battery::Ocv;
    ///
    /// let ocv = Ocv::new([(0.0_f64, 3.0), (1.0, 4.0)])?;
    /// assert!((ocv.voltage(0.25) - 3.25).abs() < 1e-12);
    /// # Ok::<(), estimate_examples::battery::OcvError>(())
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
    /// use estimate_examples::battery::Ocv;
    ///
    /// let ocv = Ocv::new([(0.0_f64, 3.0), (1.0, 4.0)])?;
    /// assert!((ocv.slope(0.25) - 1.0).abs() < 1e-12);
    /// # Ok::<(), estimate_examples::battery::OcvError>(())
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
/// use estimate_examples::battery::Cell;
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// // R1 C1, the polarization time constant: 30 s.
/// assert!((cell.polarization_resistance * cell.polarization_capacitance - 30.0).abs() < 1e-9);
/// # Ok::<(), estimate_examples::battery::OcvError>(())
/// ```
// --8<-- [start:cell]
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
// --8<-- [end:cell]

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
    /// use estimate_examples::battery::Cell;
    ///
    /// let cell = Cell::<f32>::nmc_3ah()?;
    /// assert!((cell.ocv.voltage(1.0) - 4.18).abs() < 1e-6);
    /// # Ok::<(), estimate_examples::battery::OcvError>(())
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
/// use estimate_examples::battery::Sensors;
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
    /// use estimate_examples::battery::Sensors;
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
/// use estimate_examples::battery::{Cell, Sensors, process};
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
// --8<-- [start:process]
// The process model. The dynamics are linear with fixed matrices, so no trait is implemented by
// hand: `LinearProcess` implements `ProcessModel` (its input is the measured current, as a
// 1-vector), `GaussianProcess` (f = A x + B u, and Q) and `LinearizeProcess` (F = A) from the
// three matrices built here. The filter's `predict` calls them.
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
/// use estimate_examples::battery::{Cell, Sensors, TerminalVoltage};
/// use nalgebra::Vector2;
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let sensors = Sensors::nominal();
/// let sensor = TerminalVoltage { cell: &cell, sensors: &sensors, current: 2.0 };
/// // Full, polarized by 10 mV, at 2 A: 4.18 - 0.01 - 0.06.
/// let voltage = sensor.observe(&Vector2::new(1.0, 0.01));
/// assert!((voltage.x - 4.11).abs() < 1e-9);
/// # Ok::<(), estimate_examples::battery::OcvError>(())
/// ```
// --8<-- [start:terminal_voltage]
#[derive(Clone, Copy, Debug)]
pub struct TerminalVoltage<'a, T: RealField> {
    /// The cell.
    pub cell: &'a Cell<T>,
    /// The sensors' noise.
    pub sensors: &'a Sensors<T>,
    /// The measured current $\tilde I$ at the same instant, in amperes, positive on discharge.
    pub current: T,
}

// Layer 1, what the model is: a sensor on the state (SoC, V1) whose reading is one voltage, held
// in a 1-vector.
impl<T: RealField + Copy> MeasurementModel<Vector2<T>> for TerminalVoltage<'_, T> {
    type Z = Vector1<T>;
}

// Layer 2, what it can compute for a Gaussian filter: the expected reading h(x) and its variance
// R. The EKF's and the UKF's `update` both call these.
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

// What the EKF also needs: the Jacobian H, exact from the OCV curve's slope. The UKF never calls
// this.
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
/// use estimate_examples::battery::{Cell, Sensors, SocEstimator};
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let mut estimator = SocEstimator::<f64>::new(cell, &Sensors::nominal(), 0.5, 0.1)?;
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
    /// use estimate_examples::battery::Estimate;
    /// use nalgebra::Matrix2;
    ///
    /// let estimate = Estimate { soc: 0.5_f64, polarization: 0.0, covariance: Matrix2::new(0.04, 0.0, 0.0, 1.0), nis: 1.0 };
    /// assert!((estimate.soc_deviation() - 0.2).abs() < 1e-12);
    /// ```
    pub fn soc_deviation(&self) -> T {
        self.covariance.m11.sqrt()
    }
}

/// A Gaussian filter that an estimator starts from a prior: the EKF or the UKF.
///
/// [`SocEstimator`] and [`AgingEstimator`] are generic over it, so the same process and
/// measurement `impl`s run under either filter and only the type changes. [`Ekf`] linearizes them
/// with their analytic Jacobians; [`Ukf`] pushes sigma points through them and needs no Jacobian.
///
/// # Examples
///
/// ```
/// use estimate::covariance::Dense;
/// use estimate::filter::Filter;
/// use estimate::gaussian::{Ekf, Ukf};
/// use estimate_examples::battery::GaussianFilter;
/// use nalgebra::{Matrix2, Vector2};
///
/// let covariance = Dense::new(Matrix2::new(0.01_f64, 0.0, 0.0, 1e-6))?;
/// let extended = Ekf::from_prior(Vector2::new(0.5, 0.0), covariance.clone())?;
/// let unscented = Ukf::from_prior(Vector2::new(0.5, 0.0), covariance)?;
/// assert_eq!(extended.belief().mean(), unscented.belief().mean());
/// # Ok::<(), estimate::FilterError>(())
/// ```
pub trait GaussianFilter<X: Manifold>:
    Filter<State = X, Belief = Gaussian<X, Dense<X::Scalar, X::Dim>>> + Clone
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// The filter at the prior $\mathcal{N}(x_0, P_0)$.
    ///
    /// # Arguments
    ///
    /// * `mean` - The prior mean $x_0$.
    /// * `covariance` - The prior covariance $P_0$.
    ///
    /// # Returns
    ///
    /// The filter, before its first step.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the mean is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Ukf;
    /// use estimate_examples::battery::GaussianFilter;
    /// use nalgebra::{Matrix2, Vector2};
    ///
    /// let unknown = Ukf::from_prior(Vector2::new(f64::NAN, 0.0), Dense::new(Matrix2::identity())?);
    /// assert_eq!(unknown.err(), Some(FilterError::NonFinite));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn from_prior(mean: X, covariance: Dense<X::Scalar, X::Dim>) -> Result<Self, FilterError>;
}

impl<X: Manifold> GaussianFilter<X> for Ekf<X>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn from_prior(mean: X, covariance: Dense<X::Scalar, X::Dim>) -> Result<Self, FilterError> {
        Self::new(mean, covariance)
    }
}

impl<X: Manifold> GaussianFilter<X> for Ukf<X>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn from_prior(mean: X, covariance: Dense<X::Scalar, X::Dim>) -> Result<Self, FilterError> {
        Self::new(mean, covariance)
    }
}

/// The SoC estimator: the cell, its process, and a Gaussian filter, stepped once per sample.
///
/// Each step updates on the voltage $z_k$ at the current $\tilde I_k$, then predicts to the next
/// sample with $\tilde I_k$ held. It allocates nothing and returns a `Result` from every step.
///
/// The filter `F` is the EKF unless chosen otherwise: `SocEstimator<T, Ukf<Vector2<T>>>` runs the
/// same [`process`] and [`TerminalVoltage`] under the UKF.
///
/// # Examples
///
/// ```
/// use estimate::gaussian::Ukf;
/// use estimate_examples::battery::{Cell, Sensors, SocEstimator};
///
/// let cell = Cell::<f32>::nmc_3ah()?;
/// let mut extended = SocEstimator::<f32>::new(cell.clone(), &Sensors::nominal(), 0.6, 0.3)?;
/// let mut unscented = SocEstimator::<f32, Ukf<_>>::new(cell, &Sensors::nominal(), 0.6, 0.3)?;
/// // A rested cell reading 4.05 V is at 90%. The EKF's first reading moves the guess most of the
/// // way; what its linearization leaves over sits in V1 and decays with R1 C1 = 30 s.
/// let (mut soc, mut unscented_soc) = (0.0, 0.0);
/// for _ in 0..120 {
///     soc = extended.step(0.0, 4.05)?.soc;
///     unscented_soc = unscented.step(0.0, 4.05)?.soc;
/// }
/// assert!((soc - 0.9).abs() < 0.01);
/// assert!((unscented_soc - 0.9).abs() < 0.01);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
// --8<-- [start:estimator]
#[derive(Clone, Debug)]
pub struct SocEstimator<T: RealField, F = Ekf<Vector2<T>>> {
    /// The cell.
    cell: Cell<T>,
    /// The sensors.
    sensors: Sensors<T>,
    /// The discretized process.
    process: LinearProcess<T, U2, U1>,
    /// The filter on $(\text{SoC}, V_1)$.
    filter: F,
}
// --8<-- [end:estimator]

// The bounds on `F` are the whole contract between the estimator and its filter: it starts from a
// prior, predicts through the cell's `LinearProcess`, and updates on a `TerminalVoltage`. The EKF
// and the UKF both satisfy them, because the two models implement what each filter asks for.
impl<T, F> SocEstimator<T, F>
where
    T: RealField + Copy,
    F: GaussianFilter<Vector2<T>>
        + Predict<LinearProcess<T, U2, U1>>
        + for<'a> Update<TerminalVoltage<'a, T>, Report = GaussianReport<T, U1>>,
{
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
    /// use estimate_examples::battery::{Cell, Sensors, SocEstimator};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let unknown = SocEstimator::<f64>::new(cell, &Sensors::nominal(), f64::NAN, 0.1);
    /// assert_eq!(unknown.err(), Some(estimate::FilterError::NonFinite));
    /// # Ok::<(), estimate_examples::battery::OcvError>(())
    /// ```
    pub fn new(cell: Cell<T>, sensors: &Sensors<T>, soc: T, soc_deviation: T) -> Result<Self, FilterError> {
        let polarization_deviation: T = nalgebra::convert(RESTED_POLARIZATION_DEVIATION);
        let covariance = Matrix2::new(
            soc_deviation * soc_deviation,
            T::zero(),
            T::zero(),
            polarization_deviation * polarization_deviation,
        );
        Ok(Self {
            process: process(&cell, sensors)?,
            filter: F::from_prior(Vector2::new(soc, T::zero()), Dense::new(covariance)?)?,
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
    /// use estimate_examples::battery::{Cell, Sensors, SocEstimator};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let mut estimator = SocEstimator::<f64>::new(cell, &Sensors::nominal(), 0.5, 0.1)?;
    /// assert_eq!(estimator.step(1.0, f64::NAN).err(), Some(FilterError::NonFinite));
    /// # Ok::<(), Box<dyn core::error::Error>>(())
    /// ```
    // --8<-- [start:estimator_step]
    pub fn step(&mut self, current: T, voltage: T) -> Result<Estimate<T>, FilterError> {
        // The measurement model for this sample. It holds the current measured at the same
        // instant, so a new one is built every step.
        let sensor = TerminalVoltage {
            cell: &self.cell,
            sensors: &self.sensors,
            current,
        };
        // Work on a copy, so that an error from either call leaves `self.filter` as it was.
        let mut filter = self.filter.clone();
        // Update: correct the belief with the voltage read at this sample.
        let report = filter.update(&sensor, &Vector1::new(voltage))?;
        let estimate = Estimate {
            soc: filter.belief().mean().x,
            polarization: filter.belief().mean().y,
            covariance: filter.belief().covariance().dense(),
            nis: report.nis(),
        };
        // Predict: move the belief to the next sample, with this sample's current held.
        filter.predict(&self.process, &Vector1::new(current))?;
        self.filter = filter;
        Ok(estimate)
    }
    // --8<-- [end:estimator_step]

    /// Takes one sample period with no reading: predicts to the next sample, with no update.
    ///
    /// For a sensor that did not answer. The caller supplies a stand-in for the current, such as
    /// the last one measured, and how far off it may be. That deviation takes the place of
    /// [`Sensors::current_deviation`] in $Q$ for this period, so the belief widens by more than it
    /// does between readings. $Q$ treats the error as independent from one sample to the next, so
    /// over a long gap with a steady error the belief widens too little.
    ///
    /// # Arguments
    ///
    /// * `current` - The current assumed over the period, in amperes, positive on discharge.
    /// * `current_deviation` - The standard deviation of that assumption, in amperes.
    ///
    /// # Returns
    ///
    /// The belief at this sample, over $(\text{SoC}, V_1)$, before the prediction.
    ///
    /// # Errors
    ///
    /// A [`FilterError`] from the prediction, such as [`FilterError::NonFinite`] for a NaN
    /// current. The filter is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::covariance::Covariance;
    /// use estimate_examples::battery::{Cell, Sensors, SocEstimator};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let mut estimator = SocEstimator::<f64>::new(cell, &Sensors::nominal(), 0.5, 0.01)?;
    /// let before = estimator.coast(3.0, 1.0)?;
    /// let after = estimator.coast(3.0, 1.0)?;
    /// assert!(after.mean().x < before.mean().x);
    /// assert!(after.covariance().dense().m11 > before.covariance().dense().m11);
    /// # Ok::<(), Box<dyn core::error::Error>>(())
    /// ```
    // --8<-- [start:estimator_coast]
    pub fn coast(
        &mut self,
        current: T,
        current_deviation: T,
    ) -> Result<Gaussian<Vector2<T>, Dense<T, U2>>, FilterError> {
        // The same cell, with the current known only as well as the caller says.
        let sensors = Sensors {
            current_deviation,
            ..self.sensors
        };
        let process = process(&self.cell, &sensors)?;
        let mut filter = self.filter.clone();
        let belief = filter.belief().clone();
        filter.predict(&process, &Vector1::new(current))?;
        self.filter = filter;
        Ok(belief)
    }
    // --8<-- [end:estimator_coast]
}

/// The prior standard deviation of $V_1$ for a rested cell, in volts.
const RESTED_POLARIZATION_DEVIATION: f64 = 0.002;

/// What the augmented filter assumes about how the cell ages.
///
/// How well $R_0$ and $c = 1/C_{\mathrm{cap}}$ are known at the start, and how fast they may
/// wander. $R_0$ and $c$ are random walks, $R_{0,k+1} = R_{0,k} + w^R_k$ and $c_{k+1} = c_k + w^c_k$, with
/// $w^R_k \sim \mathcal{N}(0, \sigma_R^2)$ and $w^c_k \sim \mathcal{N}(0, \sigma_c^2)$ per sample.
/// The prior is centred on the cell's datasheet values, [`Cell::series_resistance`] and
/// $1 / $[`Cell::capacity`].
///
/// # Examples
///
/// ```
/// use estimate_examples::battery::Aging;
///
/// let aging = Aging::<f64>::nominal();
/// // c's prior deviation is 5% of 1 / 10,800 A·s.
/// assert!((aging.inverse_capacity_deviation * 10_800.0 - 0.05).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aging<T> {
    /// The prior standard deviation of $R_0$, in ohms.
    pub series_resistance_deviation: T,
    /// The prior standard deviation of $c$, in $(\text{A·s})^{-1}$.
    pub inverse_capacity_deviation: T,
    /// $\sigma_R$, the random walk of $R_0$ per sample, in ohms.
    pub series_resistance_walk: T,
    /// $\sigma_c$, the random walk of $c$ per sample, in $(\text{A·s})^{-1}$.
    pub inverse_capacity_walk: T,
}

impl<T: RealField + Copy> Aging<T> {
    /// The aging assumptions for [`Cell::nmc_3ah`] in the battery example.
    ///
    /// A prior of $R_0 \pm 5$ mΩ and $c$ within 5%; random walks of
    /// $\sigma_R = 10\ \mu\Omega$ and $\sigma_c = 2 \times 10^{-8}\ (\text{A·s})^{-1}$ per 1 s
    /// sample. Over an hour those let $R_0$ move by 0.6 mΩ and the capacity by about 1.3%, one
    /// standard deviation: enough to follow a cell that loses 20% of its capacity and gains 50% in
    /// $R_0$ over 17 hours of cycling.
    ///
    /// # Returns
    ///
    /// The assumptions.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::battery::Aging;
    ///
    /// assert!((Aging::<f32>::nominal().series_resistance_deviation - 0.005).abs() < 1e-9);
    /// ```
    pub fn nominal() -> Self {
        Self {
            series_resistance_deviation: nalgebra::convert(0.005),
            inverse_capacity_deviation: nalgebra::convert(0.05 / (3.0 * 3600.0)),
            series_resistance_walk: nalgebra::convert(1e-5),
            inverse_capacity_walk: nalgebra::convert(2e-8),
        }
    }
}

/// The augmented cell's dynamics, with $R_0$ and $c = 1/C_{\mathrm{cap}}$ as slow random walks.
///
/// The cell's dynamics, with the two parameters moved into the state:
///
/// ```math
/// \begin{aligned}
/// \text{SoC}_{k+1} &= \text{SoC}_k - \eta\, \Delta t\, c_k\, \tilde I_k, &
/// V_{1,k+1} &= a V_{1,k} + R_1 (1 - a) \tilde I_k, \\
/// R_{0,k+1} &= R_{0,k} + w^R_k, &
/// c_{k+1} &= c_k + w^c_k
/// \end{aligned}
/// ```
///
/// $c$ rather than $C_{\mathrm{cap}}$ keeps the SoC update bilinear in $c$ and $\tilde I$ instead
/// of rational. Given the measured current it is linear in the state, but the current noise now
/// multiplies $c$, so $Q$ depends on the state:
///
/// ```math
/// F = \begin{bmatrix}
///   1 & 0 & 0 & -\eta\, \Delta t\, \tilde I_k \\
///   0 & a & 0 & 0 \\
///   0 & 0 & 1 & 0 \\
///   0 & 0 & 0 & 1
/// \end{bmatrix}, \qquad
/// Q = \sigma_I^2\, b b^\top + \operatorname{diag}(Q_0, \sigma_R^2, \sigma_c^2), \qquad
/// b = \begin{bmatrix} -\eta\, \Delta t\, c_k \\ R_1 (1 - a) \\ 0 \\ 0 \end{bmatrix}
/// ```
///
/// with $a = e^{-\Delta t / (R_1 C_1)}$ and $Q_0$ the cell model's error on $(\text{SoC}, V_1)$.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianProcess;
/// use estimate_examples::battery::{Aging, AgingProcess, Cell, Sensors};
/// use nalgebra::{Vector1, Vector4};
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let model = AgingProcess::new(&cell, &Sensors::nominal(), &Aging::nominal())?;
/// // An hour at 2.4 A empties a 2.4 Ah cell: c = 1 / (2.4 × 3600) A⁻¹s⁻¹.
/// let mut state = Vector4::new(1.0, 0.0, 0.03, 1.0 / (2.4 * 3600.0));
/// for _ in 0..3600 {
///     state = model.transition(&state, &Vector1::new(2.4));
/// }
/// assert!(state.x.abs() < 1e-9);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
// --8<-- [start:aging_process_struct]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgingProcess<T: RealField> {
    /// $\eta \Delta t$, in seconds.
    charge_time: T,
    /// $a = e^{-\Delta t / (R_1 C_1)}$.
    decay: T,
    /// $R_1 (1 - a)$, in ohms.
    polarization_gain: T,
    /// $\sigma_I$, in amperes.
    current_deviation: T,
    /// $\operatorname{diag}(Q_0, \sigma_R^2, \sigma_c^2)$.
    model_error: Matrix4<T>,
}
// --8<-- [end:aging_process_struct]

impl<T: RealField + Copy> AgingProcess<T> {
    /// The augmented process for a cell, its sensors and the aging assumptions.
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell: $R_1$, $C_1$ and $\eta$. Its $R_0$ and capacity are not used, since
    ///   they are in the state.
    /// * `sensors` - The sample period, the current noise and $Q_0$.
    /// * `aging` - The random walks $\sigma_R$ and $\sigma_c$.
    ///
    /// # Returns
    ///
    /// The process, with the measured current as its one-element input.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a parameter makes $a$, $R_1 (1 - a)$ or $Q$ non-finite, such
    /// as a zero $R_1 C_1$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::battery::{Aging, AgingProcess, Cell, Sensors};
    ///
    /// let cell = Cell { polarization_capacitance: f64::NAN, ..Cell::nmc_3ah()? };
    /// let model = AgingProcess::new(&cell, &Sensors::nominal(), &Aging::nominal());
    /// assert_eq!(model.err(), Some(FilterError::NonFinite));
    /// # Ok::<(), estimate_examples::battery::OcvError>(())
    /// ```
    pub fn new(cell: &Cell<T>, sensors: &Sensors<T>, aging: &Aging<T>) -> Result<Self, FilterError> {
        let decay = (-sensors.time_step / (cell.polarization_resistance * cell.polarization_capacitance)).exp();
        let mut model_error = Matrix4::zeros();
        model_error.fixed_view_mut::<2, 2>(0, 0).copy_from(&sensors.model_error);
        model_error.m33 = aging.series_resistance_walk * aging.series_resistance_walk;
        model_error.m44 = aging.inverse_capacity_walk * aging.inverse_capacity_walk;
        let model = Self {
            charge_time: cell.coulombic_efficiency * sensors.time_step,
            decay,
            polarization_gain: cell.polarization_resistance * (T::one() - decay),
            current_deviation: sensors.current_deviation,
            model_error,
        };
        let parameters = [
            model.charge_time,
            model.decay,
            model.polarization_gain,
            model.current_deviation,
        ];
        if parameters.iter().chain(model_error.iter()).all(T::is_finite) {
            Ok(model)
        } else {
            Err(FilterError::NonFinite)
        }
    }
}

// --8<-- [start:aging_process]
// Layer 1, what the model is: a process on the state (SoC, V1, R0, c), driven by the measured
// current, held in a 1-vector.
impl<T: RealField + Copy> ProcessModel<Vector4<T>> for AgingProcess<T> {
    type Input = Vector1<T>;
}

// Layer 2, what it can compute for a Gaussian filter: the mean f(x, I) and the covariance Q(x).
// The EKF's and the UKF's `predict` both call these. Q depends on the state, through c.
impl<T: RealField + Copy> GaussianProcess<Vector4<T>> for AgingProcess<T> {
    /// $f(x, \tilde I) = (\text{SoC} - \eta \Delta t c \tilde I,\ a V_1 + R_1 (1 - a) \tilde I,\ R_0,\ c)$.
    fn transition(&self, state: &Vector4<T>, current: &Vector1<T>) -> Vector4<T> {
        let (soc, polarization, series_resistance, inverse_capacity) = (state.x, state.y, state.z, state.w);
        Vector4::new(
            soc - self.charge_time * inverse_capacity * current.x,
            self.decay * polarization + self.polarization_gain * current.x,
            series_resistance,
            inverse_capacity,
        )
    }

    /// $Q = \sigma_I^2 b b^\top + \operatorname{diag}(Q_0, \sigma_R^2, \sigma_c^2)$, with $b$ at
    /// the state's $c$.
    fn process_noise(&self, state: &Vector4<T>, _current: &Vector1<T>) -> Matrix4<T> {
        let input = Vector4::new(
            -self.charge_time * state.w,
            self.polarization_gain,
            T::zero(),
            T::zero(),
        );
        input * input.transpose() * (self.current_deviation * self.current_deviation) + self.model_error
    }
}

// What the EKF also needs: the Jacobian F, written out. The UKF never calls this.
impl<T: RealField + Copy> LinearizeProcess<Vector4<T>> for AgingProcess<T> {
    /// $F$: the identity, with $a$ for $V_1$ and $-\eta \Delta t \tilde I$ coupling $c$ into
    /// the SoC.
    fn transition_jacobian(&self, _state: &Vector4<T>, current: &Vector1<T>) -> Result<Matrix4<T>, FilterError> {
        let mut jacobian = Matrix4::identity();
        jacobian.m14 = -self.charge_time * current.x;
        jacobian.m22 = self.decay;
        Ok(jacobian)
    }
}
// --8<-- [end:aging_process]

/// The terminal voltage of the augmented cell, with $R_0$ taken from the state.
///
/// ```math
/// h(x) = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 \tilde I, \qquad
/// H = \begin{bmatrix} \operatorname{OCV}'(\text{SoC}) & -1 & -\tilde I & 0 \end{bmatrix}, \qquad
/// R = \sigma_V^2 + R_0^2 \sigma_I^2
/// ```
///
/// $R_0$ is observable through $-\tilde I$ in $H$, best when the current steps, since $V_1$
/// cannot follow a step and the OCV barely moves in one sample. $c$ does not enter $h$ at all: it
/// is seen only through the SoC it predicts, over excursions long enough for the OCV to change.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianMeasurement;
/// use estimate_examples::battery::{AgingVoltage, Cell, Sensors};
/// use nalgebra::Vector4;
///
/// let cell = Cell::<f64>::nmc_3ah()?;
/// let sensors = Sensors::nominal();
/// let sensor = AgingVoltage { cell: &cell, sensors: &sensors, current: 2.0 };
/// // Full, polarized by 10 mV, at 2 A through an aged 45 mΩ: 4.18 - 0.01 - 0.09.
/// let voltage = sensor.observe(&Vector4::new(1.0, 0.01, 0.045, 1.0 / 10_800.0));
/// assert!((voltage.x - 4.08).abs() < 1e-9);
/// # Ok::<(), estimate_examples::battery::OcvError>(())
/// ```
// --8<-- [start:aging_voltage]
#[derive(Clone, Copy, Debug)]
pub struct AgingVoltage<'a, T: RealField> {
    /// The cell, for its OCV curve. Its $R_0$ is not used, since it is in the state.
    pub cell: &'a Cell<T>,
    /// The sensors' noise.
    pub sensors: &'a Sensors<T>,
    /// The measured current $\tilde I$ at the same instant, in amperes, positive on discharge.
    pub current: T,
}

// Layer 1, what the model is: the same one-voltage reading, now on the four-element state.
impl<T: RealField + Copy> MeasurementModel<Vector4<T>> for AgingVoltage<'_, T> {
    type Z = Vector1<T>;
}

// Layer 2, what it can compute for a Gaussian filter: h(x) and R(x), both reading R0 from the
// state.
impl<T: RealField + Copy> GaussianMeasurement<Vector4<T>> for AgingVoltage<'_, T> {
    /// $h(x) = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 \tilde I$.
    fn observe(&self, state: &Vector4<T>) -> Vector1<T> {
        let (soc, polarization, series_resistance) = (state.x, state.y, state.z);
        Vector1::new(self.cell.ocv.voltage(soc) - polarization - series_resistance * self.current)
    }

    /// $R = \sigma_V^2 + R_0^2 \sigma_I^2$, at the state's $R_0$.
    fn measurement_noise(&self, state: &Vector4<T>) -> Matrix1<T> {
        let current_part = state.z * self.sensors.current_deviation;
        Matrix1::new(self.sensors.voltage_deviation * self.sensors.voltage_deviation + current_part * current_part)
    }
}

// What the EKF also needs: the Jacobian H, with a column for R0. The UKF never calls this.
impl<T: RealField + Copy> LinearizeMeasurement<Vector4<T>> for AgingVoltage<'_, T> {
    /// $H = [\operatorname{OCV}'(\text{SoC}) \quad -1 \quad -\tilde I \quad 0]$.
    fn observation_jacobian(&self, state: &Vector4<T>) -> Result<Matrix1x4<T>, FilterError> {
        Ok(Matrix1x4::new(
            self.cell.ocv.slope(state.x),
            -T::one(),
            -self.current,
            T::zero(),
        ))
    }
}
// --8<-- [end:aging_voltage]

/// One sample's estimate from the augmented filter.
///
/// # Examples
///
/// ```
/// use estimate_examples::battery::AgingEstimate;
/// use nalgebra::Matrix4;
///
/// let estimate = AgingEstimate {
///     soc: 0.5_f64,
///     polarization: 0.0,
///     series_resistance: 0.03,
///     inverse_capacity: 1.0 / 10_800.0,
///     covariance: Matrix4::from_diagonal(&[1e-4, 1e-6, 1e-6, 1e-12].into()),
///     nis: 1.0,
/// };
/// assert!((estimate.capacity() - 10_800.0).abs() < 1e-6);
/// assert!((estimate.soc_deviation() - 0.01).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgingEstimate<T: RealField> {
    /// The state of charge.
    pub soc: T,
    /// The polarization voltage $V_1$, in volts.
    pub polarization: T,
    /// The series resistance $R_0$, in ohms.
    pub series_resistance: T,
    /// The inverse capacity $c = 1/C_{\mathrm{cap}}$, in $(\text{A·s})^{-1}$.
    pub inverse_capacity: T,
    /// The covariance of $(\text{SoC}, V_1, R_0, c)$.
    pub covariance: Matrix4<T>,
    /// The voltage innovation's NIS.
    pub nis: T,
}

impl<T: RealField + Copy> AgingEstimate<T> {
    /// The SoC standard deviation, $\sqrt{P_{11}}$.
    ///
    /// # Returns
    ///
    /// $\sigma_{\text{SoC}}$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::battery::AgingEstimate;
    /// use nalgebra::Matrix4;
    ///
    /// let covariance = Matrix4::from_diagonal(&[0.04_f64, 0.0, 0.0, 0.0].into());
    /// let estimate = AgingEstimate { soc: 0.5, polarization: 0.0, series_resistance: 0.03, inverse_capacity: 1e-4, covariance, nis: 1.0 };
    /// assert!((estimate.soc_deviation() - 0.2).abs() < 1e-12);
    /// ```
    pub fn soc_deviation(&self) -> T {
        self.covariance.m11.sqrt()
    }

    /// The $R_0$ standard deviation, $\sqrt{P_{33}}$.
    ///
    /// # Returns
    ///
    /// $\sigma_{R_0}$, in ohms.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::battery::AgingEstimate;
    /// use nalgebra::Matrix4;
    ///
    /// let covariance = Matrix4::from_diagonal(&[0.0_f64, 0.0, 1e-6, 0.0].into());
    /// let estimate = AgingEstimate { soc: 0.5, polarization: 0.0, series_resistance: 0.03, inverse_capacity: 1e-4, covariance, nis: 1.0 };
    /// assert!((estimate.series_resistance_deviation() - 1e-3).abs() < 1e-12);
    /// ```
    pub fn series_resistance_deviation(&self) -> T {
        self.covariance.m33.sqrt()
    }

    /// The capacity $C_{\mathrm{cap}} = 1/c$.
    ///
    /// # Returns
    ///
    /// $1/c$, in ampere-seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::battery::AgingEstimate;
    /// use nalgebra::Matrix4;
    ///
    /// let estimate = AgingEstimate { soc: 0.5_f64, polarization: 0.0, series_resistance: 0.03, inverse_capacity: 1.0 / 8640.0, covariance: Matrix4::zeros(), nis: 1.0 };
    /// // 8640 A·s is 2.4 Ah.
    /// assert!((estimate.capacity() / 3600.0 - 2.4).abs() < 1e-12);
    /// ```
    pub fn capacity(&self) -> T {
        T::one() / self.inverse_capacity
    }

    /// The capacity's standard deviation to first order, $\sqrt{P_{44}} / c^2$.
    ///
    /// # Returns
    ///
    /// $\sigma_C$, in ampere-seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::battery::AgingEstimate;
    /// use nalgebra::Matrix4;
    ///
    /// // c = 1e-4 ± 1e-6, a 1% deviation, so C = 10,000 ± 100 A·s.
    /// let covariance = Matrix4::from_diagonal(&[0.0_f64, 0.0, 0.0, 1e-12].into());
    /// let estimate = AgingEstimate { soc: 0.5, polarization: 0.0, series_resistance: 0.03, inverse_capacity: 1e-4, covariance, nis: 1.0 };
    /// assert!((estimate.capacity_deviation() - 100.0).abs() < 1e-6);
    /// ```
    pub fn capacity_deviation(&self) -> T {
        self.covariance.m44.sqrt() / (self.inverse_capacity * self.inverse_capacity)
    }
}

/// The augmented estimator of SoC, $V_1$, $R_0$ and $c = 1/C_{\mathrm{cap}}$, stepped per sample.
///
/// The same loop as [`SocEstimator`] on $x = (\text{SoC}, V_1, R_0, c)$, with [`AgingProcess`]
/// and [`AgingVoltage`]. The filter `F` is the EKF unless chosen otherwise; it allocates nothing,
/// with `Const<4>` dimensions, and returns a `Result` from every step.
///
/// # Examples
///
/// ```
/// use estimate::gaussian::Ukf;
/// use estimate_examples::battery::{Aging, AgingEstimator, Cell, Sensors};
///
/// // A cell whose R0 has grown from 30 to 40 mΩ, pulsed between rest and 3 A.
/// let cell = Cell::<f32>::nmc_3ah()?;
/// let mut estimator = AgingEstimator::<f32, Ukf<_>>::new(cell.clone(), &Sensors::nominal(), &Aging::nominal(), 0.8, 0.01)?;
/// let mut soc = 0.8_f32;
/// let mut estimate = None;
/// for second in 0..600 {
///     let current = if second % 20 < 10 { 3.0 } else { 0.0 };
///     let voltage = cell.ocv.voltage(soc) - 0.040 * current;
///     estimate = Some(estimator.step(current, voltage)?);
///     soc -= current / cell.capacity;
/// }
/// let estimate = estimate.ok_or(estimate::FilterError::Degenerate)?;
/// assert!((estimate.series_resistance - 0.040).abs() < 0.002);
/// # Ok::<(), Box<dyn core::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct AgingEstimator<T: RealField, F = Ekf<Vector4<T>>> {
    /// The cell, for its OCV curve.
    cell: Cell<T>,
    /// The sensors.
    sensors: Sensors<T>,
    /// The augmented process.
    process: AgingProcess<T>,
    /// The filter on $(\text{SoC}, V_1, R_0, c)$.
    filter: F,
}

impl<T, F> AgingEstimator<T, F>
where
    T: RealField + Copy,
    F: GaussianFilter<Vector4<T>>
        + Predict<AgingProcess<T>>
        + for<'a> Update<AgingVoltage<'a, T>, Report = GaussianReport<T, U1>>,
{
    /// A filter at an initial SoC guess and the cell's datasheet $R_0$ and capacity.
    ///
    /// The cell is taken as rested, $V_1 = 0 \pm 2$ mV.
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell, as its datasheet gives it: $R_0$ and $1 / C_{\mathrm{cap}}$ are the
    ///   prior means of the parameters.
    /// * `sensors` - The sample period and the sensors' noise.
    /// * `aging` - The parameters' prior deviations and random walks.
    /// * `soc` - The initial SoC guess.
    /// * `soc_deviation` - Its standard deviation.
    ///
    /// # Returns
    ///
    /// The estimator, before its first sample.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a cell or aging parameter, `soc` or `soc_deviation` is not
    /// finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::battery::{Aging, AgingEstimator, Cell, Sensors};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let unknown = AgingEstimator::<f64>::new(cell, &Sensors::nominal(), &Aging::nominal(), f64::NAN, 0.1);
    /// assert_eq!(unknown.err(), Some(estimate::FilterError::NonFinite));
    /// # Ok::<(), estimate_examples::battery::OcvError>(())
    /// ```
    // --8<-- [start:aging_estimator_new]
    pub fn new(
        cell: Cell<T>,
        sensors: &Sensors<T>,
        aging: &Aging<T>,
        soc: T,
        soc_deviation: T,
    ) -> Result<Self, FilterError> {
        let polarization_deviation: T = nalgebra::convert(RESTED_POLARIZATION_DEVIATION);
        let deviations = Vector4::new(
            soc_deviation,
            polarization_deviation,
            aging.series_resistance_deviation,
            aging.inverse_capacity_deviation,
        );
        // The prior mean of the two parameters is the datasheet's R0 and 1 / capacity.
        let mean = Vector4::new(soc, T::zero(), cell.series_resistance, T::one() / cell.capacity);
        let covariance = Matrix4::from_diagonal(&deviations.component_mul(&deviations));
        Ok(Self {
            process: AgingProcess::new(&cell, sensors, aging)?,
            filter: F::from_prior(mean, Dense::new(covariance)?)?,
            cell,
            sensors: *sensors,
        })
    }
    // --8<-- [end:aging_estimator_new]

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
    /// use estimate_examples::battery::{Aging, AgingEstimator, Cell, Sensors};
    ///
    /// let cell = Cell::<f64>::nmc_3ah()?;
    /// let mut estimator = AgingEstimator::<f64>::new(cell, &Sensors::nominal(), &Aging::nominal(), 0.5, 0.1)?;
    /// assert_eq!(estimator.step(f64::INFINITY, 3.7).err(), Some(FilterError::NonFinite));
    /// # Ok::<(), Box<dyn core::error::Error>>(())
    /// ```
    pub fn step(&mut self, current: T, voltage: T) -> Result<AgingEstimate<T>, FilterError> {
        let sensor = AgingVoltage {
            cell: &self.cell,
            sensors: &self.sensors,
            current,
        };
        let mut filter = self.filter.clone();
        let report = filter.update(&sensor, &Vector1::new(voltage))?;
        let mean = *filter.belief().mean();
        let estimate = AgingEstimate {
            soc: mean.x,
            polarization: mean.y,
            series_resistance: mean.z,
            inverse_capacity: mean.w,
            covariance: filter.belief().covariance().dense(),
            nis: report.nis(),
        };
        filter.predict(&self.process, &Vector1::new(current))?;
        self.filter = filter;
        Ok(estimate)
    }
}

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
/// use estimate_examples::battery::{Sample, samples};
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
    /// use estimate_examples::battery::{SAMPLE_BYTES, Sample};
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
/// use estimate_examples::battery::{Sample, samples};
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
    use estimate::covariance::Covariance;
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    use nalgebra::{Matrix1, Matrix1x2, Vector1, Vector2};
    use proptest::prelude::*;

    use super::{Cell, Ocv, Sensors, SocEstimator, TerminalVoltage};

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
    fn coasting_widens_the_belief_and_a_reading_recovers_it() {
        let cell = Cell::<f64>::nmc_3ah().expect("a valid table");
        // At rest, the terminal voltage is the OCV.
        let rested = cell.ocv.voltage(0.8);
        let mut estimator = SocEstimator::<f64>::new(cell, &Sensors::nominal(), 0.8, 0.1).expect("a valid prior");
        for _ in 0..60 {
            estimator.step(0.0, rested).expect("a finite reading");
        }
        let settled = estimator.step(0.0, rested).expect("a finite reading").soc_deviation();
        let mut previous = 0.0;
        for _ in 0..60 {
            let belief = estimator.coast(0.0, 2.0).expect("a finite current");
            let deviation = belief.covariance().dense().m11.sqrt();
            assert!(deviation > previous, "{deviation} after {previous}");
            previous = deviation;
        }
        assert!(previous > settled);
        assert!(estimator.coast(f64::NAN, 2.0).is_err());
        let recovered = estimator.step(0.0, rested).expect("a finite reading");
        assert!(recovered.soc_deviation() < previous);
        assert!((recovered.soc - 0.8).abs() < 0.01);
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
