//! Models for machine health monitoring: a hidden health mode, seen through vibration readings.
//!
//! The machine is healthy, worn or faulty, $m_k \in \lbrace \mathrm{H}, \mathrm{W}, \mathrm{F} \rbrace$,
//! stored as a cell index ([`HEALTHY`], [`WORN`], [`FAULTY`]). It only degrades, unless a repair
//! ([`Maintenance::Repair`]) returns it to healthy. One step is one hourly inspection, which reads
//! the log of the RMS vibration amplitude, $y_k = \log z_k$.
//!
//! Two model families share the mode dynamics [`Degradation`]:
//!
//! | Model | Kind | Filter that needs only it |
//! |---|---|---|
//! | [`Degradation`] | $\log \Pi_{ij}(u)$, a `TransitionDensity<usize>` | histogram |
//! | [`VibrationLevels`] | $y_k \mid m_k \sim \mathcal{N}(\mu_{m_k}, s_{m_k}^2)$, a `Likelihood<usize>` | histogram |
//! | [`SwitchingTrend`] | the mode, plus a trend $\xi_k$ linear given the mode | RBPF |
//! | [`TrendSensor`] | $y_k = C \xi_k + v_k$ | RBPF |
//!
//! The first pair is the discrete-only model of #36, filtered exactly by the histogram filter. The
//! second is the jump Markov linear system of #40, where the vibration level drifts at a rate set
//! by the mode, and the RBPF samples the mode and runs one Kalman filter per particle on the trend.
//!
//! # Examples
//!
//! The discrete model, one inspection:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::discrete::HistogramFilter;
//! use estimate::filter::{Predict, Update};
//! use estimate_examples::machine_health::{Degradation, FAULTY, HEALTHY, Maintenance, VibrationLevels};
//!
//! let degradation = Degradation::new(1e-3, 5e-3, 1e-5)?;
//! let levels = VibrationLevels { means: [0.0, 0.4, 1.0], deviations: [0.25; 3] };
//! let mut filter = HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])?;
//! filter.predict(&degradation, &Maintenance::Run)?;
//! // A reading between the healthy and worn levels: worn and faulty start rare, so one reading
//! // barely moves the belief.
//! filter.update(&levels, &0.6)?;
//! assert!(filter.probability(HEALTHY)? > 0.9);
//! assert!(filter.probability(FAULTY)? < 0.01);
//! # Ok::<(), FilterError>(())
//! ```

use std::fmt;

use estimate::FilterError;
use estimate::discrete::Neighbourhood;
use estimate::model::{Likelihood, MeasurementModel, ProcessModel, TransitionDensity};
use estimate::rand_core::Rng;
use estimate::rao_blackwell::{
    ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep, NonlinearStep,
};
use nalgebra::{Matrix1, Matrix1x2, Matrix2, OVector, U0, U2, Vector1, Vector2};

/// The healthy mode H, as a cell index.
pub const HEALTHY: usize = 0;
/// The worn mode W, as a cell index.
pub const WORN: usize = 1;
/// The faulty mode F, as a cell index.
pub const FAULTY: usize = 2;
/// The number of modes.
pub const MODE_COUNT: usize = 3;
/// The mode names, by cell index.
pub const MODE_NAMES: [&str; MODE_COUNT] = ["H", "W", "F"];

/// $\frac{1}{2} \log 2\pi$.
const HALF_LOG_TWO_PI: f64 = 0.918_938_533_204_672_8;
/// $2^{32}$, to turn a `u32` draw into a uniform number in $[0, 1)$.
const TWO_TO_THE_32: f64 = 4_294_967_296.0;

/// The input $u_k$: keep running, or repair the machine.
///
/// # Examples
///
/// ```
/// use estimate_examples::machine_health::Maintenance;
///
/// assert_ne!(Maintenance::Run, Maintenance::Repair);
/// ```
// --8<-- [start:maintenance]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Maintenance {
    /// Keep running: the machine may degrade.
    Run,
    /// Repair: the machine is healthy at the next step.
    Repair,
}
// --8<-- [end:maintenance]

/// The mode dynamics: degradation while running, and a reset to healthy on repair.
///
/// With $\Pi_{ij}(u) = p(m_{k+1} = j \mid m_k = i, u_k = u)$:
///
/// ```math
/// \Pi(\text{run}) = \begin{bmatrix}
/// 1 - p_{\mathrm{HW}} - p_{\mathrm{HF}} & p_{\mathrm{HW}} & p_{\mathrm{HF}} \\
/// 0 & 1 - p_{\mathrm{WF}} & p_{\mathrm{WF}} \\
/// 0 & 0 & 1
/// \end{bmatrix},
/// \qquad
/// \Pi(\text{repair}) = \begin{bmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 0 & 0 \end{bmatrix}
/// ```
///
/// It is a [`TransitionDensity<usize>`](TransitionDensity), $\log \Pi_{ij}(u)$, with the dense
/// [`Neighbourhood`] (three cells, so no stencil is worth having).
///
/// # Examples
///
/// ```
/// use estimate::model::TransitionDensity;
/// use estimate_examples::machine_health::{Degradation, HEALTHY, Maintenance, WORN};
///
/// let degradation = Degradation::new(1e-3, 5e-3, 1e-5)?;
/// assert_eq!(degradation.probability(WORN, HEALTHY, Maintenance::Run)?, 1e-3);
/// assert_eq!(degradation.log_transition(&HEALTHY, &WORN, &Maintenance::Run)?, f64::NEG_INFINITY);
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:degradation]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Degradation {
    /// $p_{\mathrm{HW}}$.
    healthy_to_worn: f64,
    /// $p_{\mathrm{WF}}$.
    worn_to_faulty: f64,
    /// $p_{\mathrm{HF}}$.
    healthy_to_faulty: f64,
}
// --8<-- [end:degradation]

impl Degradation {
    /// The degradation model from its per-step probabilities.
    ///
    /// # Arguments
    ///
    /// * `healthy_to_worn` - $p_{\mathrm{HW}}$.
    /// * `worn_to_faulty` - $p_{\mathrm{WF}}$.
    /// * `healthy_to_faulty` - $p_{\mathrm{HF}}$, sudden failures that skip worn.
    ///
    /// # Returns
    ///
    /// The model.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a probability is NaN or outside $[0, 1]$, or if
    /// $p_{\mathrm{HW}} + p_{\mathrm{HF}} > 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::Degradation;
    ///
    /// assert!(Degradation::new(1e-3, 5e-3, 1e-5).is_ok());
    /// assert!(Degradation::new(0.7, 5e-3, 0.7).is_err());
    /// ```
    pub fn new(healthy_to_worn: f64, worn_to_faulty: f64, healthy_to_faulty: f64) -> Result<Self, FilterError> {
        let probabilities = [
            healthy_to_worn,
            worn_to_faulty,
            healthy_to_faulty,
            healthy_to_worn + healthy_to_faulty,
        ];
        if !probabilities
            .iter()
            .all(|probability| (0.0..=1.0).contains(probability))
        {
            return Err(FilterError::NonFinite);
        }
        Ok(Self {
            healthy_to_worn,
            worn_to_faulty,
            healthy_to_faulty,
        })
    }

    /// One row of $\Pi(u)$: the distribution of the next mode given the current one.
    ///
    /// # Arguments
    ///
    /// * `mode` - The current mode $i$.
    /// * `maintenance` - The input $u$.
    ///
    /// # Returns
    ///
    /// $\Pi_{i \cdot}(u)$, which sums to one.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if `mode` is not below [`MODE_COUNT`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Degradation, FAULTY, Maintenance};
    ///
    /// let degradation = Degradation::new(1e-3, 5e-3, 1e-5)?;
    /// assert_eq!(degradation.row(FAULTY, Maintenance::Run)?, [0.0, 0.0, 1.0]);
    /// assert_eq!(degradation.row(FAULTY, Maintenance::Repair)?, [1.0, 0.0, 0.0]);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn row(&self, mode: usize, maintenance: Maintenance) -> Result<[f64; MODE_COUNT], FilterError> {
        // --8<-- [start:row]
        let row = match (maintenance, mode) {
            (Maintenance::Repair, HEALTHY | WORN | FAULTY) => [1.0, 0.0, 0.0],
            (Maintenance::Run, HEALTHY) => [
                1.0 - self.healthy_to_worn - self.healthy_to_faulty,
                self.healthy_to_worn,
                self.healthy_to_faulty,
            ],
            (Maintenance::Run, WORN) => [0.0, 1.0 - self.worn_to_faulty, self.worn_to_faulty],
            (Maintenance::Run, FAULTY) => [0.0, 0.0, 1.0],
            _ => {
                return Err(FilterError::DimensionMismatch {
                    expected: MODE_COUNT,
                    found: mode,
                });
            }
        };
        // --8<-- [end:row]
        Ok(row)
    }

    /// One entry of $\Pi(u)$.
    ///
    /// # Arguments
    ///
    /// * `next` - The next mode $j$.
    /// * `mode` - The current mode $i$.
    /// * `maintenance` - The input $u$.
    ///
    /// # Returns
    ///
    /// $\Pi_{ij}(u)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if a mode is not below [`MODE_COUNT`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Degradation, FAULTY, Maintenance, WORN};
    ///
    /// let degradation = Degradation::new(1e-3, 5e-3, 1e-5)?;
    /// assert_eq!(degradation.probability(FAULTY, WORN, Maintenance::Run)?, 5e-3);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn probability(&self, next: usize, mode: usize, maintenance: Maintenance) -> Result<f64, FilterError> {
        self.row(mode, maintenance)?
            .get(next)
            .copied()
            .ok_or(FilterError::DimensionMismatch {
                expected: MODE_COUNT,
                found: next,
            })
    }

    /// Draws the next mode from $\Pi_{i \cdot}(u)$, by inverting its cumulative distribution.
    ///
    /// # Arguments
    ///
    /// * `mode` - The current mode $i$.
    /// * `maintenance` - The input $u$.
    /// * `uniform` - A uniform draw from $[0, 1)$.
    ///
    /// # Returns
    ///
    /// The smallest $j$ with $\sum_{j' \le j} \Pi_{i j'}(u) > $ `uniform`.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if `mode` is not below [`MODE_COUNT`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Degradation, FAULTY, HEALTHY, Maintenance, WORN};
    ///
    /// let degradation = Degradation::new(1e-3, 5e-3, 1e-5)?;
    /// assert_eq!(degradation.sample(HEALTHY, Maintenance::Run, 0.5)?, HEALTHY);
    /// assert_eq!(degradation.sample(WORN, Maintenance::Run, 0.999)?, FAULTY);
    /// assert_eq!(degradation.sample(FAULTY, Maintenance::Repair, 0.999)?, HEALTHY);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn sample(&self, mode: usize, maintenance: Maintenance, uniform: f64) -> Result<usize, FilterError> {
        let mut cumulative = 0.0;
        let mut last_possible = HEALTHY;
        for (next, probability) in self.row(mode, maintenance)?.into_iter().enumerate() {
            if probability > 0.0 {
                last_possible = next;
            }
            cumulative += probability;
            if uniform < cumulative {
                return Ok(next);
            }
        }
        // Round-off can leave the total a hair below one.
        Ok(last_possible)
    }
}

// --8<-- [start:transition]
// Layer 1, what the model is: a process on a mode index (0, 1 or 2), driven by the maintenance
// input. A `usize` is not a manifold, and the base trait does not ask it to be.
impl ProcessModel<usize> for Degradation {
    type Input = Maintenance;
}

// Layer 2, what it can compute: the log-probability of one transition. This is the only process
// capability the model has. There is no `GaussianProcess` impl, because a jump between three
// modes has no mean f(x) or covariance Q. The histogram filter's `predict` calls this once for
// every pair of cells.
impl TransitionDensity<usize> for Degradation {
    type Scalar = f64;

    /// log Π_ij(u), with i = mode and j = next. An impossible jump is log 0 = -∞.
    fn log_transition(&self, next: &usize, mode: &usize, maintenance: &Maintenance) -> Result<f64, FilterError> {
        Ok(self.probability(*next, *mode, *maintenance)?.ln())
    }
}

// Which cells `predict` sums over for each destination. The default is every cell, which is right
// for three modes; a large grid would list only the cells a step can reach.
impl Neighbourhood for Degradation {}
// --8<-- [end:transition]

/// The discrete model's vibration reading: log-normal, at a level set by the mode.
///
/// ```math
/// y_k = \log z_k \mid m_k \sim \mathcal{N}\!\left(\mu_{m_k}, s_{m_k}^2\right), \qquad
/// \mu_{\mathrm{H}} < \mu_{\mathrm{W}} < \mu_{\mathrm{F}}
/// ```
///
/// It is a [`Likelihood<usize>`](Likelihood) on the log reading $y_k$.
///
/// # Examples
///
/// ```
/// use estimate::model::Likelihood;
/// use estimate_examples::machine_health::{FAULTY, HEALTHY, VibrationLevels};
///
/// let levels = VibrationLevels { means: [0.0, 0.4, 1.0], deviations: [0.25; 3] };
/// // A reading at the faulty level is far likelier under F than under H.
/// assert!(levels.log_likelihood(&FAULTY, &1.0)? > levels.log_likelihood(&HEALTHY, &1.0)?);
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:likelihood]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VibrationLevels {
    /// The mean log levels $\mu_m$, by mode.
    pub means: [f64; MODE_COUNT],
    /// The standard deviations $s_m$, by mode.
    pub deviations: [f64; MODE_COUNT],
}

// Layer 1, what the model is: a sensor on the mode index whose reading is one number, the log
// RMS vibration.
impl MeasurementModel<usize> for VibrationLevels {
    type Z = f64;
}

// Layer 2, what it can compute: the log-density of a reading given the mode. The noise happens
// to be Gaussian, but the state is a mode index, so there is no h(x) to differentiate and no
// `GaussianMeasurement` impl. The histogram filter's `update` calls this once per cell.
impl Likelihood<usize> for VibrationLevels {
    type Scalar = f64;

    /// log N(y; μ_m, s_m²).
    fn log_likelihood(&self, mode: &usize, log_rms: &f64) -> Result<f64, FilterError> {
        let mismatch = FilterError::DimensionMismatch {
            expected: MODE_COUNT,
            found: *mode,
        };
        let mean = self.means.get(*mode).ok_or(mismatch)?;
        let deviation = self.deviations.get(*mode).ok_or(mismatch)?;
        let standardized = (log_rms - mean) / deviation;
        Ok(-0.5 * standardized.powi(2) - deviation.ln() - HALF_LOG_TWO_PI)
    }
}
// --8<-- [end:likelihood]

/// The hybrid model's process: the mode jumps by [`Degradation`], and the trend is linear given it.
///
/// The trend $\xi_k = (\ell_k, d_k)$ is the log vibration level and its drift rate. The drift
/// relaxes toward the new mode's mean drift $\bar d_m$ at rate $1 - a$:
///
/// ```math
/// \xi_{k+1} = A\, \xi_k + b(m_{k+1}) + w_k, \qquad
/// w_k \sim \mathcal{N}\!\left(0, Q(m_{k+1})\right), \qquad
/// A = \begin{bmatrix} 1 & \Delta t \\ 0 & a \end{bmatrix}, \qquad
/// b(m) = \begin{bmatrix} 0 \\ (1 - a)\, \bar d_m \end{bmatrix}
/// ```
///
/// with $Q(m) = \operatorname{diag}(q_\ell, q_{d,m})$. A repair resets the trend to a fresh draw
/// of the new machine's prior, $\xi_{k+1} \sim \mathcal{N}(\bar\xi_0, P_0)$: $A = 0$,
/// $b = \bar\xi_0$, $Q = P_0$. The mode does not depend on $\xi$, so the coupling has dimension
/// zero and the RBPF runs as a jump Markov linear filter.
///
/// # Examples
///
/// ```
/// use estimate_examples::machine_health::{Degradation, FAULTY, Maintenance, SwitchingTrend};
/// use nalgebra::{Matrix2, Vector2};
///
/// let trend = SwitchingTrend {
///     degradation: Degradation::new(1e-3, 5e-3, 1e-5)?,
///     time_step: 1.0,
///     relaxation: 0.95,
///     drift_means: [0.0, 0.005, 0.05],
///     level_noise: 1e-6,
///     drift_noises: [1e-8; 3],
///     reset_mean: Vector2::zeros(),
///     reset_covariance: Matrix2::from_diagonal(&Vector2::new(0.01, 1e-6)),
/// };
/// let step = trend.linear_dynamics(FAULTY, Maintenance::Run)?;
/// // The drift relaxes toward 0.05 per hour: b = (0, 0.05 · 0.05).
/// assert!((step.offset.y - 0.0025).abs() < 1e-12);
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:switching_trend]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchingTrend {
    /// The mode dynamics $\Pi(u)$.
    pub degradation: Degradation,
    /// The step $\Delta t$, in hours.
    pub time_step: f64,
    /// The drift's persistence $a$ per step.
    pub relaxation: f64,
    /// The mean drift $\bar d_m$ by mode, in log units per hour.
    pub drift_means: [f64; MODE_COUNT],
    /// The level's process noise variance $q_\ell$ per step.
    pub level_noise: f64,
    /// The drift's process noise variance $q_{d,m}$ per step, by mode.
    pub drift_noises: [f64; MODE_COUNT],
    /// The trend's mean $\bar\xi_0$ for a new or repaired machine.
    pub reset_mean: Vector2<f64>,
    /// The trend's covariance $P_0$ for a new or repaired machine.
    pub reset_covariance: Matrix2<f64>,
}
// --8<-- [end:switching_trend]

impl SwitchingTrend {
    /// The trend's dynamics into a mode: $(A, b(m), Q(m))$, or the reset after a repair.
    ///
    /// # Arguments
    ///
    /// * `next` - The new mode $m_{k+1}$.
    /// * `maintenance` - The input $u_k$.
    ///
    /// # Returns
    ///
    /// The [`LinearStep`] for $\xi_k \to \xi_{k+1}$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if `next` is not below [`MODE_COUNT`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Degradation, HEALTHY, Maintenance, SwitchingTrend};
    /// use nalgebra::{Matrix2, Vector2};
    ///
    /// let trend = SwitchingTrend {
    ///     degradation: Degradation::new(1e-3, 5e-3, 1e-5)?,
    ///     time_step: 1.0,
    ///     relaxation: 0.95,
    ///     drift_means: [0.0, 0.005, 0.05],
    ///     level_noise: 1e-6,
    ///     drift_noises: [1e-8; 3],
    ///     reset_mean: Vector2::zeros(),
    ///     reset_covariance: Matrix2::from_diagonal(&Vector2::new(0.01, 1e-6)),
    /// };
    /// let repair = trend.linear_dynamics(HEALTHY, Maintenance::Repair)?;
    /// assert_eq!(repair.transition, Matrix2::zeros());
    /// assert_eq!(repair.noise, trend.reset_covariance);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn linear_dynamics(&self, next: usize, maintenance: Maintenance) -> Result<LinearStep<f64, U2>, FilterError> {
        let mismatch = FilterError::DimensionMismatch {
            expected: MODE_COUNT,
            found: next,
        };
        let drift_mean = self.drift_means.get(next).ok_or(mismatch)?;
        let drift_noise = self.drift_noises.get(next).ok_or(mismatch)?;
        // --8<-- [start:dynamics]
        Ok(match maintenance {
            Maintenance::Repair => LinearStep {
                transition: Matrix2::zeros(),
                offset: self.reset_mean,
                noise: self.reset_covariance,
            },
            Maintenance::Run => LinearStep {
                transition: Matrix2::new(1.0, self.time_step, 0.0, self.relaxation),
                offset: Vector2::new(0.0, (1.0 - self.relaxation) * drift_mean),
                noise: Matrix2::from_diagonal(&Vector2::new(self.level_noise, *drift_noise)),
            },
        })
        // --8<-- [end:dynamics]
    }
}

// --8<-- [start:trend]
// Layer 1, what the model is: a process on the pair (mode, trend), driven by the maintenance
// input.
impl ProcessModel<(usize, Vector2<f64>)> for SwitchingTrend {
    type Input = Maintenance;
}

// Layer 2, what it can compute for the RBPF: a draw of the sampled part (the mode), and the
// linear-Gaussian step of the other part (the trend) given that draw. The type parameters are the
// sampled part `usize`, the scalar, and the linear part's dimension. The RBPF's `predict` calls
// `nonlinear_step` and then `linear_step` once per particle.
impl ConditionallyLinearProcess<usize, f64, U2> for SwitchingTrend {
    // The dimension of the part of the mode's step that depends on the trend: zero, since the
    // mode jumps by Π whatever the trend is.
    type Coupling = U0;

    /// m_{k+1} ~ Π_{m_k ·}(u): the prior proposal.
    fn nonlinear_step<R: Rng + ?Sized>(
        &self,
        mode: &usize,
        maintenance: &Maintenance,
        rng: &mut R,
    ) -> Result<NonlinearStep<usize, f64, U0, U2>, FilterError> {
        let uniform = f64::from(rng.next_u32()) / TWO_TO_THE_32;
        Ok(NonlinearStep::uncoupled(self.degradation.sample(
            *mode,
            *maintenance,
            uniform,
        )?))
    }

    /// With no coupling, the mode is what `nonlinear_step` drew.
    fn couple(&self, base: &usize, _increment: &OVector<f64, U0>) -> usize {
        *base
    }

    /// (A, b(m_{k+1}), Q(m_{k+1})): each particle's Kalman filter predicts with these.
    fn linear_step(
        &self,
        _previous: &usize,
        next: &usize,
        maintenance: &Maintenance,
    ) -> Result<LinearStep<f64, U2>, FilterError> {
        self.linear_dynamics(*next, *maintenance)
    }
}
// --8<-- [end:trend]

/// The hybrid model's reading: the log level, with white noise.
///
/// ```math
/// y_k = C \xi_k + v_k, \qquad C = \begin{bmatrix} 1 & 0 \end{bmatrix}, \qquad v_k \sim \mathcal{N}(0, r)
/// ```
///
/// The same for every mode; the mode acts only through the trend's dynamics.
///
/// # Examples
///
/// ```
/// use estimate::rao_blackwell::ConditionallyLinearMeasurement;
/// use estimate_examples::machine_health::{TrendSensor, WORN};
/// use nalgebra::Matrix1x2;
///
/// let sensor = TrendSensor { noise: 0.05_f64.powi(2) };
/// let observation = sensor.linear_observation(&WORN)?;
/// assert_eq!(observation.matrix, Matrix1x2::new(1.0, 0.0));
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:sensor]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrendSensor {
    /// The measurement noise variance $r$.
    pub noise: f64,
}

// Layer 1, what the model is: a sensor on the pair (mode, trend) that reads one number.
impl MeasurementModel<(usize, Vector2<f64>)> for TrendSensor {
    type Z = Vector1<f64>;
}

// Layer 2, what it can compute for the RBPF: the reading as a linear function of the trend, given
// the mode. The RBPF's `update` calls this once per particle, runs that particle's Kalman update
// with it, and weights the particle by the innovation's likelihood.
impl ConditionallyLinearMeasurement<usize, f64, U2> for TrendSensor {
    /// y = 0 ⊞ (C ξ + v): an offset, the matrix C and the noise r. None depends on the mode here.
    fn linear_observation(&self, _mode: &usize) -> Result<LinearObservation<Vector1<f64>, f64, U2>, FilterError> {
        Ok(LinearObservation {
            offset: Vector1::zeros(),
            matrix: Matrix1x2::new(1.0, 0.0),
            noise: Matrix1::new(self.noise),
        })
    }
}
// --8<-- [end:sensor]

/// One point of the detection trade-off: an alarm threshold and how it performs.
///
/// # Examples
///
/// ```
/// use estimate_examples::machine_health::AlarmSweep;
///
/// let mut sweep = AlarmSweep::new(&[0.5]);
/// sweep.record_run(&[0, 2, 2, 0], &[0.0, 0.2, 0.9, 0.0], 1.0)?;
/// let point = sweep.points()[0];
/// assert_eq!(point.mean_delay, 1.0);
/// # Ok::<(), estimate::FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TradeOff {
    /// The alarm threshold $\tau$ on $p(m_k = \mathrm{F})$.
    pub threshold: f64,
    /// Alarms raised while the machine was not faulty, per 1000 hours of not being faulty.
    pub false_alarms_per_1000_hours: f64,
    /// The mean time from fault onset to the first alarm, in hours.
    ///
    /// A fault that is never detected counts with its full duration, the time until the machine
    /// broke down.
    pub mean_delay: f64,
    /// The fraction of faults never detected before the machine broke down.
    pub missed_fraction: f64,
}

/// The detection delay against false-alarm trade-off, as the alarm threshold $\tau$ varies.
///
/// The alarm is on at step $k$ when $p(m_k = \mathrm{F} \mid y_{1:k}) > \tau$. A false alarm is
/// an alarm switching on while the machine is not faulty. A fault episode is a run of faulty
/// steps; its detection delay is the time from its first step to the first step with the alarm
/// on. An episode still undetected when the run ends is left out, since its delay is unknown.
///
/// # Examples
///
/// ```
/// use estimate_examples::machine_health::{AlarmSweep, FAULTY, HEALTHY};
///
/// let truth = [HEALTHY, HEALTHY, FAULTY, FAULTY, FAULTY, HEALTHY];
/// let fault_probability = [0.0, 0.95, 0.3, 0.6, 0.99, 0.0];
/// let mut sweep = AlarmSweep::new(&[0.5, 0.9]);
/// sweep.record_run(&truth, &fault_probability, 1.0)?;
/// let points = sweep.points();
/// // τ = 0.5: one false alarm (step 1) in 3 healthy hours, and a delay of 1 hour.
/// assert!((points[0].false_alarms_per_1000_hours - 1000.0 / 3.0).abs() < 1e-9);
/// assert_eq!(points[0].mean_delay, 1.0);
/// // τ = 0.9: the same false alarm, and a delay of 2 hours.
/// assert_eq!(points[1].mean_delay, 2.0);
/// # Ok::<(), estimate::FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AlarmSweep {
    /// The thresholds $\tau$, one tally each.
    thresholds: Vec<f64>,
    /// Per threshold: false alarms, detected episodes, missed episodes and the summed delay.
    tallies: Vec<(f64, f64, f64, f64)>,
    /// Hours spent not faulty, over every run.
    healthy_hours: f64,
}

impl AlarmSweep {
    /// An empty sweep over the given thresholds.
    ///
    /// # Arguments
    ///
    /// * `thresholds` - The thresholds $\tau$ to evaluate.
    ///
    /// # Returns
    ///
    /// The sweep, with nothing recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::AlarmSweep;
    ///
    /// let sweep = AlarmSweep::new(&[0.5, 0.9, 0.99]);
    /// assert_eq!(sweep.episodes(), 0.0);
    /// ```
    pub fn new(thresholds: &[f64]) -> Self {
        Self {
            thresholds: thresholds.to_vec(),
            tallies: vec![(0.0, 0.0, 0.0, 0.0); thresholds.len()],
            healthy_hours: 0.0,
        }
    }

    /// Adds one run: the true mode and the filter's $p(m_k = \mathrm{F})$ at every step.
    ///
    /// # Arguments
    ///
    /// * `truth` - The true mode $m_k$ at each step.
    /// * `fault_probability` - The filter's $p(m_k = \mathrm{F} \mid y_{1:k})$ at each step.
    /// * `time_step` - The step $\Delta t$, in hours.
    ///
    /// # Returns
    ///
    /// `Ok(())` once recorded.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if the two slices differ in length.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{AlarmSweep, FAULTY, HEALTHY};
    ///
    /// let mut sweep = AlarmSweep::new(&[0.5]);
    /// sweep.record_run(&[HEALTHY, FAULTY], &[0.0, 0.9], 1.0)?;
    /// assert_eq!(sweep.episodes(), 1.0);
    /// assert!(sweep.record_run(&[HEALTHY], &[0.0, 0.0], 1.0).is_err());
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn record_run(
        &mut self,
        truth: &[usize],
        fault_probability: &[f64],
        time_step: f64,
    ) -> Result<(), FilterError> {
        if truth.len() != fault_probability.len() {
            return Err(FilterError::DimensionMismatch {
                expected: truth.len(),
                found: fault_probability.len(),
            });
        }
        let healthy_steps = truth.iter().filter(|mode| **mode != FAULTY).count();
        self.healthy_hours += f64::from(u32::try_from(healthy_steps).unwrap_or(u32::MAX)) * time_step;
        for (threshold, tally) in self.thresholds.iter().zip(self.tallies.iter_mut()) {
            let (false_alarms, detected, missed, total_delay) = tally;
            let mut alarm_was_on = false;
            // Hours since the current fault began, and whether it has been detected yet.
            let mut episode: Option<(f64, bool)> = None;
            for (mode, probability) in truth.iter().zip(fault_probability) {
                let alarm_on = probability > threshold;
                if *mode == FAULTY {
                    let (elapsed, found) = episode.get_or_insert((0.0, false));
                    if alarm_on && !*found {
                        *found = true;
                        *detected += 1.0;
                        *total_delay += *elapsed;
                    }
                    *elapsed += time_step;
                } else {
                    if let Some((elapsed, false)) = episode {
                        *missed += 1.0;
                        *total_delay += elapsed;
                    }
                    episode = None;
                    if alarm_on && !alarm_was_on {
                        *false_alarms += 1.0;
                    }
                }
                alarm_was_on = alarm_on;
            }
        }
        Ok(())
    }

    /// The number of fault episodes counted (detected or missed), the same for every threshold.
    ///
    /// # Returns
    ///
    /// The count, as a float.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{AlarmSweep, FAULTY, HEALTHY};
    ///
    /// let mut sweep = AlarmSweep::new(&[0.5]);
    /// // The second episode is undetected when the run ends, so it is left out.
    /// sweep.record_run(&[FAULTY, HEALTHY, FAULTY], &[0.9, 0.0, 0.0], 1.0)?;
    /// assert_eq!(sweep.episodes(), 1.0);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn episodes(&self) -> f64 {
        self.tallies
            .first()
            .map_or(0.0, |(_, detected, missed, _)| detected + missed)
    }

    /// The trade-off at each threshold.
    ///
    /// # Returns
    ///
    /// One [`TradeOff`] per threshold, in the order given to [`new`](Self::new). Rates and delays
    /// are NaN when nothing was counted.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::AlarmSweep;
    ///
    /// let sweep = AlarmSweep::new(&[0.9]);
    /// assert!(sweep.points()[0].mean_delay.is_nan());
    /// ```
    pub fn points(&self) -> Vec<TradeOff> {
        self.thresholds
            .iter()
            .zip(&self.tallies)
            .map(|(threshold, (false_alarms, detected, missed, total_delay))| {
                let episodes = detected + missed;
                TradeOff {
                    threshold: *threshold,
                    false_alarms_per_1000_hours: 1000.0 * false_alarms / self.healthy_hours,
                    mean_delay: total_delay / episodes,
                    missed_fraction: missed / episodes,
                }
            })
            .collect()
    }

    /// The fastest detection whose false-alarm rate is at most a given rate.
    ///
    /// # Arguments
    ///
    /// * `rate` - The most false alarms per 1000 hours allowed.
    ///
    /// # Returns
    ///
    /// The [`TradeOff`] with the smallest mean delay among those at or below `rate`, or `None` if
    /// no threshold is.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{AlarmSweep, FAULTY, HEALTHY};
    ///
    /// let mut sweep = AlarmSweep::new(&[0.5, 0.9]);
    /// sweep.record_run(&[HEALTHY, HEALTHY, FAULTY, FAULTY], &[0.0, 0.6, 0.7, 0.95], 1.0)?;
    /// // τ = 0.5 raises a false alarm; τ = 0.9 does not, and detects after 1 hour.
    /// let best = sweep.at_false_alarm_rate(0.0).ok_or(estimate::FilterError::Degenerate)?;
    /// assert_eq!(best.threshold, 0.9);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn at_false_alarm_rate(&self, rate: f64) -> Option<TradeOff> {
        self.points()
            .into_iter()
            .filter(|point| point.false_alarms_per_1000_hours <= rate && !point.mean_delay.is_nan())
            .min_by(|first, second| first.mean_delay.total_cmp(&second.mean_delay))
    }
}

impl fmt::Display for AlarmSweep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  threshold   false alarms / 1000 h   mean delay (h)   missed")?;
        for point in self.points() {
            writeln!(
                f,
                "  {:>9}   {:>21.2}   {:>14.1}   {:>5.1}%",
                point.threshold,
                point.false_alarms_per_1000_hours,
                point.mean_delay,
                100.0 * point.missed_fraction
            )?;
        }
        Ok(())
    }
}

/// How far outside $[0, 1]$ a probability may stray from round-off.
const ROUND_OFF: f64 = 1e-9;

/// The number of probability bins in [`Calibration`]'s reliability table.
pub const CALIBRATION_BINS: usize = 10;

/// How well the mode probabilities are calibrated, and how often the MAP mode is right.
///
/// Every step contributes all three probabilities $p(m_k = j \mid y_{1:k})$, each paired with
/// whether $m_k = j$. Binned by predicted probability, a calibrated filter's events happen as
/// often as it predicts. The summary is the expected calibration error, the bin-weighted gap
/// between the two:
///
/// ```math
/// \text{ECE} = \sum_b \frac{n_b}{n} \left| \bar o_b - \bar p_b \right|
/// ```
///
/// with $\bar p_b$ the mean predicted probability in bin $b$ and $\bar o_b$ the observed frequency.
/// The Brier score $\frac{1}{K} \sum_k \sum_j (p_{k,j} - [m_k = j])^2$ is kept too.
///
/// # Examples
///
/// ```
/// use estimate_examples::machine_health::{Calibration, HEALTHY, WORN};
///
/// let mut calibration = Calibration::default();
/// calibration.record(&[0.8, 0.2, 0.0], HEALTHY)?;
/// calibration.record(&[0.8, 0.2, 0.0], HEALTHY)?;
/// calibration.record(&[0.8, 0.2, 0.0], HEALTHY)?;
/// calibration.record(&[0.8, 0.2, 0.0], WORN)?;
/// assert_eq!(calibration.accuracy(), 0.75);
/// // Said 0.8 for H and saw 0.75; said 0.2 for W and saw 0.25; said 0 for F and saw 0.
/// assert!((calibration.expected_calibration_error() - 0.05 * 2.0 / 3.0).abs() < 1e-12);
/// # Ok::<(), estimate::FilterError>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Calibration {
    /// Per bin: summed predicted probability, events that happened, predictions.
    bins: [(f64, f64, f64); CALIBRATION_BINS],
    /// `confusion[truth][map]` step counts.
    confusion: [[f64; MODE_COUNT]; MODE_COUNT],
    /// Summed squared probability error over steps.
    squared_error: f64,
}

impl Calibration {
    /// Adds one step: the mode probabilities and the true mode.
    ///
    /// # Arguments
    ///
    /// * `probabilities` - $p(m_k = j \mid y_{1:k})$ for each mode $j$.
    /// * `truth` - The true mode $m_k$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once recorded.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if `truth` is not below [`MODE_COUNT`], and
    /// [`FilterError::NonFinite`] if a probability is NaN or outside $[0, 1]$ by more than
    /// round-off ($10^{-9}$).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Calibration, FAULTY};
    ///
    /// let mut calibration = Calibration::default();
    /// calibration.record(&[0.0, 0.1, 0.9], FAULTY)?;
    /// assert_eq!(calibration.accuracy(), 1.0);
    /// assert!(calibration.record(&[0.0, 0.1, 0.9], 3).is_err());
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn record(&mut self, probabilities: &[f64; MODE_COUNT], truth: usize) -> Result<(), FilterError> {
        let mismatch = FilterError::DimensionMismatch {
            expected: MODE_COUNT,
            found: truth,
        };
        if !probabilities
            .iter()
            .all(|probability| (-ROUND_OFF..=1.0 + ROUND_OFF).contains(probability))
        {
            return Err(FilterError::NonFinite);
        }
        let mut map = HEALTHY;
        let mut best = f64::NEG_INFINITY;
        for (mode, probability) in probabilities.iter().enumerate() {
            // A sum of particle weights can land a hair outside [0, 1].
            let probability = &probability.clamp(0.0, 1.0);
            let happened = if mode == truth { 1.0 } else { 0.0 };
            self.squared_error += (probability - happened).powi(2);
            // Bin b holds [b/10, (b+1)/10); a probability of exactly 1 goes in the top bin.
            let bin = (0..CALIBRATION_BINS)
                .rev()
                .find(|bin| *probability >= bin_edge(*bin))
                .and_then(|bin| self.bins.get_mut(bin))
                .ok_or(FilterError::NonFinite)?;
            bin.0 += probability;
            bin.1 += happened;
            bin.2 += 1.0;
            if *probability > best {
                best = *probability;
                map = mode;
            }
        }
        let row = self.confusion.get_mut(truth).ok_or(mismatch)?;
        if let Some(count) = row.get_mut(map) {
            *count += 1.0;
        }
        Ok(())
    }

    /// The number of steps recorded.
    ///
    /// # Returns
    ///
    /// The count, as a float.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::Calibration;
    ///
    /// assert_eq!(Calibration::default().steps(), 0.0);
    /// ```
    pub fn steps(&self) -> f64 {
        self.confusion.iter().flatten().sum()
    }

    /// The fraction of steps whose most probable mode is the true one.
    ///
    /// # Returns
    ///
    /// The classification accuracy, or NaN if nothing was recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Calibration, HEALTHY, WORN};
    ///
    /// let mut calibration = Calibration::default();
    /// calibration.record(&[0.6, 0.4, 0.0], WORN)?;
    /// assert_eq!(calibration.accuracy(), 0.0);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn accuracy(&self) -> f64 {
        let correct: f64 = (0..MODE_COUNT)
            .filter_map(|mode| self.confusion.get(mode).and_then(|row| row.get(mode)))
            .sum();
        correct / self.steps()
    }

    /// The confusion matrix: steps by true mode (rows) and MAP mode (columns).
    ///
    /// # Returns
    ///
    /// `confusion[truth][map]`, in steps.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Calibration, HEALTHY, WORN};
    ///
    /// let mut calibration = Calibration::default();
    /// calibration.record(&[0.6, 0.4, 0.0], WORN)?;
    /// assert_eq!(calibration.confusion()[WORN][HEALTHY], 1.0);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub const fn confusion(&self) -> &[[f64; MODE_COUNT]; MODE_COUNT] {
        &self.confusion
    }

    /// The expected calibration error over the reliability bins.
    ///
    /// # Returns
    ///
    /// $\text{ECE} \in [0, 1]$; 0 for perfect calibration, NaN if nothing was recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Calibration, HEALTHY};
    ///
    /// let mut calibration = Calibration::default();
    /// calibration.record(&[1.0, 0.0, 0.0], HEALTHY)?;
    /// assert_eq!(calibration.expected_calibration_error(), 0.0);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn expected_calibration_error(&self) -> f64 {
        let predictions: f64 = self.bins.iter().map(|(_, _, count)| count).sum();
        self.bins
            .iter()
            .filter(|(_, _, count)| *count > 0.0)
            .map(|(predicted, happened, _)| (happened - predicted).abs())
            .sum::<f64>()
            / predictions
    }

    /// The Brier score: the mean over steps of $\sum_j (p_{k,j} - [m_k = j])^2$.
    ///
    /// # Returns
    ///
    /// The score in $[0, 2]$; lower is better, NaN if nothing was recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Calibration, HEALTHY};
    ///
    /// let mut calibration = Calibration::default();
    /// calibration.record(&[0.5, 0.5, 0.0], HEALTHY)?;
    /// assert_eq!(calibration.brier_score(), 0.5);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn brier_score(&self) -> f64 {
        self.squared_error / self.steps()
    }

    /// The reliability table: predicted probability against observed frequency, per bin.
    ///
    /// # Returns
    ///
    /// One `(predicted, observed, count)` per non-empty bin, from low to high probability.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::machine_health::{Calibration, HEALTHY};
    ///
    /// let mut calibration = Calibration::default();
    /// calibration.record(&[0.75, 0.25, 0.0], HEALTHY)?;
    /// // Three non-empty bins: 0.0, 0.25 and 0.75.
    /// assert_eq!(calibration.reliability().len(), 3);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn reliability(&self) -> Vec<(f64, f64, f64)> {
        self.bins
            .iter()
            .filter(|(_, _, count)| *count > 0.0)
            .map(|(predicted, happened, count)| (predicted / count, happened / count, *count))
            .collect()
    }
}

impl fmt::Display for Calibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "  accuracy {:.2}%, expected calibration error {:.4}, Brier score {:.4}",
            100.0 * self.accuracy(),
            self.expected_calibration_error(),
            self.brier_score()
        )?;
        writeln!(f, "  confusion (rows: true mode, columns: MAP mode, % of the row)")?;
        for (truth, row) in self.confusion.iter().enumerate() {
            let total: f64 = row.iter().sum();
            let name = MODE_NAMES.get(truth).unwrap_or(&"?");
            write!(f, "    {name}  {total:>8} steps")?;
            for count in row {
                write!(f, "  {:>6.2}%", 100.0 * count / total)?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  reliability (predicted, observed, predictions)")?;
        for (predicted, observed, count) in self.reliability() {
            writeln!(f, "    {predicted:>6.3}  {observed:>6.3}  {count:>9}")?;
        }
        Ok(())
    }
}

/// The lower edge of reliability bin `bin`.
fn bin_edge(bin: usize) -> f64 {
    f64::from(u32::try_from(bin).unwrap_or(u32::MAX)) / 10.0
}
