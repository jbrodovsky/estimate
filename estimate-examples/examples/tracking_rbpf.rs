//! 2-D target tracking with maneuvers: a Rao-Blackwellized particle filter over the motion mode,
//! against Kalman filters that assume constant velocity or know the true mode.
//!
//! The target switches between constant velocity and coordinated turns at ±3°/s, following a
//! Markov chain. Given the mode the motion is linear, so this is a jump Markov linear system: the
//! RBPF samples the mode sequence and runs one Kalman filter per particle on the kinematic state.
//! The constant-velocity model and the position sensor are the v0.1 tracking example's, reused
//! unchanged; only the turn and the mode are new. See `docs/examples/tracking.md` for the models.
//!
//! Run it with `cargo run -p estimate-examples --example tracking_rbpf`. It prints the harness
//! summary for each filter, the position error on straight and turning stretches, and how often
//! the RBPF's most probable mode is the true one. It writes one CSV per run under
//! `target/examples/tracking_rbpf/`, and `--figure` redraws
//! `docs/examples/figures/tracking_rbpf_*.svg`. It exits with an error if the RBPF's or the
//! mode-matched KF's NEES leave their bounds on too many steps, if the RBPF is not more accurate
//! than the constant-velocity KF in the turns, or if it identifies the mode too rarely.

use std::cmp::Ordering;
use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Kf;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearProcess, LinearizeMeasurement, LinearizeProcess,
    MeasurementModel, ProcessModel,
};
use estimate::particle::Particle;
use estimate::rand_core::Rng;
use estimate::rao_blackwell::{
    Conditional, ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep,
    NonlinearStep, RaoBlackwellizedParticleFilter,
};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::tracking::{constant_velocity, position_sensor};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix4, OVector, SMatrix, SVector, U0, U2, U4, Vector2, Vector4};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Seconds between steps, $\Delta t$.
const TIME_STEP: f64 = 1.0;
/// Acceleration noise power spectral density $\tilde q$ within a mode, in m²/s³. A steady target:
/// its maneuvers are the mode switches, not the noise.
const ACCELERATION_DENSITY: f64 = 0.01;
/// The constant-velocity KF's inflated $\tilde q$, in m²/s³, chosen to cover a turn's lateral
/// acceleration $\lVert v \rVert \omega_0 \approx 1$ m/s² as if it were noise.
const INFLATED_DENSITY: f64 = 1.0;
/// Turn rate $\omega_0$ of the coordinated turns, in degrees per second.
const TURN_RATE_DEGREES: f64 = 3.0;
/// Position sensor noise $\sigma_p$, in metres.
const POSITION_DEVIATION: f64 = 10.0;
/// Target speed, in m/s.
const SPEED: f64 = 20.0;
/// Prior standard deviations of position (m) and velocity (m/s).
const PRIOR_DEVIATION: (f64, f64) = (50.0, 2.0);
/// The probability of staying in constant velocity for one more step; leaving, the target turns
/// either way with equal probability. The mean straight stretch is $1 / (1 - 0.95) = 20$ s.
const STAY_STRAIGHT: f64 = 0.95;
/// The probability of continuing a turn for one more step; leaving, the target flies straight.
/// The mean turn is $1 / (1 - 0.92) = 12.5$ s, about 37° of heading.
const STAY_TURNING: f64 = 0.92;
/// Particles in the RBPF.
const PARTICLES: usize = 200;
/// The fraction of steps whose NEES must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// The fraction of steps on which the RBPF's most probable mode must be the true one. The
/// filtered mode lags each switch by a few steps, so this is well below 1.
const MINIMUM_MODE_ACCURACY: f64 = 0.7;
/// Turns at least this long, in steps, count for detection: a shorter one barely moves the target
/// off a straight line before it ends.
const DETECTABLE_TURN_STEPS: usize = 10;
/// The fraction of detectable turns the RBPF must detect before they end.
const MINIMUM_DETECTED: f64 = 0.8;

/// The motion mode $m_k$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Constant velocity, CV.
    Straight,
    /// A coordinated turn at $+\omega_0$ (counterclockwise), CT($+\omega_0$).
    Left,
    /// A coordinated turn at $-\omega_0$ (clockwise), CT($-\omega_0$).
    Right,
}

impl Mode {
    /// Every mode, in the order of the transition matrix's rows.
    const ALL: [Self; 3] = [Self::Straight, Self::Left, Self::Right];

    /// The row of the transition matrix $\Pi$ for this mode: the probabilities of the next mode,
    /// in the order of [`Mode::ALL`].
    fn transition_probabilities(self) -> [f64; 3] {
        let leave_straight = (1.0 - STAY_STRAIGHT) / 2.0;
        match self {
            Self::Straight => [STAY_STRAIGHT, leave_straight, leave_straight],
            Self::Left => [1.0 - STAY_TURNING, STAY_TURNING, 0.0],
            Self::Right => [1.0 - STAY_TURNING, 0.0, STAY_TURNING],
        }
    }

    /// Draws the next mode from this mode's row of $\Pi$.
    ///
    /// * `uniform` - A draw from $U[0, 1)$.
    fn next(self, uniform: f64) -> Self {
        let mut cumulative = 0.0;
        for (mode, probability) in Self::ALL.into_iter().zip(self.transition_probabilities()) {
            cumulative += probability;
            if uniform < cumulative {
                return mode;
            }
        }
        self
    }

    /// The signed turn rate $\omega$, in radians per second: 0 when flying straight.
    fn turn_rate(self) -> f64 {
        match self {
            Self::Straight => 0.0,
            Self::Left => TURN_RATE_DEGREES.to_radians(),
            Self::Right => -TURN_RATE_DEGREES.to_radians(),
        }
    }

    /// The mode's position in [`Mode::ALL`].
    const fn index(self) -> usize {
        match self {
            Self::Straight => 0,
            Self::Left => 1,
            Self::Right => 2,
        }
    }

    /// The mode's number in the CSV: 0 straight, 1 left, 2 right.
    const fn code(self) -> f64 {
        match self {
            Self::Straight => 0.0,
            Self::Left => 1.0,
            Self::Right => 2.0,
        }
    }
}

/// A draw from $U[0, 1)$ from any generator.
fn uniform<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    f64::from(rng.next_u32()) / (f64::from(u32::MAX) + 1.0)
}

// --8<-- [start:maneuvering]
/// The maneuvering target as the RBPF sees it: $x^n = m$, sampled, and $x^l = x \in
/// \mathbb{R}^4$, linear given the mode.
///
/// ```math
/// m_{k+1} \sim \Pi_{m_k, \cdot}, \qquad x_{k+1} = F(m_{k+1})\, x_k + w_k, \quad
/// w_k \sim \mathcal{N}(0, Q)
/// ```
///
/// $F(\mathrm{CV})$ and $Q$ are read from the v0.1 example's constant-velocity model; the turns
/// use $F_{\mathrm{CT}}(\pm\omega_0)$. The mode never depends on $x$, so the coupling has
/// dimension zero.
struct Maneuvering {
    /// $F(\mathrm{CV})$.
    straight: Matrix4<f64>,
    /// $F_{\mathrm{CT}}(+\omega_0)$ and $F_{\mathrm{CT}}(-\omega_0)$.
    turns: (Matrix4<f64>, Matrix4<f64>),
    /// The process noise $Q$, the same in every mode.
    process_noise: Matrix4<f64>,
}

impl ProcessModel<(Mode, Vector4<f64>)> for Maneuvering {
    type Input = ();
}

impl ConditionallyLinearProcess<Mode, f64, U4> for Maneuvering {
    type Coupling = U0;

    fn nonlinear_step<R: Rng + ?Sized>(
        &self,
        mode: &Mode,
        _input: &(),
        rng: &mut R,
    ) -> Result<NonlinearStep<Mode, f64, U0, U4>, FilterError> {
        Ok(NonlinearStep::uncoupled(mode.next(uniform(rng))))
    }

    fn couple(&self, base: &Mode, _increment: &OVector<f64, U0>) -> Mode {
        *base
    }

    fn linear_step(&self, _previous: &Mode, next: &Mode, _input: &()) -> Result<LinearStep<f64, U4>, FilterError> {
        Ok(LinearStep {
            transition: self.transition(*next),
            offset: Vector4::zeros(),
            noise: self.process_noise,
        })
    }
}
// --8<-- [end:maneuvering]

impl Maneuvering {
    /// Builds the model from the v0.1 constant-velocity process, adding the two turns.
    ///
    /// * `straight` - The constant-velocity model, for $F(\mathrm{CV})$ and $Q$.
    fn new(straight: &LinearProcess<f64, U4, U0>) -> Result<Self, FilterError> {
        let (state, input) = (Vector4::zeros(), SVector::<f64, 0>::zeros());
        Ok(Self {
            straight: straight.transition_jacobian(&state, &input)?,
            turns: (
                coordinated_turn(Mode::Left.turn_rate(), TIME_STEP),
                coordinated_turn(Mode::Right.turn_rate(), TIME_STEP),
            ),
            process_noise: straight.process_noise(&state, &input),
        })
    }

    /// $F(m)$.
    const fn transition(&self, mode: Mode) -> Matrix4<f64> {
        match mode {
            Mode::Straight => self.straight,
            Mode::Left => self.turns.0,
            Mode::Right => self.turns.1,
        }
    }

    /// The motion in one mode as a plain `LinearProcess`, for the truth and the mode-matched KF.
    fn linear_process(&self, mode: Mode) -> Result<LinearProcess<f64, U4, U0>, FilterError> {
        LinearProcess::new(self.transition(mode), SMatrix::<f64, 4, 0>::zeros(), self.process_noise)
    }
}

/// The coordinated-turn transition at a known rate $\omega \neq 0$.
///
/// ```math
/// F_{\mathrm{CT}}(\omega) = \begin{bmatrix}
/// 1 & 0 & \frac{\sin \omega\Delta t}{\omega} & -\frac{1 - \cos \omega\Delta t}{\omega} \\
/// 0 & 1 & \frac{1 - \cos \omega\Delta t}{\omega} & \frac{\sin \omega\Delta t}{\omega} \\
/// 0 & 0 & \cos \omega\Delta t & -\sin \omega\Delta t \\
/// 0 & 0 & \sin \omega\Delta t & \cos \omega\Delta t
/// \end{bmatrix}
/// ```
fn coordinated_turn(turn_rate: f64, time_step: f64) -> Matrix4<f64> {
    let angle = turn_rate * time_step;
    let (sine, cosine) = angle.sin_cos();
    let along = sine / turn_rate;
    let across = (1.0 - cosine) / turn_rate;
    Matrix4::new(
        1.0, 0.0, along, -across, //
        0.0, 1.0, across, along, //
        0.0, 0.0, cosine, -sine, //
        0.0, 0.0, sine, cosine,
    )
}

// --8<-- [start:sensor]
/// The v0.1 position sensor as a conditionally linear measurement: $z = H x + v$ for every mode,
/// so $h(x^n) = 0$ and $C = H$.
struct ModeBlind<'sensor>(&'sensor LinearMeasurement<f64, U2, U4>);

impl MeasurementModel<(Mode, Vector4<f64>)> for ModeBlind<'_> {
    type Z = Vector2<f64>;
}

impl ConditionallyLinearMeasurement<Mode, f64, U4> for ModeBlind<'_> {
    fn linear_observation(&self, _mode: &Mode) -> Result<LinearObservation<Vector2<f64>, f64, U4>, FilterError> {
        let state = Vector4::zeros();
        Ok(LinearObservation {
            offset: Vector2::zeros(),
            matrix: self.0.observation_jacobian(&state)?,
            noise: self.0.measurement_noise(&state),
        })
    }
}
// --8<-- [end:sensor]

/// The RBPF in this example: modes sampled, one `Kf` per particle on $x$.
type Rbpf = RaoBlackwellizedParticleFilter<f64, Mode, Kf<Vector4<f64>>, Vec<ModeParticle>, StdRng>;
/// One RBPF particle.
type ModeParticle = Particle<Conditional<Mode, Kf<Vector4<f64>>>, f64>;

/// One step of one run: what the CSV and the figures need.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Time, in seconds.
    time: f64,
    /// The true mode.
    mode: Mode,
    /// The true position.
    truth: Vector2<f64>,
    /// The RBPF's posterior mean position.
    rbpf: Vector2<f64>,
    /// The constant-velocity KF's posterior position.
    straight: Vector2<f64>,
    /// The inflated constant-velocity KF's posterior position.
    inflated: Vector2<f64>,
    /// The mode-matched KF's posterior position.
    matched: Vector2<f64>,
    /// The RBPF's posterior probability of each mode, in the order of [`Mode::ALL`].
    probabilities: [f64; 3],
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 15] = [
        "time",
        "true_mode",
        "true_x",
        "true_y",
        "rbpf_x",
        "rbpf_y",
        "cv_x",
        "cv_y",
        "inflated_x",
        "inflated_y",
        "matched_x",
        "matched_y",
        "p_straight",
        "p_left",
        "p_right",
    ];

    /// The CSV row.
    fn row(&self) -> [f64; 15] {
        let [straight, left, right] = self.probabilities;
        [
            self.time,
            self.mode.code(),
            self.truth.x,
            self.truth.y,
            self.rbpf.x,
            self.rbpf.y,
            self.straight.x,
            self.straight.y,
            self.inflated.x,
            self.inflated.y,
            self.matched.x,
            self.matched.y,
            straight,
            left,
            right,
        ]
    }
}

/// One filter's position error, split by whether the target was turning.
#[derive(Clone, Copy, Debug, Default)]
struct PositionError {
    /// Sum of squared position errors on straight steps, in m².
    straight_sum: f64,
    /// Straight steps.
    straight_steps: u32,
    /// Sum of squared position errors on turning steps, in m².
    turning_sum: f64,
    /// Turning steps.
    turning_steps: u32,
    /// The largest position error on a turning step, in metres.
    largest_turning: f64,
}

impl PositionError {
    /// Adds one step's error $\lVert p - \hat p \rVert$.
    fn add(&mut self, mode: Mode, error: f64) {
        if mode == Mode::Straight {
            self.straight_sum += error.powi(2);
            self.straight_steps = self.straight_steps.saturating_add(1);
        } else {
            self.turning_sum += error.powi(2);
            self.turning_steps = self.turning_steps.saturating_add(1);
            self.largest_turning = self.largest_turning.max(error);
        }
    }

    /// Position RMSE on straight steps, in metres.
    fn straight_rmse(&self) -> f64 {
        (self.straight_sum / f64::from(self.straight_steps)).sqrt()
    }

    /// Position RMSE on turning steps, in metres.
    fn turning_rmse(&self) -> f64 {
        (self.turning_sum / f64::from(self.turning_steps)).sqrt()
    }
}

/// How well the RBPF identifies the mode.
#[derive(Clone, Copy, Debug, Default)]
struct ModeScore {
    /// Sum of the posterior probability of the true mode.
    probability_sum: f64,
    /// Steps whose most probable mode is the true one, on straight and turning steps.
    correct: (u32, u32),
    /// Straight and turning steps.
    steps: (u32, u32),
}

impl ModeScore {
    /// Adds one step.
    fn add(&mut self, mode: Mode, probabilities: [f64; 3]) {
        let mut most_probable = Mode::Straight;
        let mut highest = f64::NEG_INFINITY;
        for (candidate, probability) in Mode::ALL.into_iter().zip(probabilities) {
            if candidate == mode {
                self.probability_sum += probability;
            }
            if probability > highest {
                highest = probability;
                most_probable = candidate;
            }
        }
        let hit = u32::from(most_probable == mode);
        if mode == Mode::Straight {
            self.correct.0 = self.correct.0.saturating_add(hit);
            self.steps.0 = self.steps.0.saturating_add(1);
        } else {
            self.correct.1 = self.correct.1.saturating_add(hit);
            self.steps.1 = self.steps.1.saturating_add(1);
        }
    }

    /// The fraction of all steps whose most probable mode is the true one.
    fn accuracy(&self) -> f64 {
        f64::from(self.correct.0.saturating_add(self.correct.1)) / f64::from(self.steps.0.saturating_add(self.steps.1))
    }

    /// The mean posterior probability of the true mode.
    fn mean_probability(&self) -> f64 {
        self.probability_sum / f64::from(self.steps.0.saturating_add(self.steps.1))
    }
}

/// How quickly the RBPF notices turns: a turn is detected once the posterior probability of its
/// mode passes 0.5.
#[derive(Clone, Debug, Default)]
struct TurnDetection {
    /// The step the current turn began, and whether it has been detected yet.
    current: Option<(usize, bool)>,
    /// The delay from onset to detection of each detected turn, in steps.
    delays: Vec<usize>,
    /// Detectable turns (at least `DETECTABLE_TURN_STEPS` long), and how many were detected.
    detectable: (u32, u32),
}

impl TurnDetection {
    /// Adds one step of the true mode and the posterior probability of it.
    fn add(&mut self, index: usize, mode: Mode, probability: f64) {
        if mode == Mode::Straight {
            self.finish(index);
            return;
        }
        let (onset, detected) = self.current.get_or_insert((index, false));
        if !*detected && probability > 0.5 {
            *detected = true;
            self.delays.push(index.saturating_sub(*onset));
        }
    }

    /// Closes the current turn, if any, at step `index` (the first step after it).
    fn finish(&mut self, index: usize) {
        if let Some((onset, detected)) = self.current.take()
            && index.saturating_sub(onset) >= DETECTABLE_TURN_STEPS
        {
            self.detectable.0 = self.detectable.0.saturating_add(1);
            self.detectable.1 = self.detectable.1.saturating_add(u32::from(detected));
        }
    }

    /// The fraction of detectable turns that were detected.
    fn detected_fraction(&self) -> f64 {
        f64::from(self.detectable.1) / f64::from(self.detectable.0)
    }

    /// The median detection delay, in steps.
    fn median_delay(&self) -> f64 {
        let mut delays = self.delays.clone();
        delays.sort_unstable();
        delays
            .get(delays.len() / 2)
            .map_or(f64::NAN, |&delay| u32::try_from(delay).map_or(f64::NAN, f64::from))
    }
}

/// Per-filter accumulators, in the order RBPF, constant velocity, inflated, mode-matched.
const FILTER_NAMES: [&str; 4] = ["RBPF", "KF CV", "KF CV inflated", "KF true mode"];

/// The models every run shares.
struct Models {
    /// The v0.1 constant-velocity process at the target's $\tilde q$.
    straight: LinearProcess<f64, U4, U0>,
    /// The same process at the inflated $\tilde q$.
    inflated: LinearProcess<f64, U4, U0>,
    /// The v0.1 position sensor.
    sensor: LinearMeasurement<f64, U2, U4>,
    /// The mode-switching process the RBPF sees.
    maneuvering: Maneuvering,
    /// The motion while turning left and right, for the truth and the mode-matched KF.
    turns: (LinearProcess<f64, U4, U0>, LinearProcess<f64, U4, U0>),
}

impl Models {
    /// Builds every model from the constants above.
    fn new() -> Result<Self, FilterError> {
        // --8<-- [start:models]
        let straight = constant_velocity(TIME_STEP, ACCELERATION_DENSITY)?;
        let inflated = constant_velocity(TIME_STEP, INFLATED_DENSITY)?;
        let sensor = position_sensor(POSITION_DEVIATION)?;
        let maneuvering = Maneuvering::new(&straight)?;
        // --8<-- [end:models]
        let turns = (
            maneuvering.linear_process(Mode::Left)?,
            maneuvering.linear_process(Mode::Right)?,
        );
        Ok(Self {
            straight,
            inflated,
            sensor,
            maneuvering,
            turns,
        })
    }

    /// The motion in one mode, as a plain `LinearProcess`.
    const fn process(&self, mode: Mode) -> &LinearProcess<f64, U4, U0> {
        match mode {
            Mode::Straight => &self.straight,
            Mode::Left => &self.turns.0,
            Mode::Right => &self.turns.1,
        }
    }
}

/// What the runs accumulate.
struct Scores {
    /// The harness metrics, in the order of [`FILTER_NAMES`].
    metrics: [MonteCarlo; 4],
    /// The position errors, in the order of [`FILTER_NAMES`].
    errors: [PositionError; 4],
    /// The RBPF's mode identification.
    modes: ModeScore,
    /// The RBPF's turn detection.
    detection: TurnDetection,
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 200,
        steps: 100,
        figure: false,
    })?;
    let models = Models::new()?;
    let mut simulator = Simulator::new(options.seed);
    let mut mode_draws = StdRng::seed_from_u64(options.seed.wrapping_add(1));
    let mut scores = Scores {
        metrics: core::array::from_fn(|_| MonteCarlo::new(options.runs, options.steps)),
        errors: [PositionError::default(); 4],
        modes: ModeScore::default(),
        detection: TurnDetection::default(),
    };
    let mut run_zero = Vec::new();
    for run in 0..options.runs {
        let steps = simulate_run(run, &options, &models, &mut simulator, &mut mode_draws, &mut scores)?;
        if run == 0 {
            run_zero = steps;
        }
    }

    let summaries: Vec<Summary> = scores
        .metrics
        .iter()
        .zip(FILTER_NAMES)
        .map(|(accumulator, name)| accumulator.summary(name))
        .collect();
    println!("{}", Summary::HEADER);
    for summary in &summaries {
        println!("{summary}");
    }
    print_errors(&scores.errors);
    print_modes(&scores.modes, &scores.detection);
    if options.figure {
        for path in figures(&run_zero)? {
            println!("figure: {}", path.display());
        }
    }
    check(&summaries, &scores)
}

/// Simulates one run, runs every filter over it, and adds it to `scores`.
///
/// * `run` - The run number, for the CSV name and the RBPF's seed.
/// * `options` - The command-line options.
/// * `models` - The shared models.
/// * `simulator` - The truth and measurement noise.
/// * `mode_draws` - The randomness of the true mode switches.
/// * `scores` - The accumulators.
///
/// Returns the run's steps, for the figures.
fn simulate_run(
    run: u32,
    options: &Options,
    models: &Models,
    simulator: &mut Simulator,
    mode_draws: &mut StdRng,
    scores: &mut Scores,
) -> Result<Vec<Step>, Box<dyn Error>> {
    let input = SVector::<f64, 0>::zeros();
    let (prior_mean, prior_covariance) = prior();
    let mut truth = prior_mean + simulator.tangent_noise(&prior_mean, &prior_covariance)?;
    let mut mode = Mode::Straight;
    // --8<-- [start:filters]
    let start = Kf::new(prior_mean, Dense::new(prior_covariance)?)?;
    // Every particle starts flying straight, as the target does.
    let particles = vec![
        Particle {
            state: Conditional {
                nonlinear: Mode::Straight,
                linear: start.clone()
            },
            log_weight: 0.0,
        };
        PARTICLES
    ];
    let rng = StdRng::seed_from_u64(options.seed.wrapping_add(2).wrapping_add(u64::from(run)));
    let mut rbpf: Rbpf = RaoBlackwellizedParticleFilter::new(particles, rng)?;
    let mut constant = start.clone();
    let mut loose = start.clone();
    let mut matched = start;
    // --8<-- [end:filters]
    let mut csv = Csv::create("tracking_rbpf", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let mut steps = Vec::new();
    let [rbpf_metrics, constant_metrics, loose_metrics, matched_metrics] = &mut scores.metrics;
    for index in 0..usize::try_from(options.steps)? {
        mode = mode.next(uniform(mode_draws));
        let process = models.process(mode);
        truth = simulator.advance(process, &truth, &input)?;
        let measurement = simulator.measure(&models.sensor, &truth)?;

        // --8<-- [start:step]
        rbpf_metrics.time(|| {
            rbpf.predict(&models.maneuvering, &())?;
            rbpf.update(&ModeBlind(&models.sensor), &measurement)
        })?;
        let (rbpf_mean, rbpf_covariance) = rbpf.linear_mixture::<U4, Dense<f64, U4>>()?;
        let probabilities = Mode::ALL.map(|candidate| rbpf.probability(|particle| *particle == candidate));
        // --8<-- [end:step]
        rbpf_metrics.record_estimate(index, &rbpf_mean, &rbpf_covariance, &truth)?;
        for (accumulator, (filter, motion)) in [&mut *constant_metrics, &mut *loose_metrics, &mut *matched_metrics]
            .into_iter()
            .zip([
                (&mut constant, &models.straight),
                (&mut loose, &models.inflated),
                (&mut matched, process),
            ])
        {
            let report = accumulator.time(|| {
                filter.predict(motion, &input)?;
                filter.update(&models.sensor, &measurement)
            })?;
            let belief = filter.belief();
            accumulator.record(index, belief.mean(), &belief.covariance().dense(), &truth, &report)?;
        }

        let means = [
            &rbpf_mean,
            constant.belief().mean(),
            loose.belief().mean(),
            matched.belief().mean(),
        ];
        for (error, mean) in scores.errors.iter_mut().zip(means) {
            error.add(mode, (truth.fixed_rows::<2>(0) - mean.fixed_rows::<2>(0)).norm());
        }
        scores.modes.add(mode, probabilities);
        let true_probability = probabilities.get(mode.index()).copied().unwrap_or(0.0);
        scores.detection.add(index, mode, true_probability);
        let position = |mean: &Vector4<f64>| mean.fixed_rows::<2>(0).into_owned();
        let step = Step {
            time: index_time(index)?,
            mode,
            truth: position(&truth),
            rbpf: position(&rbpf_mean),
            straight: position(constant.belief().mean()),
            inflated: position(loose.belief().mean()),
            matched: position(matched.belief().mean()),
            probabilities,
        };
        csv.row(&step.row())?;
        steps.push(step);
    }
    scores.detection.finish(usize::try_from(options.steps)?);
    csv.finish()?;
    Ok(steps)
}

/// Prints how well the RBPF identified the mode and how quickly it noticed turns.
fn print_modes(modes: &ModeScore, detection: &TurnDetection) {
    println!(
        "\nRBPF mode: mean probability of the true mode {:.3}; most probable mode correct on {:.1}% of steps \
         ({:.1}% straight, {:.1}% turning)",
        modes.mean_probability(),
        100.0 * modes.accuracy(),
        100.0 * f64::from(modes.correct.0) / f64::from(modes.steps.0),
        100.0 * f64::from(modes.correct.1) / f64::from(modes.steps.1),
    );
    println!(
        "RBPF turns: {} of {} turns lasting at least {DETECTABLE_TURN_STEPS} s detected ({:.1}%); \
         median delay {:.0} s after onset",
        detection.detectable.1,
        detection.detectable.0,
        100.0 * detection.detected_fraction(),
        detection.median_delay() * TIME_STEP,
    );
}

/// The time of step `index`, in seconds: the first posterior is at $\Delta t$.
fn index_time(index: usize) -> Result<f64, Box<dyn Error>> {
    Ok(f64::from(u32::try_from(index)?.saturating_add(1)) * TIME_STEP)
}

/// The prior $\mathcal{N}(\bar x_0, P_0)$: a target at the origin flying east at `SPEED`.
fn prior() -> (Vector4<f64>, Matrix4<f64>) {
    let (position_deviation, velocity_deviation) = PRIOR_DEVIATION;
    let covariance = Matrix4::from_diagonal(&Vector4::new(
        position_deviation.powi(2),
        position_deviation.powi(2),
        velocity_deviation.powi(2),
        velocity_deviation.powi(2),
    ));
    (Vector4::new(0.0, 0.0, SPEED, 0.0), covariance)
}

/// Prints each filter's position RMSE on straight and turning steps, and its largest error.
fn print_errors(errors: &[PositionError; 4]) {
    println!("\nposition error (m)    RMSE straight   RMSE turning   largest in a turn");
    for (name, error) in FILTER_NAMES.iter().zip(errors) {
        println!(
            "  {name:<18} {:>13.2}  {:>13.2}  {:>8.1}",
            error.straight_rmse(),
            error.turning_rmse(),
            error.largest_turning
        );
    }
}

/// The figures for run 0: the RBPF's mode probabilities against the true mode, and each filter's
/// position error.
fn figures(run_zero: &[Step]) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    // The true mode as shaded stretches: 1 while it holds, 0 otherwise.
    let holds = |wanted: Mode| {
        run_zero
            .iter()
            .map(move |step| (step.time, 0.0, if step.mode == wanted { 1.0 } else { 0.0 }))
    };
    let probability = |mode: Mode| {
        run_zero.iter().map(move |step| {
            (
                step.time,
                step.probabilities.get(mode.index()).copied().unwrap_or(f64::NAN),
            )
        })
    };
    let modes = Figure::new("time (s)", "RBPF mode probability")
        .band("true mode: turning left", Color::Green, holds(Mode::Left))
        .band("true mode: turning right", Color::Red, holds(Mode::Right))
        .line("P(CT +3°/s)", Color::Green, probability(Mode::Left))
        .line("P(CT −3°/s)", Color::Red, probability(Mode::Right))
        .line("P(CV)", Color::Black, probability(Mode::Straight))
        .save("tracking_rbpf_modes")?;

    let error = |position: fn(&Step) -> Vector2<f64>| -> Vec<(f64, f64)> {
        run_zero
            .iter()
            .map(|step| (step.time, (step.truth - position(step)).norm()))
            .collect()
    };
    let largest = run_zero
        .iter()
        .map(|step| (step.truth - step.straight).norm())
        .fold(0.0_f64, f64::max);
    let turning = run_zero.iter().map(|step| {
        let height = if step.mode == Mode::Straight { 0.0 } else { largest };
        (step.time, 0.0, height)
    });
    let errors = Figure::new("time (s)", "position error (m)")
        .band("target turning", Color::Grey, turning)
        .line("KF, constant velocity", Color::Orange, error(|step| step.straight))
        .line("KF, inflated noise", Color::Green, error(|step| step.inflated))
        .line("KF, true mode", Color::Black, error(|step| step.matched))
        .line("RBPF", Color::Blue, error(|step| step.rbpf))
        .save("tracking_rbpf_error")?;
    Ok(vec![modes, errors])
}

/// Fails if the RBPF's or the mode-matched KF's NEES is outside its bounds on too many steps, if
/// the RBPF is not more accurate than the constant-velocity KF in the turns, or if its most
/// probable mode is wrong too often or it misses too many turns.
fn check(summaries: &[Summary], scores: &Scores) -> Result<(), Box<dyn Error>> {
    for summary in summaries
        .iter()
        .filter(|summary| summary.name == "RBPF" || summary.name == "KF true mode")
    {
        let inside = summary.nees.fraction_inside;
        // A NaN fraction (nothing was checked) fails too.
        if inside.is_nan() || inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "{} NEES inside its bounds on {:.1}% of steps, below {:.0}%",
                summary.name,
                100.0 * inside,
                100.0 * MINIMUM_FRACTION_INSIDE
            )
            .into());
        }
    }
    let [rbpf, constant, ..] = &scores.errors;
    // A NaN (no turns at all) is unordered and fails too.
    if rbpf.turning_rmse().partial_cmp(&constant.turning_rmse()) != Some(Ordering::Less) {
        return Err(format!(
            "RBPF position RMSE in turns {:.2} m is not below the constant-velocity KF's {:.2} m",
            rbpf.turning_rmse(),
            constant.turning_rmse()
        )
        .into());
    }
    let accuracy = scores.modes.accuracy();
    if accuracy.is_nan() || accuracy < MINIMUM_MODE_ACCURACY {
        return Err(format!(
            "RBPF most probable mode correct on {:.1}% of steps, below {:.0}%",
            100.0 * accuracy,
            100.0 * MINIMUM_MODE_ACCURACY
        )
        .into());
    }
    let detected = scores.detection.detected_fraction();
    if detected.is_nan() || detected < MINIMUM_DETECTED {
        return Err(format!(
            "RBPF detected {:.1}% of turns lasting at least {DETECTABLE_TURN_STEPS} s, below {:.0}%",
            100.0 * detected,
            100.0 * MINIMUM_DETECTED
        )
        .into());
    }
    Ok(())
}
