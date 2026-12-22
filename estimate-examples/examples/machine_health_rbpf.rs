//! Machine health monitoring with the RBPF: a hidden mode plus a vibration trend that switches
//! with it, against the discrete-only histogram model on the same data.
//!
//! The machine is healthy, worn or faulty, as in the `machine_health` example, but now the log
//! vibration level drifts at a rate set by the mode: not at all when healthy, slowly when worn,
//! fast when faulty. This is a jump Markov linear system. The RBPF samples the mode with 200
//! particles and runs one Kalman filter per particle on the trend (level and drift). The
//! discrete-only histogram filter of the `machine_health` example, with its parameters unchanged,
//! runs on the same readings. See `docs/examples/machine-health.md` for the model.
//!
//! # The models
//!
//! The state is a pair: a mode, which has no Gaussian description, and a trend, which is linear
//! and Gaussian once the mode is known. The RBPF's two capability traits say exactly that. The
//! models are defined in `estimate-examples/src/machine_health.rs`:
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `SwitchingTrend` | the mode's jumps, and the trend's $A$, $b(m)$, $Q(m)$ given the mode | `ProcessModel<(usize, Vector2)>` (the input type, `Maintenance`), `ConditionallyLinearProcess` (`nonlinear_step`, `couple`, `linear_step`) |
//! | `TrendSensor` | $y = C \xi + v$ | `MeasurementModel<(usize, Vector2)>` (the measurement type), `ConditionallyLinearMeasurement` (`linear_observation`) |
//! | `Degradation` | the mode's transition matrix $\Pi(u)$, held by `SwitchingTrend` and used on its own by the histogram filter | `ProcessModel<usize>`, `TransitionDensity<usize>` |
//! | `VibrationLevels` | the discrete-only model's reading density | `MeasurementModel<usize>`, `Likelihood<usize>` |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the four models from the constants below |
//! | `new_hybrid_filter`, `hybrid_estimate` | the RBPF at a new machine's prior, and its mode probabilities and trend moments |
//! | `Monitors` | the two filters; `Monitors::step` is one predict/update of each |
//! | `Tallies`, `Scores` | trend RMSE and NEES, runtimes, effective sample size, and each filter's calibration and alarm sweep |
//! | `simulate` | draws one machine history from the hybrid model |
//! | `monitor_machine` | one Monte Carlo run: filter a history, score it, write the CSV |
//! | `seed_spread` | reruns the RBPF on run 0 with other seeds, to measure its Monte Carlo spread |
//! | `main` | runs every machine, then reports, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example machine_health_rbpf`. It
//! prints the harness summary for the trend (RMSE and NEES of $\xi = (\ell, d)$), the mode
//! accuracy and calibration of both filters, detection delay against false alarms per 1000 hours
//! for both, and the Monte Carlo spread of the RBPF's estimates over filter seeds on run 0. It
//! writes one CSV per run under `target/examples/machine_health_rbpf/`, and `--figure` redraws
//! `docs/examples/figures/machine_health_rbpf_*.svg`. It exits with an error if the trend's mean
//! NEES is far from 2 or leaves its bounds on too many steps, or the RBPF's mode probabilities
//! are miscalibrated or wrong too often.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::chi_squared_bounds;
use estimate::covariance::Dense;
use estimate::discrete::{HistogramArray, HistogramFilter};
use estimate::filter::{Predict, Update};
use estimate::gaussian::Kf;
use estimate::particle::Particle;
use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::machine_health::{
    AlarmSweep, Calibration, Degradation, FAULTY, HEALTHY, MODE_COUNT, Maintenance, SwitchingTrend, TrendSensor,
    VibrationLevels, WORN,
};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix2, Vector1, Vector2};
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
/// The drift's persistence $a$ per hour.
const RELAXATION: f64 = 0.95;
/// The mean drift $\bar d_m$ by mode, in log units per hour.
const DRIFT_MEANS: [f64; MODE_COUNT] = [0.0, 0.005, 0.05];
/// The level's process noise standard deviation $\sqrt{q_\ell}$ per hour.
const LEVEL_NOISE_DEVIATION: f64 = 0.002;
/// The drift's process noise standard deviation $\sqrt{q_{d,m}}$ per hour, by mode.
const DRIFT_NOISE_DEVIATIONS: [f64; MODE_COUNT] = [1e-4, 2e-4, 1e-3];
/// The reading's noise standard deviation $\sqrt{r}$.
const READING_DEVIATION: f64 = 0.05;
/// The prior standard deviations of a new machine's level and drift.
const RESET_DEVIATIONS: (f64, f64) = (0.05, 1e-4);
/// The discrete-only model's log-RMS levels, from the `machine_health` example.
const LEVEL_MEANS: [f64; MODE_COUNT] = [0.0, 0.4, 1.0];
/// The discrete-only model's spread of the log RMS about its level.
const LEVEL_DEVIATION: f64 = 0.25;
/// Hours a faulty machine runs before it breaks down and is repaired.
const BREAKDOWN_HOURS: u32 = 48;
/// The number of particles $N$.
const PARTICLES: usize = 200;
/// The alarm thresholds $\tau$ swept.
const THRESHOLDS: [f64; 9] = [0.05, 0.1, 0.2, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999];
/// The false-alarm rate, per 1000 hours, at which the two filters' detection delays are compared.
const FALSE_ALARM_BUDGET: f64 = 1.0;
/// The trade-off figure shows false-alarm rates up to this, per 1000 hours.
const TRADE_OFF_AXIS_LIMIT: f64 = 2.5;
/// Extra RBPFs, with other seeds, run on run 0 to measure the spread of its estimates.
const REPLICAS: u64 = 8;
/// The fraction of steps whose run-averaged trend NEES must lie in its 95% bounds. Lower than a
/// Kalman filter's 80%: the trend's posterior is a Gaussian mixture, so its NEES is heavy-tailed.
const MINIMUM_FRACTION_INSIDE: f64 = 0.5;
/// The range the trend's mean NEES must lie in: a guard against gross errors, wide because a fast
/// fault can leave the prior proposal's level estimate lagging by several standard deviations.
const MEAN_NEES_RANGE: (f64, f64) = (0.5, 10.0);
/// The largest expected calibration error accepted for the RBPF's mode probabilities.
const MAXIMUM_CALIBRATION_ERROR: f64 = 0.05;
/// The smallest classification accuracy accepted for the RBPF.
const MINIMUM_ACCURACY: f64 = 0.85;
/// The trend's dimension, the NEES degrees of freedom.
const TREND_DIMENSION: u32 = 2;
/// Hours of run 0 shown before and after its first fault, in the figures.
const WINDOW_HOURS: (f64, f64) = (250.0, 60.0);
/// Offset between the seeds of the noise and the mode jumps, so they differ.
const MODE_SEED_OFFSET: u64 = 0x9e37_79b9_7f4a_7c15;
/// Offset between the seeds of the truth and of the filters' own random draws.
const FILTER_SEED_OFFSET: u64 = 0x2545_f491_4f6c_dd1d;

/// One particle's filter over the trend $\xi = (\ell, d)$.
type TrendFilter = Kf<Vector2<f64>>;
/// The RBPF: `PARTICLES` modes, each with a Kalman filter over the trend, in a fixed-size array.
type HybridFilter = RaoBlackwellizedParticleFilter<
    f64,
    usize,
    TrendFilter,
    [Particle<Conditional<usize, TrendFilter>, f64>; PARTICLES],
    StdRng,
>;
/// The discrete-only filter of the `machine_health` example.
type DiscreteFilter = HistogramFilter<f64, HistogramArray<f64, MODE_COUNT>>;

/// One hourly inspection of the simulated machine.
#[derive(Clone, Copy, Debug)]
struct Inspection {
    /// The input $u_k$ that moved the machine from step $k - 1$ to $k$.
    maintenance: Maintenance,
    /// The true mode $m_k$.
    mode: usize,
    /// The true trend $\xi_k = (\ell_k, d_k)$.
    trend: Vector2<f64>,
    /// The reading $y_k = \ell_k + v_k$.
    log_rms: f64,
}

/// The spread of the RBPF's estimates over filter seeds, on the same readings.
#[derive(Clone, Copy, Debug)]
struct Spread {
    /// The standard deviation of $p(m_k = \mathrm{F})$ over seeds, averaged over steps.
    fault_probability: f64,
    /// The largest standard deviation of $p(m_k = \mathrm{F})$ over seeds at any step.
    largest_fault_probability: f64,
    /// The standard deviation of the level estimate over seeds, averaged over steps.
    level: f64,
}

/// What one step of the RBPF gives.
#[derive(Clone, Copy, Debug)]
struct HybridEstimate {
    /// $p(m_k = j \mid y_{1:k})$ for each mode.
    probabilities: [f64; MODE_COUNT],
    /// The mixture mean of the trend.
    trend: Vector2<f64>,
    /// The mixture covariance of the trend.
    covariance: Matrix2<f64>,
}

/// One step of one run: what the CSV and the figures need.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Time, in hours.
    time: f64,
    /// The inspection.
    inspection: Inspection,
    /// The RBPF's estimate.
    hybrid: HybridEstimate,
    /// The histogram filter's $p(m_k = j \mid y_{1:k})$.
    discrete: [f64; MODE_COUNT],
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 15] = [
        "time",
        "repair",
        "true_mode",
        "true_level",
        "true_drift",
        "log_rms",
        "rbpf_probability_healthy",
        "rbpf_probability_worn",
        "rbpf_probability_faulty",
        "rbpf_level",
        "rbpf_drift",
        "rbpf_level_deviation",
        "histogram_probability_healthy",
        "histogram_probability_worn",
        "histogram_probability_faulty",
    ];

    /// The CSV row.
    fn row(&self) -> [f64; 15] {
        let [rbpf_healthy, rbpf_worn, rbpf_faulty] = self.hybrid.probabilities;
        let [histogram_healthy, histogram_worn, histogram_faulty] = self.discrete;
        [
            self.time,
            f64::from(u8::from(self.inspection.maintenance == Maintenance::Repair)),
            f64::from(u32::try_from(self.inspection.mode).unwrap_or(u32::MAX)),
            self.inspection.trend.x,
            self.inspection.trend.y,
            self.inspection.log_rms,
            rbpf_healthy,
            rbpf_worn,
            rbpf_faulty,
            self.hybrid.trend.x,
            self.hybrid.trend.y,
            self.hybrid.covariance.m11.sqrt(),
            histogram_healthy,
            histogram_worn,
            histogram_faulty,
        ]
    }
}

/// Both filters' mode statistics and alarms.
#[derive(Clone, Debug)]
struct Scores {
    /// Mode calibration and accuracy.
    calibration: Calibration,
    /// Detection delay against false alarms.
    sweep: AlarmSweep,
}

impl Default for Scores {
    fn default() -> Self {
        Self {
            calibration: Calibration::default(),
            sweep: AlarmSweep::new(&THRESHOLDS),
        }
    }
}

/// The models of the scenario: the hybrid pair for the RBPF, and the discrete-only pair for the
/// histogram filter.
struct Models {
    /// The hybrid process: the mode's jumps and the trend's dynamics given the mode.
    trend: SwitchingTrend,
    /// The hybrid sensor: the log level plus noise.
    sensor: TrendSensor,
    /// The mode's transition matrix alone, for the histogram filter. The same one `trend` holds.
    degradation: Degradation,
    /// The discrete-only sensor: a fixed level per mode.
    levels: VibrationLevels,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
fn models() -> Result<Models, FilterError> {
    let degradation = Degradation::new(HEALTHY_TO_WORN, WORN_TO_FAULTY, HEALTHY_TO_FAULTY)?;
    Ok(Models {
        trend: SwitchingTrend {
            degradation,
            time_step: TIME_STEP,
            relaxation: RELAXATION,
            drift_means: DRIFT_MEANS,
            // The constants are standard deviations; the model holds variances.
            level_noise: LEVEL_NOISE_DEVIATION.powi(2),
            drift_noises: DRIFT_NOISE_DEVIATIONS.map(|deviation| deviation.powi(2)),
            reset_mean: Vector2::zeros(),
            reset_covariance: Matrix2::from_diagonal(&Vector2::new(
                RESET_DEVIATIONS.0.powi(2),
                RESET_DEVIATIONS.1.powi(2),
            )),
        },
        sensor: TrendSensor {
            noise: READING_DEVIATION.powi(2),
        },
        degradation,
        // The discrete-only model of the `machine_health` example, unchanged.
        levels: VibrationLevels {
            means: LEVEL_MEANS,
            deviations: [LEVEL_DEVIATION; MODE_COUNT],
        },
    })
}
// --8<-- [end:models]

/// The two filters that watch one machine.
struct Monitors {
    /// The RBPF on the hybrid model: a sampled mode and a Kalman filter on the trend per particle.
    hybrid: HybridFilter,
    /// The histogram filter on the discrete-only model, which knows nothing of the trend.
    discrete: DiscreteFilter,
}

/// What one step of both filters gives.
struct Beliefs {
    /// The RBPF's mode probabilities and trend moments.
    hybrid: HybridEstimate,
    /// The histogram filter's $p(m_k = j \mid y_{1:k})$.
    discrete: [f64; MODE_COUNT],
}

// --8<-- [start:step]
impl Monitors {
    /// Both filters for a new machine: certainly healthy. `seed` seeds the RBPF's own random
    /// draws; the histogram filter is deterministic.
    fn new(models: &Models, seed: u64) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            hybrid: new_hybrid_filter(&models.trend, seed)?,
            discrete: HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])?,
        })
    }

    /// One inspection for each filter: predict with the maintenance input, update on the reading.
    ///
    /// The RBPF's `predict` draws each particle's next mode (`nonlinear_step`) and predicts that
    /// particle's Kalman filter with the dynamics into that mode (`linear_step`). Its `update`
    /// runs each particle's Kalman update (`linear_observation`) and multiplies the particle's
    /// weight by the likelihood of the innovation, then resamples if the weights have collapsed.
    /// The histogram filter makes the same two calls on the discrete-only models.
    fn step(
        &mut self,
        models: &Models,
        inspection: &Inspection,
        tallies: &mut Tallies,
    ) -> Result<Beliefs, Box<dyn Error>> {
        let (hybrid, discrete) = (&mut self.hybrid, &mut self.discrete);
        let report = tallies.trend.time(|| {
            hybrid.predict(&models.trend, &inspection.maintenance)?;
            hybrid.update(&models.sensor, &Vector1::new(inspection.log_rms))
        })?;
        let estimate = hybrid_estimate(hybrid)?;
        tallies.discrete.time(|| {
            discrete.predict(&models.degradation, &inspection.maintenance)?;
            discrete.update(&models.levels, &inspection.log_rms)
        })?;
        // How many particles still carry weight: 1 / Σ w², between 1 and `PARTICLES`.
        tallies.effective_sample_size.0 += report.effective_sample_size();
        tallies.effective_sample_size.1 += 1.0;
        Ok(Beliefs {
            hybrid: estimate,
            discrete: [
                discrete.probability(HEALTHY)?,
                discrete.probability(WORN)?,
                discrete.probability(FAULTY)?,
            ],
        })
    }
}
// --8<-- [end:step]

/// Everything accumulated over the Monte Carlo runs.
struct Tallies {
    /// The RBPF's trend RMSE and NEES, from its mixture moments, and its runtime.
    trend: MonteCarlo,
    /// The histogram filter's runtime.
    discrete: MonteCarlo,
    /// The RBPF's mode calibration and alarms.
    hybrid_scores: Scores,
    /// The histogram filter's mode calibration and alarms.
    discrete_scores: Scores,
    /// The RBPF's effective sample size: its sum over steps, and the number of steps.
    effective_sample_size: (f64, f64),
}

impl Tallies {
    /// Empty tallies for `runs` runs of `steps` steps.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            trend: MonteCarlo::new(runs, steps),
            discrete: MonteCarlo::new(runs, steps),
            hybrid_scores: Scores::default(),
            discrete_scores: Scores::default(),
            effective_sample_size: (0.0, 0.0),
        }
    }
}

/// One Monte Carlo run: filters one machine's history with both filters, scores every
/// inspection and writes the run's CSV.
///
/// Returns the run's steps, for the figures and the seed spread.
fn monitor_machine(
    run: u32,
    models: &Models,
    history: &[Inspection],
    seed: u64,
    tallies: &mut Tallies,
) -> Result<Vec<Step>, Box<dyn Error>> {
    let mut csv = Csv::create("machine_health_rbpf", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let mut monitors = Monitors::new(models, filter_seed(seed, u64::from(run)))?;
    let mut recorded = Vec::with_capacity(history.len());
    // The true mode and each filter's p(F) at every step, for the alarm sweeps.
    let (mut truth, mut hybrid_fault, mut discrete_fault) = (Vec::new(), Vec::new(), Vec::new());
    for (index, inspection) in history.iter().enumerate() {
        let beliefs = monitors.step(models, inspection, tallies)?;
        // The trend is continuous, so it is scored like any Gaussian estimate: RMSE and NEES.
        tallies.trend.record_estimate(
            index,
            &beliefs.hybrid.trend,
            &beliefs.hybrid.covariance,
            &inspection.trend,
        )?;
        // The mode is discrete, so it is scored by calibration and by the alarm it raises.
        tallies
            .hybrid_scores
            .calibration
            .record(&beliefs.hybrid.probabilities, inspection.mode)?;
        tallies
            .discrete_scores
            .calibration
            .record(&beliefs.discrete, inspection.mode)?;
        truth.push(inspection.mode);
        let ([_, _, hybrid_faulty], [_, _, discrete_faulty]) = (beliefs.hybrid.probabilities, beliefs.discrete);
        hybrid_fault.push(hybrid_faulty);
        discrete_fault.push(discrete_faulty);
        let step = Step {
            time: f64::from(u32::try_from(index)?.saturating_add(1)) * TIME_STEP,
            inspection: *inspection,
            hybrid: beliefs.hybrid,
            discrete: beliefs.discrete,
        };
        csv.row(&step.row())?;
        recorded.push(step);
    }
    tallies
        .hybrid_scores
        .sweep
        .record_run(&truth, &hybrid_fault, TIME_STEP)?;
    tallies
        .discrete_scores
        .sweep
        .record_run(&truth, &discrete_fault, TIME_STEP)?;
    csv.finish()?;
    Ok(recorded)
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 40,
        runs: 20,
        steps: 5000,
        figure: false,
    })?;
    let models = models()?;

    // Two streams for the truth, seeded apart: the noise and the mode jumps. Each run's RBPF has
    // a third, its own.
    let mut simulator = Simulator::new(options.seed);
    let mut mode_generator = StdRng::seed_from_u64(options.seed ^ MODE_SEED_OFFSET);
    let mut tallies = Tallies::new(options.runs, options.steps);
    let mut run_zero = Vec::new();
    let mut run_zero_history = Vec::new();
    for run in 0..options.runs {
        // The truth comes from the hybrid model, so the RBPF's model is exact and the histogram
        // filter's is not.
        let history = simulate(&models.trend, options.steps, &mut simulator, &mut mode_generator)?;
        let steps = monitor_machine(run, &models, &history, options.seed, &mut tallies)?;
        if run == 0 {
            run_zero = steps;
            run_zero_history = history;
        }
    }

    let trend_summary = tallies.trend.summary("RBPF trend");
    println!(
        "{}\n{trend_summary}\n{}",
        Summary::HEADER,
        tallies.discrete.summary("histogram")
    );
    println!(
        "(the RBPF's NEES is for the trend (level, drift) from its mixture moments; the histogram has no \
         continuous state; mean effective sample size {:.1} of {PARTICLES})",
        tallies.effective_sample_size.0 / tallies.effective_sample_size.1
    );
    print_scores(&tallies.hybrid_scores, &tallies.discrete_scores, options);
    print_spread(&seed_spread(&models, &run_zero_history, &run_zero, options.seed)?);
    if options.figure {
        for path in figures(
            &run_zero,
            &tallies.hybrid_scores,
            &tallies.discrete_scores,
            &tallies.trend,
            options.runs,
        )? {
            println!("figure: {}", path.display());
        }
    }
    check(&trend_summary, &tallies.hybrid_scores.calibration)
}

/// Prints both filters' mode calibration and detection trade-off, and their fastest detection
/// within the false-alarm budget.
fn print_scores(hybrid: &Scores, discrete: &Scores, options: Options) {
    for (name, scores) in [("RBPF", hybrid), ("histogram", discrete)] {
        println!(
            "\n{name} mode probabilities over {} runs of {} hours:",
            options.runs, options.steps
        );
        print!("{}", scores.calibration);
    }
    for (name, scores) in [("RBPF", hybrid), ("histogram", discrete)] {
        println!(
            "\n{name} detection of F: {} fault episodes, alarm when p(F) > threshold",
            scores.sweep.episodes()
        );
        print!("{}", scores.sweep);
    }
    println!("\nfastest detection at <= {FALSE_ALARM_BUDGET} false alarm per 1000 h, same data:");
    for (name, scores) in [("RBPF", hybrid), ("histogram", discrete)] {
        match scores.sweep.at_false_alarm_rate(FALSE_ALARM_BUDGET) {
            Some(best) => println!(
                "  {name:<10} threshold {:<8} mean delay {:>5.1} h, {:.2} false alarms per 1000 h, {:.1}% missed",
                best.threshold,
                best.mean_delay,
                best.false_alarms_per_1000_hours,
                100.0 * best.missed_fraction
            ),
            None => println!("  {name:<10} no threshold within the budget with a fault to detect"),
        }
    }
}

/// Simulates one machine history with the hybrid model: the mode jumps by $\Pi$, the trend moves
/// linearly given the mode, and a faulty machine breaks down after `BREAKDOWN_HOURS` and is
/// repaired, a known input.
fn simulate(
    trend: &SwitchingTrend,
    steps: u32,
    simulator: &mut Simulator,
    mode_generator: &mut StdRng,
) -> Result<Vec<Inspection>, Box<dyn Error>> {
    let mut history = Vec::with_capacity(usize::try_from(steps)?);
    let mut mode = HEALTHY;
    let mut state = trend.reset_mean + simulator.tangent_noise(&trend.reset_mean, &trend.reset_covariance)?;
    let mut faulty_hours = 0_u32;
    for _ in 0..steps {
        let maintenance = if faulty_hours >= BREAKDOWN_HOURS {
            Maintenance::Repair
        } else {
            Maintenance::Run
        };
        // The sampled part: the next mode is a draw from the current mode's row of Π(u).
        mode = trend
            .degradation
            .sample(mode, maintenance, mode_generator.random::<f64>())?;
        faulty_hours = if mode == FAULTY {
            faulty_hours.saturating_add(1)
        } else {
            0
        };
        // The linear part: given the new mode, the trend moves by A ξ + b(m) + w.
        let dynamics = trend.linear_dynamics(mode, maintenance)?;
        state = dynamics.transition * state + dynamics.offset + simulator.tangent_noise(&state, &dynamics.noise)?;
        history.push(Inspection {
            maintenance,
            mode,
            trend: state,
            log_rms: state.x + READING_DEVIATION * simulator.standard_normal(),
        });
    }
    Ok(history)
}

/// The seed of run `run`'s RBPF.
const fn filter_seed(seed: u64, run: u64) -> u64 {
    (seed ^ FILTER_SEED_OFFSET).wrapping_add(run)
}

// --8<-- [start:filter]
/// A new RBPF: every particle healthy, with the new machine's trend prior.
///
/// A particle is a `Conditional`: a sampled value (`nonlinear`, the mode) and a filter over the
/// rest of the state given that value (`linear`, a Kalman filter on the trend). The particles
/// start with equal weights, and the filter owns the random number generator its `predict` draws
/// modes from.
fn new_hybrid_filter(trend: &SwitchingTrend, seed: u64) -> Result<HybridFilter, Box<dyn Error>> {
    let new_machine = Kf::new(trend.reset_mean, Dense::new(trend.reset_covariance)?)?;
    let particles = core::array::from_fn(|_| Particle {
        state: Conditional {
            nonlinear: HEALTHY,
            linear: new_machine.clone(),
        },
        log_weight: 0.0,
    });
    Ok(RaoBlackwellizedParticleFilter::new(
        particles,
        StdRng::seed_from_u64(seed),
    )?)
}
// --8<-- [end:filter]

// --8<-- [start:estimate]
/// The RBPF's mode probabilities and its trend's mixture moments.
///
/// $p(m_k = j)$ is the summed weight of the particles in mode $j$. The trend's posterior is a
/// mixture of the particles' Gaussians, and `linear_mixture` returns its mean and covariance.
fn hybrid_estimate(hybrid: &HybridFilter) -> Result<HybridEstimate, Box<dyn Error>> {
    let probabilities = [HEALTHY, WORN, FAULTY].map(|mode| hybrid.probability(|particle_mode| *particle_mode == mode));
    let (trend, covariance) = hybrid.linear_mixture()?;
    Ok(HybridEstimate {
        probabilities,
        trend,
        covariance,
    })
}
// --8<-- [end:estimate]

/// Prints the spread of the RBPF's estimates over filter seeds.
fn print_spread(spread: &Spread) {
    println!(
        "\nspread of the RBPF (prior proposal) over {} filter seeds on run 0: standard deviation of p(F) \
         {:.4} on average, {:.4} at most; of the level {:.5} on average",
        REPLICAS.saturating_add(1),
        spread.fault_probability,
        spread.largest_fault_probability,
        spread.level
    );
}

/// The spread of the RBPF's estimates from its own randomness: `REPLICAS` more filters, with
/// other seeds, on run 0's readings.
fn seed_spread(
    models: &Models,
    history: &[Inspection],
    run_zero: &[Step],
    seed: u64,
) -> Result<Spread, Box<dyn Error>> {
    // Per step: the sum and the sum of squares of p(F) and of the level, over seeds.
    let mut sums: Vec<[f64; 4]> = run_zero
        .iter()
        .map(|step| {
            let ([_, _, faulty], level) = (step.hybrid.probabilities, step.hybrid.trend.x);
            [faulty, faulty.powi(2), level, level.powi(2)]
        })
        .collect();
    for replica in 1..=REPLICAS {
        // The same models and readings; only the filter's own random draws differ.
        let mut hybrid = new_hybrid_filter(&models.trend, filter_seed(seed, replica.wrapping_mul(1_000_003)))?;
        for (inspection, sum) in history.iter().zip(sums.iter_mut()) {
            hybrid.predict(&models.trend, &inspection.maintenance)?;
            hybrid.update(&models.sensor, &Vector1::new(inspection.log_rms))?;
            let estimate = hybrid_estimate(&hybrid)?;
            let ([_, _, faulty], level) = (estimate.probabilities, estimate.trend.x);
            let [faulty_sum, faulty_squares, level_sum, level_squares] = sum;
            *faulty_sum += faulty;
            *faulty_squares += faulty.powi(2);
            *level_sum += level;
            *level_squares += level.powi(2);
        }
    }
    let count = f64::from(u32::try_from(REPLICAS)?.saturating_add(1));
    // Sample standard deviation from the sums: s² = (Σx² − (Σx)²/n) / (n − 1).
    let deviation = |sum: f64, squares: f64| ((squares - sum.powi(2) / count) / (count - 1.0)).max(0.0).sqrt();
    let steps = f64::from(u32::try_from(sums.len())?);
    let (faulty, largest, level) = sums.iter().fold((0.0, 0.0_f64, 0.0), |(faulty, largest, level), sum| {
        let [faulty_sum, faulty_squares, level_sum, level_squares] = *sum;
        let faulty_deviation = deviation(faulty_sum, faulty_squares);
        (
            faulty + faulty_deviation,
            largest.max(faulty_deviation),
            level + deviation(level_sum, level_squares),
        )
    });
    Ok(Spread {
        fault_probability: faulty / steps,
        largest_fault_probability: largest,
        level: level / steps,
    })
}

/// The steps of run 0 around its first fault: from `WINDOW_HOURS.0` before its onset to
/// `WINDOW_HOURS.1` after the repair. The first 500 hours if there is no fault.
fn window(run_zero: &[Step]) -> &[Step] {
    let Some(onset) = run_zero.iter().position(|step| step.inspection.mode == FAULTY) else {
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

/// The figures: run 0's trend and both filters' $p(\mathrm{F})$ around its first fault, the
/// detection trade-off of both, and the trend's run-averaged NEES.
fn figures(
    run_zero: &[Step],
    hybrid: &Scores,
    discrete: &Scores,
    trend_metrics: &MonteCarlo,
    runs: u32,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let shown = window(run_zero);
    let level = Figure::new("time (h)", "log RMS vibration")
        .band(
            "RBPF level ± 2σ",
            Color::Blue,
            shown.iter().map(|step| {
                let deviation = step.hybrid.covariance.m11.sqrt();
                (
                    step.time,
                    step.hybrid.trend.x - 2.0 * deviation,
                    step.hybrid.trend.x + 2.0 * deviation,
                )
            }),
        )
        .dots(
            "reading",
            Color::Grey,
            shown.iter().map(|step| (step.time, step.inspection.log_rms)),
        )
        .line(
            "true level",
            Color::Black,
            shown.iter().map(|step| (step.time, step.inspection.trend.x)),
        )
        .line(
            "RBPF level",
            Color::Blue,
            shown.iter().map(|step| (step.time, step.hybrid.trend.x)),
        )
        .save("machine_health_rbpf_trend")?;
    let belief = Figure::new("time (h)", "posterior probability")
        .band(
            "truly faulty",
            Color::Grey,
            shown
                .iter()
                .map(|step| (step.time, 0.0, if step.inspection.mode == FAULTY { 1.0 } else { 0.0 })),
        )
        .line(
            "RBPF p(W)",
            Color::Green,
            shown.iter().map(|step| {
                let [_, worn, _] = step.hybrid.probabilities;
                (step.time, worn)
            }),
        )
        .line(
            "RBPF p(F)",
            Color::Blue,
            shown.iter().map(|step| {
                let [_, _, faulty] = step.hybrid.probabilities;
                (step.time, faulty)
            }),
        )
        .line(
            "histogram p(F)",
            Color::Orange,
            shown.iter().map(|step| {
                let [_, _, faulty] = step.discrete;
                (step.time, faulty)
            }),
        )
        .save("machine_health_rbpf_belief")?;
    let curve = |scores: &Scores| -> Vec<(f64, f64)> {
        scores
            .sweep
            .points()
            .iter()
            .filter(|point| point.false_alarms_per_1000_hours <= TRADE_OFF_AXIS_LIMIT)
            .map(|point| (point.false_alarms_per_1000_hours, point.mean_delay))
            .collect()
    };
    let trade_off = Figure::new("false alarms per 1000 h", "mean detection delay (h)")
        .line("RBPF, threshold swept", Color::Blue, curve(hybrid))
        .dots("RBPF thresholds", Color::Blue, curve(hybrid))
        .line("histogram, threshold swept", Color::Orange, curve(discrete))
        .dots("histogram thresholds", Color::Orange, curve(discrete))
        .save("machine_health_rbpf_tradeoff")?;
    let (lower, upper) = chi_squared_bounds(runs, TREND_DIMENSION, 0.95_f64)?;
    let times: Vec<f64> = run_zero.iter().map(|step| step.time).collect();
    // On a log scale: fault onsets give spikes of 50 to 100 that would flatten the rest.
    let nees = Figure::new("time (h)", "log10 trend NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            times.iter().map(|&time| (time, lower.log10(), upper.log10())),
        )
        .line(
            "RBPF trend",
            Color::Blue,
            times
                .iter()
                .copied()
                .zip(trend_metrics.nees_per_step().into_iter().map(f64::log10)),
        )
        .save("machine_health_rbpf_nees")?;
    Ok(vec![level, belief, trade_off, nees])
}

/// Fails if the trend's mean NEES is far from 2 or its run average is outside its bounds on too
/// many steps, or the RBPF's mode
/// probabilities are miscalibrated or its MAP mode is wrong too often.
fn check(trend: &Summary, calibration: &Calibration) -> Result<(), Box<dyn Error>> {
    let mean = trend.nees.mean;
    if !(MEAN_NEES_RANGE.0..=MEAN_NEES_RANGE.1).contains(&mean) {
        return Err(format!("trend mean NEES {mean:.3}, outside {MEAN_NEES_RANGE:?}").into());
    }
    let inside = trend.nees.fraction_inside;
    // A NaN (nothing checked) fails too.
    if inside.is_nan() || inside < MINIMUM_FRACTION_INSIDE {
        return Err(format!(
            "trend NEES inside its bounds on {:.1}% of steps, below {:.0}%",
            100.0 * inside,
            100.0 * MINIMUM_FRACTION_INSIDE
        )
        .into());
    }
    let error = calibration.expected_calibration_error();
    if error.is_nan() || error > MAXIMUM_CALIBRATION_ERROR {
        return Err(format!("RBPF expected calibration error {error:.4}, above {MAXIMUM_CALIBRATION_ERROR}").into());
    }
    let accuracy = calibration.accuracy();
    if accuracy.is_nan() || accuracy < MINIMUM_ACCURACY {
        return Err(format!(
            "RBPF MAP mode right on {:.1}% of steps, below {:.0}%",
            100.0 * accuracy,
            100.0 * MINIMUM_ACCURACY
        )
        .into());
    }
    Ok(())
}
