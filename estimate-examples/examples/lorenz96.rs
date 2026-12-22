//! Lorenz-96 data assimilation: EKF and UKF baselines on a 40-variable chaotic ring, half observed.
//!
//! The state is an `SVector<f64, 40>`. Every other variable is measured with noise $\sigma_o = 1$ every
//! $\Delta t = 0.05$. Three filters get the same data: the EKF with the library's
//! finite-difference Jacobian, the EKF with the analytic tangent-linear Jacobian, and the UKF.
//! Two scenarios are run: the perfect-model twin experiment ($q = 0$), where the filters carry a
//! small additive inflation as their only process noise, and a model-error experiment, where the
//! truth gets $\mathcal{N}(0, qI)$ per cycle and the filters know $q$. See
//! `docs/examples/lorenz96.md`.
//!
//! # The models
//!
//! The models are defined in `estimate-examples/src/lorenz96.rs`, where each `impl` block is the
//! code you would write for a model of your own:
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `Lorenz96` | the flow map $f = \Phi_{\Delta t}$ and $Q = qI$ | `ProcessModel` (no input), `GaussianProcess` (`transition`, `process_noise`), `LinearizeProcess` (empty: $F$ by finite differences) |
//! | `TangentLinear` | the same process, with an analytic $F$ | `ProcessModel`, `GaussianProcess` (both passed through), `LinearizeProcess` (`transition_jacobian`) |
//! | `EveryOther` | $z = H x + v$, every other variable | `MeasurementModel` (`Z = SVector<f64, M>`), `GaussianMeasurement` (`observe`, `measurement_noise`), `LinearizeMeasurement` (`observation_jacobian`) |
//!
//! The state and the measurement are plain vectors, so there is no manifold to write: $\boxplus$
//! and $\boxminus$ are $+$ and $-$.
//!
//! # Dimensions
//!
//! Every dimension is part of a type. The models are generic over the state dimension `N`, so the
//! same code runs the experiments at `DIMENSION` = 40 and the cost sweep at $n = 20$ to $160$. The
//! sensor carries its own dimension `M`, and `EveryOther<M>` with the wrong `M` for the state does
//! not compile. Nothing in a filter's step is allocated: an $n \times n$ matrix is an array on the
//! stack, so the sweep, whose matrices are the largest, runs in a thread with a larger stack.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `SCENARIOS` | the two experiments: the truth's process and the one the filters assume |
//! | `setup` | builds the sensor and draws the initial truths |
//! | `Filters` | the three filters; `Filters::cycle` is one predict and update of each |
//! | `assimilate` | the predict/update pair on one filter, timed and scored |
//! | `Metrics` | one filter's scores in one scenario |
//! | `Experiment` | one scenario over the Monte Carlo runs; `Experiment::run` is one run |
//! | `scaling`, `time_per_cycle` | the cost sweep over $n$ |
//! | `main` | runs both scenarios, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example lorenz96`. It prints the
//! harness summary for each filter and scenario, then time-averaged RMSE over all and over the
//! unobserved variables, the spread-skill ratio and the time per cycle. It writes one CSV per run
//! and scenario under `target/examples/lorenz96/`, and `--figure` redraws
//! `docs/examples/figures/lorenz96_*.svg`. `--scaling` adds the wall-clock time per cycle for
//! $n = 20, 40, 80, 160$. It exits with an error if a filter's RMSE is not well below
//! $\sigma_o$, if the two EKFs disagree, or if, with model error, a filter's mean NEES or its NIS
//! leaves its bounds.

use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, Gaussian, GaussianReport, Ukf};
use estimate::model::ProcessModel;
use estimate_examples::figure::{Color, Figure};
use estimate_examples::lorenz96::{Climatology, EveryOther, Lorenz96, Skill, TangentLinear};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Const, SMatrix, SVector};

/// The state dimension $n$. The cost sweep of `--scaling` also runs others.
const DIMENSION: usize = 40;
/// The measurement dimension $m = n / 2$: every other variable is observed.
const OBSERVED: usize = 20;
/// The observation noise $\sigma_o$.
const OBSERVATION_DEVIATION: f64 = 1.0;
/// The model error $q$ added to the truth per cycle in the model-error scenario.
const MODEL_ERROR: f64 = 0.05;
/// The additive inflation the Gaussian filters carry as $Q = q I$ in the perfect-model twin.
const TWIN_INFLATION: f64 = 0.01;
/// The first $K / 10$ cycles of each run are burn-in, not scored.
const BURN_IN_DIVISOR: u32 = 10;
/// The fraction of steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// The two EKFs' RMSEs must agree to this relative tolerance.
const EKF_AGREEMENT: f64 = 0.01;
/// The stack of the thread the cost sweep runs in. An $n \times n$ matrix is an array on the stack,
/// 200 KB at $n = 160$, and a filter's step holds dozens of them at once.
const SCALING_STACK_BYTES: usize = 256 << 20;
/// Cycles timed per filter and dimension in the cost sweep, after `SCALING_WARM_UP`.
const SCALING_CYCLES: u32 = 50;
/// Cycles run before timing starts in the cost sweep.
const SCALING_WARM_UP: u32 = 10;
/// The unobserved variable drawn in the figure, 0-based.
const FIGURE_VARIABLE: usize = 1;

/// One row of the cost sweep: the dimension $n$ and each filter's microseconds per cycle.
type ScalingRow = (usize, [f64; 3]);
/// The state of the experiments.
type State = SVector<f64, DIMENSION>;
/// The measurement of the experiments.
type Measurement = SVector<f64, OBSERVED>;
/// The belief every filter here holds.
type Belief = Gaussian<State, Dense<f64, Const<DIMENSION>>>;
/// The measurement model.
type Sensor = EveryOther<OBSERVED>;

/// A filter that runs one assimilation cycle with process `P` and the sensor.
///
/// The EKF and the UKF are different types, and the two EKFs take different process models. This
/// trait names what [`assimilate`] needs of any of them: a Gaussian belief on the state, a
/// `predict` that accepts `P`, and an `update` that accepts the sensor.
trait Cycle<P: ProcessModel<State, Input = ()>>:
    Filter<State = State, Belief = Belief> + Predict<P> + Update<Sensor, Report = GaussianReport<f64, Const<OBSERVED>>>
{
}

impl<P, F> Cycle<P> for F
where
    P: ProcessModel<State, Input = ()>,
    F: Filter<State = State, Belief = Belief>
        + Predict<P>
        + Update<Sensor, Report = GaussianReport<f64, Const<OBSERVED>>>,
{
}

/// The command line: the harness options and this example's own flags.
#[derive(Clone, Copy, Debug)]
struct Arguments {
    /// `--seed`, `--runs`, `--steps` and `--figure`.
    options: Options,
    /// `--scaling`: also time a cycle for $n = 20, 40, 80, 160$.
    scaling: bool,
}

impl Arguments {
    /// Splits this example's flags from the harness's, then parses the harness's.
    fn from_env(defaults: Options) -> Result<Self, Box<dyn Error>> {
        let mut harness = Vec::new();
        let mut scaling = false;
        for argument in std::env::args().skip(1) {
            match argument.as_str() {
                "--scaling" => scaling = true,
                _ => harness.push(argument),
            }
        }
        let mut options = Options::parse_from(harness, defaults)?;
        if let Ok(seed) = std::env::var("ESTIMATE_SEED") {
            options.seed = seed.parse().map_err(|_| format!("ESTIMATE_SEED={seed} is not a u64"))?;
        }
        Ok(Self { options, scaling })
    }
}

/// One experiment: how the truth moves, and the process model the filters use.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    /// The name, for the printout and the CSV files.
    name: &'static str,
    /// The truth's process, with its model error $q$.
    truth: Lorenz96,
    /// The filters' process, with the $Q = qI$ they assume.
    filter: Lorenz96,
    /// A working filter's time-averaged RMSE is below this fraction of $\sigma_o$.
    maximum_rmse: f64,
}

/// The two scenarios: the perfect-model twin experiment and the model-error experiment.
const SCENARIOS: [Scenario; 2] = [
    Scenario {
        name: "perfect model",
        truth: Lorenz96::standard(0.0),
        filter: Lorenz96::standard(TWIN_INFLATION),
        maximum_rmse: 0.5,
    },
    Scenario {
        name: "model error",
        truth: Lorenz96::standard(MODEL_ERROR),
        filter: Lorenz96::standard(MODEL_ERROR),
        // The model error sets a floor of about 0.6 on the RMSE.
        maximum_rmse: 0.8,
    },
];

/// The filters, in printing order.
const FILTER_NAMES: [&str; 3] = ["EKF (FD)", "EKF (TLM)", "UKF"];

/// Accumulators for one filter in one scenario.
#[derive(Debug)]
struct Metrics {
    /// RMSE, NEES, NIS and runtime, from the shared harness.
    harness: MonteCarlo,
    /// Time-averaged RMSE over all and the unobserved variables, and spread.
    skill: Skill,
    /// Per scored step, the sum over runs of the per-variable mean squared error.
    squared_error_per_step: Vec<f64>,
    /// The number of runs $N$.
    runs: f64,
}

impl Metrics {
    /// Empty accumulators for `runs` runs of `scored` scored steps.
    fn new(runs: u32, scored: u32) -> Self {
        Self {
            harness: MonteCarlo::new(runs, scored),
            skill: Skill::default(),
            squared_error_per_step: vec![0.0; usize::try_from(scored).unwrap_or(0)],
            runs: f64::from(runs),
        }
    }

    /// Records the posterior against the truth, and the update's innovation.
    fn record(
        &mut self,
        step: usize,
        belief: &Belief,
        truth: &State,
        report: &GaussianReport<f64, Const<OBSERVED>>,
    ) -> Result<(), FilterError> {
        let covariance = belief.covariance().dense();
        self.harness.record(step, belief.mean(), &covariance, truth, report)?;
        let error = truth - belief.mean();
        self.skill.record(&error, covariance.trace());
        if let Some(slot) = self.squared_error_per_step.get_mut(step) {
            *slot += error.norm_squared() / f64::from(u32::try_from(error.len()).unwrap_or(u32::MAX));
        }
        Ok(())
    }
}

/// One step of run 0, for the figure.
#[derive(Clone, Copy, Debug)]
struct Snapshot {
    /// Model time.
    time: f64,
    /// The true value of `FIGURE_VARIABLE`.
    truth: f64,
    /// The finite-difference EKF's estimate of it and its standard deviation.
    ekf: (f64, f64),
    /// The UKF's estimate of it.
    ukf: f64,
}

/// The three filters that assimilate one run.
struct Filters<const N: usize> {
    /// The EKF whose process model leaves $F$ to the library's finite differences.
    ekf: Ekf<SVector<f64, N>>,
    /// The EKF whose process model supplies $F$ from the tangent-linear model.
    ekf_tangent_linear: Ekf<SVector<f64, N>>,
    /// The UKF, which needs no $F$.
    ukf: Ukf<SVector<f64, N>>,
}

// --8<-- [start:filters]
impl<const N: usize> Filters<N> {
    /// Starts all three filters from the same prior, $\mathcal{N}(\bar x_0, I)$.
    ///
    /// The dimension is the mean's, `N`: nothing here fixes $n$.
    fn new(mean: SVector<f64, N>) -> Result<Self, FilterError> {
        let prior = Dense::new(SMatrix::identity())?;
        Ok(Self {
            ekf: Ekf::new(mean, prior.clone())?,
            ekf_tangent_linear: Ekf::new(mean, prior.clone())?,
            ukf: Ukf::new(mean, prior)?,
        })
    }
}

impl Filters<DIMENSION> {
    /// One assimilation cycle of every filter on the same measurement.
    ///
    /// The two EKFs are the same type. They differ only in the process model they are handed:
    /// `Lorenz96`, whose Jacobian is the default, or `TangentLinear`, which overrides it.
    fn cycle(
        &mut self,
        process: &Lorenz96,
        sensor: Sensor,
        (truth, measurement): (&State, &Measurement),
        scored_step: Option<usize>,
        metrics: &mut [Metrics; 3],
    ) -> Result<(), FilterError> {
        let [ekf_metrics, tangent_linear_metrics, ukf_metrics] = metrics;
        assimilate(
            &mut self.ekf,
            process,
            sensor,
            measurement,
            truth,
            scored_step,
            ekf_metrics,
        )?;
        assimilate(
            &mut self.ekf_tangent_linear,
            &TangentLinear(*process),
            sensor,
            measurement,
            truth,
            scored_step,
            tangent_linear_metrics,
        )?;
        assimilate(
            &mut self.ukf,
            process,
            sensor,
            measurement,
            truth,
            scored_step,
            ukf_metrics,
        )
    }
}
// --8<-- [end:filters]

/// Runs the cycle on one filter, timed into its metrics, and records it once burn-in is over.
fn assimilate<P, F>(
    filter: &mut F,
    process: &P,
    sensor: Sensor,
    measurement: &Measurement,
    truth: &State,
    scored_step: Option<usize>,
    metrics: &mut Metrics,
) -> Result<(), FilterError>
where
    P: ProcessModel<State, Input = ()>,
    F: Cycle<P>,
{
    // --8<-- [start:cycle]
    // Forecast: carry the belief over one observation interval. Both filters call `transition`
    // and `process_noise`; the EKF also calls `transition_jacobian`.
    // Analysis: fuse the measurement. Both call `observe` and `measurement_noise`; the EKF also
    // calls `observation_jacobian`.
    let report = metrics.harness.time(|| {
        filter.predict(process, &())?;
        filter.update(&sensor, measurement)
    })?;
    // --8<-- [end:cycle]
    if let Some(step) = scored_step {
        metrics.record(step, filter.belief(), truth, &report)?;
    }
    Ok(())
}

/// One cycle of one run, as the CSV and the figure need it.
#[derive(Clone, Copy, Debug)]
struct Row {
    /// Model time.
    time: f64,
    /// The true value of `FIGURE_VARIABLE`.
    truth: f64,
    /// Each filter's estimate of it and its standard deviation, in `FILTER_NAMES` order.
    variable: [(f64, f64); 3],
    /// Each filter's per-variable RMSE over the whole state.
    rmse: [f64; 3],
}

impl Row {
    /// Reads the row off the filters' posteriors.
    fn new(time: f64, truth: &State, filters: &Filters<DIMENSION>) -> Self {
        let per_variable_rmse = |belief: &Belief| {
            ((truth - belief.mean()).norm_squared() / f64::from(u32::try_from(truth.len()).unwrap_or(u32::MAX))).sqrt()
        };
        let variable = |belief: &Belief| {
            let value = belief.mean().get(FIGURE_VARIABLE).copied().unwrap_or(f64::NAN);
            let variance = belief
                .covariance()
                .dense()
                .get((FIGURE_VARIABLE, FIGURE_VARIABLE))
                .copied()
                .unwrap_or(f64::NAN);
            (value, variance.sqrt())
        };
        let beliefs = [
            filters.ekf.belief(),
            filters.ekf_tangent_linear.belief(),
            filters.ukf.belief(),
        ];
        Self {
            time,
            truth: truth.get(FIGURE_VARIABLE).copied().unwrap_or(f64::NAN),
            variable: beliefs.map(variable),
            rmse: beliefs.map(per_variable_rmse),
        }
    }

    /// The CSV row, in `COLUMNS` order.
    const fn values(&self) -> [f64; 10] {
        let [
            (ekf_value, ekf_deviation),
            (tangent_linear_value, _),
            (ukf_value, ukf_deviation),
        ] = self.variable;
        let [ekf_rmse, tangent_linear_rmse, ukf_rmse] = self.rmse;
        [
            self.time,
            self.truth,
            ekf_value,
            ekf_deviation,
            tangent_linear_value,
            ukf_value,
            ukf_deviation,
            ekf_rmse,
            tangent_linear_rmse,
            ukf_rmse,
        ]
    }

    /// The part of the row the figure draws.
    const fn snapshot(&self) -> Snapshot {
        let [ekf, _, (ukf, _)] = self.variable;
        Snapshot {
            time: self.time,
            truth: self.truth,
            ekf,
            ukf,
        }
    }
}

/// Everything the Monte Carlo runs of one scenario share.
#[derive(Debug)]
struct Experiment {
    /// The truth's and the filters' process.
    scenario: Scenario,
    /// The sensor.
    sensor: Sensor,
    /// The initial truths and the prior covariance.
    climatology: Climatology<DIMENSION>,
    /// Steps per run, and how many of them are burn-in.
    steps: (u32, u32),
    /// The random stream.
    simulator: Simulator,
    /// One set of accumulators per filter, in `FILTER_NAMES` order.
    metrics: [Metrics; 3],
    /// Run 0, for the figure.
    run_zero: Vec<Snapshot>,
}

impl Experiment {
    /// One scenario, ready to run: empty scores and its own random stream.
    fn new(scenario: Scenario, sensor: Sensor, climatology: &Climatology<DIMENSION>, options: &Options) -> Self {
        let burn_in = options.steps / BURN_IN_DIVISOR;
        let scored = options.steps.saturating_sub(burn_in);
        Self {
            scenario,
            sensor,
            climatology: climatology.clone(),
            steps: (options.steps, burn_in),
            // Both scenarios use the same stream, so they see the same priors.
            simulator: Simulator::new(options.seed.wrapping_add(1)),
            metrics: [
                Metrics::new(options.runs, scored),
                Metrics::new(options.runs, scored),
                Metrics::new(options.runs, scored),
            ],
            run_zero: Vec::new(),
        }
    }

    /// Moves the truth over one observation interval.
    ///
    /// With model error the truth takes the flow map plus a draw of $\mathcal{N}(0, qI)$. In the
    /// perfect-model twin it takes the flow map alone, and no random number is drawn.
    fn advance_truth(&mut self, truth: &State) -> Result<State, FilterError> {
        let truth_model = self.scenario.truth;
        if truth_model.model_error > 0.0 {
            self.simulator.advance(&truth_model, truth, &())
        } else {
            Ok(truth_model.flow(truth))
        }
    }

    /// Simulates one run and assimilates it with every filter.
    fn run(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let Scenario {
            name,
            truth: truth_model,
            filter: filter_model,
            ..
        } = self.scenario;
        let index = usize::try_from(run)?;
        // Each run starts from its own state on the attractor.
        let mut truth = self
            .climatology
            .starts
            .get(index)
            .copied()
            .ok_or("fewer initial truths than runs")?;
        // The prior mean: the truth plus N(0, I), and the filters are told so (P₀ = I).
        let mean = truth + State::from_fn(|_, _| self.simulator.standard_normal());
        let mut filters = Filters::new(mean)?;
        let file = format!("{}-run-{run}.csv", name.replace(' ', "-"));
        let mut csv = Csv::create("lorenz96", &file, &COLUMNS)?;
        let (steps, burn_in) = self.steps;
        for step in 0..steps {
            // 1. The truth moves, and the sensor reads it.
            truth = self.advance_truth(&truth)?;
            let measurement = self.simulator.measure(&self.sensor, &truth)?;
            // 2. Every filter forecasts over the interval and takes the measurement. The first
            //    cycles are burn-in: the filters run, but are not scored.
            let scored_step = step.checked_sub(burn_in).map(usize::try_from).transpose()?;
            filters.cycle(
                &filter_model,
                self.sensor,
                (&truth, &measurement),
                scored_step,
                &mut self.metrics,
            )?;
            // 3. Record the cycle.
            let time = f64::from(step.saturating_add(1)) * truth_model.observation_interval();
            let row = Row::new(time, &truth, &filters);
            csv.row(&row.values())?;
            if run == 0 {
                self.run_zero.push(row.snapshot());
            }
        }
        csv.finish()?;
        Ok(())
    }

    /// Prints the harness table rows, then the Lorenz-96 skill table.
    fn print(&self) {
        println!("{}", self.scenario.name);
        println!("{}", Summary::HEADER);
        for (name, metrics) in FILTER_NAMES.iter().zip(&self.metrics) {
            println!("{}", metrics.harness.summary(name));
        }
        println!("{SKILL_HEADER}");
        for (name, metrics) in FILTER_NAMES.iter().zip(&self.metrics) {
            print_skill(name, &metrics.skill, metrics.harness.summary(name).runtime_per_step);
        }
        println!();
    }
}

/// The header of the skill table.
const SKILL_HEADER: &str = "filter          RMSE  unobserved RMSE  spread  spread/skill   µs/cycle";

/// Prints one row of the skill table.
fn print_skill(name: &str, skill: &Skill, runtime: Option<Duration>) {
    let micros = runtime.map_or_else(
        || "-".to_owned(),
        |duration| format!("{:.1}", duration.as_secs_f64() * 1e6),
    );
    println!(
        "{name:<13} {:6.3}  {:15.3}  {:6.3}  {:12.2}  {micros:>9}",
        skill.rmse(),
        skill.unobserved_rmse(),
        skill.spread(),
        skill.spread_skill_ratio(),
    );
}

/// The CSV columns, one row per cycle.
const COLUMNS: [&str; 10] = [
    "time",
    "true_x2",
    "ekf_x2",
    "ekf_x2_deviation",
    "ekf_tlm_x2",
    "ukf_x2",
    "ukf_x2_deviation",
    "ekf_rmse",
    "ekf_tlm_rmse",
    "ukf_rmse",
];

// --8<-- [start:setup]
/// Builds the sensor, and draws one initial truth per run from a long free run of the model.
///
/// `EveryOther` is a struct with hand-written trait impls, in `estimate_examples::lorenz96`. The
/// process models are the constants in `SCENARIOS`.
fn setup(options: &Options) -> Result<(Sensor, Climatology<DIMENSION>), FilterError> {
    let sensor = EveryOther {
        deviation: OBSERVATION_DEVIATION,
    };
    let mut simulator = Simulator::new(options.seed);
    let climatology = Climatology::new(&Lorenz96::standard(0.0), options.runs, &mut simulator)?;
    Ok((sensor, climatology))
}
// --8<-- [end:setup]

fn main() -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::from_env(Options {
        seed: 35,
        runs: 20,
        steps: 1100,
        figure: false,
    })?;
    let options = arguments.options;
    let burn_in = options.steps / BURN_IN_DIVISOR;
    let (sensor, climatology) = setup(&options)?;
    println!(
        "Lorenz-96, n = {DIMENSION}, {OBSERVED} of them observed with σ_o = {OBSERVATION_DEVIATION}; {} runs of {} cycles, \
         the first {burn_in} not scored; climatological spread {:.2}",
        options.runs,
        options.steps,
        climatology.covariance.diagonal().mean().sqrt(),
    );
    println!();
    let mut experiments = Vec::new();
    for scenario in SCENARIOS {
        let mut experiment = Experiment::new(scenario, sensor, &climatology, &options);
        for run in 0..options.runs {
            experiment.run(run)?;
        }
        experiment.print();
        experiments.push(experiment);
    }
    let scaling = if arguments.scaling {
        // Box<dyn Error> cannot cross threads, so the message does.
        let seed = options.seed;
        let sweep = std::thread::Builder::new()
            .stack_size(SCALING_STACK_BYTES)
            .spawn(move || scaling(seed).map_err(|error| error.to_string()))?;
        Some(sweep.join().map_err(|_| "the cost sweep panicked")??)
    } else {
        None
    };
    if options.figure {
        for path in figures(&experiments, scaling.as_deref(), burn_in)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiments)
}

/// The time per cycle of one filter at one dimension, in microseconds.
fn time_per_cycle<P, F, const N: usize, const M: usize>(
    filter: &mut F,
    process: &P,
    sensor: EveryOther<M>,
    truth_model: &Lorenz96,
    truth: &SVector<f64, N>,
    simulator: &mut Simulator,
) -> Result<f64, Box<dyn Error>>
where
    P: ProcessModel<SVector<f64, N>, Input = ()>,
    F: Filter<State = SVector<f64, N>> + Predict<P> + Update<EveryOther<M>>,
{
    let mut truth = *truth;
    let mut elapsed = Duration::ZERO;
    for cycle in 0..SCALING_WARM_UP.saturating_add(SCALING_CYCLES) {
        truth = truth_model.flow(&truth);
        let measurement = simulator.measure(&sensor, &truth)?;
        let start = Instant::now();
        filter.predict(process, &())?;
        filter.update(&sensor, &measurement)?;
        if cycle >= SCALING_WARM_UP {
            elapsed = elapsed.saturating_add(start.elapsed());
        }
    }
    Ok(elapsed.as_secs_f64() * 1e6 / f64::from(SCALING_CYCLES))
}

/// The cost sweep: microseconds per cycle of each filter for $n = 20, 40, 80, 160$, in the
/// perfect-model twin.
fn scaling(seed: u64) -> Result<Vec<ScalingRow>, Box<dyn Error>> {
    println!("time per cycle (µs) as n grows, perfect model, {SCALING_CYCLES} cycles each");
    println!("    n    EKF (FD)   EKF (TLM)         UKF");
    // The dimension is a type parameter, so each row is its own instantiation.
    let rows = vec![
        scaling_row::<20, 10>(seed)?,
        scaling_row::<40, 20>(seed)?,
        scaling_row::<80, 40>(seed)?,
        scaling_row::<160, 80>(seed)?,
    ];
    println!();
    Ok(rows)
}

/// One row of the cost sweep: every filter timed at the state dimension `N`.
fn scaling_row<const N: usize, const M: usize>(seed: u64) -> Result<ScalingRow, Box<dyn Error>> {
    let [twin, _] = SCENARIOS;
    let sensor = EveryOther::<M> {
        deviation: OBSERVATION_DEVIATION,
    };
    let mut simulator = Simulator::new(seed);
    let climatology = Climatology::<N>::new(&twin.truth, 1, &mut simulator)?;
    let truth = climatology.starts.first().copied().ok_or("no initial truth")?;
    // Timing only: the filters start at the truth, and nothing is scored.
    let mut filters = Filters::new(truth)?;
    let times = [
        time_per_cycle(
            &mut filters.ekf,
            &twin.filter,
            sensor,
            &twin.truth,
            &truth,
            &mut simulator,
        )?,
        time_per_cycle(
            &mut filters.ekf_tangent_linear,
            &TangentLinear(twin.filter),
            sensor,
            &twin.truth,
            &truth,
            &mut simulator,
        )?,
        time_per_cycle(
            &mut filters.ukf,
            &twin.filter,
            sensor,
            &twin.truth,
            &truth,
            &mut simulator,
        )?,
    ];
    let [fd, tlm, unscented] = times;
    println!("{N:5} {fd:11.1} {tlm:11.1} {unscented:11.1}");
    Ok((N, times))
}

/// The figures: run 0's unobserved variable in the twin experiment, the RMSE over time, and, with
/// `--scaling`, the cost against $n$.
fn figures(
    experiments: &[Experiment],
    scaling: Option<&[ScalingRow]>,
    burn_in: u32,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let mut paths = Vec::new();
    let Some(twin) = experiments.first() else {
        return Ok(paths);
    };
    // Ten time units of run 0, after burn-in.
    let window: Vec<&Snapshot> = twin.run_zero.iter().skip(usize::try_from(burn_in)?).take(200).collect();
    paths.push(
        Figure::new("time", "x₂ (unobserved)")
            .band(
                "EKF ±2σ",
                Color::Blue,
                window.iter().map(|snapshot| {
                    let (value, deviation) = snapshot.ekf;
                    (snapshot.time, value - 2.0 * deviation, value + 2.0 * deviation)
                }),
            )
            .line(
                "truth",
                Color::Black,
                window.iter().map(|snapshot| (snapshot.time, snapshot.truth)),
            )
            .line(
                "EKF (FD)",
                Color::Blue,
                window.iter().map(|snapshot| (snapshot.time, snapshot.ekf.0)),
            )
            .line(
                "UKF",
                Color::Orange,
                window.iter().map(|snapshot| (snapshot.time, snapshot.ukf)),
            )
            .save("lorenz96_unobserved")?,
    );
    let interval = twin.scenario.truth.observation_interval();
    let rmse_series = |metrics: &Metrics| -> Vec<(f64, f64)> {
        metrics
            .squared_error_per_step
            .iter()
            .zip(0_u32..)
            .map(|(sum, step)| {
                let time = f64::from(step.saturating_add(burn_in).saturating_add(1)) * interval;
                (time, (sum / metrics.runs).sqrt())
            })
            .collect()
    };
    let [ekf, tangent_linear, ukf] = &twin.metrics;
    let ekf_rmse = rmse_series(ekf);
    let span = ekf_rmse
        .first()
        .zip(ekf_rmse.last())
        .map_or((0.0, 0.0), |(&(first, _), &(last, _))| (first, last));
    paths.push(
        Figure::new("time", "RMSE, averaged over runs")
            .line(
                "σ_o",
                Color::Red,
                [(span.0, OBSERVATION_DEVIATION), (span.1, OBSERVATION_DEVIATION)],
            )
            .line("UKF", Color::Orange, rmse_series(ukf))
            .line("EKF (TLM)", Color::Green, rmse_series(tangent_linear))
            .line("EKF (FD)", Color::Blue, ekf_rmse)
            .save("lorenz96_rmse")?,
    );
    if let Some(rows) = scaling {
        let series = |filter: usize| -> Vec<(f64, f64)> {
            rows.iter()
                .filter_map(|(dimension, times)| {
                    let dimension = f64::from(u32::try_from(*dimension).ok()?);
                    Some((dimension, times.get(filter)?.log10()))
                })
                .collect()
        };
        paths.push(
            Figure::new("state dimension n", "log₁₀ µs per cycle")
                .line("EKF (FD)", Color::Blue, series(0))
                .line("EKF (TLM)", Color::Green, series(1))
                .line("UKF", Color::Orange, series(2))
                .save("lorenz96_scaling")?,
        );
    }
    Ok(paths)
}

/// Fails if a filter does not work or the two EKFs disagree; with model error, also if a filter is
/// inconsistent.
///
/// Every filter's time-averaged RMSE must be well below $\sigma_o$ (half of it in the perfect-model
/// twin, 0.8 of it with model error, whose noise sets a floor), and the two EKFs, which
/// differ only in how $F$ is computed, must agree to 1%. With model error the filters assume the
/// true $Q$, so each filter's NIS must lie inside its 95% bounds on most steps, and its mean NEES
/// over every run and step inside the single-step bounds. The error is correlated over many
/// cycles, so the per-step NEES is not checked step by step (as in the navigation example). In
/// the perfect-model twin the filters' $Q$ is inflation, not the truth's, so it is not checked
/// for consistency.
fn check(experiments: &[Experiment]) -> Result<(), Box<dyn Error>> {
    for experiment in experiments {
        let scenario = experiment.scenario.name;
        for (name, metrics) in FILTER_NAMES.iter().zip(&experiment.metrics) {
            let rmse = metrics.skill.rmse();
            // A NaN RMSE (nothing was scored) fails too.
            let limit = experiment.scenario.maximum_rmse;
            if rmse.is_nan() || rmse >= limit * OBSERVATION_DEVIATION {
                return Err(format!("{scenario}: {name} RMSE {rmse:.3} is not below {limit} σ_o").into());
            }
        }
        let [ekf, tangent_linear, _] = &experiment.metrics;
        let (finite_differences, analytic) = (ekf.skill.rmse(), tangent_linear.skill.rmse());
        let disagreement = (finite_differences - analytic).abs();
        if disagreement.is_nan() || disagreement > EKF_AGREEMENT * finite_differences {
            return Err(format!(
                "{scenario}: the EKF's RMSE is {finite_differences:.4} with finite differences and {analytic:.4} with \
                 the tangent-linear model"
            )
            .into());
        }
    }
    let Some(model_error) = experiments.get(1) else {
        return Ok(());
    };
    for (name, metrics) in FILTER_NAMES.iter().zip(&model_error.metrics) {
        let summary = metrics.harness.summary(name);
        let (lower, upper) = summary.nees.bounds;
        if !(lower..=upper).contains(&summary.nees.mean) {
            return Err(format!(
                "model error: {name} mean NEES {:.2} outside [{lower:.2}, {upper:.2}]",
                summary.nees.mean
            )
            .into());
        }
        if summary.nis.fraction_inside.is_nan() || summary.nis.fraction_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "model error: {name} NIS inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * summary.nis.fraction_inside,
                100.0 * MINIMUM_FRACTION_INSIDE
            )
            .into());
        }
    }
    Ok(())
}
