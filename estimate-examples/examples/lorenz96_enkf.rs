//! Lorenz-96 with an ensemble Kalman filter of $N = 20$ members, fewer than the $n = 40$ variables.
//!
//! The perfect-model twin experiment of the `lorenz96` example (every other variable observed with
//! $\sigma_o = 1$ every $\Delta t = 0.05$, `Dyn` dimensions), assimilated by the EnKF from
//! `estimate::ensemble` with multiplicative inflation $\lambda$ after every forecast. The same
//! data go to the EnKF without inflation, which diverges, and to the EKF and UKF baselines of the
//! `lorenz96` example. See `docs/examples/lorenz96.md`.
//!
//! # The models
//!
//! The models are defined in `estimate-examples/src/lorenz96.rs`. An ensemble filter asks the
//! process model for a random draw of each member's next state, not for a mean and a covariance,
//! so the process is wrapped in a model that samples:
//!
//! | Model | What it is | Traits it implements | Used by |
//! |---|---|---|---|
//! | `Sampled` | a draw $\Phi_{\Delta t}(x) + \sqrt{q}\, \xi$ | `ProcessModel` (no input), `SampleProcess` (`sample`) | EnKF: `predict` |
//! | `Lorenz96` | $f = \Phi_{\Delta t}$ and $Q = qI$ | `ProcessModel`, `GaussianProcess`, `LinearizeProcess` (empty) | UKF: `predict` |
//! | `TangentLinear` | the same, with an analytic $F$ | `ProcessModel`, `GaussianProcess`, `LinearizeProcess` | EKF: `predict` |
//! | `EveryOther` | $z = H x + v$, every other variable | `MeasurementModel`, `GaussianMeasurement`, `LinearizeMeasurement` | every filter: `update` |
//!
//! # Dynamic dimensions
//!
//! Like `lorenz96`, this example sizes its state at run time (`--dimension N`), so the state is a
//! `DVector<f64>` and every matrix a `DMatrix<f64>`. They are heap-allocated and need the
//! library's `alloc` feature, which the default `std` feature turns on. Every example outside the
//! Lorenz-96 pair uses fixed dimensions (`Vector4<f64>`, `Const<N>`), which live on the stack and
//! work without an allocator. With `Dyn` sizes a wrongly sized vector or matrix is a
//! `FilterError::DimensionMismatch` at run time, not a compile error.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | the process every filter assumes, in its two forms, and the sensor |
//! | `simulate` | the truths and measurements of every run, drawn once and shared by every filter |
//! | `draw_members`, `ensemble` | an EnKF from draws of the prior |
//! | `Filters` | the filters of one run; `Filters::cycle` is one predict and update of each |
//! | `assimilate_ensemble`, `assimilate_gaussian` | the predict/update pair on one filter, timed and scored |
//! | `Metrics` | one filter's scores |
//! | `assimilate` | every run through every filter |
//! | `sweep`, `ensemble_rmse` | the $N \times \lambda$ grid |
//! | `scaling`, `time_per_cycle` | the cost sweep over $n$ |
//! | `main` | simulates, assimilates, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example lorenz96_enkf`. It prints the
//! harness summary and the skill table (RMSE over all and over the unobserved variables, spread
//! and spread-skill ratio, time per cycle) for each filter. `--sweep` adds the time-averaged RMSE
//! for a grid of ensemble sizes $N$ and inflations $\lambda$, and `--scaling` the time per cycle
//! of every filter for $n = 20, 40, 80, 160$. It writes one CSV per run under
//! `target/examples/lorenz96_enkf/`, and `--figure` redraws
//! `docs/examples/figures/lorenz96_enkf_*.svg`. It exits with an error if the inflated EnKF's RMSE
//! is not well below $\sigma_o$, if its NIS leaves its bounds on too many steps, or if the EnKF
//! without inflation does not diverge.

use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::ensemble::{Analysis, EnsembleKalmanFilter, EnsembleVec};
use estimate::filter::{Estimate, Filter, Predict, Update};
use estimate::gaussian::{Ekf, Gaussian, GaussianReport, Ukf};
use estimate::model::ProcessModel;
use estimate_examples::figure::{Color, Figure};
use estimate_examples::lorenz96::{Climatology, EveryOther, Lorenz96, Sampled, Skill, TangentLinear};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{DMatrix, DVector, Dyn};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// The state dimension $n$ unless `--dimension` says otherwise.
const DEFAULT_DIMENSION: usize = 40;
/// The observation noise $\sigma_o$.
const OBSERVATION_DEVIATION: f64 = 1.0;
/// The ensembles of the default run, $(N, \lambda)$: $N = 20$ tuned and without inflation, and
/// $N = 25$, the smallest ensemble that tracks reliably with every other variable observed.
const ENSEMBLES: [(usize, f64); 3] = [(20, 1.1), (20, 1.0), (25, 1.05)];
/// The ensemble size and inflation of the cost sweep.
const SCALING_ENSEMBLE: (usize, f64) = (20, 1.1);
/// The additive inflation the Gaussian baselines carry as $Q = q I$, as in the `lorenz96` example.
const BASELINE_INFLATION: f64 = 0.01;
/// The first $K / 10$ cycles of each run are burn-in, not scored.
const BURN_IN_DIVISOR: u32 = 10;
/// The fraction of steps whose NIS must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// Runs at least this long get the strict checks. Without inflation the error keeps growing for
/// about 200 cycles, and the averages over a few short runs are noisy, so shorter runs (CI's
/// 100) get only the loose checks.
const LONG_RUN: u32 = 1000;
/// On a long run the $N = 25$ EnKF's RMSE must be below this fraction of $\sigma_o$.
const MAXIMUM_RMSE_FRACTION: f64 = 0.6;
/// On a long run, without inflation the $N = 20$ EnKF's RMSE must exceed the inflated one's by
/// this factor.
const DIVERGENCE_FACTOR: f64 = 2.0;
/// The ensemble sizes of the sweep.
const SWEEP_MEMBERS: [usize; 5] = [15, 20, 25, 30, 40];
/// The inflations of the sweep.
const SWEEP_INFLATIONS: [f64; 6] = [1.0, 1.02, 1.05, 1.08, 1.1, 1.15];
/// The dimensions of the cost sweep.
const SCALING_DIMENSIONS: [usize; 4] = [20, 40, 80, 160];
/// Cycles timed per filter and dimension in the cost sweep, after `SCALING_WARM_UP`.
const SCALING_CYCLES: u32 = 50;
/// Cycles run before timing starts in the cost sweep.
const SCALING_WARM_UP: u32 = 10;

/// The EnKF here: members in a `Vec`, a seeded generator.
type Enkf = EnsembleKalmanFilter<DVector<f64>, EnsembleVec<DVector<f64>>, StdRng>;
/// The belief the Gaussian baselines hold.
type Belief = Gaussian<DVector<f64>, Dense<f64, Dyn>>;
/// The measurement model.
type Sensor = EveryOther;

/// The Gaussian baselines, printed after the ensembles.
const BASELINE_NAMES: [&str; 2] = ["EKF (TLM)", "UKF"];
/// One row of the cost sweep: the dimension $n$ and each filter's microseconds per cycle.
type ScalingRow = (usize, [f64; 5]);
/// One row of the $N \times \lambda$ sweep: $N$ and the RMSE for each inflation.
type SweepRow = (usize, Vec<f64>);

/// The command line: the harness options and this example's own flags.
#[derive(Clone, Copy, Debug)]
struct Arguments {
    /// `--seed`, `--runs`, `--steps` and `--figure`.
    options: Options,
    /// `--dimension N`: the state dimension $n$.
    dimension: usize,
    /// `--sweep`: also run the $N \times \lambda$ grid.
    sweep: bool,
    /// `--scaling`: also time a cycle for each of `SCALING_DIMENSIONS`.
    scaling: bool,
}

impl Arguments {
    /// Splits this example's flags from the harness's, then parses the harness's.
    fn from_env(defaults: Options) -> Result<Self, Box<dyn Error>> {
        let mut harness = Vec::new();
        let (mut dimension, mut sweep, mut scaling) = (DEFAULT_DIMENSION, false, false);
        let mut arguments = std::env::args().skip(1);
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--sweep" => sweep = true,
                "--scaling" => scaling = true,
                "--dimension" => {
                    let value = arguments.next().ok_or("--dimension needs a value")?;
                    dimension = value
                        .parse()
                        .map_err(|_| format!("--dimension {value}: not a number"))?;
                }
                _ => harness.push(argument),
            }
        }
        if dimension < 4 {
            return Err("--dimension must be at least 4, the width of the Lorenz-96 stencil".into());
        }
        let mut options = Options::parse_from(harness, defaults)?;
        if let Ok(seed) = std::env::var("ESTIMATE_SEED") {
            options.seed = seed.parse().map_err(|_| format!("ESTIMATE_SEED={seed} is not a u64"))?;
        }
        Ok(Self {
            options,
            dimension,
            sweep,
            scaling,
        })
    }
}

/// What every filter is told about the system.
#[derive(Clone, Copy, Debug)]
struct Models {
    /// The process as the EnKF needs it, a `SampleProcess`: one draw of the next state.
    ensemble_process: Sampled,
    /// The same process as the EKF and UKF need it, a `GaussianProcess`: $f$ and $Q$.
    baseline_process: Lorenz96,
    /// Every other variable, with noise $\sigma_o$: a `GaussianMeasurement` for every filter.
    sensor: Sensor,
}

/// Builds the models.
const fn models() -> Models {
    // --8<-- [start:models]
    // Every filter assumes the same process: the flow map plus N(0, qI). The EnKF samples it;
    // the EKF and UKF use Q = qI. In the perfect-model twin q is pure (additive) inflation.
    let ensemble_process = Sampled(Lorenz96::standard(BASELINE_INFLATION));
    let baseline_process = Lorenz96::standard(BASELINE_INFLATION);
    // --8<-- [end:models]
    Models {
        ensemble_process,
        baseline_process,
        sensor: EveryOther {
            deviation: OBSERVATION_DEVIATION,
        },
    }
}

/// One simulated run: the true states and the measurements, one per cycle.
#[derive(Clone, Debug)]
struct Run {
    /// The prior mean: $x_0$ plus $\mathcal{N}(0, I)$.
    prior_mean: DVector<f64>,
    /// $x_k$ and $z_k$ for $k = 1, \dots, K$.
    cycles: Vec<(DVector<f64>, DVector<f64>)>,
}

/// Simulates `runs` runs of the perfect-model twin experiment.
fn simulate(
    climatology: &Climatology,
    sensor: Sensor,
    runs: u32,
    steps: u32,
    simulator: &mut Simulator,
) -> Result<Vec<Run>, Box<dyn Error>> {
    let truth_model = Lorenz96::standard(0.0);
    let mut simulated = Vec::new();
    for start in climatology.starts.iter().take(usize::try_from(runs)?) {
        let prior_mean = start + DVector::from_fn(start.len(), |_, _| simulator.standard_normal());
        let mut truth = start.clone();
        let mut cycles = Vec::new();
        for _ in 0..steps {
            truth = truth_model.flow(&truth);
            let measurement = simulator.measure(&sensor, &truth)?;
            cycles.push((truth.clone(), measurement));
        }
        simulated.push(Run { prior_mean, cycles });
    }
    Ok(simulated)
}

// --8<-- [start:ensemble]
/// $N$ members drawn from the prior $\mathcal{N}(\hat x_0, P_0)$.
fn draw_members(
    prior_mean: &DVector<f64>,
    prior_covariance: &DMatrix<f64>,
    count: usize,
    simulator: &mut Simulator,
) -> Result<EnsembleVec<DVector<f64>>, FilterError> {
    (0..count)
        .map(|_| Ok(prior_mean + simulator.tangent_noise(prior_mean, prior_covariance)?))
        .collect()
}

/// An EnKF over the given members, with inflation $\lambda$.
///
/// The analysis is the deterministic ensemble adjustment Kalman filter (EAKF), which has less
/// sampling noise than perturbed observations at small $N$.
fn ensemble(members: EnsembleVec<DVector<f64>>, inflation: f64, seed: u64) -> Result<Enkf, FilterError> {
    EnsembleKalmanFilter::new(members, StdRng::seed_from_u64(seed))?
        .with_analysis(Analysis::Adjustment)
        .with_inflation(inflation)
}
// --8<-- [end:ensemble]

/// The trace of the members' sample covariance, $\frac{1}{N-1} \sum_i \lVert x^i - \bar x \rVert^2$,
/// without forming the $n \times n$ matrix.
fn ensemble_trace(members: &[DVector<f64>], mean: &DVector<f64>) -> f64 {
    let count = f64::from(u32::try_from(members.len()).unwrap_or(u32::MAX));
    members.iter().map(|member| (member - mean).norm_squared()).sum::<f64>() / (count - 1.0)
}

/// Accumulators for one filter.
#[derive(Debug)]
struct Metrics {
    /// NEES (Gaussian baselines only), NIS and runtime, from the shared harness.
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

    /// Records the error, the covariance trace and the innovation.
    fn record(&mut self, step: usize, error: &DVector<f64>, covariance_trace: f64, report: &GaussianReport<f64, Dyn>) {
        self.harness.record_innovation(step, report);
        self.skill.record(error, covariance_trace);
        if let Some(slot) = self.squared_error_per_step.get_mut(step) {
            *slot += error.norm_squared() / f64::from(u32::try_from(error.len()).unwrap_or(u32::MAX));
        }
    }

    /// The harness row, with the RMSE column filled in from the skill: the harness's RMSE is
    /// over the whole state vector, $\sqrt{n}$ times the per-variable RMSE.
    fn summary(&self, name: &str, dimension: usize) -> Summary {
        let mut summary = self.harness.summary(name);
        if summary.rmse.is_nan() {
            summary.rmse = self.skill.rmse() * f64::from(u32::try_from(dimension).unwrap_or(u32::MAX)).sqrt();
        }
        summary
    }
}

/// Runs one cycle of an EnKF, timed into its metrics, and records it once burn-in is over.
fn assimilate_ensemble(
    filter: &mut Enkf,
    process: &Sampled,
    sensor: Sensor,
    (truth, measurement): &(DVector<f64>, DVector<f64>),
    scored_step: Option<usize>,
    metrics: &mut Metrics,
) -> Result<(), FilterError> {
    // --8<-- [start:cycle]
    // Forecast: `predict` calls `Sampled::sample` on every member, then inflates the spread.
    // Analysis: `update` calls `EveryOther::observe` on every member and `measurement_noise` at
    // the ensemble mean, and moves the members toward the measurement.
    let report = metrics.harness.time(|| {
        filter.predict(process, &())?;
        filter.update(&sensor, measurement)
    })?;
    // --8<-- [end:cycle]
    if let Some(step) = scored_step {
        let mean = filter.estimate()?;
        metrics.record(step, &(truth - &mean), ensemble_trace(filter.members(), &mean), &report);
    }
    Ok(())
}

/// Runs one cycle of a Gaussian baseline, timed into its metrics, and records it once burn-in is
/// over, NEES included.
fn assimilate_gaussian<P, F>(
    filter: &mut F,
    process: &P,
    sensor: Sensor,
    (truth, measurement): &(DVector<f64>, DVector<f64>),
    scored_step: Option<usize>,
    metrics: &mut Metrics,
) -> Result<(), FilterError>
where
    P: ProcessModel<DVector<f64>, Input = ()>,
    F: Filter<State = DVector<f64>, Belief = Belief> + Predict<P> + Update<Sensor, Report = GaussianReport<f64, Dyn>>,
{
    let report = metrics.harness.time(|| {
        filter.predict(process, &())?;
        filter.update(&sensor, measurement)
    })?;
    if let Some(step) = scored_step {
        let belief = filter.belief();
        let covariance = belief.covariance().dense();
        metrics
            .harness
            .record_estimate(step, belief.mean(), &covariance, truth)?;
        metrics.record(step, &(truth - belief.mean()), covariance.trace(), &report);
    }
    Ok(())
}

/// The time-averaged RMSE of the EAKF with `members` members and inflation $\lambda$, over every
/// run, scored after burn-in. A run that fails (a non-finite member) counts as diverged: NaN.
fn ensemble_rmse(
    runs: &[Run],
    prior_covariance: &DMatrix<f64>,
    sensor: Sensor,
    members: usize,
    inflation: f64,
    burn_in: u32,
    seed: u64,
) -> Result<f64, Box<dyn Error>> {
    let process = models().ensemble_process;
    let mut skill = Skill::default();
    let mut simulator = Simulator::new(seed);
    for (run, simulated) in (0_u64..).zip(runs) {
        let initial = draw_members(&simulated.prior_mean, prior_covariance, members, &mut simulator)?;
        let mut filter = ensemble(initial, inflation, seed.wrapping_add(run))?;
        for (step, (truth, measurement)) in (0_u32..).zip(&simulated.cycles) {
            filter.predict(&process, &())?;
            // A collapsed or blown-up ensemble makes the update fail; the sweep reports it as "-".
            if filter.update(&sensor, measurement).is_err() {
                return Ok(f64::NAN);
            }
            if step >= burn_in {
                let mean = filter.estimate()?;
                skill.record(&(truth - &mean), ensemble_trace(filter.members(), &mean));
            }
        }
    }
    Ok(skill.rmse())
}

/// The filters of one run: the ensembles of `ENSEMBLES`, then the two Gaussian baselines.
struct Filters {
    /// One EnKF per entry of `ENSEMBLES`.
    ensembles: Vec<Enkf>,
    /// The EKF, run with the tangent-linear Jacobian.
    ekf: Ekf<DVector<f64>>,
    /// The UKF.
    ukf: Ukf<DVector<f64>>,
}

impl Filters {
    /// Starts every filter from the same prior $\mathcal{N}(\hat x_0, P_0)$.
    fn new(
        prior_mean: &DVector<f64>,
        prior_covariance: &DMatrix<f64>,
        seed: u64,
        simulator: &mut Simulator,
    ) -> Result<Self, FilterError> {
        let largest_ensemble = ENSEMBLES.iter().map(|&(members, _)| members).max().unwrap_or(0);
        // --8<-- [start:filters]
        // The ensembles share their first members: each takes the first N of one draw.
        let draw = draw_members(prior_mean, prior_covariance, largest_ensemble, simulator)?;
        let ensembles = ENSEMBLES
            .iter()
            .map(|&(members, inflation)| ensemble(draw.iter().take(members).cloned().collect(), inflation, seed))
            .collect::<Result<Vec<_>, _>>()?;
        // The Gaussian baselines hold the prior as a mean and an n × n covariance.
        let prior = Dense::new(prior_covariance.clone())?;
        let ekf = Ekf::new(prior_mean.clone(), prior.clone())?;
        let ukf = Ukf::new(prior_mean.clone(), prior)?;
        // --8<-- [end:filters]
        Ok(Self { ensembles, ekf, ukf })
    }

    /// One assimilation cycle of every filter on the same measurement.
    ///
    /// `metrics` holds one set of scores per filter: the ensembles', then the EKF's and the UKF's.
    fn cycle(
        &mut self,
        models: &Models,
        cycle: &(DVector<f64>, DVector<f64>),
        scored_step: Option<usize>,
        metrics: &mut [Metrics],
    ) -> Result<(), Box<dyn Error>> {
        let (ensemble_metrics, baseline_metrics) = metrics.split_at_mut(ENSEMBLES.len());
        let [ekf_metrics, ukf_metrics] = baseline_metrics else {
            return Err("one set of metrics per baseline".into());
        };
        let Models {
            ensemble_process,
            baseline_process,
            sensor,
        } = *models;
        for (filter, filter_metrics) in self.ensembles.iter_mut().zip(ensemble_metrics.iter_mut()) {
            assimilate_ensemble(filter, &ensemble_process, sensor, cycle, scored_step, filter_metrics)?;
        }
        assimilate_gaussian(
            &mut self.ekf,
            &TangentLinear(baseline_process),
            sensor,
            cycle,
            scored_step,
            ekf_metrics,
        )?;
        assimilate_gaussian(
            &mut self.ukf,
            &baseline_process,
            sensor,
            cycle,
            scored_step,
            ukf_metrics,
        )?;
        Ok(())
    }

    /// The CSV row of one cycle: the time, then every filter's per-variable RMSE.
    fn row(&self, time: f64, truth: &DVector<f64>) -> Result<Vec<f64>, Box<dyn Error>> {
        let count = f64::from(u32::try_from(truth.len())?);
        let rmse = |estimate: &DVector<f64>| ((truth - estimate).norm_squared() / count).sqrt();
        let mut row = vec![time];
        for filter in &self.ensembles {
            // An ensemble's estimate is the mean of its members.
            row.push(rmse(&filter.estimate()?));
        }
        row.push(rmse(self.ekf.belief().mean()));
        row.push(rmse(self.ukf.belief().mean()));
        Ok(row)
    }
}

/// Assimilates every run with every filter: the ensembles of `ENSEMBLES`, then the baselines.
///
/// Returns one set of metrics per filter, in `names` order.
fn assimilate(
    runs: &[Run],
    names: &[String],
    models: &Models,
    prior_covariance: &DMatrix<f64>,
    seed_and_burn_in: (u64, u32),
    simulator: &mut Simulator,
) -> Result<Vec<Metrics>, Box<dyn Error>> {
    let (seed, burn_in) = seed_and_burn_in;
    let run_count = u32::try_from(runs.len())?;
    let steps = runs.first().map_or(0, |run| run.cycles.len());
    let scored = u32::try_from(steps)?.saturating_sub(burn_in);
    let mut metrics: Vec<Metrics> = names.iter().map(|_| Metrics::new(run_count, scored)).collect();
    let mut header = vec!["time".to_owned()];
    header.extend(names.iter().map(|name| format!("{name} rmse")));
    let header: Vec<&str> = header.iter().map(String::as_str).collect();
    let interval = Lorenz96::standard(0.0).observation_interval();
    for (run, simulated) in (0_u32..).zip(runs) {
        // Each run's ensembles get their own generator seed.
        let seed = seed.wrapping_mul(1000).wrapping_add(u64::from(run));
        let mut filters = Filters::new(&simulated.prior_mean, prior_covariance, seed, simulator)?;
        let mut csv = Csv::create("lorenz96_enkf", &format!("run-{run}.csv"), &header)?;
        for (step, cycle) in (0_u32..).zip(&simulated.cycles) {
            // The first cycles are burn-in: the filters run, but are not scored.
            let scored_step = step.checked_sub(burn_in).map(usize::try_from).transpose()?;
            filters.cycle(models, cycle, scored_step, &mut metrics)?;
            let (truth, _) = cycle;
            csv.row(&filters.row(f64::from(step.saturating_add(1)) * interval, truth)?)?;
        }
        csv.finish()?;
    }
    Ok(metrics)
}

/// Prints the harness table, then the Lorenz-96 skill table, one row per filter.
fn print_tables(names: &[String], metrics: &[Metrics], dimension: usize) {
    println!("{}", Summary::HEADER);
    for (name, filter_metrics) in names.iter().zip(metrics) {
        println!("{}", filter_metrics.summary(name, dimension));
    }
    println!("{SKILL_HEADER}");
    for (name, filter_metrics) in names.iter().zip(metrics) {
        print_skill(
            name,
            &filter_metrics.skill,
            filter_metrics.harness.summary(name).runtime_per_step,
        );
    }
    println!();
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::from_env(Options {
        seed: 38,
        runs: 20,
        steps: 1100,
        figure: false,
    })?;
    let Arguments { options, dimension, .. } = arguments;
    let burn_in = options.steps / BURN_IN_DIVISOR;
    let models = models();
    let sensor = models.sensor;
    // The truths and measurements are simulated once, so every filter sees the same data.
    let mut simulator = Simulator::new(options.seed);
    let climatology = Climatology::new(&Lorenz96::standard(0.0), dimension, options.runs, &mut simulator)?;
    let runs = simulate(&climatology, sensor, options.runs, options.steps, &mut simulator)?;
    // P₀ = I: the prior mean is the truth plus N(0, I), and the filters are told so. The matrix
    // is sized at run time, from `--dimension`.
    let prior_covariance = DMatrix::identity(dimension, dimension);
    println!(
        "Lorenz-96, perfect model, n = {dimension}, {} observed with σ_o = {OBSERVATION_DEVIATION}; {} runs of {} \
         cycles, the first {burn_in} not scored; climatological spread {:.2}",
        dimension.div_ceil(2),
        options.runs,
        options.steps,
        climatology.covariance.diagonal().mean().sqrt(),
    );
    println!();

    let names: Vec<String> = ENSEMBLES
        .iter()
        .map(|&(members, inflation)| format!("EnKF {members} λ={inflation}"))
        .chain(BASELINE_NAMES.iter().map(|&name| name.to_owned()))
        .collect();
    let metrics = assimilate(
        &runs,
        &names,
        &models,
        &prior_covariance,
        (options.seed, burn_in),
        &mut simulator,
    )?;
    print_tables(&names, &metrics, dimension);

    let sweep = if arguments.sweep {
        Some(sweep(&runs, &prior_covariance, sensor, burn_in, options.seed)?)
    } else {
        None
    };
    let scaling = if arguments.scaling {
        Some(scaling(options.seed)?)
    } else {
        None
    };
    if options.figure {
        for path in figures(&metrics, sweep.as_deref(), scaling.as_deref(), burn_in)? {
            println!("figure: {}", path.display());
        }
    }
    check(&metrics, dimension, options.steps)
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

/// The $N \times \lambda$ sweep: the EAKF's time-averaged RMSE for each pair, on the same runs.
fn sweep(
    runs: &[Run],
    prior_covariance: &DMatrix<f64>,
    sensor: Sensor,
    burn_in: u32,
    seed: u64,
) -> Result<Vec<SweepRow>, Box<dyn Error>> {
    println!("time-averaged RMSE of the EnKF (EAKF) by ensemble size N and inflation λ; - for a run that failed");
    print!("    N");
    for inflation in SWEEP_INFLATIONS {
        print!("  λ={inflation:<5}");
    }
    println!();
    let mut table = Vec::new();
    for members in SWEEP_MEMBERS {
        print!("{members:5}");
        let mut row = Vec::new();
        for inflation in SWEEP_INFLATIONS {
            let rmse = ensemble_rmse(runs, prior_covariance, sensor, members, inflation, burn_in, seed)?;
            if rmse.is_nan() {
                print!("  {:>7}", "-");
            } else {
                print!("  {rmse:7.3}");
            }
            row.push(rmse);
        }
        println!();
        table.push((members, row));
    }
    println!();
    Ok(table)
}

/// The time per cycle of one filter at one dimension, in microseconds.
///
/// `cycle` runs one predict and update on the measurement it is given.
fn time_per_cycle(
    mut cycle: impl FnMut(&DVector<f64>) -> Result<(), FilterError>,
    truth: &DVector<f64>,
    sensor: Sensor,
    simulator: &mut Simulator,
) -> Result<f64, Box<dyn Error>> {
    let truth_model = Lorenz96::standard(0.0);
    let mut truth = truth.clone();
    let mut elapsed = Duration::ZERO;
    for step in 0..SCALING_WARM_UP.saturating_add(SCALING_CYCLES) {
        truth = truth_model.flow(&truth);
        let measurement = simulator.measure(&sensor, &truth)?;
        let start = Instant::now();
        cycle(&measurement)?;
        if step >= SCALING_WARM_UP {
            elapsed = elapsed.saturating_add(start.elapsed());
        }
    }
    Ok(elapsed.as_secs_f64() * 1e6 / f64::from(SCALING_CYCLES))
}

/// The cost sweep: microseconds per cycle of each filter for each of `SCALING_DIMENSIONS`.
///
/// The EnKF is timed with both analyses: the adjustment filter used everywhere else here, and
/// perturbed observations, whose update costs $O(N n m + m^3)$.
fn scaling(seed: u64) -> Result<Vec<ScalingRow>, Box<dyn Error>> {
    let (members, inflation) = SCALING_ENSEMBLE;
    println!("time per cycle (µs) as n grows, perfect model, {SCALING_CYCLES} cycles each; EnKF N = {members}");
    println!("    n  EnKF (EAKF)    EnKF (PO)    EKF (FD)   EKF (TLM)         UKF");
    let Models {
        ensemble_process,
        baseline_process,
        sensor,
    } = models();
    let mut rows = Vec::new();
    for dimension in SCALING_DIMENSIONS {
        let mut simulator = Simulator::new(seed);
        let climatology = Climatology::new(&Lorenz96::standard(0.0), dimension, 1, &mut simulator)?;
        let truth = climatology.starts.first().cloned().ok_or("no initial truth")?;
        let prior_covariance = DMatrix::identity(dimension, dimension);
        let prior = Dense::new(prior_covariance.clone())?;
        let draw = draw_members(&truth, &prior_covariance, members, &mut simulator)?;
        let mut adjustment = ensemble(draw.clone(), inflation, seed)?;
        let mut perturbed = ensemble(draw, inflation, seed)?.with_analysis(Analysis::PerturbedObservations);
        let mut ekf = Ekf::new(truth.clone(), prior.clone())?;
        let mut ekf_tangent_linear = Ekf::new(truth.clone(), prior.clone())?;
        let mut ukf = Ukf::new(truth.clone(), prior)?;
        let times = [
            time_per_cycle(
                |measurement| {
                    adjustment.predict(&ensemble_process, &())?;
                    adjustment.update(&sensor, measurement).map(drop)
                },
                &truth,
                sensor,
                &mut simulator,
            )?,
            time_per_cycle(
                |measurement| {
                    perturbed.predict(&ensemble_process, &())?;
                    perturbed.update(&sensor, measurement).map(drop)
                },
                &truth,
                sensor,
                &mut simulator,
            )?,
            time_per_cycle(
                |measurement| {
                    ekf.predict(&baseline_process, &())?;
                    ekf.update(&sensor, measurement).map(drop)
                },
                &truth,
                sensor,
                &mut simulator,
            )?,
            time_per_cycle(
                |measurement| {
                    ekf_tangent_linear.predict(&TangentLinear(baseline_process), &())?;
                    ekf_tangent_linear.update(&sensor, measurement).map(drop)
                },
                &truth,
                sensor,
                &mut simulator,
            )?,
            time_per_cycle(
                |measurement| {
                    ukf.predict(&baseline_process, &())?;
                    ukf.update(&sensor, measurement).map(drop)
                },
                &truth,
                sensor,
                &mut simulator,
            )?,
        ];
        let [eakf, po, fd, tlm, unscented] = times;
        println!("{dimension:5} {eakf:12.1} {po:12.1} {fd:11.1} {tlm:11.1} {unscented:11.1}");
        rows.push((dimension, times));
    }
    println!();
    Ok(rows)
}

/// The figures: RMSE over time for every filter, the $N \times \lambda$ sweep with `--sweep`, and
/// the cost against $n$ with `--scaling`.
fn figures(
    metrics: &[Metrics],
    sweep: Option<&[SweepRow]>,
    scaling: Option<&[ScalingRow]>,
    burn_in: u32,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let interval = Lorenz96::standard(0.0).observation_interval();
    let rmse_series = |filter_metrics: &Metrics| -> Vec<(f64, f64)> {
        filter_metrics
            .squared_error_per_step
            .iter()
            .zip(0_u32..)
            .map(|(sum, step)| {
                let time = f64::from(step.saturating_add(burn_in).saturating_add(1)) * interval;
                (time, (sum / filter_metrics.runs).sqrt())
            })
            .collect()
    };
    let [tuned, uninflated, larger, ekf, ukf] = metrics else {
        return Err("one set of metrics per filter".into());
    };
    let larger_rmse = rmse_series(larger);
    let span = larger_rmse
        .first()
        .zip(larger_rmse.last())
        .map_or((0.0, 0.0), |(&(first, _), &(last, _))| (first, last));
    let mut paths = vec![
        Figure::new("time", "RMSE, averaged over runs")
            .line(
                "σ_o",
                Color::Red,
                [(span.0, OBSERVATION_DEVIATION), (span.1, OBSERVATION_DEVIATION)],
            )
            .line("EnKF N = 20, λ = 1", Color::Grey, rmse_series(uninflated))
            .line("EnKF N = 20, λ = 1.1", Color::Black, rmse_series(tuned))
            .line("UKF", Color::Orange, rmse_series(ukf))
            .line("EKF (TLM)", Color::Green, rmse_series(ekf))
            .line("EnKF N = 25, λ = 1.05", Color::Blue, larger_rmse)
            .save("lorenz96_enkf_rmse")?,
    ];
    if let Some(table) = sweep {
        let colors = [Color::Grey, Color::Black, Color::Blue, Color::Green, Color::Orange];
        let last_inflation = SWEEP_INFLATIONS.last().copied().unwrap_or(1.0);
        let mut figure = Figure::new("inflation λ", "time-averaged RMSE").line(
            "σ_o",
            Color::Red,
            [(1.0, OBSERVATION_DEVIATION), (last_inflation, OBSERVATION_DEVIATION)],
        );
        for ((members, row), color) in table.iter().zip(colors) {
            let points: Vec<(f64, f64)> = SWEEP_INFLATIONS
                .iter()
                .zip(row)
                .filter(|(_, rmse)| rmse.is_finite())
                .map(|(&inflation, &rmse)| (inflation, rmse))
                .collect();
            figure = figure.line(&format!("N = {members}"), color, points);
        }
        paths.push(figure.save("lorenz96_enkf_sweep")?);
    }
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
                .line("EnKF N = 20 (EAKF)", Color::Blue, series(0))
                .line("EnKF N = 20 (perturbed obs.)", Color::Grey, series(1))
                .line("EKF (FD)", Color::Black, series(2))
                .line("EKF (TLM)", Color::Green, series(3))
                .line("UKF", Color::Orange, series(4))
                .save("lorenz96_enkf_scaling")?,
        );
    }
    Ok(paths)
}

/// Fails if the EnKF does not work, is inconsistent, or does not diverge without inflation.
///
/// On a run of at least `LONG_RUN` cycles: with $N = 25$ the EnKF's time-averaged RMSE must be
/// below $0.6\, \sigma_o$ and its NIS inside its 95% bounds on most steps, and without inflation
/// the $N = 20$ RMSE must be above $\sigma_o$ and at least twice the tuned one. On a shorter run,
/// such as CI's 100 cycles, the uninflated ensemble is still diverging and the averages
/// are noisy, so the $N = 25$ RMSE need only be below $\sigma_o$, and the $N = 20$ RMSE without
/// inflation above the tuned one. The EnKF's NEES cannot be checked: the sample covariance of $N$
/// members has rank at most $N - 1 < n$, so it has no inverse.
fn check(metrics: &[Metrics], dimension: usize, steps: u32) -> Result<(), Box<dyn Error>> {
    let [tuned, uninflated, larger, ..] = metrics else {
        return Err("one set of metrics per filter".into());
    };
    let long_run = steps >= LONG_RUN;
    let (rmse_limit, divergence_factor, divergence_floor) = if long_run {
        (MAXIMUM_RMSE_FRACTION, DIVERGENCE_FACTOR, OBSERVATION_DEVIATION)
    } else {
        (1.0, 1.0, 0.0)
    };
    let rmse = larger.skill.rmse();
    // A NaN RMSE (nothing was scored) fails too.
    if rmse.is_nan() || rmse >= rmse_limit * OBSERVATION_DEVIATION {
        return Err(format!("EnKF N = 25: RMSE {rmse:.3} is not below {rmse_limit} σ_o").into());
    }
    let nis = larger.summary("", dimension).nis;
    if long_run && (nis.fraction_inside.is_nan() || nis.fraction_inside < MINIMUM_FRACTION_INSIDE) {
        return Err(format!(
            "EnKF N = 25: NIS inside its bounds on {:.1}% of steps, below {:.0}%",
            100.0 * nis.fraction_inside,
            100.0 * MINIMUM_FRACTION_INSIDE
        )
        .into());
    }
    let tuned_rmse = tuned.skill.rmse();
    let diverged = uninflated.skill.rmse();
    if diverged.is_nan() || diverged <= divergence_factor * tuned_rmse || diverged <= divergence_floor {
        return Err(format!(
            "EnKF N = 20: RMSE {diverged:.3} without inflation and {tuned_rmse:.3} with it, so there is no \
             divergence to show"
        )
        .into());
    }
    Ok(())
}
