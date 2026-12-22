//! An SEIR outbreak with an unknown, changing transmission rate: a particle filter on the exact
//! count model, a UKF on the positive-reals manifold, and SIR against SEIR by marginal likelihood.
//!
//! A chain-binomial outbreak in a population of $10^6$ grows from a few dozen infections until an
//! intervention on day 70 cuts $\mathcal{R}_0$ from 2.5 to 1.4. Only daily negative-binomial case
//! counts are observed. The filters learn $\beta$ online through a random walk on $\log\beta$. See
//! `docs/examples/epidemic.md` for the models.
//!
//! # The models
//!
//! The same outbreak is modelled twice, because the two filters ask different questions of a
//! model. The particle filter asks for a random draw of the next state and for the probability of
//! a count. The UKF asks for a mean and a covariance. The models are defined in
//! `estimate-examples/src/epidemic.rs`, where each `impl` block is the code you would write for a
//! model of your own:
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `SeirChain`, `SirChain` | the chain binomial on counts $(S, E, I, R, \beta, C)$: the exact process | `ProcessModel` (no input), `SampleProcess` (`sample`) |
//! | `CaseCounts` | the negative-binomial probability of the reported count | `MeasurementModel` (`Z = f64`), `Likelihood` (`log_likelihood`) |
//! | `SeirFlow`, `SirFlow` | the chain binomial's mean and variance, on positive reals | `ProcessModel` (no input), `GaussianProcess` (`transition`, `process_noise`) |
//! | `ExpectedCases` | the count's mean and variance | `MeasurementModel` (`Z = Vector1<f64>`), `GaussianMeasurement` (`observe`, `measurement_noise`) |
//! | `Positive<N>` | the state space of the Gaussian models, $\mathbb{R}_{>0}^n$ | `Manifold` (`boxplus`, `boxminus`), so no compartment goes negative |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the six models from the shared disease parameters |
//! | `Filters` | the four filters; `Filters::assimilate` and `Filters::advance` are one day of the recursion |
//! | `Evidence` | sums each update's $\log p(z_k \mid z_{1:k-1})$ into the model comparison |
//! | `Experiment` | every score over the runs; `Experiment::record` scores one day against the truth |
//! | `filter_outbreak` | one Monte Carlo run: every filter over one simulated outbreak |
//! | `Setup`, `run_outbreak` | what the runs share; simulates a run, filters it, writes its CSV and adds it to the scores |
//! | `main` | runs every outbreak, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example epidemic`. It prints the harness summary
//! for both filters (scored in log space, where the UKF's covariance lives), $\mathcal{R}_t$
//! interval coverage and error by phase of the outbreak, the UKF's smallest compartment and its
//! drift of $S + E + I + R$ from $N$, and the log Bayes factor of SEIR over SIR. It writes one CSV
//! per run under `target/examples/epidemic/`, and `--figure` redraws
//! `docs/examples/figures/epidemic_*.svg`. It exits with an error if the particle filter's
//! $\mathcal{R}_t$ intervals cover the truth too rarely, if its mean NEES leaves its bounds, if
//! the UKF's state leaves the positive reals, or if the evidence does not favor SEIR.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::{chi_squared_bounds, nees};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update, UpdateReport};
use estimate::gaussian::{GaussianReport, Ukf};
use estimate::model::GaussianMeasurement;
use estimate::particle::{Particle, ParticleFilter, ParticleReport};
use estimate_examples::epidemic::{
    CaseCounts, Day, ExpectedCases, Outbreak, Parameters, Positive, Scenario, SeirChain, SeirFlow, SirChain, SirFlow,
    log_space_belief, positive_compartments, reproduction_interval, to_sir, weighted_quantiles,
};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Summary};
use nalgebra::{U1, Vector1, Vector5, Vector6};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Particles per particle filter.
const PARTICLES: usize = 2000;
/// The half-width of a 95% interval, in standard deviations.
const STANDARD_SCORE: f64 = 1.96;
/// The probabilities of a 95% interval's ends, and of the median.
const INTERVAL: [f64; 3] = [0.5, 0.025, 0.975];
/// The particle filter's $\mathcal{R}_t$ intervals must cover the truth on at least this fraction
/// of all days, pooled over runs. The intervention is a jump the random walk takes about a week
/// to follow, so a few days after it are missed.
const MINIMUM_COVERAGE: f64 = 0.85;
/// The state dimension of the log-space belief $(S, E, I, R, \beta)$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 5;
/// The phases of the outbreak, as `(name, first day, last day)`: small counts, growth, the weeks
/// after the intervention, and the rest.
const PHASES: [(&str, f64, f64); 4] = [
    ("early (days 1-30)", 1.0, 30.0),
    ("growth (31-69)", 31.0, 69.0),
    ("intervention (70-90)", 70.0, 90.0),
    ("late (91+)", 91.0, f64::INFINITY),
];

/// An $\mathcal{R}_t$ estimate: the median and the ends of its 95% interval.
#[derive(Clone, Copy, Debug)]
struct Interval {
    /// The median.
    median: f64,
    /// The 2.5% quantile.
    lower: f64,
    /// The 97.5% quantile.
    upper: f64,
}

impl Interval {
    /// Builds an interval from `[median, lower, upper]`.
    const fn from_array([median, lower, upper]: [f64; 3]) -> Self {
        Self { median, lower, upper }
    }

    /// Whether the interval contains `truth`.
    fn covers(&self, truth: f64) -> bool {
        self.lower <= truth && truth <= self.upper
    }
}

/// One day of one run: what the CSV, the phase table and the figures need.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// The day $k$.
    day: f64,
    /// The reported cases $z_k$.
    cases: f64,
    /// The true $\mathcal{R}_t$ at the end of day $k$, which the particle filter estimates.
    particle_truth: f64,
    /// The particle filter's $\mathcal{R}_t$ at the end of day $k$.
    particle: Interval,
    /// The true $\mathcal{R}_t$ at the start of day $k$, which the UKF estimates.
    ukf_truth: f64,
    /// The UKF's $\mathcal{R}_t$ at the start of day $k$.
    ukf: Interval,
    /// The particle filter's expected cases, $\rho\, \bar C_k$.
    particle_cases: f64,
    /// The UKF's expected cases before its update, $h(x_{k-1}^-)$.
    ukf_cases: f64,
    /// The UKF's $(S + E + I + R - N) / N$ after its update.
    ukf_drift: f64,
    /// The UKF's smallest compartment after its update.
    ukf_smallest: f64,
    /// The particle filter's NEES, in log space.
    particle_nees: f64,
    /// The UKF's NEES.
    ukf_nees: f64,
    /// The UKF's NIS.
    ukf_nis: f64,
    /// The particle filter's log predictive score, $\log p(z_k \mid z_{1:k-1})$.
    particle_score: f64,
    /// The UKF's log predictive score: its Gaussian density at the count.
    ukf_score: f64,
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 19] = [
        "day",
        "cases",
        "pf_true_rt",
        "pf_rt",
        "pf_rt_lower",
        "pf_rt_upper",
        "ukf_true_rt",
        "ukf_rt",
        "ukf_rt_lower",
        "ukf_rt_upper",
        "pf_expected_cases",
        "ukf_expected_cases",
        "ukf_drift",
        "ukf_smallest_compartment",
        "pf_nees",
        "ukf_nees",
        "ukf_nis",
        "pf_log_score",
        "ukf_log_score",
    ];

    /// The CSV row.
    const fn row(&self) -> [f64; 19] {
        [
            self.day,
            self.cases,
            self.particle_truth,
            self.particle.median,
            self.particle.lower,
            self.particle.upper,
            self.ukf_truth,
            self.ukf.median,
            self.ukf.lower,
            self.ukf.upper,
            self.particle_cases,
            self.ukf_cases,
            self.ukf_drift,
            self.ukf_smallest,
            self.particle_nees,
            self.ukf_nees,
            self.ukf_nis,
            self.particle_score,
            self.ukf_score,
        ]
    }
}

/// One filter's score over one phase of the outbreak: $\mathcal{R}_t$ interval coverage and
/// error, mean NEES and NIS, and the mean log predictive score.
#[derive(Clone, Copy, Debug, Default)]
struct PhaseScore {
    /// Days scored.
    days: u32,
    /// Days whose interval covered the truth.
    covered: u32,
    /// The sum of $(\log\hat{\mathcal{R}}_t - \log\mathcal{R}_t)^2$.
    squared_log_error: f64,
    /// The sum of the NEES.
    nees: f64,
    /// The sum of the NIS (NaN for the particle filter, which has none).
    nis: f64,
    /// The sum of the log predictive scores, $\log p(z_k \mid z_{1:k-1})$.
    log_score: f64,
}

impl PhaseScore {
    /// Adds one day: the $\mathcal{R}_t$ estimate and its truth, and the day's NEES, NIS and log
    /// predictive score.
    fn add(&mut self, estimate: &Interval, truth: f64, [nees, nis, log_score]: [f64; 3]) {
        self.days = self.days.saturating_add(1);
        self.covered = self.covered.saturating_add(u32::from(estimate.covers(truth)));
        self.squared_log_error += (estimate.median / truth).ln().powi(2);
        self.nees += nees;
        self.nis += nis;
        self.log_score += log_score;
    }

    /// Adds another score.
    fn merge(&mut self, other: &Self) {
        self.days = self.days.saturating_add(other.days);
        self.covered = self.covered.saturating_add(other.covered);
        self.squared_log_error += other.squared_log_error;
        self.nees += other.nees;
        self.nis += other.nis;
        self.log_score += other.log_score;
    }

    /// The fraction of days covered.
    fn coverage(&self) -> f64 {
        f64::from(self.covered) / f64::from(self.days)
    }

    /// The RMS error of $\log\mathcal{R}_t$.
    fn rms_log_error(&self) -> f64 {
        (self.squared_log_error / f64::from(self.days)).sqrt()
    }

    /// The mean of a per-day sum.
    fn mean(&self, sum: f64) -> f64 {
        sum / f64::from(self.days)
    }
}

/// The log marginal likelihoods $\log p(z_{1:K} \mid \mathcal{M})$ of one run.
#[derive(Clone, Copy, Debug, Default)]
struct Evidence {
    /// The particle filter on the SEIR chain binomial.
    particle_seir: f64,
    /// The particle filter on the SIR chain binomial.
    particle_sir: f64,
    /// The UKF on the SEIR flow.
    ukf_seir: f64,
    /// The UKF on the SIR flow.
    ukf_sir: f64,
}

impl Evidence {
    // --8<-- [start:evidence]
    /// Adds one day's $\log p(z_k \mid z_{1:k-1})$ from each filter's update report.
    ///
    /// Every filter's `update` returns a report that carries this number, whatever the filter. The
    /// sum over the days is the log marginal likelihood of the model the filter ran on.
    fn add(&mut self, reports: &Reports) {
        self.particle_seir += reports.particle_seir.log_marginal_likelihood();
        self.particle_sir += reports.particle_sir.log_marginal_likelihood();
        self.ukf_seir += reports.ukf_seir.log_marginal_likelihood();
        self.ukf_sir += reports.ukf_sir.log_marginal_likelihood();
    }
    // --8<-- [end:evidence]
}

/// Everything accumulated over the runs.
#[derive(Debug)]
struct Experiment {
    /// The particle filter's harness metrics, in log space.
    particle_metrics: MonteCarlo,
    /// The UKF's harness metrics.
    ukf_metrics: MonteCarlo,
    /// The particle filter's $\mathcal{R}_t$ score per phase.
    particle_phases: [PhaseScore; PHASES.len()],
    /// The UKF's $\mathcal{R}_t$ score per phase.
    ukf_phases: [PhaseScore; PHASES.len()],
    /// Per day, the sum over runs of the UKF's log predictive score minus the particle filter's.
    daily_score_gap: Vec<f64>,
    /// The evidence of each run.
    evidence: Vec<Evidence>,
    /// The UKF's largest $\lvert S + E + I + R - N \rvert / N$.
    largest_drift: f64,
    /// The UKF's smallest compartment.
    smallest_compartment: f64,
    /// Run 0, for the figures.
    run_zero: Vec<Step>,
}

impl Experiment {
    /// Empty scores for the runs the options ask for, each of `days` days.
    fn new(options: &Options, days: usize) -> Self {
        Self {
            particle_metrics: MonteCarlo::new(options.runs, options.steps),
            ukf_metrics: MonteCarlo::new(options.runs, options.steps),
            particle_phases: [PhaseScore::default(); PHASES.len()],
            ukf_phases: [PhaseScore::default(); PHASES.len()],
            daily_score_gap: vec![0.0; days],
            evidence: Vec::new(),
            largest_drift: 0.0,
            smallest_compartment: f64::INFINITY,
            run_zero: Vec::new(),
        }
    }

    /// Scores both SEIR filters against the truth on one day, and returns the day's record.
    ///
    /// Both are scored in log space, each against the truth it estimates. The particle filter has
    /// just predicted through day $k$, so its truth is the state at the end of the day. The UKF
    /// has just updated on day $k$'s cases, which measure the start of the day, so its truth is
    /// the state there.
    fn record(
        &mut self,
        index: usize,
        parameters: &Parameters,
        (start, record): (&Vector6<f64>, &Day),
        filters: &Filters,
        reports: &Reports,
    ) -> Result<Step, Box<dyn Error>> {
        // The particle cloud, summarized as the UKF's belief is: a mean on the positive reals and a
        // covariance of log-ratios about it.
        let weighted: Vec<(Vector6<f64>, f64)> = filters
            .particle_seir
            .belief()
            .iter()
            .map(|particle| (particle.state, particle.log_weight.exp()))
            .collect();
        let (particle_mean, particle_covariance) = log_space_belief(&weighted)?;
        let particle_truth = positive_compartments(&record.state)?;
        self.particle_metrics
            .record_estimate(index, &particle_mean, &particle_covariance, &particle_truth)?;
        let ukf_belief = filters.ukf_seir.belief();
        let ukf_covariance = ukf_belief.covariance().dense();
        let ukf_truth = positive_compartments(start)?;
        self.ukf_metrics
            .record(index, ukf_belief.mean(), &ukf_covariance, &ukf_truth, &reports.ukf_seir)?;
        // R_t is a function of the state, so each particle has its own value of it.
        let reproduction: Vec<(f64, f64)> = weighted
            .iter()
            .map(|(state, weight)| (parameters.reproduction_number(state.a, state.x), *weight))
            .collect();
        let particle_onsets: f64 = weighted.iter().map(|(state, weight)| state.b * weight).sum();
        let ukf_values = ukf_belief.mean().values();
        Ok(Step {
            day: record.day,
            cases: record.cases,
            particle_truth: parameters.reproduction_number(record.state.a, record.state.x),
            particle: Interval::from_array(
                weighted_quantiles(&reproduction, &INTERVAL)
                    .try_into()
                    .map_err(|_| "quantiles")?,
            ),
            ukf_truth: parameters.reproduction_number(start.a, start.x),
            ukf: Interval::from_array(reproduction_interval(
                parameters,
                ukf_belief.mean(),
                &ukf_covariance,
                STANDARD_SCORE,
            )),
            particle_cases: parameters.reporting_fraction * particle_onsets,
            ukf_cases: reports.ukf_cases,
            ukf_drift: (ukf_values.fixed_rows::<4>(0).sum() - parameters.population) / parameters.population,
            ukf_smallest: ukf_values.fixed_rows::<4>(0).min(),
            particle_nees: nees(&particle_mean, &particle_covariance, &particle_truth)?,
            ukf_nees: nees(ukf_belief.mean(), &ukf_covariance, &ukf_truth)?,
            ukf_nis: reports.ukf_seir.nis(),
            particle_score: reports.particle_seir.log_marginal_likelihood(),
            ukf_score: reports.ukf_seir.log_marginal_likelihood(),
        })
    }
}

/// The six models: the outbreak written twice, each time for SEIR and for SIR.
struct Models {
    /// The SEIR chain binomial, a `SampleProcess`: the particle filter's process.
    seir_chain: SeirChain,
    /// The SIR chain binomial, for the model comparison.
    sir_chain: SirChain,
    /// The exact count probability, a `Likelihood`: both particle filters' measurement.
    counts: CaseCounts,
    /// The SEIR mean flow and its noise, a `GaussianProcess`: the UKF's process.
    seir_flow: SeirFlow,
    /// The SIR mean flow, for the model comparison.
    sir_flow: SirFlow,
    /// The count's mean and variance, a `GaussianMeasurement`: both UKFs' measurement.
    expected: ExpectedCases,
}

// --8<-- [start:models]
/// Builds every model from the shared disease parameters.
///
/// Each model is a struct that holds the parameters; what it can do is in its trait impls, in
/// `estimate_examples::epidemic`.
const fn models(parameters: &Parameters) -> Models {
    let parameters = *parameters;
    Models {
        seir_chain: SeirChain { parameters },
        sir_chain: SirChain { parameters },
        counts: CaseCounts { parameters },
        seir_flow: SeirFlow { parameters },
        sir_flow: SirFlow { parameters },
        expected: ExpectedCases { parameters },
    }
}
// --8<-- [end:models]

/// A particle filter with its particles in a `Vec`.
type Particles<X> = ParticleFilter<X, Vec<Particle<X, f64>>, StdRng>;

/// The filters of one run.
struct Filters {
    /// The particle filter on the SEIR chain binomial.
    particle_seir: Particles<Vector6<f64>>,
    /// The particle filter on the SIR chain binomial.
    particle_sir: Particles<Vector5<f64>>,
    /// The UKF on the SEIR flow.
    ukf_seir: Ukf<Positive<5>>,
    /// The UKF on the SIR flow.
    ukf_sir: Ukf<Positive<4>>,
}

/// What the four updates of one day reported.
struct Reports {
    /// The SEIR particle filter's report: $\log p(z_k \mid z_{1:k-1})$.
    particle_seir: ParticleReport<f64>,
    /// The SIR particle filter's report.
    particle_sir: ParticleReport<f64>,
    /// The SEIR UKF's report: innovation, NIS and $\log p(z_k \mid z_{1:k-1})$.
    ukf_seir: GaussianReport<f64, U1>,
    /// The SIR UKF's report.
    ukf_sir: GaussianReport<f64, U1>,
    /// The SEIR UKF's expected cases before its update, $h(x^-)$, for the CSV and the figure.
    ukf_cases: f64,
}

impl Filters {
    /// Builds every filter from the scenario's prior. The particles are independent draws of the
    /// prior; the SIR particles are the same draws with the exposed counted as infectious.
    fn new(scenario: &Scenario, parameters: &Parameters, rng: &mut StdRng) -> Result<Self, Box<dyn Error>> {
        let draws = (0..PARTICLES)
            .map(|_| scenario.draw_initial(parameters, rng))
            .collect::<Result<Vec<_>, _>>()?;
        let (sir_mean, sir_covariance) = scenario.sir_prior(parameters)?;
        Ok(Self {
            // A particle filter owns a random number generator, for its predicts and resampling.
            particle_seir: ParticleFilter::new(
                draws.iter().copied().map(Particle::new).collect(),
                StdRng::from_rng(rng),
            )?,
            particle_sir: ParticleFilter::new(
                draws.iter().map(|draw| Particle::new(to_sir(draw))).collect(),
                StdRng::from_rng(rng),
            )?,
            // A UKF holds a mean on the manifold and a covariance in its tangent space.
            ukf_seir: Ukf::new(
                scenario.prior_mean(parameters)?,
                Dense::new(scenario.prior_covariance())?,
            )?,
            ukf_sir: Ukf::new(sir_mean, Dense::new(sir_covariance)?)?,
        })
    }

    // --8<-- [start:filters]
    /// Day $k$'s reported cases, for every filter.
    ///
    /// The calls are the same for each family: `predict` with a process model, `update` with a
    /// measurement model and a reading. Which trait methods a call reaches depends on the filter.
    fn assimilate(&mut self, models: &Models, cases: f64, experiment: &mut Experiment) -> Result<Reports, FilterError> {
        // Particle filters. `predict` calls `SeirChain::sample` on every particle: day k's flows.
        // `update` calls `CaseCounts::log_likelihood` on every particle, reweights, and resamples
        // once the weights have concentrated on too few particles.
        let particle_seir = experiment.particle_metrics.time(|| {
            self.particle_seir.predict(&models.seir_chain, &())?;
            self.particle_seir.update(&models.counts, &cases)
        })?;
        self.particle_sir.predict(&models.sir_chain, &())?;
        let particle_sir = self.particle_sir.update(&models.counts, &cases)?;

        // UKFs. Day k's onsets leave E during day k, so they measure the state at the start of
        // the day: update now, and predict in `advance`. `update` calls `ExpectedCases::observe`
        // at each sigma point and `measurement_noise` at the mean.
        let measurement = Vector1::new(cases);
        let ukf_cases = models.expected.observe(self.ukf_seir.belief().mean()).x;
        let ukf_seir = experiment
            .ukf_metrics
            .time(|| self.ukf_seir.update(&models.expected, &measurement))?;
        let ukf_sir = self.ukf_sir.update(&models.expected, &measurement)?;
        Ok(Reports {
            particle_seir,
            particle_sir,
            ukf_seir,
            ukf_sir,
            ukf_cases,
        })
    }

    /// Moves both UKFs to the start of the next day. `predict` calls `SeirFlow::transition` at
    /// each sigma point and `process_noise` at the mean.
    fn advance(&mut self, models: &Models) -> Result<(), FilterError> {
        self.ukf_seir.predict(&models.seir_flow, &())?;
        self.ukf_sir.predict(&models.sir_flow, &())
    }
    // --8<-- [end:filters]
}

/// One Monte Carlo run: every filter over one outbreak, a day at a time.
///
/// Returns the run's days, for the CSV and the figures, and its evidence.
fn filter_outbreak(
    models: &Models,
    parameters: &Parameters,
    outbreak: &Outbreak,
    filters: &mut Filters,
    experiment: &mut Experiment,
) -> Result<(Vec<Step>, Evidence), Box<dyn Error>> {
    let mut evidence = Evidence::default();
    let mut steps = Vec::with_capacity(outbreak.days.len());
    for (index, record) in outbreak.days.iter().enumerate() {
        // The true state at the start of day k, which the UKF's estimate is scored against.
        let start = outbreak.start_of(index.saturating_add(1)).ok_or("missing day")?;
        // 1. Fuse the day's count in every filter.
        let reports = filters.assimilate(models, record.cases, experiment)?;
        // 2. Add the day's log p(z_k | z_1:k-1) to each model's evidence.
        evidence.add(&reports);
        // 3. Score the two SEIR filters against the truth.
        steps.push(experiment.record(index, parameters, (start, record), filters, &reports)?);
        // 4. Carry the UKFs to the start of the next day.
        filters.advance(models)?;
    }
    Ok((steps, evidence))
}

/// What every run shares: the disease, the outbreak's prior, the models and the run length.
struct Setup {
    /// The disease and reporting parameters, known to the filters.
    parameters: Parameters,
    /// The prior, and the intervention the truth goes through.
    scenario: Scenario,
    /// The models, built from the parameters.
    models: Models,
    /// Days per run, $K$.
    days: usize,
}

/// Simulates one outbreak, runs the filters over it, writes its CSV and adds it to the scores.
fn run_outbreak(
    run: u32,
    setup: &Setup,
    (truth_rng, filter_rng): (&mut StdRng, &mut StdRng),
    experiment: &mut Experiment,
) -> Result<(), Box<dyn Error>> {
    let Setup {
        parameters,
        scenario,
        models,
        days,
    } = setup;
    // The truth is a draw of the prior run through the chain binomial, with its own generator.
    let outbreak = scenario.simulate(parameters, *days, truth_rng)?;
    let mut filters = Filters::new(scenario, parameters, filter_rng)?;
    let mut csv = Csv::create("epidemic", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let (steps, evidence) = filter_outbreak(models, parameters, &outbreak, &mut filters, experiment)?;
    for (index, step) in steps.iter().enumerate() {
        csv.row(&step.row())?;
        score(experiment, index, step);
    }
    csv.finish()?;
    experiment.evidence.push(evidence);
    if run == 0 {
        experiment.run_zero = steps;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 20,
        steps: 180,
        figure: false,
    })?;
    let parameters = Parameters::NOMINAL;
    let setup = Setup {
        parameters,
        scenario: Scenario::NOMINAL,
        models: models(&parameters),
        days: usize::try_from(options.steps)?,
    };
    // Separate generators for the truth and for the filters, so the outbreaks do not depend on
    // how many draws the filters make.
    let mut truth_rng = StdRng::seed_from_u64(options.seed);
    let mut filter_rng = StdRng::seed_from_u64(options.seed.wrapping_add(1));
    let mut experiment = Experiment::new(&options, setup.days);
    for run in 0..options.runs {
        run_outbreak(run, &setup, (&mut truth_rng, &mut filter_rng), &mut experiment)?;
    }

    let particle_summary = experiment.particle_metrics.summary("PF SEIR");
    let ukf_summary = experiment.ukf_metrics.summary("UKF SEIR");
    println!("{}\n{particle_summary}\n{ukf_summary}", Summary::HEADER);
    print_phases(&experiment);
    print_positivity(&experiment);
    print_evidence(&experiment.evidence);
    if options.figure {
        for path in figures(&experiment, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, options.runs)
}

/// Adds one day of one run to the phase scores, the daily coverage and the positivity record.
fn score(experiment: &mut Experiment, index: usize, step: &Step) {
    if let Some(phase) = PHASES
        .iter()
        .position(|&(_, first, last)| (first..=last).contains(&step.day))
    {
        if let Some(score) = experiment.particle_phases.get_mut(phase) {
            score.add(
                &step.particle,
                step.particle_truth,
                [step.particle_nees, f64::NAN, step.particle_score],
            );
        }
        if let Some(score) = experiment.ukf_phases.get_mut(phase) {
            score.add(&step.ukf, step.ukf_truth, [step.ukf_nees, step.ukf_nis, step.ukf_score]);
        }
    }
    if let Some(gap) = experiment.daily_score_gap.get_mut(index) {
        *gap += step.ukf_score - step.particle_score;
    }
    experiment.largest_drift = experiment.largest_drift.max(step.ukf_drift.abs());
    experiment.smallest_compartment = experiment.smallest_compartment.min(step.ukf_smallest);
}

/// The particle filter's score over every day.
fn total(phases: &[PhaseScore]) -> PhaseScore {
    phases.iter().fold(PhaseScore::default(), |mut sum, phase| {
        sum.merge(phase);
        sum
    })
}

/// Prints $\mathcal{R}_t$ coverage and error by phase for both filters.
fn print_phases(experiment: &Experiment) {
    let totals = (total(&experiment.particle_phases), total(&experiment.ukf_phases));
    let rows: Vec<_> = PHASES
        .iter()
        .map(|&(name, _, _)| name)
        .zip(experiment.particle_phases.iter().zip(&experiment.ukf_phases))
        .chain([("all days", (&totals.0, &totals.1))])
        .filter(|(_, (particle, _))| particle.days > 0)
        .collect();
    println!(
        "\nR_t by phase: 95% interval coverage (95% if calibrated) and RMS error of log R_t; \
         mean NEES ({STATE_DIMENSION} if consistent) and NIS (1)"
    );
    println!("  phase                   days  PF cover  PF err  UKF cover  UKF err   PF NEES  UKF NEES  UKF NIS");
    for (name, (particle, ukf)) in &rows {
        println!(
            "  {name:<21} {:>6}  {:>7.1}%  {:>6.3}  {:>8.1}%  {:>7.3}  {:>8.2}  {:>8.2}  {:>7.2}",
            particle.days,
            100.0 * particle.coverage(),
            particle.rms_log_error(),
            100.0 * ukf.coverage(),
            ukf.rms_log_error(),
            particle.mean(particle.nees),
            ukf.mean(ukf.nees),
            ukf.mean(ukf.nis),
        );
    }
    println!(
        "\nOne-step-ahead log predictive score per day, mean log p(z_k | z_1:k-1): the PF's exact count \
         probability against the UKF's Gaussian density at the count (a unit-width bin)"
    );
    println!("  phase                   PF score  UKF score  UKF - PF");
    for (name, (particle, ukf)) in &rows {
        let (particle_score, ukf_score) = (particle.mean(particle.log_score), ukf.mean(ukf.log_score));
        println!(
            "  {name:<21} {particle_score:>10.3} {ukf_score:>10.3} {:>9.3}",
            ukf_score - particle_score
        );
    }
}

/// Prints the UKF's positivity and conservation diagnostics.
fn print_positivity(experiment: &Experiment) {
    println!(
        "\nUKF on the positive reals: smallest compartment estimate {:.3} (never clamped); \
         largest |S + E + I + R - N| / N = {:.2e}",
        experiment.smallest_compartment, experiment.largest_drift
    );
}

/// The mean and standard deviation of a sample.
fn mean_and_deviation(values: &[f64]) -> (f64, f64) {
    let count = f64::from(u32::try_from(values.len()).unwrap_or(u32::MAX));
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    (mean, variance.sqrt())
}

/// Prints the log marginal likelihoods and the log Bayes factor of SEIR over SIR.
fn print_evidence(evidence: &[Evidence]) {
    println!("\nModel comparison: log p(z_1:K | model), summed from each update's log_marginal_likelihood()");
    println!("  filter   log p(z | SEIR)   log p(z | SIR)   log Bayes factor (mean ± sd)   runs favoring SEIR");
    let report = |name: &str, seir: Vec<f64>, sir: Vec<f64>| {
        let factors: Vec<f64> = seir.iter().zip(&sir).map(|(seir, sir)| seir - sir).collect();
        let (factor, deviation) = mean_and_deviation(&factors);
        let favoring = factors.iter().filter(|factor| **factor > 0.0).count();
        println!(
            "  {name:<6} {:>16.1} {:>16.1}   {factor:>12.1} ± {deviation:<12.1}   {favoring} of {}",
            mean_and_deviation(&seir).0,
            mean_and_deviation(&sir).0,
            factors.len(),
        );
    };
    report(
        "PF",
        evidence.iter().map(|run| run.particle_seir).collect(),
        evidence.iter().map(|run| run.particle_sir).collect(),
    );
    report(
        "UKF",
        evidence.iter().map(|run| run.ukf_seir).collect(),
        evidence.iter().map(|run| run.ukf_sir).collect(),
    );
    println!(
        "  (Compare within a row: the PF scores count probabilities, the UKF Gaussian densities at the \
         counts.)"
    );
}

/// The figures: run 0's $\mathcal{R}_t$ from both filters, run 0's cases, and the gap between
/// the filters' daily log predictive scores, averaged over the runs.
fn figures(experiment: &Experiment, runs: u32) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let run_zero = &experiment.run_zero;
    let reproduction = Figure::new("day", "effective reproduction number R_t")
        .band(
            "UKF 95% interval",
            Color::Orange,
            run_zero
                .iter()
                .map(|step| (step.day - 1.0, step.ukf.lower, step.ukf.upper)),
        )
        .band(
            "PF 95% interval",
            Color::Blue,
            run_zero
                .iter()
                .map(|step| (step.day, step.particle.lower, step.particle.upper)),
        )
        .line(
            "truth",
            Color::Black,
            run_zero.iter().map(|step| (step.day, step.particle_truth)),
        )
        .line(
            "UKF median",
            Color::Orange,
            run_zero.iter().map(|step| (step.day - 1.0, step.ukf.median)),
        )
        .line(
            "PF median",
            Color::Blue,
            run_zero.iter().map(|step| (step.day, step.particle.median)),
        )
        .save("epidemic_rt")?;
    let cases = Figure::new("day", "reported cases")
        .dots(
            "reported",
            Color::Grey,
            run_zero.iter().map(|step| (step.day, step.cases)),
        )
        .line(
            "PF expected",
            Color::Blue,
            run_zero.iter().map(|step| (step.day, step.particle_cases)),
        )
        .line(
            "UKF expected, before update",
            Color::Orange,
            run_zero.iter().map(|step| (step.day, step.ukf_cases)),
        )
        .save("epidemic_cases")?;
    let days: Vec<f64> = run_zero.iter().map(|step| step.day).collect();
    let score = Figure::new("day", "UKF minus PF log predictive score (nats)")
        .line("equal", Color::Grey, days.iter().map(|&day| (day, 0.0)))
        .line(
            "UKF - PF, mean over runs",
            Color::Orange,
            days.iter()
                .copied()
                .zip(experiment.daily_score_gap.iter().map(|gap| gap / f64::from(runs))),
        )
        .save("epidemic_score")?;
    Ok(vec![reproduction, cases, score])
}

/// Fails if the particle filter's $\mathcal{R}_t$ intervals cover the truth on too few days, if
/// its mean NEES leaves its bounds, if the UKF's compartments leave the positive reals, or if the
/// particle filter's evidence does not favor SEIR on average.
fn check(experiment: &Experiment, runs: u32) -> Result<(), Box<dyn Error>> {
    let coverage = total(&experiment.particle_phases).coverage();
    if coverage.is_nan() || coverage < MINIMUM_COVERAGE {
        return Err(format!(
            "PF R_t intervals cover the truth on {:.1}% of days, below {:.0}%",
            100.0 * coverage,
            100.0 * MINIMUM_COVERAGE
        )
        .into());
    }
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95)?;
    let nees = experiment.particle_metrics.summary("PF").nees.mean;
    if !(lower..=upper).contains(&nees) {
        return Err(format!("PF mean NEES {nees:.3} outside [{lower:.3}, {upper:.3}]").into());
    }
    if !(experiment.smallest_compartment > 0.0 && experiment.smallest_compartment.is_finite()) {
        return Err(format!(
            "UKF compartment estimate {} is not positive",
            experiment.smallest_compartment
        )
        .into());
    }
    let factors: Vec<f64> = experiment
        .evidence
        .iter()
        .map(|run| run.particle_seir - run.particle_sir)
        .collect();
    let (factor, _) = mean_and_deviation(&factors);
    if factor.is_nan() || factor <= 0.0 {
        return Err(format!("PF log Bayes factor of SEIR over SIR is {factor:.1}, not positive").into());
    }
    Ok(())
}
