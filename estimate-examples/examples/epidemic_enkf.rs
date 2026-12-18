//! Epidemic forecasting with ensembles: the stochastic EnKF and the EAKF on the SEIR model of the
//! `epidemic` example, against a particle filter with as many particles as they have members.
//!
//! The outbreak, the models and the data are those of `epidemic` (#32), unchanged. Each filter
//! assimilates the daily reported cases up to day 100, a month after the intervention, then
//! propagates its ensemble with no further updates to forecast incidence and the peak. See
//! `docs/examples/epidemic.md`.
//!
//! # The models
//!
//! No model is written for this example. The ensemble filters take the Gaussian models the UKF
//! used in `epidemic`, and the particle filter takes the count models. All are defined in
//! `estimate-examples/src/epidemic.rs`:
//!
//! | Model | What it is | Traits it implements | Used by |
//! |---|---|---|---|
//! | [`SeirFlow`] | the chain binomial's mean and variance, on positive reals | `ProcessModel`, `GaussianProcess`; `SampleProcess` comes from the library's blanket impl | EnKF, EAKF: `predict` |
//! | [`ExpectedCases`] | the count's mean and variance | `MeasurementModel`, `GaussianMeasurement` | EnKF, EAKF: `update` |
//! | [`SeirChain`] | the chain binomial on counts | `ProcessModel`, `SampleProcess` | particle filter: `predict` |
//! | [`CaseCounts`] | the negative-binomial probability of a count | `MeasurementModel`, `Likelihood` | particle filter: `update`; the forecast's noise |
//! | [`Positive`] | the ensemble's state space, $\mathbb{R}_{>0}^5$ | `Manifold` | the members, and their mean and anomalies |
//!
//! An ensemble filter needs a draw of the next state for each member and a Gaussian measurement
//! model. Every `GaussianProcess` can be sampled, $x' = f(x) \boxplus L \xi$ with $L L^\top = Q$, so
//! a model written for the UKF runs in the EnKF as it is.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the four models from the shared disease parameters |
//! | `Filters` | the three filters; `Filters::new` draws them from one prior sample |
//! | `Filters::assimilate` | one day with data: update, score, predict |
//! | `Filters::forecast` | the days with no data: predict only, recording each member's expected cases |
//! | `summarize_forecast` | turns member trajectories into predictive intervals and a peak |
//! | `Score`, `Experiment` | the assimilation and forecast scores over the runs |
//! | `run_filters` | one Monte Carlo run: assimilate to the origin, then forecast |
//! | `main` | runs every outbreak, prints the tables, draws the figure and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example epidemic_enkf`. It prints the harness
//! summary over the assimilation window, $\mathcal{R}_t$ coverage and error, and the forecast's
//! interval coverage, error and peak timing and height against the truth. It writes one CSV per
//! run under `target/examples/epidemic_enkf/`, and `--figure` redraws
//! `docs/examples/figures/epidemic_forecast.svg`. It exits with an error if an ensemble filter's
//! $\mathcal{R}_t$ intervals or forecast intervals cover the truth too rarely, or if its mean
//! NEES leaves its bounds.

use std::error::Error;
use std::path::PathBuf;

use estimate::ensemble::{Analysis, EnsembleKalmanFilter, EnsembleVec};
use estimate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use estimate::model::GaussianMeasurement;
use estimate::particle::{Particle, ParticleFilter, ParticleVec};
use estimate_examples::epidemic::{
    CaseCounts, Day, ExpectedCases, Outbreak, Parameters, Positive, Scenario, SeirChain, SeirFlow, log_space_belief,
    positive_compartments, reproduction_interval, weighted_quantiles,
};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Summary, chi_squared_bounds};
use nalgebra::{Vector1, Vector6};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Ensemble members, and particles for the particle filter it is compared with.
const MEMBERS: usize = 50;
/// The last day assimilated, a month after the intervention; the forecast starts the day after.
const FORECAST_ORIGIN: usize = 100;
/// The shortest forecast: a short run (CI's 100 days) moves the origin earlier to keep it.
const MINIMUM_HORIZON: usize = 14;
/// Multiplicative inflation of the ensemble spread after each predict while assimilating, which
/// offsets a 50-member ensemble's underestimate of its own spread. It is switched off to forecast.
const INFLATION: f64 = 1.01;
/// Reported counts drawn per member and forecast day, to sample the predictive distribution.
const DRAWS_PER_MEMBER: usize = 20;
/// The probabilities of the median and the ends of a 90% forecast interval.
const FORECAST_INTERVAL: [f64; 3] = [0.5, 0.05, 0.95];
/// The half-width of a 95% $\mathcal{R}_t$ interval, in standard deviations.
const STANDARD_SCORE: f64 = 1.96;
/// The probabilities of the median and the ends of a 95% interval.
const REPRODUCTION_INTERVAL: [f64; 3] = [0.5, 0.025, 0.975];
/// An ensemble filter's $\mathcal{R}_t$ intervals must cover the truth on at least this fraction
/// of assimilated days.
const MINIMUM_COVERAGE: f64 = 0.8;
/// An ensemble filter's 90% forecast intervals must cover the reported cases on at least this
/// fraction of forecast days.
const MINIMUM_FORECAST_COVERAGE: f64 = 0.7;
/// The state dimension $(S, E, I, R, \beta)$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 5;
/// The names of the filters, in the order of [`Experiment::filters`].
const NAMES: [&str; 3] = ["EnKF", "EAKF", "PF"];

/// A median and the ends of an interval.
#[derive(Clone, Copy, Debug, Default)]
struct Interval {
    /// The median.
    median: f64,
    /// The lower end.
    lower: f64,
    /// The upper end.
    upper: f64,
}

impl Interval {
    /// Builds an interval from `[median, lower, upper]`.
    const fn from_slice(values: &[f64]) -> Self {
        match *values {
            [median, lower, upper] => Self { median, lower, upper },
            _ => Self {
                median: f64::NAN,
                lower: f64::NAN,
                upper: f64::NAN,
            },
        }
    }

    /// Whether the interval contains `truth`.
    fn covers(&self, truth: f64) -> bool {
        self.lower <= truth && truth <= self.upper
    }
}

/// One filter's forecast from the origin: per forecast day, the predictive interval of the
/// reported cases; and the predictive distribution of the peak.
#[derive(Clone, Debug, Default)]
struct Forecast {
    /// The 90% interval of each forecast day's reported cases.
    cases: Vec<Interval>,
    /// The 90% interval of the day on which expected incidence peaks, within the window.
    peak_day: Interval,
    /// The 90% interval of the peak's expected reported cases.
    peak_height: Interval,
}

/// One filter's score, summed over runs.
#[derive(Clone, Debug)]
struct Score {
    /// The harness metrics over the assimilated days.
    metrics: MonteCarlo,
    /// Assimilated days scored for $\mathcal{R}_t$, and days whose 95% interval covered it.
    reproduction_days: (u32, u32),
    /// The sum of $(\log\hat{\mathcal{R}}_t - \log\mathcal{R}_t)^2$.
    reproduction_squared_error: f64,
    /// Forecast days scored, and days whose 90% interval covered the reported cases.
    forecast_days: (u32, u32),
    /// The sum of $\log^2\!\big((\hat z + 1) / (z + 1)\big)$ for the forecast median $\hat z$.
    forecast_squared_error: f64,
    /// Per run whose true peak lies inside the forecast window: the peak-day error (days), the
    /// peak-height log error, and whether each 90% interval covered the truth.
    peaks: Vec<(f64, f64, bool, bool)>,
}

impl Score {
    /// An empty score.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            metrics: MonteCarlo::new(runs, steps),
            reproduction_days: (0, 0),
            reproduction_squared_error: 0.0,
            forecast_days: (0, 0),
            forecast_squared_error: 0.0,
            peaks: Vec::new(),
        }
    }

    /// Adds one day's $\mathcal{R}_t$ estimate.
    fn add_reproduction(&mut self, estimate: &Interval, truth: f64) {
        self.reproduction_days.0 = self.reproduction_days.0.saturating_add(1);
        self.reproduction_days.1 = self
            .reproduction_days
            .1
            .saturating_add(u32::from(estimate.covers(truth)));
        self.reproduction_squared_error += (estimate.median / truth).ln().powi(2);
    }

    /// Adds one run's forecast, against the true reported cases and the true onsets of the
    /// forecast window.
    fn add_forecast(&mut self, forecast: &Forecast, truth: &Window<'_>, reporting_fraction: f64) {
        let Window { origin, cases, onsets } = *truth;
        for (interval, &truth) in forecast.cases.iter().zip(cases) {
            self.forecast_days.0 = self.forecast_days.0.saturating_add(1);
            self.forecast_days.1 = self.forecast_days.1.saturating_add(u32::from(interval.covers(truth)));
            self.forecast_squared_error += ((interval.median + 1.0) / (truth + 1.0)).ln().powi(2);
        }
        if let Some((peak_index, peak_onsets)) = peak(onsets)
            && peak_index > 0
            && peak_index.saturating_add(1) < onsets.len()
        {
            let peak_day = day_number(origin.saturating_add(peak_index).saturating_add(1));
            let peak_height = reporting_fraction * peak_onsets;
            self.peaks.push((
                forecast.peak_day.median - peak_day,
                (forecast.peak_height.median / peak_height).ln(),
                forecast.peak_day.covers(peak_day),
                forecast.peak_height.covers(peak_height),
            ));
        }
    }

    /// The fraction of assimilated days whose $\mathcal{R}_t$ interval covered the truth.
    fn reproduction_coverage(&self) -> f64 {
        f64::from(self.reproduction_days.1) / f64::from(self.reproduction_days.0)
    }

    /// The fraction of forecast days whose interval covered the reported cases.
    fn forecast_coverage(&self) -> f64 {
        f64::from(self.forecast_days.1) / f64::from(self.forecast_days.0)
    }
}

/// Everything accumulated over the runs.
#[derive(Debug)]
struct Experiment {
    /// The stochastic EnKF's, the EAKF's and the particle filter's scores.
    filters: [Score; 3],
    /// Run 0's data and forecasts, for the figure.
    run_zero: Option<RunZero>,
}

impl Experiment {
    /// Empty scores for `runs` runs that each assimilate `assimilated` days.
    fn new(runs: u32, assimilated: u32) -> Self {
        Self {
            filters: [
                Score::new(runs, assimilated),
                Score::new(runs, assimilated),
                Score::new(runs, assimilated),
            ],
            run_zero: None,
        }
    }

    /// Scores one run's forecasts against what happened after the forecast origin.
    fn score_forecasts(&mut self, forecasts: &[Forecast; 3], outbreak: &Outbreak, reporting_fraction: f64) {
        let origin = forecast_origin(outbreak.days.len());
        let window = outbreak.days.get(origin..).unwrap_or_default();
        let cases: Vec<f64> = window.iter().map(|day| day.cases).collect();
        let onsets: Vec<f64> = window.iter().map(|day| day.state.b).collect();
        let truth = Window {
            origin,
            cases: &cases,
            onsets: &onsets,
        };
        for (score, forecast) in self.filters.iter_mut().zip(forecasts) {
            score.add_forecast(forecast, &truth, reporting_fraction);
        }
    }
}

/// Run 0, for the figure.
#[derive(Clone, Debug)]
struct RunZero {
    /// The outbreak.
    outbreak: Outbreak,
    /// Each filter's forecast.
    forecasts: [Forecast; 3],
}

/// The last day assimilated in a run of `days` days.
fn forecast_origin(days: usize) -> usize {
    FORECAST_ORIGIN.min(days.saturating_sub(MINIMUM_HORIZON))
}

/// The truth over a forecast window.
#[derive(Clone, Copy, Debug)]
struct Window<'a> {
    /// The last day assimilated.
    origin: usize,
    /// The reported cases of each forecast day.
    cases: &'a [f64],
    /// The true onsets of each forecast day.
    onsets: &'a [f64],
}

/// A day number as a float, from its index.
fn day_number(day: usize) -> f64 {
    f64::from(u32::try_from(day).unwrap_or(u32::MAX))
}

/// The index and value of a series' maximum.
fn peak(series: &[f64]) -> Option<(usize, f64)> {
    series
        .iter()
        .copied()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1))
}

/// The predictive distribution of a forecast, from weighted sample trajectories of expected
/// reported cases: each day's cases with negative-binomial noise drawn on top, and the peak.
fn summarize_forecast(
    origin: usize,
    trajectories: &[(Vec<f64>, f64)],
    sensor: &CaseCounts,
    rng: &mut StdRng,
) -> Result<Forecast, Box<dyn Error>> {
    let horizon = trajectories.first().map_or(0, |(trajectory, _)| trajectory.len());
    let draw_weight = 1.0 / day_number(DRAWS_PER_MEMBER);
    let mut cases = Vec::with_capacity(horizon);
    for day in 0..horizon {
        let mut draws = Vec::with_capacity(trajectories.len().saturating_mul(DRAWS_PER_MEMBER));
        for (trajectory, weight) in trajectories {
            let expected = trajectory.get(day).copied().ok_or("short trajectory")?;
            for _ in 0..DRAWS_PER_MEMBER {
                let onsets = expected / sensor.parameters.reporting_fraction;
                draws.push((sensor.draw(onsets, rng)?, weight * draw_weight));
            }
        }
        cases.push(Interval::from_slice(&weighted_quantiles(&draws, &FORECAST_INTERVAL)));
    }
    let peaks: Vec<(usize, f64, f64)> = trajectories
        .iter()
        .filter_map(|(trajectory, weight)| peak(trajectory).map(|(index, height)| (index, height, *weight)))
        .collect();
    let peak_days: Vec<(f64, f64)> = peaks
        .iter()
        .map(|&(index, _, weight)| (day_number(origin.saturating_add(index).saturating_add(1)), weight))
        .collect();
    let peak_heights: Vec<(f64, f64)> = peaks.iter().map(|&(_, height, weight)| (height, weight)).collect();
    Ok(Forecast {
        cases,
        peak_day: Interval::from_slice(&weighted_quantiles(&peak_days, &FORECAST_INTERVAL)),
        peak_height: Interval::from_slice(&weighted_quantiles(&peak_heights, &FORECAST_INTERVAL)),
    })
}

/// One day of one run, for the CSV: the truth and the filters' forecast medians.
#[derive(Clone, Copy, Debug)]
struct Row {
    /// The day $k$.
    day: f64,
    /// The reported cases $z_k$.
    cases: f64,
    /// The true onsets $C_k$.
    onsets: f64,
    /// The true $\mathcal{R}_t$ at the start of day $k$.
    reproduction: f64,
    /// Each filter's forecast median of $z_k$, NaN while assimilating.
    forecasts: [f64; 3],
}

impl Row {
    /// The CSV header.
    const COLUMNS: [&str; 7] = [
        "day",
        "cases",
        "true_onsets",
        "true_rt",
        "enkf_forecast",
        "eakf_forecast",
        "pf_forecast",
    ];

    /// The CSV row.
    const fn values(&self) -> [f64; 7] {
        let [enkf_forecast, eakf_forecast, particle_forecast] = self.forecasts;
        [
            self.day,
            self.cases,
            self.onsets,
            self.reproduction,
            enkf_forecast,
            eakf_forecast,
            particle_forecast,
        ]
    }
}

/// An ensemble Kalman filter on the positive reals: its members in a `Vec`, and a seeded generator.
type Ensemble = EnsembleKalmanFilter<Positive<5>, EnsembleVec<Positive<5>>, StdRng>;
/// The particle filter of `epidemic`, on the chain-binomial state $(S, E, I, R, \beta, C)$.
type Particles = ParticleFilter<Vector6<f64>, ParticleVec<Vector6<f64>>, StdRng>;
/// Per member or particle, its expected reported cases on each forecast day, and its weight.
type Trajectories = Vec<(Vec<f64>, f64)>;

/// The models of `epidemic`, unchanged: the Gaussian pair for the ensembles and the count pair
/// for the particle filter.
struct Models {
    /// The SEIR mean flow and its noise, a `GaussianProcess`: the ensembles' process.
    flow: SeirFlow,
    /// The count's mean and variance, a `GaussianMeasurement`: the ensembles' measurement.
    expected: ExpectedCases,
    /// The chain binomial, a `SampleProcess`: the particle filter's process.
    chain: SeirChain,
    /// The exact count probability, a `Likelihood`: the particle filter's measurement.
    counts: CaseCounts,
}

// --8<-- [start:models]
/// Builds the models from the shared disease parameters.
const fn models(parameters: &Parameters) -> Models {
    let parameters = *parameters;
    Models {
        flow: SeirFlow { parameters },
        expected: ExpectedCases { parameters },
        chain: SeirChain { parameters },
        counts: CaseCounts { parameters },
    }
}
// --8<-- [end:models]

/// The filters of one run.
struct Filters {
    /// The stochastic EnKF: each member is updated on its own perturbed copy of the count.
    enkf: Ensemble,
    /// The ensemble adjustment Kalman filter: a deterministic update, one observation at a time.
    eakf: Ensemble,
    /// A particle filter with as many particles as the ensembles have members.
    particle: Particles,
}

impl Filters {
    /// Builds the three filters from one sample of the prior.
    fn new(scenario: &Scenario, parameters: &Parameters, rng: &mut StdRng) -> Result<Self, Box<dyn Error>> {
        // --8<-- [start:ensembles]
        // Every filter starts from the same 50 draws of the prior. An ensemble member is a point
        // of the positive reals; a particle is the full count state.
        let draws = (0..MEMBERS)
            .map(|_| scenario.draw_initial(parameters, rng))
            .collect::<Result<Vec<_>, _>>()?;
        let members: EnsembleVec<Positive<5>> = draws.iter().map(positive_compartments).collect::<Result<_, _>>()?;
        // The two ensemble filters differ only in the analysis, the way `update` moves the members.
        let enkf = EnsembleKalmanFilter::new(members.clone(), StdRng::from_rng(rng))?
            .with_analysis(Analysis::PerturbedObservations)
            .with_inflation(INFLATION)?;
        let eakf = EnsembleKalmanFilter::new(members, StdRng::from_rng(rng))?
            .with_analysis(Analysis::Adjustment)
            .with_inflation(INFLATION)?;
        // --8<-- [end:ensembles]
        let particles: ParticleVec<Vector6<f64>> = draws.iter().copied().map(Particle::new).collect();
        let particle = ParticleFilter::new(particles, StdRng::from_rng(rng))?;
        Ok(Self { enkf, eakf, particle })
    }

    /// One day with data: every filter fuses day $k$'s reported cases and is scored.
    ///
    /// `start` is the true state at the start of the day and `record` the day itself, with the
    /// true state at its end.
    fn assimilate(
        &mut self,
        models: &Models,
        parameters: &Parameters,
        index: usize,
        (start, record): (&Vector6<f64>, &Day),
        scores: &mut [Score; 3],
    ) -> Result<(), Box<dyn Error>> {
        let start_truth = positive_compartments(start)?;
        let start_reproduction = parameters.reproduction_number(start.a, start.x);
        let measurement = Vector1::new(record.cases);
        let (flow, expected) = (&models.flow, &models.expected);
        // --8<-- [start:assimilate]
        // Day k's onsets measure the state at the start of day k: update, then predict.
        for (filter, score) in [&mut self.enkf, &mut self.eakf].into_iter().zip(scores.iter_mut()) {
            // `update` calls `ExpectedCases::observe` on every member and `measurement_noise`
            // at the ensemble mean.
            let report = score.metrics.time(|| filter.update(expected, &measurement))?;
            // The belief is the members; its mean and covariance are computed on request.
            let (mean, covariance) = (filter.estimate()?, filter.covariance()?);
            score.metrics.record(index, &mean, &covariance, &start_truth, &report)?;
            let [median, lower, upper] = reproduction_interval(parameters, &mean, &covariance, STANDARD_SCORE);
            score.add_reproduction(&Interval { median, lower, upper }, start_reproduction);
            // `predict` draws each member's next state, Φ(x) ⊞ Lξ, through `SeirFlow`'s
            // `transition` and `process_noise`, then inflates the spread.
            filter.predict(flow, &())?;
        }
        // --8<-- [end:assimilate]

        // The particle filter, as in `epidemic`: predict through day k, then weigh by the count.
        let [_, _, particle_score] = scores;
        let particle_filter = &mut self.particle;
        particle_score.metrics.time(|| {
            particle_filter.predict(&models.chain, &())?;
            particle_filter
                .update(&models.counts, &record.cases)
                .map(|report| report.log_marginal_likelihood())
        })?;
        let weighted = weighted_particles(particle_filter);
        let (mean, covariance) = log_space_belief(&weighted)?;
        particle_score
            .metrics
            .record_estimate(index, &mean, &covariance, &positive_compartments(&record.state)?)?;
        let reproduction: Vec<(f64, f64)> = weighted
            .iter()
            .map(|(state, weight)| (parameters.reproduction_number(state.a, state.x), *weight))
            .collect();
        particle_score.add_reproduction(
            &Interval::from_slice(&weighted_quantiles(&reproduction, &REPRODUCTION_INTERVAL)),
            parameters.reproduction_number(record.state.a, record.state.x),
        );
        Ok(())
    }

    /// The days with no data: propagates every filter `horizon` days with no updates.
    ///
    /// Returns, for the EnKF, the EAKF and the particle filter, each member's expected reported
    /// cases on each forecast day, with the member's weight.
    fn forecast(
        self,
        models: &Models,
        parameters: &Parameters,
        horizon: usize,
    ) -> Result<[Trajectories; 3], Box<dyn Error>> {
        let Self {
            enkf,
            eakf,
            particle: mut particle_filter,
        } = self;
        let expected = &models.expected;
        // --8<-- [start:forecast]
        // Forecast: no updates and no inflation. The random walk on log β is how a filter learns β
        // from data; with no data there is nothing to learn, so each member keeps its own β, as in
        // Shaman and Karspeck. Same models, with the walk switched off.
        let held = Parameters {
            transmission_walk: 0.0,
            ..*parameters
        };
        let (flow, chain) = (SeirFlow { parameters: held }, SeirChain { parameters: held });
        let mut enkf = enkf.with_inflation(1.0)?;
        let mut eakf = eakf.with_inflation(1.0)?;
        // Day k's expected cases are h(x_{k-1}): record them, then predict.
        let mut ensemble_trajectories = [empty_trajectories(horizon), empty_trajectories(horizon)];
        let mut particle_trajectories = empty_trajectories(horizon);
        for _ in 0..horizon {
            for (filter, trajectories) in [&mut enkf, &mut eakf].into_iter().zip(ensemble_trajectories.iter_mut()) {
                for (member, trajectory) in filter.members().iter().zip(trajectories.iter_mut()) {
                    trajectory.push(expected.observe(member).x);
                }
                filter.predict(&flow, &())?;
            }
            particle_filter.predict(&chain, &())?;
            for (particle, trajectory) in particle_filter.belief().iter().zip(particle_trajectories.iter_mut()) {
                trajectory.push(parameters.reporting_fraction * particle.state.b);
            }
        }
        // --8<-- [end:forecast]
        // Ensemble members are equally likely. Particles keep the weights of the last update.
        let particle_weighted: Trajectories = particle_trajectories
            .into_iter()
            .zip(
                particle_filter
                    .belief()
                    .iter()
                    .map(|particle| particle.log_weight.exp()),
            )
            .collect();
        let [enkf_trajectories, eakf_trajectories] = ensemble_trajectories.map(equally_weighted);
        Ok([enkf_trajectories, eakf_trajectories, particle_weighted])
    }
}

/// One Monte Carlo run: assimilates the outbreak's reported cases up to the forecast origin with
/// every filter, then forecasts to its last day.
fn run_filters(
    models: &Models,
    parameters: &Parameters,
    outbreak: &Outbreak,
    rng: &mut StdRng,
    experiment: &mut Experiment,
) -> Result<[Forecast; 3], Box<dyn Error>> {
    let mut filters = Filters::new(&Scenario::NOMINAL, parameters, rng)?;

    // 1. Assimilate: one update and one predict per day, up to the forecast origin.
    let assimilated = forecast_origin(outbreak.days.len());
    for (index, record) in outbreak.days.iter().take(assimilated).enumerate() {
        let start = outbreak.start_of(index.saturating_add(1)).ok_or("missing day")?;
        filters.assimilate(models, parameters, index, (start, record), &mut experiment.filters)?;
    }

    // 2. Forecast: predicts only, to the end of the run.
    let horizon = outbreak.days.len().saturating_sub(assimilated);
    let [enkf, eakf, particle] = filters.forecast(models, parameters, horizon)?;

    // 3. Summarize: add the count noise to each member's expected cases, and find the peak.
    Ok([
        summarize_forecast(assimilated, &enkf, &models.counts, rng)?,
        summarize_forecast(assimilated, &eakf, &models.counts, rng)?,
        summarize_forecast(assimilated, &particle, &models.counts, rng)?,
    ])
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 20,
        steps: 180,
        figure: false,
    })?;
    let parameters = Parameters::NOMINAL;
    let scenario = Scenario::NOMINAL;
    let models = models(&parameters);
    let days = usize::try_from(options.steps)?;
    let assimilated = forecast_origin(days);
    // The same truth generator and seed as `epidemic`, so the outbreaks are the same.
    let mut truth_rng = StdRng::seed_from_u64(options.seed);
    let mut filter_rng = StdRng::seed_from_u64(options.seed.wrapping_add(2));
    let mut experiment = Experiment::new(options.runs, u32::try_from(assimilated)?);
    for run in 0..options.runs {
        let outbreak = scenario.simulate(&parameters, days, &mut truth_rng)?;
        let forecasts = run_filters(&models, &parameters, &outbreak, &mut filter_rng, &mut experiment)?;
        experiment.score_forecasts(&forecasts, &outbreak, parameters.reporting_fraction);
        write_csv(run, &parameters, &outbreak, &forecasts)?;
        if run == 0 {
            experiment.run_zero = Some(RunZero { outbreak, forecasts });
        }
    }

    println!("Assimilating days 1-{assimilated} with {MEMBERS} members or particles each");
    println!("{}", Summary::HEADER);
    for (name, score) in NAMES.iter().zip(&experiment.filters) {
        println!("{}", score.metrics.summary(name));
    }
    print_scores(&experiment, days);
    if options.figure {
        for path in figures(&experiment)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, options.runs)
}

/// One empty case trajectory per member, each with room for `horizon` days.
fn empty_trajectories(horizon: usize) -> Vec<Vec<f64>> {
    (0..MEMBERS).map(|_| Vec::with_capacity(horizon)).collect()
}

/// Pairs each ensemble member's trajectory with the equal weight $1 / N$.
fn equally_weighted(trajectories: Vec<Vec<f64>>) -> Trajectories {
    let member_weight = 1.0 / day_number(MEMBERS);
    trajectories
        .into_iter()
        .map(|trajectory| (trajectory, member_weight))
        .collect()
}

/// The particle filter's states and normalized weights.
fn weighted_particles<R: rand::Rng>(
    filter: &ParticleFilter<Vector6<f64>, ParticleVec<Vector6<f64>>, R>,
) -> Vec<(Vector6<f64>, f64)> {
    filter
        .belief()
        .iter()
        .map(|particle| (particle.state, particle.log_weight.exp()))
        .collect()
}

/// Writes one run's CSV: the truth, and each filter's forecast medians.
fn write_csv(
    run: u32,
    parameters: &Parameters,
    outbreak: &Outbreak,
    forecasts: &[Forecast; 3],
) -> Result<(), Box<dyn Error>> {
    let mut csv = Csv::create("epidemic_enkf", &format!("run-{run}.csv"), &Row::COLUMNS)?;
    for (index, record) in outbreak.days.iter().enumerate() {
        let start = outbreak.start_of(index.saturating_add(1)).ok_or("missing day")?;
        let forecast_median = |forecast: &Forecast| {
            index
                .checked_sub(forecast_origin(outbreak.days.len()))
                .and_then(|offset| forecast.cases.get(offset))
                .map_or(f64::NAN, |interval| interval.median)
        };
        let row = Row {
            day: record.day,
            cases: record.cases,
            onsets: record.state.b,
            reproduction: parameters.reproduction_number(start.a, start.x),
            forecasts: forecasts.each_ref().map(forecast_median),
        };
        csv.row(&row.values())?;
    }
    csv.finish()?;
    Ok(())
}

/// The mean of a sample.
fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0.0), |(sum, count), value| (sum + value, count + 1.0));
    sum / count
}

/// Prints the assimilation and forecast scores of every filter.
fn print_scores(experiment: &Experiment, days: usize) {
    println!(
        "\nAssimilation (days 1-{}): R_t 95% interval coverage and RMS error of log R_t",
        forecast_origin(days)
    );
    for (name, score) in NAMES.iter().zip(&experiment.filters) {
        println!(
            "  {name:<5} coverage {:>5.1}%   log error {:.3}",
            100.0 * score.reproduction_coverage(),
            (score.reproduction_squared_error / f64::from(score.reproduction_days.0)).sqrt(),
        );
    }
    println!(
        "\nForecast (days {}-{days}, no updates): reported cases, 90% intervals with negative-binomial noise",
        forecast_origin(days).saturating_add(1)
    );
    println!(
        "  filter  coverage  log error   runs with peak in window   peak day error   peak height log error   peak intervals cover (day, height)"
    );
    for (name, score) in NAMES.iter().zip(&experiment.filters) {
        let count = score.peaks.len();
        let fraction = |covered: usize| 100.0 * day_number(covered) / day_number(count);
        println!(
            "  {name:<6} {:>7.1}%  {:>9.3}   {count:>24}   {:>+9.1} ± {:<4.1}   {:>+12.3} ± {:<6.3}   {:>5.0}%, {:>3.0}%",
            100.0 * score.forecast_coverage(),
            (score.forecast_squared_error / f64::from(score.forecast_days.0)).sqrt(),
            mean(score.peaks.iter().map(|peak| peak.0)),
            mean(score.peaks.iter().map(|peak| peak.0.abs())),
            mean(score.peaks.iter().map(|peak| peak.1)),
            mean(score.peaks.iter().map(|peak| peak.1.abs())),
            fraction(score.peaks.iter().filter(|peak| peak.2).count()),
            fraction(score.peaks.iter().filter(|peak| peak.3).count()),
        );
    }
    println!(
        "  (peak errors: mean signed error ± mean absolute error, over runs whose true peak is inside the window)"
    );
}

/// The figure: run 0's reported cases, true incidence, and each filter's forecast.
fn figures(experiment: &Experiment) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let Some(run_zero) = &experiment.run_zero else {
        return Ok(Vec::new());
    };
    let days = &run_zero.outbreak.days;
    let forecast_days = days.get(forecast_origin(days.len())..).unwrap_or_default();
    let [enkf, eakf, particle] = &run_zero.forecasts;
    let reporting_fraction = Parameters::NOMINAL.reporting_fraction;
    let medians = |forecast: &Forecast| -> Vec<(f64, f64)> {
        forecast_days
            .iter()
            .zip(&forecast.cases)
            .map(|(day, interval)| (day.day, interval.median))
            .collect()
    };
    let forecast = Figure::new("day", "reported cases")
        .band(
            "EAKF 90% forecast",
            Color::Blue,
            forecast_days
                .iter()
                .zip(&eakf.cases)
                .map(|(day, interval)| (day.day, interval.lower, interval.upper)),
        )
        .dots("reported", Color::Grey, days.iter().map(|day| (day.day, day.cases)))
        .line(
            "true expected cases, ρ C",
            Color::Black,
            days.iter().map(|day| (day.day, reporting_fraction * day.state.b)),
        )
        .line("EAKF median", Color::Blue, medians(eakf))
        .line("EnKF median", Color::Green, medians(enkf))
        .line("PF median", Color::Orange, medians(particle))
        .save("epidemic_forecast")?;
    Ok(vec![forecast])
}

/// Fails if an ensemble filter's $\mathcal{R}_t$ or forecast intervals cover the truth too rarely,
/// or its mean NEES over the assimilated days leaves its bounds.
fn check(experiment: &Experiment, runs: u32) -> Result<(), Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    for (name, score) in NAMES.iter().zip(&experiment.filters).take(2) {
        let coverage = score.reproduction_coverage();
        if coverage.is_nan() || coverage < MINIMUM_COVERAGE {
            return Err(format!(
                "{name} R_t intervals cover the truth on {:.1}% of days, below {:.0}%",
                100.0 * coverage,
                100.0 * MINIMUM_COVERAGE
            )
            .into());
        }
        let forecast = score.forecast_coverage();
        if score.forecast_days.0 > 0 && forecast < MINIMUM_FORECAST_COVERAGE {
            return Err(format!(
                "{name} forecast intervals cover the cases on {:.1}% of days, below {:.0}%",
                100.0 * forecast,
                100.0 * MINIMUM_FORECAST_COVERAGE
            )
            .into());
        }
        let nees = score.metrics.summary(name).nees.mean;
        if !(lower..=upper).contains(&nees) {
            return Err(format!("{name} mean NEES {nees:.3} outside [{lower:.3}, {upper:.3}]").into());
        }
    }
    Ok(())
}
