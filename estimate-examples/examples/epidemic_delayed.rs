//! The SEIR outbreak of `epidemic` with delayed and backfilled case reports: the rollback wrapper
//! over the #32 particle filter, against two ways of ignoring the delay and an oracle.
//!
//! A case with onset on day $k$ is reported $d \in \lbrace 0, \dots, D \rbrace$ days later with
//! probability $\pi_d$ (a gamma delay with mean 4 days, rounded to whole days, $D = 14$), so the
//! count for a recent day keeps growing for two weeks. Each increment
//! $\Delta z_{k,d} \sim \operatorname{Poisson}(\rho\, \pi_d\, C_k)$ is a separate measurement of
//! the state on day $k$ that arrives on day $k + d$, and the increments arriving on one day come in
//! a random order, so reports for day $k$ often arrive after reports for later days. Four
//! strategies see identical reports and start from the same particle filter:
//!
//! - **as reported** treats each recent day's count so far as complete;
//! - **complete days** fuses only the days whose reports are complete, $t - D$ and earlier, and
//!   forecasts the last $D$ days with no reports;
//! - **rollback** (`fusion::Rollback`) takes each day's increments as one batch: it restores the
//!   belief at the oldest onset day among them, and replays every later step, applying each
//!   $\Delta z_{k,d}$ at day $k$;
//! - **oracle** gets every report for day $k$ on day $k$, the unattainable best case.
//!
//! See `docs/examples/epidemic.md`.
//!
//! # The models
//!
//! The process is the chain binomial of `epidemic`, unchanged. The measurement model is new: a
//! count of reports for one onset day over a range of delays. Both are defined in
//! `estimate-examples/src/epidemic.rs`. What this file adds is the glue that tells the rollback
//! wrapper how to drive a filter with them.
//!
//! | Model | What it is | Traits it implements | Where |
//! |---|---|---|---|
//! | `SeirChain` | the chain binomial on counts $(S, E, I, R, \beta, C)$ | `ProcessModel` (no input), `SampleProcess` (`sample`) | `src/epidemic.rs` |
//! | `DelayedReports` | the Poisson probability of a count of reports with delays $d_1$ to $d_2$ | `MeasurementModel` (`Z = Reports`), `Likelihood` (`log_likelihood`) | `src/epidemic.rs` |
//! | `Reports` | the measurement: a count and the delays it covers | none: a `Likelihood` puts no demands on its measurement type | `src/epidemic.rs` |
//! | `ReportingDelay` | the delay distribution $\pi_d$; also draws the simulated reports | none: a parameter of `DelayedReports` | `src/epidemic.rs` |
//! | `Surveillance` | one predict and one update of the particle filter, for rollback to replay | `fusion::Models` (`predict`, `update`) | this file |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Surveillance` | the process and measurement models, and how a filter is stepped with them |
//! | `rollback_capacity` | how many steps of history $D$ days of late reports need |
//! | `Setup` | the parameters, prior, delay and models every run shares |
//! | `Reporting` | one run's simulated reports, and the day each arrives |
//! | `Filters` | the filters of one run; `Filters::draw` starts them all from one prior sample |
//! | `Filters::step` | one day of the oracle and of rollback |
//! | `Filters::naive` | one day of the two strategies that ignore the delay |
//! | `Filters::refilter`, `Filters::backfill` | the two exactness checks on rollback |
//! | `Scores`, `Experiment` | each strategy's scores; `Experiment::score_day` scores one day |
//! | `run_outbreak` | one Monte Carlo run: every strategy over one outbreak, a day at a time |
//! | `main` | runs every outbreak, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example epidemic_delayed`. It prints the
//! harness summary for each strategy (scored in log space at the present), $\mathcal{R}_t$ by
//! phase of the outbreak, the nowcast error over the last $D$ days, and the rollback's runtime
//! and memory. It writes one CSV per run under `target/examples/epidemic_delayed/`, and
//! `--figure` redraws `docs/examples/figures/epidemic_delayed_*.svg`. It exits with an error if
//! rollback does not end a run on the oracle's particles, or does not equal a re-filter of the
//! last $D$ days on any day, if no report arrives out of order, if rollback's mean NEES or
//! $\mathcal{R}_t$ coverage is off, if treating partial counts as complete does not bias
//! $\mathcal{R}_t$ low during growth, or if rollback's nowcast is not the best causal one.

use std::error::Error;
use std::mem::size_of;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::filter::{Filter, Predict, Update};
use estimate::fusion::{Models, Rollback};
use estimate::particle::{Particle, ParticleFilter, ParticleReport};
use estimate_examples::epidemic::{
    DelayedReports, Outbreak, Parameters, ReportingDelay, Reports, Scenario, SeirChain, log_space_belief,
    positive_compartments, weighted_quantiles,
};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::{Csv, MonteCarlo, Options, Summary};
use nalgebra::Vector6;
use rand::SeedableRng;
use rand::rngs::{StdRng, Xoshiro256PlusPlus};
use rand::seq::SliceRandom;

/// Particles per filter.
///
/// Rollback's cost is linear in the particle count: each snapshot is a copy of the particles, and
/// each replayed predict draws every particle. With 1000 particles $\mathcal{R}_t$ and the nowcast
/// are no better than with 500, at twice the cost. Neither count makes the cloud consistent in the
/// compartments under the sharp Poisson likelihood (the oracle's NEES is far above its bounds at
/// both), which is why the checks are on coverage instead.
const PARTICLES: usize = 500;
/// The longest reporting delay $D$, in days.
const LONGEST_DELAY: usize = 14;
/// The reporting delay's gamma shape $a$.
const DELAY_SHAPE: u32 = 2;
/// The reporting delay's gamma scale $\theta$, in days: a mean of $a \theta = 4$ days.
const DELAY_SCALE: f64 = 2.0;
/// Rollback's history, from [`rollback_capacity`].
const HISTORY: usize = rollback_capacity(LONGEST_DELAY);
/// Offset from the seed for the reports, so they do not share the truth's draws.
const REPORT_SEED_OFFSET: u64 = 0x5eed_0033;
/// The probabilities of the median and of a 95% interval's ends.
const INTERVAL: [f64; 3] = [0.5, 0.025, 0.975];
/// The largest difference between rollback and the oracle, or rollback and its re-filter, that
/// counts as equal: none. Each snapshot carries the filter's random number generator, so a replay
/// draws the same numbers and does the same arithmetic in the same order.
const EXACT_TOLERANCE: f64 = 0.0;
/// Rollback's $\mathcal{R}_t$ intervals, and its intervals for the onsets of the last $D$ days, must
/// cover the truth at least this often.
///
/// Both cover more than 90% over the default 180 days. The weeks after the intervention, which the
/// random walk on $\log\beta$ takes about two weeks to follow, are a larger share of a short run.
const MINIMUM_COVERAGE: f64 = 0.8;
/// During growth, treating partial counts as complete must bias $\log\mathcal{R}_t$ by at least this
/// much below the truth (a 10% underestimate).
const MINIMUM_GROWTH_BIAS: f64 = 0.1;
/// The day whose nowcast the figure shows, in the growth phase; the last day if the run is shorter.
const NOWCAST_DAY: usize = 60;
/// Days before the figure's nowcast day that it shows.
const NOWCAST_CONTEXT: usize = 35;
/// A count of zero is read as one half in log errors, as in `epidemic`.
const COUNT_FLOOR: f64 = 0.5;
/// The phases of the outbreak, as `(name, first day, last day)`, as in `epidemic`.
const PHASES: [(&str, f64, f64); 4] = [
    ("early (days 1-30)", 1.0, 30.0),
    ("growth (31-69)", 31.0, 69.0),
    ("intervention (70-90)", 70.0, 90.0),
    ("late (91+)", 91.0, f64::INFINITY),
];
/// The strategies' names, in printing order.
const STRATEGIES: [&str; 4] = ["as reported", "complete days", "rollback", "oracle"];
/// The phase in which treating partial counts as complete must bias $\mathcal{R}_t$ low.
const GROWTH_PHASE: usize = 1;

/// The particle filter of #32, on the chain-binomial state $(S, E, I, R, \beta, C)$.
///
/// Rollback snapshots the filter by cloning it, random number generator included, so the generator
/// must be `Clone`. `StdRng` is not; xoshiro256++ is, and its output is portable.
type ParticleFilterSeir = ParticleFilter<Vector6<f64>, Vec<Particle<Vector6<f64>, f64>>, Xoshiro256PlusPlus>;

// --8<-- [start:models]
/// How the rollback wrapper predicts and updates the particle filter: the #32 chain binomial, and
/// one report increment per update.
#[derive(Clone, Debug)]
struct Surveillance {
    /// The chain-binomial SEIR process, a `SampleProcess`.
    chain: SeirChain,
    /// Poisson report increments by delay, a `Likelihood`.
    reports: DelayedReports,
}

// `fusion::Models` is not a model of the outbreak. It tells `Rollback` how to step the filter it
// wraps, so that it can repeat those steps when a late report arrives. The two methods are the
// same calls the oracle makes directly.
impl Models<ParticleFilterSeir> for Surveillance {
    type Input = ();
    type Measurement = Reports;
    type Report = ParticleReport<f64>;

    fn predict(&self, filter: &mut ParticleFilterSeir, _input: &()) -> Result<(), FilterError> {
        filter.predict(&self.chain, &())
    }

    fn update(&self, filter: &mut ParticleFilterSeir, reports: &Reports) -> Result<Self::Report, FilterError> {
        filter.update(&self.reports, reports)
    }
}
// --8<-- [end:models]

// --8<-- [start:sizing]
/// Rollback history for reports up to $D$ days late: every step after the oldest onset day that
/// can still receive a report.
///
/// On day $t$ the last reports for day $t - D$ arrive, so the history must reach back to the state
/// just after day $t - D$: the $D$ predicts since, and the increments already in for days
/// $t - D + 1, \dots, t$, of which there are $D, D - 1, \dots, 1$.
///
/// ```math
/// N = \underbrace{D}_{\text{predicts}} + \underbrace{1 + 2 + \dots + D}_{\text{increments}}
///   = \frac{D (D + 3)}{2}
/// ```
const fn rollback_capacity(longest_delay: usize) -> usize {
    longest_delay
        .saturating_mul(longest_delay.saturating_add(3))
        .saturating_div(2)
}
// --8<-- [end:sizing]

/// A day count as a float.
fn as_float(count: usize) -> f64 {
    u32::try_from(count).map_or(f64::NAN, f64::from)
}

/// One run's reports: every increment, and when each arrives.
#[derive(Debug)]
struct Reporting {
    /// `increments[k - 1][d]` is $\Delta z_{k,d}$, the reports for onset day $k$ that arrive $d$
    /// days later.
    increments: Vec<Vec<f64>>,
    /// `arrivals[t - 1]` lists the increments arriving on day $t$, as (onset day, delay), in the
    /// order they arrive. Days $1, \dots, K + D$.
    arrivals: Vec<Vec<(usize, usize)>>,
    /// The increments that arrived after a report for a later onset day.
    out_of_order: u32,
    /// Every increment.
    total: u32,
}

impl Reporting {
    /// Draws the reports for an outbreak.
    fn simulate(
        outbreak: &Outbreak,
        parameters: &Parameters,
        delay: &ReportingDelay,
        rng: &mut StdRng,
    ) -> Result<Self, Box<dyn Error>> {
        // --8<-- [start:simulate]
        // Increment Δz_{k,d} arrives on day k + d; those arriving on one day come in a random order.
        let days = outbreak.days.len();
        let mut arrivals = vec![Vec::new(); days.saturating_add(delay.longest())];
        let mut increments = Vec::with_capacity(days);
        for (index, record) in outbreak.days.iter().enumerate() {
            let onset = index.saturating_add(1);
            let counts = delay.draw(parameters.reporting_fraction * record.state.b, rng)?;
            for lag in 0..counts.len() {
                arrivals
                    .get_mut(index.saturating_add(lag))
                    .ok_or("a report arrives after reporting ends")?
                    .push((onset, lag));
            }
            increments.push(counts);
        }
        for day in &mut arrivals {
            day.shuffle(rng);
        }
        // --8<-- [end:simulate]
        let (mut latest, mut out_of_order, mut total) = (0, 0_u32, 0_u32);
        for &(onset, _) in arrivals.iter().flatten() {
            out_of_order = out_of_order.saturating_add(u32::from(onset < latest));
            latest = latest.max(onset);
            total = total.saturating_add(1);
        }
        Ok(Self {
            increments,
            arrivals,
            out_of_order,
            total,
        })
    }

    /// The increment $\Delta z_{k,d}$ for onset day `onset` and delay `delay`.
    fn increment(&self, onset: usize, delay: usize) -> Result<Reports, Box<dyn Error>> {
        let count = onset
            .checked_sub(1)
            .and_then(|index| self.increments.get(index))
            .and_then(|counts| counts.get(delay))
            .ok_or("no such report")?;
        Ok(Reports::increment(delay, *count))
    }

    /// The reports for onset day `onset` that arrived by day `day`, $\sum_{d \le t - k} \Delta z_{k,d}$.
    fn reported_by(&self, onset: usize, day: usize) -> f64 {
        let lags = day.saturating_sub(onset).saturating_add(1);
        onset
            .checked_sub(1)
            .and_then(|index| self.increments.get(index))
            .map_or(0.0, |counts| counts.iter().take(lags).sum())
    }

    /// The increments, as (onset day, delay), that arrive on day `day`.
    fn arriving(&self, day: usize) -> &[(usize, usize)] {
        day.checked_sub(1)
            .and_then(|index| self.arrivals.get(index))
            .map_or(&[], Vec::as_slice)
    }

    /// The increments that arrive on day `day`, each stamped with its onset day, in the order
    /// they arrive: one batch for `Rollback::update_batch`.
    fn batch(&self, day: usize) -> Result<Vec<(Reports, usize)>, Box<dyn Error>> {
        self.arriving(day)
            .iter()
            .map(|&(onset, delay)| Ok((self.increment(onset, delay)?, onset)))
            .collect()
    }
}

/// A median and 95% interval.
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
    /// The weighted median and 95% interval of `(value, weight)` samples.
    fn of(samples: &[(f64, f64)]) -> Result<Self, Box<dyn Error>> {
        let [median, lower, upper]: [f64; 3] = weighted_quantiles(samples, &INTERVAL)
            .try_into()
            .map_err(|_| "quantiles")?;
        Ok(Self { median, lower, upper })
    }

    /// Whether the interval contains `truth`.
    fn covers(&self, truth: f64) -> bool {
        self.lower <= truth && truth <= self.upper
    }

    /// The interval scaled by `factor`.
    fn scaled(&self, factor: f64) -> Self {
        Self {
            median: self.median * factor,
            lower: self.lower * factor,
            upper: self.upper * factor,
        }
    }
}

/// What the scores need from a particle set: the onsets $C$ and $\mathcal{R}_t$.
#[derive(Clone, Copy, Debug)]
struct Snapshot {
    /// The onsets $C$.
    onsets: Interval,
    /// $\mathcal{R}_t = \beta S / (\gamma N)$.
    reproduction: Interval,
}

impl Snapshot {
    /// The snapshot of a particle filter.
    fn of(parameters: &Parameters, filter: &ParticleFilterSeir) -> Result<Self, Box<dyn Error>> {
        let reproduction: Vec<(f64, f64)> = filter
            .belief()
            .iter()
            .map(|particle| {
                (
                    parameters.reproduction_number(particle.state.a, particle.state.x),
                    particle.log_weight.exp(),
                )
            })
            .collect();
        Ok(Self {
            onsets: onsets(filter)?,
            reproduction: Interval::of(&reproduction)?,
        })
    }
}

/// The median and 95% interval of a particle filter's onsets $C$.
fn onsets(filter: &ParticleFilterSeir) -> Result<Interval, Box<dyn Error>> {
    let samples: Vec<(f64, f64)> = filter
        .belief()
        .iter()
        .map(|particle| (particle.state.b, particle.log_weight.exp()))
        .collect();
    Interval::of(&samples)
}

/// The log error of an estimate, $\log(\hat c / c)$, with zero counts read as [`COUNT_FLOOR`].
fn log_error(estimate: f64, truth: f64) -> f64 {
    (estimate.max(COUNT_FLOOR) / truth.max(COUNT_FLOOR)).ln()
}

/// Log errors and interval coverage, accumulated.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    /// Estimates scored.
    count: u32,
    /// Estimates whose interval covered the truth.
    covered: u32,
    /// The sum of the log errors.
    error: f64,
    /// The sum of the squared log errors.
    squared_error: f64,
}

impl Tally {
    /// Adds one estimate: its interval, its log error and the truth.
    fn add(&mut self, interval: &Interval, error: f64, truth: f64) {
        self.count = self.count.saturating_add(1);
        self.covered = self.covered.saturating_add(u32::from(interval.covers(truth)));
        self.error += error;
        self.squared_error += error.powi(2);
    }

    /// Adds another tally.
    fn merge(&mut self, other: &Self) {
        self.count = self.count.saturating_add(other.count);
        self.covered = self.covered.saturating_add(other.covered);
        self.error += other.error;
        self.squared_error += other.squared_error;
    }

    /// The mean log error: the bias, negative when the estimates are low.
    fn bias(&self) -> f64 {
        self.error / f64::from(self.count)
    }

    /// The RMS log error.
    fn rms(&self) -> f64 {
        (self.squared_error / f64::from(self.count)).sqrt()
    }

    /// The fraction of intervals that covered the truth.
    fn coverage(&self) -> f64 {
        f64::from(self.covered) / f64::from(self.count)
    }
}

/// The sum of a strategy's tallies.
fn total(tallies: &[Tally]) -> Tally {
    tallies.iter().fold(Tally::default(), |mut sum, tally| {
        sum.merge(tally);
        sum
    })
}

/// One strategy's scores.
#[derive(Debug)]
struct Scores {
    /// The harness metrics of the present belief, in log space, and the runtime per day.
    harness: MonteCarlo,
    /// $\mathcal{R}_t$ at the present, by phase.
    phases: [Tally; PHASES.len()],
    /// The nowcast of the onsets $C_k$ over the last $D$ days, by lag $t - k$.
    lags: [Tally; LONGEST_DELAY],
    /// Days on which the particles had collapsed onto one state, left out of the NEES.
    collapsed: u32,
}

impl Scores {
    /// Empty scores.
    fn new(options: &Options) -> Self {
        Self {
            harness: MonteCarlo::new(options.runs, options.steps),
            phases: [Tally::default(); PHASES.len()],
            lags: [Tally::default(); LONGEST_DELAY],
            collapsed: 0,
        }
    }

    /// Scores the present belief on day `day` against the truth.
    fn present(
        &mut self,
        parameters: &Parameters,
        filter: &ParticleFilterSeir,
        snapshot: &Snapshot,
        day: usize,
        truth: &Vector6<f64>,
    ) -> Result<(), Box<dyn Error>> {
        let weighted: Vec<(Vector6<f64>, f64)> = filter
            .belief()
            .iter()
            .map(|particle| (particle.state, particle.log_weight.exp()))
            .collect();
        let (mean, covariance) = log_space_belief(&weighted)?;
        // A cloud resampled down to copies of one particle has no covariance, and no NEES.
        match self.harness.record_estimate(
            day.saturating_sub(1),
            &mean,
            &covariance,
            &positive_compartments(truth)?,
        ) {
            Err(FilterError::NotPositiveDefinite) => self.collapsed = self.collapsed.saturating_add(1),
            result => result?,
        }
        let reproduction = parameters.reproduction_number(truth.a, truth.x);
        let day = as_float(day);
        if let Some(phase) = PHASES
            .iter()
            .position(|&(_, first, last)| (first..=last).contains(&day))
            .and_then(|phase| self.phases.get_mut(phase))
        {
            phase.add(
                &snapshot.reproduction,
                (snapshot.reproduction.median / reproduction).ln(),
                reproduction,
            );
        }
        Ok(())
    }

    /// Scores the nowcast of the onset days `first`, `first + 1`, ..., up to the present `day`.
    fn nowcast(&mut self, window: &[Interval], first: usize, day: usize, outbreak: &Outbreak) {
        for (onset, estimate) in (first..=day).zip(window) {
            let lag = day.saturating_sub(onset);
            let truth = onset
                .checked_sub(1)
                .and_then(|index| outbreak.days.get(index))
                .map_or(f64::NAN, |record| record.state.b);
            if let Some(tally) = self.lags.get_mut(lag) {
                tally.add(estimate, log_error(estimate.median, truth), truth);
            }
        }
    }
}

/// One day of run 0, for the figures and the CSV.
#[derive(Clone, Copy, Debug)]
struct DayRecord {
    /// The day $t$.
    day: f64,
    /// The true $\mathcal{R}_t$ at the end of day $t$.
    truth: f64,
    /// The true onsets $C_t$.
    onsets: f64,
    /// The reports for day $t$ that arrived on day $t$, $\Delta z_{t,0}$.
    same_day: f64,
    /// Each strategy's present belief.
    snapshots: [Snapshot; 4],
}

impl DayRecord {
    /// The CSV header.
    const COLUMNS: [&str; 20] = [
        "day",
        "true_rt",
        "true_onsets",
        "reported_same_day",
        "as_reported_rt",
        "as_reported_rt_lower",
        "as_reported_rt_upper",
        "as_reported_onsets",
        "complete_days_rt",
        "complete_days_rt_lower",
        "complete_days_rt_upper",
        "complete_days_onsets",
        "rollback_rt",
        "rollback_rt_lower",
        "rollback_rt_upper",
        "rollback_onsets",
        "oracle_rt",
        "oracle_rt_lower",
        "oracle_rt_upper",
        "oracle_onsets",
    ];

    /// The CSV row.
    fn row(&self) -> Vec<f64> {
        let mut row = vec![self.day, self.truth, self.onsets, self.same_day];
        for snapshot in &self.snapshots {
            row.extend([
                snapshot.reproduction.median,
                snapshot.reproduction.lower,
                snapshot.reproduction.upper,
                snapshot.onsets.median,
            ]);
        }
        row
    }
}

/// The nowcast on one day of run 0, for the figure.
#[derive(Clone, Debug)]
struct Nowcast {
    /// The present, day $t$.
    day: usize,
    /// For onset days $1, \dots, t$: the true onsets, the reports in by day $t$, and the oracle's
    /// onsets on that day.
    onsets: Vec<(f64, f64, Interval)>,
    /// The onsets for days $t - D + 1, \dots, t$ by as reported, complete days and rollback.
    windows: [Vec<Interval>; 3],
}

/// Everything accumulated over the runs.
#[derive(Debug)]
struct Experiment {
    /// Treating each day's count so far as complete.
    as_reported: Scores,
    /// Complete days only, forecast to the present.
    complete_days: Scores,
    /// The rollback wrapper.
    rollback: Scores,
    /// Every report on its onset day.
    oracle: Scores,
    /// Increments that arrived after a report for a later onset day, and all increments.
    out_of_order: (u32, u32),
    /// Predicts the rollback replayed, and the days it ran.
    replayed: (usize, usize),
    /// The largest difference between rollback and the oracle once every report is in.
    final_difference: f64,
    /// The largest difference, on any day, between rollback and a re-filter of the last $D$ days.
    daily_difference: f64,
    /// Per run, $\log(\hat{\mathcal{R}}_t / \hat{\mathcal{R}}_t^{\text{oracle}})$ at the end, for an
    /// oracle with another random number generator: the Monte Carlo error of one filter.
    reseeded: Vec<f64>,
    /// The longest history rollback held.
    longest_history: usize,
    /// Run 0's days.
    run_zero: Vec<DayRecord>,
    /// Run 0's nowcast on [`NOWCAST_DAY`].
    nowcast: Option<Nowcast>,
}

/// One strategy's estimate on day $t$, as the scores need it.
#[derive(Clone, Copy, Debug)]
struct Estimate<'run> {
    /// The strategy's filter at the present, day $t$.
    present: &'run ParticleFilterSeir,
    /// Its onsets $C_k$ for the recent days $t - D + 1, \dots, t$, oldest first.
    window: &'run [Interval],
}

impl Experiment {
    /// Empty scores for the runs the options ask for.
    fn new(options: &Options) -> Self {
        Self {
            as_reported: Scores::new(options),
            complete_days: Scores::new(options),
            rollback: Scores::new(options),
            oracle: Scores::new(options),
            out_of_order: (0, 0),
            replayed: (0, 0),
            final_difference: 0.0,
            daily_difference: 0.0,
            reseeded: Vec::new(),
            longest_history: 0,
            run_zero: Vec::new(),
            nowcast: None,
        }
    }

    /// Scores every strategy on day `day`: its present belief against the true state, and its
    /// nowcast of the last $D$ days against the true onsets.
    ///
    /// `estimates` is in [`STRATEGIES`] order. Returns each strategy's present $\mathcal{R}_t$ and
    /// onsets, for the CSV and the figures.
    fn score_day(
        &mut self,
        parameters: &Parameters,
        outbreak: &Outbreak,
        day: usize,
        estimates: [Estimate<'_>; 4],
    ) -> Result<[Snapshot; 4], Box<dyn Error>> {
        let truth = day
            .checked_sub(1)
            .and_then(|index| outbreak.days.get(index))
            .ok_or("missing day")?;
        let last_complete = day.saturating_sub(LONGEST_DELAY);
        let [first, second, third, fourth] = estimates;
        let snapshots = [
            Snapshot::of(parameters, first.present)?,
            Snapshot::of(parameters, second.present)?,
            Snapshot::of(parameters, third.present)?,
            Snapshot::of(parameters, fourth.present)?,
        ];
        let scores = [
            &mut self.as_reported,
            &mut self.complete_days,
            &mut self.rollback,
            &mut self.oracle,
        ];
        for (((scores, estimate), snapshot), name) in scores.into_iter().zip(estimates).zip(&snapshots).zip(STRATEGIES)
        {
            scores
                .present(parameters, estimate.present, snapshot, day, &truth.state)
                .map_err(|error| format!("{name}, day {day}: {error}"))?;
            // Only full windows of D days are scored.
            if last_complete >= 1 {
                scores.nowcast(estimate.window, last_complete.saturating_add(1), day, outbreak);
            }
        }
        Ok(snapshots)
    }

    /// The strategies in printing order, with their names.
    const fn strategies(&self) -> [(&'static str, &Scores); 4] {
        let [as_reported, complete_days, rollback, oracle] = STRATEGIES;
        [
            (as_reported, &self.as_reported),
            (complete_days, &self.complete_days),
            (rollback, &self.rollback),
            (oracle, &self.oracle),
        ]
    }
}

/// The models and prior shared by every run.
#[derive(Debug)]
struct Setup {
    /// The disease parameters.
    parameters: Parameters,
    /// The outbreak and prior.
    scenario: Scenario,
    /// The reporting delay.
    delay: ReportingDelay,
    /// The process and report models.
    models: Surveillance,
}

impl Setup {
    /// The scenario of the page: the #32 outbreak, with a gamma reporting delay of up to $D$ days.
    fn new() -> Result<Self, FilterError> {
        let parameters = Parameters::NOMINAL;
        let delay = ReportingDelay::discretized_gamma(DELAY_SHAPE, DELAY_SCALE, LONGEST_DELAY)?;
        Ok(Self {
            parameters,
            scenario: Scenario::NOMINAL,
            delay: delay.clone(),
            // The measurement model holds the delay distribution: its likelihood needs the share
            // of reports that fall in each range of delays.
            models: Surveillance {
                chain: SeirChain { parameters },
                reports: DelayedReports { parameters, delay },
            },
        })
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 33,
        runs: 10,
        steps: 180,
        figure: false,
    })?;
    let setup = Setup::new()?;
    let days = usize::try_from(options.steps)?;
    // Separate generators for the truth, the filters and the reports, so that none depends on how
    // many draws the others make.
    let mut truth_rng = StdRng::seed_from_u64(options.seed);
    let mut filter_rng = StdRng::seed_from_u64(options.seed.wrapping_add(1));
    let mut report_rng = StdRng::seed_from_u64(options.seed ^ REPORT_SEED_OFFSET);
    let mut experiment = Experiment::new(&options);
    for run in 0..options.runs {
        // The truth, then the reports about it and the day each arrives.
        let outbreak = setup.scenario.simulate(&setup.parameters, days, &mut truth_rng)?;
        let reporting = Reporting::simulate(&outbreak, &setup.parameters, &setup.delay, &mut report_rng)?;
        experiment.out_of_order.0 = experiment.out_of_order.0.saturating_add(reporting.out_of_order);
        experiment.out_of_order.1 = experiment.out_of_order.1.saturating_add(reporting.total);
        let mut filters = Filters::draw(&setup, &mut filter_rng)?;
        run_outbreak(&setup, &outbreak, &reporting, &mut filters, run, &mut experiment)?;
    }
    print_results(&setup, &experiment);
    if options.figure {
        for path in figures(&setup, &experiment)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment)
}

/// The filters of one run, all from the same start.
#[derive(Debug)]
struct Filters {
    /// Every report on its onset day.
    oracle: ParticleFilterSeir,
    /// The rollback wrapper.
    rollback: Rollback<ParticleFilterSeir, Surveillance, usize, HISTORY>,
    /// Every day whose reports are complete, $t - D$ and earlier.
    complete_days: ParticleFilterSeir,
    /// The oracle with another random number generator, for the scale of the Monte Carlo error.
    reseeded: ParticleFilterSeir,
}

/// A strategy's estimate on day $t$: its filter at the present, and its onsets for the recent days
/// $t - D + 1, \dots, t$.
#[derive(Debug)]
struct Tail {
    /// The filter on day $t$.
    present: ParticleFilterSeir,
    /// The onsets $C_k$ for the recent days, oldest first.
    window: Vec<Interval>,
}

impl Filters {
    /// Draws one sample of the prior and starts every filter from it.
    fn draw(setup: &Setup, rng: &mut StdRng) -> Result<Self, Box<dyn Error>> {
        let particles = (0..PARTICLES)
            .map(|_| setup.scenario.draw_initial(&setup.parameters, rng).map(Particle::new))
            .collect::<Result<Vec<_>, _>>()?;
        // Each particle filter owns its generator, seeded from the run's.
        let start = ParticleFilter::new(particles.clone(), Xoshiro256PlusPlus::from_rng(rng))?;
        let reseeded = ParticleFilter::new(particles, Xoshiro256PlusPlus::from_rng(rng))?;
        Ok(Self::new(start, reseeded, &setup.models))
    }

    /// The filters, from one prior draw of particles; `reseeded` has the same particles and another
    /// random number generator.
    fn new(start: ParticleFilterSeir, reseeded: ParticleFilterSeir, models: &Surveillance) -> Self {
        // --8<-- [start:strategies]
        let oracle = start.clone();
        let rollback = Rollback::<_, _, usize, HISTORY>::new(start.clone(), models.clone(), 0);
        let complete_days = start;
        // --8<-- [end:strategies]
        Self {
            oracle,
            rollback,
            complete_days,
            reseeded,
        }
    }

    /// Day `day` for the oracle and rollback, timed, and for the reseeded oracle.
    fn step(
        &mut self,
        models: &Surveillance,
        reporting: &Reporting,
        day: usize,
        experiment: &mut Experiment,
    ) -> Result<(), Box<dyn Error>> {
        let Self {
            oracle,
            rollback,
            reseeded,
            ..
        } = self;
        // --8<-- [start:daily]
        // Oracle: every report for day t, on day t, in order of delay. `predict` calls
        // `SeirChain::sample` on every particle, and each `update` calls
        // `DelayedReports::log_likelihood` on every particle.
        experiment.oracle.harness.time(|| -> Result<(), Box<dyn Error>> {
            oracle.predict(&models.chain, &())?;
            for delay in 0..=LONGEST_DELAY {
                oracle.update(&models.reports, &reporting.increment(day, delay)?)?;
            }
            Ok(())
        })?;
        // Rollback: predict to day t, then the day's reports as one batch, each stamped with its
        // onset day. It restores the oldest onset day among them and replays once.
        experiment.rollback.harness.time(|| -> Result<(), Box<dyn Error>> {
            rollback.predict((), day)?;
            rollback.update_batch(&reporting.batch(day)?)?;
            Ok(())
        })?;
        // --8<-- [end:daily]
        reseeded.predict(&models.chain, &())?;
        for delay in 0..=LONGEST_DELAY {
            reseeded.update(&models.reports, &reporting.increment(day, delay)?)?;
        }
        experiment.longest_history = experiment.longest_history.max(rollback.len());
        // The batch replays the predicts to days k + 1, ..., t, for the oldest onset day k in it.
        let replayed = reporting
            .arriving(day)
            .iter()
            .map(|&(onset, _)| day.saturating_sub(onset))
            .max()
            .unwrap_or(0);
        experiment.replayed.0 = experiment.replayed.0.saturating_add(replayed);
        experiment.replayed.1 = experiment.replayed.1.saturating_add(1);
        Ok(())
    }

    /// Day `day` for the two strategies that ignore the delay, timed: complete days and as
    /// reported.
    fn naive(
        &mut self,
        setup: &Setup,
        reporting: &Reporting,
        day: usize,
        experiment: &mut Experiment,
    ) -> Result<[Tail; 2], Box<dyn Error>> {
        let models = &setup.models;
        let complete_days = &mut self.complete_days;
        // --8<-- [start:naive]
        // On day t the reports for day t - D are complete, so the complete-days filter fuses them.
        let last_complete = day.saturating_sub(LONGEST_DELAY);
        let recent = last_complete.saturating_add(1)..=day;
        let forecast = experiment.complete_days.harness.time(|| -> Result<_, Box<dyn Error>> {
            if last_complete >= 1 {
                complete_days.predict(&models.chain, &())?;
                for delay in 0..=LONGEST_DELAY {
                    complete_days.update(&models.reports, &reporting.increment(last_complete, delay)?)?;
                }
            }
            // Complete days: forecast the recent days, with no reports.
            let mut present = complete_days.clone();
            let mut window = Vec::with_capacity(LONGEST_DELAY);
            for _ in recent.clone() {
                present.predict(&models.chain, &())?;
                window.push(onsets(&present)?);
            }
            Ok(Tail { present, window })
        })?;
        // As reported: each recent day's count so far, as if it were complete.
        let as_reported = experiment.as_reported.harness.time(|| -> Result<_, Box<dyn Error>> {
            let mut present = complete_days.clone();
            let mut window = Vec::with_capacity(LONGEST_DELAY);
            for onset in recent {
                present.predict(&models.chain, &())?;
                let so_far = Reports::through(LONGEST_DELAY, reporting.reported_by(onset, day));
                present.update(&models.reports, &so_far)?;
                window.push(onsets(&present)?);
            }
            Ok(Tail { present, window })
        })?;
        // --8<-- [end:naive]
        Ok([as_reported, forecast])
    }

    /// Rollback's estimate on day `day`, by re-filtering the recent days from the complete-days
    /// filter; also records how far rollback's own present is from it.
    fn refilter(
        &self,
        setup: &Setup,
        reporting: &Reporting,
        day: usize,
        experiment: &mut Experiment,
    ) -> Result<Tail, Box<dyn Error>> {
        let models = &setup.models;
        let last_complete = day.saturating_sub(LONGEST_DELAY);
        // --8<-- [start:refilter]
        // Rollback keeps its snapshots to itself. Re-filtering from the last complete day with the
        // increments in by today replays the same steps, so it gives the same states: rollback's
        // estimate of each recent day, and its present belief, bit for bit.
        let mut present = self.complete_days.clone();
        let mut window = Vec::with_capacity(LONGEST_DELAY);
        for onset in last_complete.saturating_add(1)..=day {
            present.predict(&models.chain, &())?;
            for delay in 0..=day.saturating_sub(onset) {
                present.update(&models.reports, &reporting.increment(onset, delay)?)?;
            }
            window.push(onsets(&present)?);
        }
        experiment.daily_difference = experiment
            .daily_difference
            .max(difference(self.rollback.filter(), &present));
        // --8<-- [end:refilter]
        Ok(Tail { present, window })
    }

    /// Delivers the reports that arrive after the last day, and records how far rollback then ends
    /// from the oracle.
    fn backfill(
        &mut self,
        reporting: &Reporting,
        last: usize,
        experiment: &mut Experiment,
    ) -> Result<(), Box<dyn Error>> {
        // --8<-- [start:backfill]
        // After the last day the reports for the last D days keep arriving. Once they are all in,
        // rollback has every report at its onset day, in order of delay, as the oracle had.
        for day in last.saturating_add(1)..=last.saturating_add(LONGEST_DELAY) {
            self.rollback.update_batch(&reporting.batch(day)?)?;
        }
        experiment.final_difference = experiment
            .final_difference
            .max(difference(self.rollback.filter(), &self.oracle));
        // --8<-- [end:backfill]
        Ok(())
    }
}

/// One Monte Carlo run: the four strategies through one outbreak, a day at a time, recording into
/// `experiment`.
fn run_outbreak(
    setup: &Setup,
    outbreak: &Outbreak,
    reporting: &Reporting,
    filters: &mut Filters,
    run: u32,
    experiment: &mut Experiment,
) -> Result<(), Box<dyn Error>> {
    let parameters = &setup.parameters;
    let mut csv = Csv::create("epidemic_delayed", &format!("run-{run}.csv"), &DayRecord::COLUMNS)?;
    // The oracle's onsets on each day so far: its estimate of day k is the one it made on day k.
    let mut oracle_days = Vec::with_capacity(outbreak.days.len());
    for (index, record) in outbreak.days.iter().enumerate() {
        let day = index.saturating_add(1);
        // 1. The oracle and rollback take the day's reports.
        filters.step(&setup.models, reporting, day, experiment)?;
        oracle_days.push(Snapshot::of(parameters, &filters.oracle)?);
        // 2. The two strategies that ignore the delay.
        let [as_reported, complete_days] = filters.naive(setup, reporting, day, experiment)?;
        // 3. Rollback's estimate of each recent day, from a re-filter that must match it exactly.
        let rollback = filters.refilter(setup, reporting, day, experiment)?;
        // 4. Score every strategy's present and its nowcast of the last D days.
        let last_complete = day.saturating_sub(LONGEST_DELAY);
        let oracle_window: Vec<Interval> = oracle_days
            .iter()
            .skip(last_complete)
            .map(|snapshot| snapshot.onsets)
            .collect();
        let estimates = [
            Estimate {
                present: &as_reported.present,
                window: &as_reported.window,
            },
            Estimate {
                present: &complete_days.present,
                window: &complete_days.window,
            },
            Estimate {
                present: filters.rollback.filter(),
                window: &rollback.window,
            },
            Estimate {
                present: &filters.oracle,
                window: &oracle_window,
            },
        ];
        let snapshots = experiment.score_day(parameters, outbreak, day, estimates)?;
        // 5. Record the day, for the CSV and the figures.
        let today = DayRecord {
            day: as_float(day),
            truth: parameters.reproduction_number(record.state.a, record.state.x),
            onsets: record.state.b,
            same_day: reporting.reported_by(day, day),
            snapshots,
        };
        csv.row(&today.row())?;
        if run == 0 {
            experiment.run_zero.push(today);
            if day == NOWCAST_DAY.min(outbreak.days.len()) {
                experiment.nowcast = Some(Nowcast {
                    day,
                    onsets: outbreak
                        .days
                        .iter()
                        .zip(&oracle_days)
                        .enumerate()
                        .map(|(index, (record, snapshot))| {
                            (
                                record.state.b,
                                reporting.reported_by(index.saturating_add(1), day),
                                snapshot.onsets,
                            )
                        })
                        .collect(),
                    windows: [as_reported.window, complete_days.window, rollback.window],
                });
            }
        }
    }
    csv.finish()?;
    // After the last day, deliver the reports still outstanding and compare with the oracle.
    filters.backfill(reporting, outbreak.days.len(), experiment)?;
    let reseeded = Snapshot::of(parameters, &filters.reseeded)?.reproduction.median;
    let oracle = Snapshot::of(parameters, &filters.oracle)?.reproduction.median;
    experiment.reseeded.push((reseeded / oracle).ln());
    Ok(())
}

/// The largest difference between two particle sets: of a state component or a log weight, or
/// infinity if they differ in size.
fn difference(first: &ParticleFilterSeir, second: &ParticleFilterSeir) -> f64 {
    let (first, second) = (first.belief(), second.belief());
    if first.len() != second.len() {
        return f64::INFINITY;
    }
    first.iter().zip(second).fold(0.0, |largest: f64, (one, other)| {
        if one == other {
            return largest;
        }
        let gap = (one.state - other.state)
            .amax()
            .max((one.log_weight - other.log_weight).abs());
        if gap.is_nan() { f64::INFINITY } else { largest.max(gap) }
    })
}

/// Prints the harness rows, $\mathcal{R}_t$ by phase, the nowcast by lag, and rollback's cost.
fn print_results(setup: &Setup, experiment: &Experiment) {
    let delay = &setup.delay;
    println!(
        "reporting delay: mean {:.2} days, {:.1}% reported on the day of onset, {:.0}% within 3 days, {:.0}% within 7; \
         D = {LONGEST_DELAY}",
        delay.mean(),
        100.0 * delay.probability(0),
        100.0 * delay.fraction(0, 3),
        100.0 * delay.fraction(0, 7),
    );
    let (late, increments) = experiment.out_of_order;
    println!(
        "{late} of {increments} report increments arrived after a report for a later onset day ({:.0}%)",
        100.0 * f64::from(late) / f64::from(increments)
    );
    println!("{}", Summary::HEADER);
    for (name, scores) in experiment.strategies() {
        println!("{}", scores.harness.summary(name));
    }
    for (name, scores) in experiment.strategies() {
        if scores.collapsed > 0 {
            println!(
                "  {name}: particles collapsed onto one state on {} days, left out of the NEES and RMSE",
                scores.collapsed
            );
        }
    }

    println!("\nR_t at the present by phase: mean log error (bias), RMS log error and 95% interval coverage");
    let phases = PHASES
        .iter()
        .enumerate()
        .map(|(index, &(name, _, _))| (name.to_owned(), Some(index)))
        .chain([("all days".to_owned(), None)]);
    print_table(experiment, "phase", phases, |scores| &scores.phases);

    println!(
        "\nNowcast of the onsets C_k over the last D = {LONGEST_DELAY} days, by days before the present: \
         mean log error (bias), RMS log error and 95% interval coverage"
    );
    let lags = (0..LONGEST_DELAY)
        .map(|lag| (format!("{lag}"), Some(lag)))
        .chain([("all".to_owned(), None)]);
    print_table(experiment, "days before present", lags, |scores| &scores.lags);
    print_cost(experiment);
}

/// Prints a table with a row per tally index and, last, a row for their total: each strategy's
/// bias, RMS error and interval coverage.
fn print_table<'scores>(
    experiment: &'scores Experiment,
    first_column: &str,
    rows: impl Iterator<Item = (String, Option<usize>)>,
    tallies: impl Fn(&'scores Scores) -> &'scores [Tally],
) {
    print!("  {first_column:<21}");
    for (name, _) in experiment.strategies() {
        print!("  {name:>22}");
    }
    println!();
    for (name, row) in rows {
        print!("  {name:<21}");
        for (_, scores) in experiment.strategies() {
            let tallies = tallies(scores);
            let tally = row.map_or_else(
                || total(tallies),
                |index| tallies.get(index).copied().unwrap_or_default(),
            );
            print!(
                "  {:+6.3} {:5.3} {:5.1}%",
                tally.bias(),
                tally.rms(),
                100.0 * tally.coverage()
            );
        }
        println!();
    }
}

/// Prints rollback's memory and runtime, and how exactly it matches the re-filter and the oracle.
fn print_cost(experiment: &Experiment) {
    // --8<-- [start:memory]
    // Only predicts keep a snapshot of the particles, and the history holds the D predicts since
    // day t - D. With the filter itself, that is D + 1 particle sets.
    let particle = size_of::<Particle<Vector6<f64>, f64>>();
    let particle_sets = LONGEST_DELAY
        .saturating_add(1)
        .saturating_mul(PARTICLES)
        .saturating_mul(particle);
    let wrapper = size_of::<Rollback<ParticleFilterSeir, Surveillance, usize, HISTORY>>();
    // --8<-- [end:memory]
    let micros = |scores: &Scores| {
        scores
            .harness
            .summary("")
            .runtime_per_step
            .map_or(f64::NAN, |duration| duration.as_secs_f64() * 1e6)
    };
    let (replayed, days) = experiment.replayed;
    println!(
        "\nrollback: history N = {HISTORY} steps (longest held: {}), D = {LONGEST_DELAY} of them predicts with a \
         snapshot; {} particle sets of {PARTICLES} × {particle} B = {:.2} MB, and {:.1} kB of wrapper; a plain filter \
         holds one set, {:.1} kB",
        experiment.longest_history,
        LONGEST_DELAY.saturating_add(1),
        as_float(particle_sets) / 1e6,
        as_float(wrapper) / 1e3,
        as_float(PARTICLES.saturating_mul(particle)) / 1e3,
    );
    println!(
        "rollback: {:.0} µs a day against the oracle's {:.0} µs ({:.0}×), replaying {:.1} predicts a day on average",
        micros(&experiment.rollback),
        micros(&experiment.oracle),
        micros(&experiment.rollback) / micros(&experiment.oracle),
        as_float(replayed) / as_float(days),
    );
    println!(
        "rollback equals the re-filter of the last D days on every day: largest difference {:.1e}",
        experiment.daily_difference
    );
    println!(
        "rollback ends every run on the oracle's particles: largest difference {:.1e}",
        experiment.final_difference
    );
    let reseeded = (experiment.reseeded.iter().map(|error| error.powi(2)).sum::<f64>()
        / as_float(experiment.reseeded.len()))
    .sqrt();
    println!(
        "  for scale, an oracle with another random number generator ends {reseeded:.3} away in log R_t (RMS over runs)"
    );
}

/// Run 0's nowcast of the reported cases per onset day on [`NOWCAST_DAY`].
fn nowcast_figure(nowcast: &Nowcast, reporting: f64) -> Result<PathBuf, Box<dyn Error>> {
    let first = nowcast.day.saturating_sub(NOWCAST_CONTEXT).max(1);
    let window_start = nowcast.day.saturating_sub(LONGEST_DELAY).saturating_add(1);
    let shown = || {
        nowcast
            .onsets
            .iter()
            .enumerate()
            .map(|(index, entry)| (index.saturating_add(1), entry))
            .filter(move |(onset, _)| *onset >= first)
    };
    let window = |index: usize| {
        nowcast
            .windows
            .get(index)
            .into_iter()
            .flatten()
            .zip(window_start..)
            .map(move |(interval, onset)| (as_float(onset), interval.scaled(reporting)))
    };
    let mut figure = Figure::new(
        &format!("onset day (the present is day {})", nowcast.day),
        "reported cases per onset day",
    )
    .band(
        "rollback 95%",
        Color::Blue,
        window(2).map(|(onset, interval)| (onset, interval.lower, interval.upper)),
    )
    .dots(
        &format!("reported by day {}", nowcast.day),
        Color::Grey,
        shown().map(|(onset, (_, reported, _))| (as_float(onset), *reported)),
    )
    .line(
        "ρ × true onsets",
        Color::Black,
        shown().map(|(onset, (truth, _, _))| (as_float(onset), reporting * truth)),
    )
    .line(
        "oracle",
        Color::Green,
        shown().map(|(onset, (_, _, oracle))| (as_float(onset), reporting * oracle.median)),
    );
    for (index, name, color) in [
        (2, "rollback", Color::Blue),
        (1, "complete days", Color::Orange),
        (0, "as reported", Color::Red),
    ] {
        figure = figure.line(
            name,
            color,
            window(index).map(|(onset, interval)| (onset, interval.median)),
        );
    }
    Ok(figure.save("epidemic_delayed_nowcast")?)
}

/// The figures: run 0's nowcast on [`NOWCAST_DAY`], run 0's $\mathcal{R}_t$, and the nowcast error
/// by days before the present.
fn figures(setup: &Setup, experiment: &Experiment) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let mut paths = Vec::new();
    if let Some(nowcast) = &experiment.nowcast {
        paths.push(nowcast_figure(nowcast, setup.parameters.reporting_fraction)?);
    }

    let run_zero = &experiment.run_zero;
    let strategy = |index: usize| {
        run_zero.iter().filter_map(move |day| {
            day.snapshots
                .get(index)
                .map(|snapshot| (day.day, snapshot.reproduction.median))
        })
    };
    let reproduction = Figure::new("day", "effective reproduction number R_t")
        .band(
            "rollback 95%",
            Color::Blue,
            run_zero.iter().filter_map(|day| {
                day.snapshots
                    .get(2)
                    .map(|snapshot| (day.day, snapshot.reproduction.lower, snapshot.reproduction.upper))
            }),
        )
        .line("truth", Color::Black, run_zero.iter().map(|day| (day.day, day.truth)))
        .line("oracle", Color::Green, strategy(3))
        .line("rollback", Color::Blue, strategy(2))
        .line("complete days", Color::Orange, strategy(1))
        .line("as reported", Color::Red, strategy(0))
        .legend(Corner::UpperRight)
        .save("epidemic_delayed_rt")?;
    paths.push(reproduction);

    let mut lags =
        Figure::new("days before the present, t - k", "RMS log error of the onsets C_k").legend(Corner::UpperRight);
    for ((name, scores), color) in
        experiment
            .strategies()
            .into_iter()
            .zip([Color::Red, Color::Orange, Color::Blue, Color::Green])
    {
        lags = lags.line(
            name,
            color,
            scores
                .lags
                .iter()
                .enumerate()
                .map(|(lag, tally)| (as_float(lag), tally.rms())),
        );
    }
    paths.push(lags.save("epidemic_delayed_lag")?);
    Ok(paths)
}

/// Fails unless the strategies behave as the design says they must.
///
/// - Rollback is exact: once every report is in, its particles are the oracle's, and on every day
///   they are a re-filter's of the last $D$ days.
/// - Some reports arrive after reports for later days, so the scenario tests that.
/// - Rollback's $\mathcal{R}_t$ and onset intervals cover the truth as often as the particle
///   filter's $\mathcal{R}_t$ intervals in `epidemic`. Its NEES is not checked: under the sharp
///   Poisson likelihood the cloud thins out in the compartments, for the oracle as much (see
///   [`PARTICLES`]).
/// - Treating partial counts as complete biases $\mathcal{R}_t$ low during growth.
/// - Rollback's nowcast of the last $D$ days beats both ways of ignoring the delay.
fn check(experiment: &Experiment) -> Result<(), Box<dyn Error>> {
    if !(..=EXACT_TOLERANCE).contains(&experiment.final_difference) {
        return Err(format!("rollback ends {:.1e} from the oracle", experiment.final_difference).into());
    }
    if !(..=EXACT_TOLERANCE).contains(&experiment.daily_difference) {
        return Err(format!(
            "rollback is {:.1e} from the re-filter of the last D days",
            experiment.daily_difference
        )
        .into());
    }
    if experiment.out_of_order.0 == 0 {
        return Err("no report arrived out of order, so the scenario tests nothing".into());
    }
    for (quantity, tallies) in [
        ("R_t", total(&experiment.rollback.phases)),
        ("onset nowcast", total(&experiment.rollback.lags)),
    ] {
        let coverage = tallies.coverage();
        if coverage.is_nan() || coverage < MINIMUM_COVERAGE {
            return Err(format!(
                "rollback's {quantity} intervals cover the truth {:.1}% of the time, below {:.0}%",
                100.0 * coverage,
                100.0 * MINIMUM_COVERAGE
            )
            .into());
        }
    }
    let growth = experiment
        .as_reported
        .phases
        .get(GROWTH_PHASE)
        .map_or(f64::NAN, Tally::bias);
    if !(..=-MINIMUM_GROWTH_BIAS).contains(&growth) {
        return Err(format!(
            "as reported biases log R_t by {growth:+.3} during growth, not below -{MINIMUM_GROWTH_BIAS}"
        )
        .into());
    }
    let rollback = total(&experiment.rollback.lags).rms();
    for (name, scores) in [
        ("as reported", &experiment.as_reported),
        ("complete days", &experiment.complete_days),
    ] {
        let other = total(&scores.lags).rms();
        if rollback.is_nan() || rollback >= other {
            return Err(format!("rollback's nowcast error {rollback:.3} is not below {name}'s {other:.3}").into());
        }
    }
    Ok(())
}
