//! 2-D navigation: global localization with a particle filter, and recovery from a kidnapping.
//!
//! A robot drives a loop in a known room whose pillars are symmetric under a half turn, so with no
//! idea where it started the posterior has two modes until a block on one wall comes into view. It
//! senses the room with a range finder whose likelihood mixes a Gaussian hit with uniform clutter:
//! a `Likelihood`, with no Gaussian form. The particle filter samples the same `Unicycle` the EKF
//! and UKF examples use (through the `GaussianProcess` → `SampleProcess` blanket impl), on the same
//! hand-written `Pose` manifold. Halfway through, the robot is carried to another part of the room
//! without the filter being told. Augmented Monte Carlo localization recovers: it tracks short- and
//! long-term averages of the scan likelihood, from the `UpdateReport`'s $\log p(z_k \mid z_{1:k-1})$,
//! and replaces resampled particles with uniform draws when the short-term average falls. See
//! `docs/examples/navigation.md`.
//!
//! # The models
//!
//! Both are defined in `estimate-examples/src/navigation.rs`. This file writes no model code.
//!
//! | Model | What it is | Traits it implements | What the particle filter calls |
//! |---|---|---|---|
//! | `Pose` | the state $(p, \theta)$ | `Manifold` (`boxplus`, `boxminus`) | ⊞ to add the sampled noise to a particle, ⊟ for the weighted mean |
//! | `Unicycle` | the motion, with an `Odometry` reading as its input | `ProcessModel`, `GaussianProcess` (`transition`, `process_noise`); `SampleProcess` comes from the library's blanket impl | `sample`, once per particle in `predict`: $x' = f(x, \tilde u) \boxplus L \xi$ with $L L^\top = Q$ |
//! | `RangeFinder` | $B$ beams in a known `Map`, a hit-or-clutter mixture | `MeasurementModel`, `Likelihood` (`log_likelihood`) and nothing else | `log_likelihood`, once per particle in `update` |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the two models from the constants below |
//! | `Drive` | the simulated robot: `Drive::epoch` moves the truth and takes a scan; `Drive::kidnap` moves it unannounced |
//! | `Localizer` | the particle filter and its recovery state: `new` spreads the first particles, `step` is predict/update, `maintain` thins and injects |
//! | `Recovery`, `inject`, `thin` | augmented MCL: the likelihood averages, and the two edits of the particle set |
//! | `Epoch`, `Outcome` | what one epoch and one run are remembered by |
//! | `Experiment` | the Monte Carlo runs: `drive` is one run, `score` grades it once it has ended |
//! | `main`, `report` | run every drive, print the tables, draw the figures and check the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example navigation_pf`. It prints the harness
//! summary over the epochs where the filter is localized (after it settles), then the time to converge and the time
//! to recover after the kidnapping. It writes one CSV per run under
//! `target/examples/navigation_pf/`, and `--figure` redraws
//! `docs/examples/figures/navigation_pf_*.svg`. It exits with an error if too few runs localize
//! before the kidnapping or recover after it, if no run's posterior shows two modes (so the
//! example would show nothing), or if the localized filter's mean NEES is out of bounds.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::particle::{Particle, ParticleFilter, ParticleReport, Resampling, resample};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::navigation::{Map, Odometry, Pose, RangeFinder, Unicycle, weighted_covariance};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, SVector, Vector1, Vector2, Vector3};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardUniform};

/// Seconds between odometry readings and between scans, $\Delta t$.
const TIME_STEP: f64 = 0.4;
/// Odometry speed noise $\sigma_v$, in m/s.
const SPEED_DEVIATION: f64 = 0.05;
/// Odometry yaw-rate noise $\sigma_\omega$, in rad/s.
const TURN_RATE_DEVIATION: f64 = 0.02;
/// Slip as random walks, position (m/√s) and heading (rad/√s); $Q_0$ is their squares times
/// $\Delta t$.
///
/// A robot on a slippery floor, and enough spread to keep the particles diverse.
const SLIP_RATE: (f64, f64) = (0.11, 0.0224);
/// Range-finder beams $B$, evenly spaced around the robot.
const BEAMS: usize = 16;
/// The range finder's largest range $r_{\max}$, in metres.
const MAX_RANGE: f64 = 4.0;
/// The hit noise $\sigma_{\mathrm{hit}}$, in metres.
const HIT_DEVIATION: f64 = 0.3;
/// The probability $w_{\mathrm{hit}}$ that a reading is a hit, not clutter.
const HIT_WEIGHT: f64 = 0.9;
/// The number of particles $N$ while tracking.
const PARTICLES: usize = 500;
/// The number of particles spread over the map for the first scan, before thinning to $N$.
const INITIAL_PARTICLES: usize = 20_000;
/// The centre of the robot's loop, in metres: the centre of the room.
const LOOP_CENTRE: (f64, f64) = (10.0, 6.0);
/// The loop's radius, in metres.
const LOOP_RADIUS: f64 = 3.0;
/// The robot's speed, in m/s; it drives the loop anticlockwise.
const SPEED: f64 = 2.0;
/// The kidnapper carries the robot this far round the loop, in degrees.
const KIDNAP_DEGREES: f64 = 150.0;
/// Smoothing rates $\alpha_{\mathrm{slow}}$ and $\alpha_{\mathrm{fast}}$ of the likelihood averages.
const AVERAGING_RATES: (f64, f64) = (0.02, 0.5);
/// A particle within this distance (m) and heading (degrees) of a pose counts as near it.
const NEAR: (f64, f64) = (1.0, 15.0);
/// The filter is localized when this much weight is near the truth.
const LOCALIZED_WEIGHT: f64 = 0.9;
/// The posterior has two modes while at least this much weight is near the truth and as much
/// near its half-turn twin.
const MODE_WEIGHT: f64 = 0.2;
/// Epochs a localized streak must last before its estimates are scored, while the cloud settles.
const SETTLING_EPOCHS: usize = 5;
/// The fraction of runs that must localize before the kidnapping, and recover after it.
const MINIMUM_SUCCESS: f64 = 0.7;
/// At most this many particles of a snapshot are drawn in a figure.
const DRAWN_PARTICLES: usize = 500;

/// The models the filter uses, and the truth's motion.
#[derive(Clone, Debug)]
struct Models {
    /// Odometry, with the reading noise and slip in its process noise.
    unicycle: Unicycle,
    /// The truth's motion: the commanded input exactly, up to slip.
    truth_motion: Unicycle,
    /// The range finder in the room.
    range_finder: RangeFinder<BEAMS>,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// `Unicycle` is the model the EKF and UKF examples use, unchanged: the particle filter samples it
/// through the library's blanket `SampleProcess` impl. `RangeFinder` owns the map its beams are
/// cast into.
fn models() -> Models {
    let (slip_position, slip_heading) = SLIP_RATE;
    let unicycle = Unicycle {
        time_step: TIME_STEP,
        speed_deviation: SPEED_DEVIATION,
        turn_rate_deviation: TURN_RATE_DEVIATION,
        // Q₀: the slip's random walk over one step. It also keeps the particles diverse.
        slip: Matrix3::from_diagonal(&Vector3::new(
            slip_position.powi(2),
            slip_position.powi(2),
            slip_heading.powi(2),
        )) * TIME_STEP,
    };
    let range_finder = RangeFinder {
        map: Map::localization_room(),
        beam_angles: RangeFinder::<BEAMS>::evenly_spaced(),
        max_range: MAX_RANGE,
        hit_deviation: HIT_DEVIATION,
        hit_weight: HIT_WEIGHT,
    };
    Models {
        unicycle,
        // The odometry noise is in the readings the filter gets, not in the truth's motion.
        truth_motion: Unicycle {
            speed_deviation: 0.0,
            turn_rate_deviation: 0.0,
            ..unicycle
        },
        range_finder,
    }
}
// --8<-- [end:models]

/// The loop's commanded input: constant speed and turn rate.
const fn command() -> Odometry {
    Odometry {
        speed: SPEED,
        turn_rate: SPEED / LOOP_RADIUS,
    }
}

/// A pose turned about the centre of the room by `degrees`.
fn turned(pose: &Pose, degrees: f64) -> Pose {
    let centre = Vector2::new(LOOP_CENTRE.0, LOOP_CENTRE.1);
    let (sine, cosine) = degrees.to_radians().sin_cos();
    let offset = pose.position - centre;
    Pose {
        position: centre + Vector2::new(cosine * offset.x - sine * offset.y, sine * offset.x + cosine * offset.y),
        heading: pose.heading.boxplus(&Vector1::new(degrees.to_radians())),
    }
}

/// The weight of the particles near a pose.
fn weight_near(particles: &[Particle<Pose, f64>], pose: &Pose) -> f64 {
    let (distance, heading) = NEAR;
    particles
        .iter()
        .filter(|particle| {
            let error = particle.state.boxminus(pose);
            error.fixed_rows::<2>(0).norm() < distance && error.z.abs().to_degrees() < heading
        })
        .map(|particle| particle.log_weight.exp())
        .sum()
}

/// The filter: particles on the pose manifold, in a `Vec`, with a seeded generator.
type PoseFilter = ParticleFilter<Pose, Vec<Particle<Pose, f64>>, StdRng>;

// --8<-- [start:recovery]
/// Augmented MCL's short- and long-term averages of the scan likelihood.
///
/// The averages are of the per-beam (geometric mean) likelihood
/// $\bar w_k = p(z_k \mid z_{1:k-1})^{1/B}$, kept as logs, so the ordinary spread of a 16-beam
/// scan's likelihood does not trigger injection:
///
/// ```math
/// w_{\mathrm{slow}} \leftarrow w_{\mathrm{slow}} + \alpha_{\mathrm{slow}} (\bar w_k - w_{\mathrm{slow}}),
/// \qquad
/// w_{\mathrm{fast}} \leftarrow w_{\mathrm{fast}} + \alpha_{\mathrm{fast}} (\bar w_k - w_{\mathrm{fast}}),
/// \qquad
/// p_{\mathrm{inject}} = \max\left(0,\ 1 - w_{\mathrm{fast}} / w_{\mathrm{slow}}\right)
/// ```
#[derive(Clone, Copy, Debug, Default)]
struct Recovery {
    /// $\log w_{\mathrm{slow}}$ and $\log w_{\mathrm{fast}}$, once there is a first scan.
    log_averages: Option<(f64, f64)>,
}

impl Recovery {
    /// Folds in one update's evidence and returns the probability of injecting a random pose.
    fn observe(&mut self, report: &ParticleReport<f64>) -> f64 {
        let beams = u32::try_from(BEAMS).map_or(1.0, f64::from);
        let log_likelihood = report.log_marginal_likelihood() / beams;
        let (slow_rate, fast_rate) = AVERAGING_RATES;
        // w ← (1 − α) w + α w̄, in logs.
        let blend =
            |log_average: f64, rate: f64| log_sum_exp((1.0 - rate).ln() + log_average, rate.ln() + log_likelihood);
        let (slow, fast) = self
            .log_averages
            .map_or((log_likelihood, log_likelihood), |(slow, fast)| {
                (blend(slow, slow_rate), blend(fast, fast_rate))
            });
        self.log_averages = Some((slow, fast));
        (1.0 - (fast - slow).exp()).max(0.0)
    }
}

/// Replaces each particle with a pose drawn uniformly over free space with probability
/// `injection`.
///
/// The particle filter owns its particles, so the filter is rebuilt from the new set, with a
/// generator seeded from the experiment's stream. Call it only after a resampling, when the
/// weights are equal.
fn inject(filter: &PoseFilter, map: &Map, injection: f64, rng: &mut StdRng) -> Result<PoseFilter, Box<dyn Error>> {
    let mut particles: Vec<Particle<Pose, f64>> = Vec::with_capacity(filter.belief().len());
    for particle in filter.belief() {
        let draw: f64 = StandardUniform.sample(rng);
        let state = if draw < injection {
            map.random_free_pose(rng).ok_or("no free space in the map")?
        } else {
            particle.state
        };
        particles.push(Particle::new(state));
    }
    Ok(ParticleFilter::new(particles, StdRng::seed_from_u64(rng.next_u64()))?)
}
// --8<-- [end:recovery]

/// Draws `count` equally weighted particles from the filter's weighted set (systematic
/// resampling), and rebuilds the filter from them.
fn thin(filter: &PoseFilter, count: usize, rng: &mut StdRng) -> Result<PoseFilter, Box<dyn Error>> {
    let resampled = resample(filter.belief(), Resampling::Systematic, rng)?;
    let stride = resampled.len().div_ceil(count).max(1);
    let particles: Vec<Particle<Pose, f64>> = resampled
        .iter()
        .step_by(stride)
        .map(|particle| Particle::new(particle.state))
        .collect();
    Ok(ParticleFilter::new(particles, StdRng::seed_from_u64(rng.next_u64()))?)
}

/// Up to `DRAWN_PARTICLES` poses drawn from the filter's weighted particles, for a figure.
fn snapshot(filter: &PoseFilter, rng: &mut StdRng) -> Result<Vec<Pose>, FilterError> {
    let resampled = resample(filter.belief(), Resampling::Systematic, rng)?;
    let stride = resampled.len().div_ceil(DRAWN_PARTICLES).max(1);
    Ok(resampled
        .iter()
        .step_by(stride)
        .map(|particle| particle.state)
        .collect())
}

/// $\log(e^a + e^b)$, without overflow.
fn log_sum_exp(first: f64, second: f64) -> f64 {
    let top = first.max(second);
    top + ((first - top).exp() + (second - top).exp()).ln()
}

/// The simulated robot: the truth, which the filter never sees.
#[derive(Clone, Copy, Debug)]
struct Drive {
    /// The true pose.
    truth: Pose,
    /// Seconds since the start.
    time: f64,
}

impl Drive {
    /// Starts on the loop's west side, heading south, with the block out of view.
    fn start() -> Self {
        Self {
            truth: Pose {
                position: Vector2::new(LOOP_CENTRE.0 - LOOP_RADIUS, LOOP_CENTRE.1),
                heading: So2::from_degrees(-90.0),
            },
            time: 0.0,
        }
    }

    /// Moves the robot one step round the loop and takes a scan.
    ///
    /// The first scan is taken before the robot moves, so the first epoch has no odometry
    /// reading, and the many initial particles are weighted once and never moved.
    fn epoch(
        &mut self,
        step: usize,
        models: &Models,
        simulator: &mut Simulator,
        rng: &mut StdRng,
    ) -> Result<(Option<Odometry>, SVector<f64, BEAMS>), FilterError> {
        let reading = if step == 0 {
            None
        } else {
            self.truth = simulator.advance(&models.truth_motion, &self.truth, &command())?;
            self.time += TIME_STEP;
            // The reading is the command plus the noise the unicycle's Q describes.
            Some(Odometry {
                speed: SPEED_DEVIATION.mul_add(simulator.standard_normal(), command().speed),
                turn_rate: TURN_RATE_DEVIATION.mul_add(simulator.standard_normal(), command().turn_rate),
            })
        };
        // `scan` draws from the same hit-or-clutter mixture the filter's likelihood evaluates.
        let scan = models.range_finder.scan(&self.truth, rng);
        Ok((reading, scan))
    }

    /// Carries the robot `KIDNAP_DEGREES` round the loop. The filter is not told.
    fn kidnap(&mut self) {
        self.truth = turned(&self.truth, KIDNAP_DEGREES);
    }
}

/// The particle filter, with the state augmented MCL keeps beside it.
struct Localizer {
    /// The particles and their weights.
    filter: PoseFilter,
    /// The short- and long-term averages of the scan likelihood.
    recovery: Recovery,
}

impl Localizer {
    // --8<-- [start:filter]
    /// Starts with no idea of the pose: `INITIAL_PARTICLES` poses drawn uniformly over the free
    /// space, with uniform headings. A particle belief needs no mean and no covariance, so
    /// "anywhere in the room" is a prior it can hold.
    fn new(map: &Map, rng: &mut StdRng) -> Result<Self, Box<dyn Error>> {
        let mut particles: Vec<Particle<Pose, f64>> = Vec::with_capacity(INITIAL_PARTICLES);
        for _ in 0..INITIAL_PARTICLES {
            particles.push(Particle::new(
                map.random_free_pose(rng).ok_or("no free space in the map")?,
            ));
        }
        // The filter owns the generator it samples the process noise with.
        Ok(Self {
            filter: ParticleFilter::new(particles, StdRng::seed_from_u64(rng.next_u64()))?,
            recovery: Recovery::default(),
        })
    }
    // --8<-- [end:filter]

    // --8<-- [start:update]
    /// One epoch of the recursion, timed for the runtime column.
    ///
    /// `predict` moves every particle with a draw from the unicycle. `update` multiplies every
    /// weight by the range finder's likelihood of the scan at that particle, and resamples when
    /// the weights have become too uneven.
    ///
    /// Returns the update's report and the probability of injecting a random pose.
    fn step(
        &mut self,
        models: &Models,
        reading: Option<&Odometry>,
        scan: &SVector<f64, BEAMS>,
        metrics: &mut MonteCarlo,
    ) -> Result<(ParticleReport<f64>, f64), FilterError> {
        let filter = &mut self.filter;
        let report = metrics.time(|| {
            if let Some(reading) = reading {
                filter.predict(&models.unicycle, reading)?;
            }
            filter.update(&models.range_finder, scan)
        })?;
        // The report carries log p(z_k | z_{1:k-1}), the evidence augmented MCL averages.
        let injection = self.recovery.observe(&report);
        Ok((report, injection))
    }
    // --8<-- [end:update]

    /// Edits the particle set after an epoch's posterior has been recorded: thins the first scan's
    /// cloud to `PARTICLES`, and injects random poses if the evidence has dropped.
    fn maintain(
        &mut self,
        step: usize,
        report: &ParticleReport<f64>,
        injection: f64,
        map: &Map,
        rng: &mut StdRng,
    ) -> Result<(), Box<dyn Error>> {
        if step == 0 {
            self.filter = thin(&self.filter, PARTICLES, rng)?;
        }
        // --8<-- [start:inject]
        // Only right after a resampling, when the weights are equal.
        if report.resampled() && injection > 0.0 {
            self.filter = inject(&self.filter, map, injection, rng)?;
        }
        // --8<-- [end:inject]
        Ok(())
    }
}

/// One epoch of a run, kept until the run ends so it can be scored.
#[derive(Clone, Debug)]
struct Epoch {
    /// Time, in seconds.
    time: f64,
    /// The true pose.
    truth: Pose,
    /// The estimate and its covariance.
    estimate: (Pose, Matrix3<f64>),
    /// The weight near the truth, and near its half turn about the room's centre.
    weights: (f64, f64),
    /// The injection probability after this epoch's update.
    injection: f64,
    /// The posterior particles after this epoch's update, resampled and thinned, for the figures.
    particles: Vec<Pose>,
}

impl Epoch {
    /// Records the filter's posterior after one epoch's update: its weighted mean and sample
    /// covariance, and how much of its weight is near the truth and near the twin.
    fn observe(
        step: usize,
        drive: &Drive,
        filter: &PoseFilter,
        injection: f64,
        figure: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let Drive { truth, time } = *drive;
        // The weighted mean, taken on the manifold. With two modes it lies between them.
        let estimate = filter.estimate()?;
        let samples = filter
            .belief()
            .iter()
            .map(|particle| (&particle.state, particle.log_weight.exp()));
        let covariance = weighted_covariance(&estimate, samples);
        Ok(Self {
            time,
            truth,
            estimate: (estimate, covariance),
            weights: (
                weight_near(filter.belief(), &truth),
                weight_near(filter.belief(), &turned(&truth, 180.0)),
            ),
            injection,
            // With its own generator, so drawing the figures does not change the results.
            particles: if figure {
                snapshot(filter, &mut StdRng::seed_from_u64(u64::try_from(step)?))?
            } else {
                Vec::new()
            },
        })
    }

    /// Whether the filter is localized: most of its weight is near the truth.
    fn localized(&self) -> bool {
        self.weights.0 >= LOCALIZED_WEIGHT
    }

    /// Whether the posterior has two modes: on the truth and on its twin.
    fn bimodal(&self) -> bool {
        self.weights.0.min(self.weights.1) >= MODE_WEIGHT
    }
}

/// The first epoch of the streak of localized epochs that ends a stretch, if the stretch ends
/// localized.
fn final_streak(epochs: &[Epoch]) -> Option<usize> {
    let unlocalized = epochs.iter().rposition(|epoch| !epoch.localized());
    match unlocalized {
        None if epochs.is_empty() => None,
        None => Some(0),
        Some(last) => {
            let first = last.saturating_add(1);
            (first < epochs.len()).then_some(first)
        }
    }
}

/// What one run found.
#[derive(Clone, Copy, Debug, Default)]
struct Outcome {
    /// When the filter localized for good before the kidnapping, in seconds.
    converged: Option<f64>,
    /// How long after the kidnapping it localized for good, in seconds.
    recovered: Option<f64>,
    /// Whether the posterior had two modes before the kidnapping.
    bimodal: bool,
}

/// Everything the Monte Carlo runs share.
#[derive(Debug)]
struct Experiment {
    /// The models.
    models: Models,
    /// Epochs per run.
    steps: usize,
    /// The epoch at the end of which the robot is kidnapped.
    kidnap_step: usize,
    /// The truth's random stream.
    simulator: Simulator,
    /// The stream for scans, the initial particles, injection and the filters' generators.
    rng: StdRng,
    /// NEES and RMSE over the epochs where the filter is localized for good.
    metrics: MonteCarlo,
    /// The number of those epochs whose particles had collapsed onto one state.
    collapsed: u32,
    /// Each run's outcome.
    outcomes: Vec<Outcome>,
    /// Whether to keep particle snapshots for the figures.
    figure: bool,
    /// The first run that shows two modes, localizes and recovers: its epochs, for the figures.
    figure_run: Option<(u32, Vec<Epoch>)>,
}

impl Experiment {
    /// One Monte Carlo run: simulates a drive, localizes on it, and scores it once it has ended.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let models = self.models.clone();
        let map = &models.range_finder.map;
        let mut drive = Drive::start();
        let mut localizer = Localizer::new(map, &mut self.rng)?;
        let mut epochs = Vec::with_capacity(self.steps);
        for step in 0..self.steps {
            // Simulate: the truth moves, and the range finder scans the room.
            let (reading, scan) = drive.epoch(step, &models, &mut self.simulator, &mut self.rng)?;
            // Filter: move the particles with the odometry, reweight them with the scan.
            let (report, injection) = localizer.step(&models, reading.as_ref(), &scan, &mut self.metrics)?;
            // Record the posterior before anything edits the particle set.
            epochs.push(Epoch::observe(step, &drive, &localizer.filter, injection, self.figure)?);
            localizer.maintain(step, &report, injection, map, &mut self.rng)?;
            if step == self.kidnap_step {
                drive.kidnap();
            }
        }
        self.score(run, epochs)
    }

    /// Scores a finished run: finds when it localized for good before and after the kidnapping,
    /// records the NEES over those epochs, and writes its CSV.
    fn score(&mut self, run: u32, epochs: Vec<Epoch>) -> Result<(), Box<dyn Error>> {
        let split = self.kidnap_step.saturating_add(1).min(epochs.len());
        let (before, after) = epochs.split_at(split);
        let converged = final_streak(before);
        let recovered = final_streak(after).map(|first| first.saturating_add(split));
        let kidnap_time = self.kidnap_time();
        let outcome = Outcome {
            converged: converged.and_then(|first| epochs.get(first)).map(|epoch| epoch.time),
            recovered: recovered
                .and_then(|first| epochs.get(first))
                .map(|epoch| epoch.time - kidnap_time),
            bimodal: before.iter().any(Epoch::bimodal),
        };
        // Scored from `SETTLING_EPOCHS` into each streak, once the cloud has settled.
        let scored = |step: usize| {
            converged.is_some_and(|first| (first.saturating_add(SETTLING_EPOCHS)..split).contains(&step))
                || recovered.is_some_and(|first| step >= first.saturating_add(SETTLING_EPOCHS))
        };
        let mut csv = Csv::create("navigation_pf", &format!("run-{run}.csv"), &COLUMNS)?;
        for (step, epoch) in epochs.iter().enumerate() {
            let (estimate, covariance) = &epoch.estimate;
            if scored(step) {
                // A cloud resampled from one particle has no spread, so no NEES.
                match self.metrics.record_estimate(step, estimate, covariance, &epoch.truth) {
                    Err(FilterError::NotPositiveDefinite) => self.collapsed = self.collapsed.saturating_add(1),
                    result => result?,
                }
            }
            csv.row(&[
                epoch.time,
                epoch.truth.position.x,
                epoch.truth.position.y,
                epoch.truth.heading.radians(),
                estimate.position.x,
                estimate.position.y,
                estimate.heading.radians(),
                epoch.weights.0,
                epoch.weights.1,
                epoch.injection,
            ])?;
        }
        csv.finish()?;
        let complete = outcome.bimodal && outcome.converged.is_some() && outcome.recovered.is_some();
        if complete && self.figure_run.is_none() {
            self.figure_run = Some((run, epochs));
        }
        self.outcomes.push(outcome);
        Ok(())
    }

    /// The time of the kidnapping, in seconds.
    fn kidnap_time(&self) -> f64 {
        u32::try_from(self.kidnap_step).map_or(0.0, f64::from) * TIME_STEP
    }
}

/// The CSV columns, one row per epoch.
const COLUMNS: [&str; 10] = [
    "time",
    "true_x",
    "true_y",
    "true_heading",
    "estimate_x",
    "estimate_y",
    "estimate_heading",
    "weight_near_truth",
    "weight_near_twin",
    "injection_probability",
];

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 7,
        runs: 50,
        steps: 300,
        figure: false,
    })?;
    let steps = usize::try_from(options.steps)?;
    let mut experiment = Experiment {
        models: models(),
        steps,
        kidnap_step: steps / 2,
        simulator: Simulator::new(options.seed),
        rng: StdRng::seed_from_u64(options.seed),
        metrics: MonteCarlo::new(options.runs, options.steps),
        collapsed: 0,
        outcomes: Vec::new(),
        figure: options.figure,
        figure_run: None,
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }

    let tally = report(&experiment, options.runs);
    if options.figure {
        for path in figures(&experiment)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, &tally)
}

/// How many runs localized before the kidnapping, recovered after it, and showed two modes.
#[derive(Clone, Copy, Debug)]
struct Tally {
    /// Runs that localized for good before the kidnapping.
    converged: usize,
    /// Runs that localized for good after it.
    recovered: usize,
    /// Runs whose posterior had two modes before the kidnapping.
    bimodal: usize,
}

/// Prints the harness summary, the times to converge and to recover, and the count of runs with
/// two modes. Returns the counts, for the checks.
fn report(experiment: &Experiment, runs: u32) -> Tally {
    println!("{}", Summary::HEADER);
    let summary = experiment.metrics.summary("PF R²×SO(2)");
    println!("{summary}");
    let converged: Vec<f64> = experiment
        .outcomes
        .iter()
        .filter_map(|outcome| outcome.converged)
        .collect();
    let recovered: Vec<f64> = experiment
        .outcomes
        .iter()
        .filter_map(|outcome| outcome.recovered)
        .collect();
    let bimodal = experiment.outcomes.iter().filter(|outcome| outcome.bimodal).count();
    println!(
        "  localized for good before the kidnapping in {} of {} runs: median {:.1} s, slowest {:.1} s",
        converged.len(),
        runs,
        median(&converged),
        converged.iter().copied().fold(f64::NAN, f64::max),
    );
    println!(
        "  kidnapped at {:.1} s; recovered for good in {} of {} runs: median {:.1} s after it, slowest {:.1} s",
        experiment.kidnap_time(),
        recovered.len(),
        runs,
        median(&recovered),
        recovered.iter().copied().fold(f64::NAN, f64::max),
    );
    println!(
        "  two modes (at least {:.0}% of the weight on the truth and on its twin) in {bimodal} of {} runs; {} \
         localized epochs with a collapsed cloud",
        100.0 * MODE_WEIGHT,
        runs,
        experiment.collapsed,
    );
    println!(
        "  NEES is recorded only on settled, localized epochs; the % column counts the {} epochs settled in every run",
        summary.nees.steps_checked,
    );
    Tally {
        converged: converged.len(),
        recovered: recovered.len(),
        bimodal,
    }
}

/// The median of some values, NaN for none.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    match (sorted.get(middle.wrapping_sub(1)), sorted.get(middle)) {
        (Some(lower), Some(upper)) if sorted.len().is_multiple_of(2) => f64::midpoint(*lower, *upper),
        (_, Some(value)) => *value,
        _ => f64::NAN,
    }
}

/// Points along the walls and obstacles, for drawing the map.
fn outline(map: &Map) -> Vec<(f64, f64)> {
    const SPACING: f64 = 0.1;
    let mut points = Vec::new();
    // Distances 0, SPACING, 2 SPACING, ... up to `length`.
    let steps = |length: f64| {
        (0..)
            .map(|index: u32| SPACING * f64::from(index))
            .take_while(move |along| *along <= length)
    };
    let mut rectangle = |lower: Vector2<f64>, upper: Vector2<f64>| {
        for along in steps(upper.x - lower.x) {
            points.push((lower.x + along, lower.y));
            points.push((lower.x + along, upper.y));
        }
        for along in steps(upper.y - lower.y) {
            points.push((lower.x, lower.y + along));
            points.push((upper.x, lower.y + along));
        }
    };
    rectangle(map.lower, map.upper);
    for obstacle in &map.obstacles {
        rectangle(obstacle.lower, obstacle.upper);
    }
    points
}

/// The figures, from the first run that shows two modes, localizes and recovers: its particle
/// cloud while localizing and around the kidnapping, and the weight near the truth and near its
/// twin over time.
fn figures(experiment: &Experiment) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (run, epochs) = experiment
        .figure_run
        .as_ref()
        .ok_or("no run showed two modes, localized and recovered")?;
    println!("figures from run {run}");
    let split = experiment.kidnap_step.saturating_add(1).min(epochs.len());
    let (before, after) = epochs.split_at(split);
    let localized = final_streak(before).and_then(|first| before.get(first));
    let recovered = final_streak(after).and_then(|first| after.get(first));
    // After the kidnapping, the posterior just after the filter injected the most random poses.
    let searching = after
        .iter()
        .enumerate()
        .max_by(|first, second| first.1.injection.total_cmp(&second.1.injection))
        .and_then(|(index, _)| after.get(index.saturating_add(1)));
    let map = outline(&experiment.models.range_finder.map);
    let cloud = |snapshots: [(&str, Color, Option<&Epoch>); 3], name: &str| -> Result<PathBuf, Box<dyn Error>> {
        let mut figure = Figure::new("east (m)", "north (m)").dots("map", Color::Black, map.iter().copied());
        for (label, color, epoch) in snapshots {
            if let Some(epoch) = epoch {
                figure = figure.dots(
                    &format!("{label} ({:.1} s)", epoch.time),
                    color,
                    epoch.particles.iter().map(|pose| (pose.position.x, pose.position.y)),
                );
            }
        }
        Ok(figure.save(name)?)
    };
    let localizing = cloud(
        [
            ("first scan", Color::Grey, epochs.first()),
            ("two modes", Color::Orange, before.iter().find(|epoch| epoch.bimodal())),
            ("localized", Color::Blue, localized),
        ],
        "navigation_pf_localization",
    )?;
    let kidnapping = cloud(
        [
            ("before the kidnapping", Color::Blue, before.last()),
            ("searching", Color::Grey, searching),
            ("recovered", Color::Green, recovered),
        ],
        "navigation_pf_kidnapping",
    )?;
    let weights = Figure::new("time (s)", "weight")
        .line(
            "injection probability",
            Color::Grey,
            epochs.iter().map(|epoch| (epoch.time, epoch.injection)),
        )
        .line(
            "near the half-turn twin",
            Color::Orange,
            epochs.iter().map(|epoch| (epoch.time, epoch.weights.1)),
        )
        .line(
            "near the truth",
            Color::Blue,
            epochs.iter().map(|epoch| (epoch.time, epoch.weights.0)),
        )
        .dots("kidnapping", Color::Black, [(experiment.kidnap_time(), 1.0)])
        .save("navigation_pf_weights")?;
    Ok(vec![localizing, kidnapping, weights])
}

/// Fails if too few runs localized or recovered, if no run showed two modes, or if the localized
/// filter is inconsistent.
///
/// A particle filter keeps one of two equally good modes at random, so some runs lock onto the
/// twin until the block on the south wall comes into view and recovery takes over, and on a short
/// horizon a few do not settle in time. The NEES check is on its mean over the epochs where the
/// filter is localized for good, after it settles, against the bounds for a single epoch, as in
/// the other navigation examples.
fn check(experiment: &Experiment, tally: &Tally) -> Result<(), Box<dyn Error>> {
    let Tally {
        converged,
        recovered,
        bimodal,
    } = *tally;
    let runs = u32::try_from(experiment.outcomes.len())?;
    let required = MINIMUM_SUCCESS * f64::from(runs);
    for (name, count) in [
        ("localized before the kidnapping", converged),
        ("recovered from it", recovered),
    ] {
        let count = u32::try_from(count)?;
        if f64::from(count) < required {
            return Err(format!(
                "only {count} of {runs} runs {name}, below {:.0}%",
                100.0 * MINIMUM_SUCCESS
            )
            .into());
        }
    }
    if bimodal == 0 {
        return Err("no run's posterior showed two modes, so the example shows nothing".into());
    }
    let nees = experiment.metrics.summary("").nees;
    let (lower, upper) = nees.bounds;
    // A NaN mean (nothing was recorded) fails too.
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!("mean NEES {:.3} outside [{lower:.3}, {upper:.3}]", nees.mean).into());
    }
    Ok(())
}
