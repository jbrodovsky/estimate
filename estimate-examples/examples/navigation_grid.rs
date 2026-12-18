//! 2-D navigation: grid (Markov) localization with the histogram filter, against the particle filter.
//!
//! The histogram filter is the exact Bayes filter over a finite set of cells: predict is a sum over
//! the cells a move can come from, update is a product with the likelihood, and nothing is
//! approximated except the discretization. The example starts with the textbook case, a robot in a
//! 1-D corridor with doors, small enough to print the whole belief at every step. It then grows to a
//! grid over the pose $(x, y, \theta)$ in the particle-filter example's room, with the same robot,
//! loop and range finder. The motion model is the shared `Unicycle`, evaluated on the grid as a
//! stencil whose heading bins wrap (`GridMotion`), and the likelihood is the shared `RangeFinder`,
//! evaluated at each cell's centre from ranges cast once (`GridRangeFinder`). The particle filter
//! of `navigation_pf` runs on the same simulated drives, so cost and accuracy compare like for like.
//! See `docs/examples/navigation.md`.
//!
//! # The models
//!
//! A histogram filter's state is a cell index, a `usize`, so its models are declared for
//! `ProcessModel<usize>` and `MeasurementModel<usize>`. It asks each model for one number: the
//! log-probability of a move between two cells, and the log-likelihood of a reading at one cell.
//!
//! | Model | What it is | Traits it implements | Defined in |
//! |---|---|---|---|
//! | `CorridorMotion` | a move of $u$ cells round the ring, one short or one past with small probability | `ProcessModel<usize>` (the input is the move), `TransitionDensity<usize>` (`log_transition`), `Neighbourhood` (`sources`) | this file |
//! | `DoorSensor` | door or wall, right most of the time | `MeasurementModel<usize>` (the reading is a `bool`), `Likelihood<usize>` (`log_likelihood`) | this file |
//! | `GridMotion` | the `Unicycle` between cells of the pose grid, for one odometry reading | `ProcessModel<usize>`, `TransitionDensity<usize>`, `Neighbourhood` | `src/navigation.rs` |
//! | `GridRangeFinder` | the `RangeFinder` at each cell's centre, from ranges cast once | `MeasurementModel<usize>`, `Likelihood<usize>` | `src/navigation.rs` |
//! | `Unicycle`, `RangeFinder` | the particle filter's models, as in `navigation_pf` | `GaussianProcess` (sampled through the blanket `SampleProcess`); `Likelihood` | `src/navigation.rs` |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `CorridorMotion`, `DoorSensor` | the corridor's two models, written out in full |
//! | `corridor_run`, `corridor` | one corridor run (simulate, predict, update), and the Monte Carlo loop over runs |
//! | `models` | builds the room's models: `navigation_pf`'s, the grid and the range table |
//! | `Drive` | one simulated drive round the room, which both filters then see |
//! | `Experiment::run_grid` | the histogram filter on a drive: `grid_filter` and `grid_step` are the filter and its recursion |
//! | `Experiment::run_particles` | `navigation_pf`'s particle filter on the same drive |
//! | `Experiment::score` | grades a finished run and writes its CSV |
//! | `main`, `report`, `check` | run both parts, print the tables, draw the figures and check the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example navigation_grid`. It prints the corridor's
//! belief step by step, then the harness summary of both filters over the epochs where both are
//! localized and settled, their time to localize, and their runtime and memory. It writes one CSV
//! per run under `target/examples/navigation_grid/`, and `--figure` redraws
//! `docs/examples/figures/navigation_grid_*.svg`. It exits with an error if the corridor's belief
//! does not end on the truth, if too few runs localize, if no run's grid belief shows two modes, or
//! if the grid filter's mean NEES is out of bounds.

use std::error::Error;
use std::mem::size_of;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use estimate::FilterError;
use estimate::discrete::{HistogramArray, HistogramFilter, HistogramVec, Neighbourhood};
use estimate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{Likelihood, MeasurementModel, ProcessModel, TransitionDensity};
use estimate::particle::{Particle, ParticleFilter, ParticleReport, ParticleVec, Resampling, resample};
use estimate_examples::figure::{Color, Corner, Figure, HeatMap};
use estimate_examples::navigation::{
    Grid, GridMotion, GridRangeFinder, Map, Odometry, Pose, RangeFinder, Unicycle, weighted_covariance,
};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix3, SVector, Vector1, Vector2, Vector3};
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use rand_distr::{Distribution, StandardUniform};

/// The number of cells $N$ in the corridor, a ring: the last cell leads back to the first.
const CORRIDOR_CELLS: usize = 20;
/// The cells with a door.
const DOORS: [usize; 10] = [1, 2, 5, 6, 7, 8, 9, 15, 16, 17];
/// The probabilities of moving one cell short of the command, exactly as commanded, and one cell
/// past it.
const MOVE_PROBABILITIES: [f64; 3] = [0.05, 0.9, 0.05];
/// $p(\text{door} \mid \text{at a door})$ and $p(\text{door} \mid \text{not at a door})$.
const DOOR_DETECTION: (f64, f64) = (0.95, 0.02);
/// The number of moves, one cell each: once around the ring.
const CORRIDOR_MOVES: usize = 20;
/// The number of corridor runs averaged for the checks, each from a start drawn from the uniform
/// prior; the first is printed.
const CORRIDOR_RUNS: u32 = 1000;
/// On average over the runs, the final belief must put at least this probability on the true
/// cell: ten times the uniform $1/N$.
const CORRIDOR_PEAK: f64 = 0.5;
/// The fraction of runs whose final most probable cell must be within one cell of the truth.
const CORRIDOR_NEARBY: f64 = 0.95;
/// The exact filter is calibrated: the mean probability on the true cell and the mean of
/// $\sum_j P(j)^2$ may differ by at most this, about four standard errors over the runs.
const CORRIDOR_CALIBRATION: f64 = 0.04;

/// Seconds between odometry readings and between scans, $\Delta t$.
const TIME_STEP: f64 = 0.4;
/// Odometry speed noise $\sigma_v$, in m/s.
const SPEED_DEVIATION: f64 = 0.05;
/// Odometry yaw-rate noise $\sigma_\omega$, in rad/s.
const TURN_RATE_DEVIATION: f64 = 0.02;
/// Slip as random walks, position (m/√s) and heading (rad/√s); $Q_0$ is their squares times
/// $\Delta t$.
const SLIP_RATE: (f64, f64) = (0.11, 0.0224);
/// Range-finder beams $B$, evenly spaced around the robot.
const BEAMS: usize = 16;
/// The range finder's largest range $r_{\max}$, in metres.
const MAX_RANGE: f64 = 4.0;
/// The hit noise $\sigma_{\mathrm{hit}}$, in metres.
const HIT_DEVIATION: f64 = 0.3;
/// The probability $w_{\mathrm{hit}}$ that a reading is a hit, not clutter.
const HIT_WEIGHT: f64 = 0.9;
/// The side $\Delta_{xy}$ of a grid cell, in metres: twice the nominal 0.25 m, for a quarter of
/// the cost.
const CELL_SIZE: f64 = 0.5;
/// The number of heading bins $N_\theta$, of 10° each. They must be finer than the 15° of
/// `NEAR`: with 15° bins, a belief one bin off is 15° to 22° from the truth, and counts as away.
const HEADING_BINS: usize = 36;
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
/// Smoothing rates $\alpha_{\mathrm{slow}}$ and $\alpha_{\mathrm{fast}}$ of the particle filter's
/// likelihood averages.
const AVERAGING_RATES: (f64, f64) = (0.02, 0.5);
/// A state within this distance (m) and heading (degrees) of a pose counts as near it.
const NEAR: (f64, f64) = (1.0, 15.0);
/// A filter localizes when this much probability is near the truth.
const LOCALIZED_WEIGHT: f64 = 0.9;
/// A localized filter is lost again when less than this much probability is near the truth: as
/// much has left as had to arrive. The gap to `LOCALIZED_WEIGHT` keeps the grid's spread over
/// neighbouring cells, which on the loop's turns can leave half its probability just outside
/// `NEAR`, from restarting the count.
const LOST_WEIGHT: f64 = 0.1;
/// A belief has two modes while at least this much probability is near the truth and as much near
/// its half-turn twin.
const MODE_WEIGHT: f64 = 0.2;
/// Epochs a localized streak must last before its estimates are scored.
const SETTLING_EPOCHS: usize = 5;
/// The fraction of runs in which the grid filter must localize for good.
const GRID_SUCCESS: f64 = 0.9;
/// The fraction of runs in which the particle filter must localize for good, as in `navigation_pf`.
const PARTICLE_SUCCESS: f64 = 0.7;
/// At most this many particles of a snapshot are drawn in a figure.
const DRAWN_PARTICLES: usize = 300;

// --8<-- [start:corridor_models]
/// The corridor's motion: a commanded move of $u$ cells lands one short, on target or one past,
/// around the ring.
///
/// ```math
/// T(j \mid i, u) = \sum_{e \in \lbrace -1, 0, 1 \rbrace} p_e \,
///   \left[ (i + u + e) \bmod N = j \right]
/// ```
#[derive(Clone, Copy, Debug)]
struct CorridorMotion;

// Layer 1, what the model is: a process on a cell index, driven by the commanded move.
impl ProcessModel<usize> for CorridorMotion {
    /// The commanded move $u$, in cells.
    type Input = isize;
}

// Layer 2, what the histogram filter asks of a process: the log-probability of landing on `next`
// from `cell`. `predict` sums it, times the belief, over the sources of every cell.
impl TransitionDensity<usize> for CorridorMotion {
    type Scalar = f64;

    /// $\log T(j \mid i, u)$.
    fn log_transition(&self, next: &usize, cell: &usize, command: &isize) -> Result<f64, FilterError> {
        let probability: f64 = MOVE_PROBABILITIES
            .iter()
            .zip(-1..=1)
            .filter(|(_, error)| landing(*cell, *command, *error) == Some(*next))
            .map(|(probability, _)| probability)
            .sum();
        Ok(probability.ln())
    }
}

// A hint, not a capability: the only cells a move can have come from. With it `predict` adds
// three terms per cell, not N.
impl Neighbourhood for CorridorMotion {
    /// The cells $(j - u - e) \bmod N$ for $e \in \lbrace -1, 0, 1 \rbrace$.
    fn sources(&self, cell: usize, _cell_count: usize, command: &isize) -> impl Iterator<Item = usize> {
        let back = command.checked_neg();
        (-1..=1).filter_map(move |error: isize| landing(cell, back?, error))
    }
}

/// Where a move of `command` cells, off by `error`, takes the robot from `cell`: $(i + u + e)
/// \bmod N$.
fn landing(cell: usize, command: isize, error: isize) -> Option<usize> {
    let landed = isize::try_from(cell).ok()?.checked_add(command)?.checked_add(error)?;
    usize::try_from(landed.checked_rem_euclid(isize::try_from(CORRIDOR_CELLS).ok()?)?).ok()
}

/// The door detector: $p(\text{door} \mid j)$ is high at a door and low elsewhere.
#[derive(Clone, Copy, Debug)]
struct DoorSensor;

// Layer 1, what the model is: a sensor on a cell index whose reading is yes or no. A measurement
// can be any type; only Gaussian filters need it to be a manifold.
impl MeasurementModel<usize> for DoorSensor {
    /// Whether a door was seen.
    type Z = bool;
}

// Layer 2, what the histogram filter asks of a sensor: the log-probability of the reading at one
// cell. `update` adds it to every cell's log-probability and renormalizes.
impl Likelihood<usize> for DoorSensor {
    type Scalar = f64;

    /// $\log p(z \mid j)$.
    fn log_likelihood(&self, cell: &usize, door_seen: &bool) -> Result<f64, FilterError> {
        let (at_door, elsewhere) = DOOR_DETECTION;
        let probability = if DOORS.contains(cell) { at_door } else { elsewhere };
        Ok(if *door_seen { probability } else { 1.0 - probability }.ln())
    }
}
// --8<-- [end:corridor_models]

/// The corridor filter: one probability per cell, in a fixed-size array.
type CorridorFilter = HistogramFilter<f64, HistogramArray<f64, CORRIDOR_CELLS>>;

/// One step of the corridor: the truth, what the sensor said, and the belief after it.
#[derive(Clone, Debug)]
struct CorridorStep {
    /// The true cell.
    truth: usize,
    /// Whether a door was seen.
    door_seen: bool,
    /// $P(j)$ for every cell.
    belief: [f64; CORRIDOR_CELLS],
}

/// What the corridor runs found: the first run's steps, and averages over every run.
#[derive(Clone, Debug)]
struct CorridorOutcome {
    /// The first run, printed and drawn.
    steps: Vec<CorridorStep>,
    /// The final belief's probability on the true cell, averaged over the runs.
    on_truth: f64,
    /// The final belief's $\sum_j P(j)^2$, its expected probability on the truth, averaged over
    /// the runs.
    expected_on_truth: f64,
    /// The fraction of runs whose most probable final cell is within one cell of the truth.
    nearby: f64,
}

/// One corridor run from `start`: the truth, the readings and the belief at every step.
fn corridor_run(start: usize, rng: &mut StdRng) -> Result<Vec<CorridorStep>, Box<dyn Error>> {
    let (at_door, elsewhere) = DOOR_DETECTION;
    // --8<-- [start:corridor_filter]
    // The belief is one log-probability per cell. Equal values are the uniform prior: the filter
    // normalizes them.
    let mut filter: CorridorFilter = HistogramFilter::new([0.0; CORRIDOR_CELLS])?;
    let mut truth = start;
    let mut steps = Vec::with_capacity(CORRIDOR_MOVES.saturating_add(1));
    for step in 0..=CORRIDOR_MOVES {
        // The first reading is taken before the robot moves.
        if step > 0 {
            // Simulate the move, which may slip a cell either way.
            truth = landing(truth, 1, move_error(StandardUniform.sample(rng)))
                .ok_or("the corridor's truth left the corridor")?;
            // Predict: P⁻(j) = Σ_i T(j | i, u) P(i), with the commanded move u = 1 as the input.
            filter.predict(&CorridorMotion, &1)?;
        }
        // Simulate the detector at the true cell.
        let detection = if DOORS.contains(&truth) { at_door } else { elsewhere };
        let draw: f64 = StandardUniform.sample(rng);
        let door_seen = draw < detection;
        // Update: P(j) ∝ p(z | j) P⁻(j).
        filter.update(&DoorSensor, &door_seen)?;
        // --8<-- [end:corridor_filter]
        let mut belief = [0.0; CORRIDOR_CELLS];
        for (cell, probability) in belief.iter_mut().enumerate() {
            *probability = filter.probability(cell)?;
        }
        steps.push(CorridorStep {
            truth,
            door_seen,
            belief,
        });
    }
    Ok(steps)
}

/// Prints what the corridor is, and the header rows of its belief table.
fn print_corridor_header() {
    let (at_door, elsewhere) = DOOR_DETECTION;
    println!(
        "1-D corridor: a ring of {CORRIDOR_CELLS} cells, doors at {DOORS:?}; each step moves 1 cell, one short \
         or one past with probability {} each",
        MOVE_PROBABILITIES.first().copied().unwrap_or(f64::NAN)
    );
    println!(
        "p(door | at a door) = {at_door}, p(door | elsewhere) = {elsewhere}. Belief in % (· below 0.5%), * marks \
         the truth:"
    );
    print!("cell         ");
    for cell in 0..CORRIDOR_CELLS {
        print!("{cell:>4}");
    }
    print!("\ndoor         ");
    for cell in 0..CORRIDOR_CELLS {
        print!("{}", if DOORS.contains(&cell) { "   D" } else { "    " });
    }
    println!();
}

/// Sums over the corridor runs of what each run's final belief says about the truth.
#[derive(Clone, Copy, Debug, Default)]
struct CorridorTally {
    /// The probability on the true cell.
    on_truth: f64,
    /// $\sum_j P(j)^2$: the probability the filter itself expects to have put on the truth.
    expected_on_truth: f64,
    /// The runs whose most probable cell is within one cell of the truth.
    nearby: f64,
}

impl CorridorTally {
    /// Adds one run's final step.
    fn add(&mut self, last: &CorridorStep) {
        self.on_truth += last.belief.get(last.truth).copied().unwrap_or(0.0);
        self.expected_on_truth += last.belief.iter().map(|probability| probability.powi(2)).sum::<f64>();
        let most_probable = last
            .belief
            .iter()
            .enumerate()
            .max_by(|first, second| first.1.total_cmp(second.1))
            .map_or(0, |(cell, _)| cell);
        if ring_distance(most_probable, last.truth) <= 1 {
            self.nearby += 1.0;
        }
    }
}

/// Runs the corridor `CORRIDOR_RUNS` times from a seeded generator, prints the first run's belief
/// at every step, and averages the final beliefs.
fn corridor(seed: u64) -> Result<CorridorOutcome, Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(seed);
    print_corridor_header();
    let mut first = Vec::new();
    let mut tally = CorridorTally::default();
    for run in 0..CORRIDOR_RUNS {
        // The truth starts at a draw from the filter's uniform prior, which is what makes the
        // calibration check below valid.
        let start = rng.random_range(0..CORRIDOR_CELLS);
        let steps = corridor_run(start, &mut rng)?;
        if run == 0 {
            for (step, record) in steps.iter().enumerate() {
                print_corridor_step(step, record.door_seen, record.truth, &record.belief);
            }
            first.clone_from(&steps);
        }
        tally.add(steps.last().ok_or("a corridor run has no steps")?);
    }
    let runs = f64::from(CORRIDOR_RUNS);
    let outcome = CorridorOutcome {
        steps: first,
        on_truth: tally.on_truth / runs,
        expected_on_truth: tally.expected_on_truth / runs,
        nearby: tally.nearby / runs,
    };
    println!(
        "over {CORRIDOR_RUNS} runs from uniform starts, the final belief puts {:.3} on the true cell (uniform: {:.3}; calibrated: \
         Σ P(j)² averages {:.3}), and its peak is within one cell of the truth in {:.0}% of runs",
        outcome.on_truth,
        1.0 / f64::from(u32::try_from(CORRIDOR_CELLS)?),
        outcome.expected_on_truth,
        100.0 * outcome.nearby,
    );
    Ok(outcome)
}

/// The number of cells between `first` and `second`, the short way around the ring.
fn ring_distance(first: usize, second: usize) -> usize {
    let apart = first.abs_diff(second);
    apart.min(CORRIDOR_CELLS.saturating_sub(apart))
}

/// The error of one move, from a uniform draw: one short, none or one past.
fn move_error(draw: f64) -> isize {
    let [short, exact, _] = MOVE_PROBABILITIES;
    match draw {
        draw if draw < short => -1,
        draw if draw < short + exact => 0,
        _ => 1,
    }
}

/// Prints one row of the corridor's belief.
fn print_corridor_step(step: usize, door_seen: bool, truth: usize, belief: &[f64]) {
    print!("step {step:>2} {}  ", if door_seen { "door" } else { "wall" });
    for (cell, probability) in belief.iter().enumerate() {
        let marker = if cell == truth { "*" } else { " " };
        if *probability < 0.005 {
            print!("  ·{marker}");
        } else {
            print!("{:>3.0}{marker}", 100.0 * probability);
        }
    }
    println!();
}

/// The models the filters use, and the truth's motion.
#[derive(Clone, Debug)]
struct Models {
    /// Odometry, with the reading noise and slip in its process noise.
    unicycle: Unicycle,
    /// The truth's motion: the commanded input exactly, up to slip.
    truth_motion: Unicycle,
    /// The range finder in the room.
    range_finder: RangeFinder<BEAMS>,
    /// The grid over the room.
    grid: Grid,
    /// The range finder on the grid, with every cell's ranges cast.
    grid_range_finder: GridRangeFinder<BEAMS>,
    /// How long casting the grid's ranges took.
    casting: Duration,
}

/// Builds the room's models: `navigation_pf`'s unicycle and range finder, and their forms on the
/// grid.
fn models() -> Result<Models, FilterError> {
    let (slip_position, slip_heading) = SLIP_RATE;
    let unicycle = Unicycle {
        time_step: TIME_STEP,
        speed_deviation: SPEED_DEVIATION,
        turn_rate_deviation: TURN_RATE_DEVIATION,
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
    let start = Instant::now();
    // --8<-- [start:grid_models]
    // The cells, and the measurement model on them: every free cell's expected ranges, cast once.
    // The motion model on the grid is not built here. It depends on the odometry reading, so the
    // prediction builds one per step.
    let grid = Grid::new(&range_finder.map, CELL_SIZE, HEADING_BINS)?;
    let grid_range_finder = GridRangeFinder::new(&range_finder, &grid);
    // --8<-- [end:grid_models]
    let casting = start.elapsed();
    Ok(Models {
        unicycle,
        // The odometry noise is in the readings the filters get, not in the truth's motion.
        truth_motion: Unicycle {
            speed_deviation: 0.0,
            turn_rate_deviation: 0.0,
            ..unicycle
        },
        range_finder,
        grid,
        grid_range_finder,
        casting,
    })
}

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

/// Whether a state is within `NEAR` of a pose.
fn is_near(state: &Pose, pose: &Pose) -> bool {
    let (distance, heading) = NEAR;
    let error = state.boxminus(pose);
    error.fixed_rows::<2>(0).norm() < distance && error.z.abs().to_degrees() < heading
}

/// One simulated drive: what both filters see.
#[derive(Clone, Debug)]
struct Drive {
    /// The true pose at each epoch.
    truths: Vec<Pose>,
    /// The odometry reading that moved the robot into each epoch; none for the first.
    readings: Vec<Option<Odometry>>,
    /// The scan at each epoch.
    scans: Vec<SVector<f64, BEAMS>>,
}

impl Drive {
    /// Simulates a drive round the loop, from the loop's west side heading south, with the block
    /// on the south wall out of view.
    fn simulate(
        models: &Models,
        steps: usize,
        simulator: &mut Simulator,
        rng: &mut StdRng,
    ) -> Result<Self, FilterError> {
        let mut truth = Pose {
            position: Vector2::new(LOOP_CENTRE.0 - LOOP_RADIUS, LOOP_CENTRE.1),
            heading: So2::from_degrees(-90.0),
        };
        let mut drive = Self {
            truths: Vec::with_capacity(steps),
            readings: Vec::with_capacity(steps),
            scans: Vec::with_capacity(steps),
        };
        for step in 0..steps {
            // The first scan is taken before the robot moves.
            let reading = if step == 0 {
                None
            } else {
                truth = simulator.advance(&models.truth_motion, &truth, &command())?;
                Some(Odometry {
                    speed: SPEED_DEVIATION.mul_add(simulator.standard_normal(), command().speed),
                    turn_rate: TURN_RATE_DEVIATION.mul_add(simulator.standard_normal(), command().turn_rate),
                })
            };
            drive.truths.push(truth);
            drive.readings.push(reading);
            drive.scans.push(models.range_finder.scan(&truth, rng));
        }
        Ok(drive)
    }
}

/// What one filter believed at one epoch.
#[derive(Clone, Debug)]
struct Belief {
    /// The estimate and its covariance.
    estimate: (Pose, Matrix3<f64>),
    /// The probability near the truth, and near its half turn about the room's centre.
    weights: (f64, f64),
}

impl Belief {
    /// Whether the filter localizes: nearly all of its probability is near the truth.
    fn localizes(&self) -> bool {
        self.weights.0 >= LOCALIZED_WEIGHT
    }

    /// Whether a localized filter is lost: most of its probability is away from the truth.
    fn lost(&self) -> bool {
        self.weights.0 < LOST_WEIGHT
    }

    /// Whether the belief has two modes: on the truth and on its twin.
    fn bimodal(&self) -> bool {
        self.weights.0.min(self.weights.1) >= MODE_WEIGHT
    }
}

/// The epoch at which the filter localized for good: the start of the localized streak that ends
/// the run, if it ends localized. A streak starts when the filter localizes and ends when it is
/// lost.
fn final_streak(beliefs: &[Belief]) -> Option<usize> {
    beliefs
        .iter()
        .enumerate()
        .fold(None, |streak, (step, belief)| match streak {
            Some(_) if belief.lost() => None,
            None if belief.localizes() => Some(step),
            streak => streak,
        })
}

/// Whether an epoch is scored: settled into the final localized streak.
fn settled(streak: Option<usize>, step: usize) -> bool {
    streak.is_some_and(|first| step >= first.saturating_add(SETTLING_EPOCHS))
}

/// The grid filter: one log-probability per cell, in a `Vec`.
type GridFilter = HistogramFilter<f64, HistogramVec<f64>>;

/// The particle filter: particles on the pose manifold, in a `Vec`, with a seeded generator.
type PoseFilter = ParticleFilter<Pose, ParticleVec<Pose>, StdRng>;

/// The probability of the grid cells near a pose.
fn grid_weight_near(grid: &Grid, belief: &[f64], pose: &Pose) -> f64 {
    belief
        .iter()
        .enumerate()
        .map(|(cell, log_probability)| (cell, log_probability.exp()))
        .filter(|(cell, probability)| {
            *probability > 1e-12 && grid.centre(*cell).is_some_and(|centre| is_near(&centre, pose))
        })
        .map(|(_, probability)| probability)
        .sum()
}

/// The weight of the particles near a pose.
fn particle_weight_near(particles: &[Particle<Pose, f64>], pose: &Pose) -> f64 {
    particles
        .iter()
        .filter(|particle| is_near(&particle.state, pose))
        .map(|particle| particle.log_weight.exp())
        .sum()
}

/// Augmented MCL's short- and long-term averages of the per-beam scan likelihood, as in
/// `navigation_pf`.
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

/// $\log(e^a + e^b)$, without overflow.
fn log_sum_exp(first: f64, second: f64) -> f64 {
    let top = first.max(second);
    top + ((first - top).exp() + (second - top).exp()).ln()
}

/// Replaces each particle with a uniform draw over free space with probability `injection`, as in
/// `navigation_pf`.
fn inject(filter: &PoseFilter, map: &Map, injection: f64, rng: &mut StdRng) -> Result<PoseFilter, Box<dyn Error>> {
    let mut particles: ParticleVec<Pose> = Vec::with_capacity(filter.belief().len());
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

/// Draws up to `count` equally weighted particles from the filter's weighted set.
fn thin(filter: &PoseFilter, count: usize, rng: &mut StdRng) -> Result<ParticleVec<Pose>, FilterError> {
    let resampled = resample(filter.belief(), Resampling::Systematic, rng)?;
    let stride = resampled.len().div_ceil(count).max(1);
    Ok(resampled
        .iter()
        .step_by(stride)
        .map(|particle| Particle::new(particle.state))
        .collect())
}

// --8<-- [start:grid_filter]
/// The histogram filter over the pose grid, from the uniform prior over the free cells: no idea
/// where the robot is, stated exactly.
fn grid_filter(grid: &Grid) -> Result<GridFilter, FilterError> {
    HistogramFilter::new(grid.uniform_prior())
}
// --8<-- [end:grid_filter]

// --8<-- [start:grid_update]
/// One epoch of the grid filter's recursion.
///
/// The first epoch has a scan and no odometry reading, so it only updates.
fn grid_step(
    filter: &mut GridFilter,
    models: &Models,
    reading: Option<&Odometry>,
    scan: &SVector<f64, BEAMS>,
) -> Result<(), FilterError> {
    if let Some(reading) = reading {
        // Predict: P⁻(j) = Σ_i T(j | i, ũ) P(i). The transition depends on the reading, so the
        // model is built from it, and the model's own input is empty.
        let motion = GridMotion::new(&models.grid, &models.unicycle, reading)?;
        filter.predict(&motion, &())?;
    }
    // Update: P(j) ∝ p(z | j) P⁻(j), at every cell.
    filter.update(&models.grid_range_finder, scan)?;
    Ok(())
}
// --8<-- [end:grid_update]

/// The grid belief's marginals over position, row by row, and over heading, for the figures.
fn grid_marginals(filter: &GridFilter, grid: &Grid) -> Result<(Vec<f64>, Vec<f64>), FilterError> {
    let mut position = vec![0.0; grid.columns().saturating_mul(grid.rows())];
    filter.marginal(|cell| grid.position_cell(cell).unwrap_or(usize::MAX), &mut position)?;
    let mut heading = vec![0.0; grid.headings()];
    filter.marginal(
        |cell| grid.coordinates(cell).map_or(usize::MAX, |(_, _, heading)| heading),
        &mut heading,
    )?;
    Ok((position, heading))
}

/// `navigation_pf`'s particle filter, from `INITIAL_PARTICLES` poses drawn uniformly over the free
/// space.
fn particle_filter(map: &Map, rng: &mut StdRng) -> Result<PoseFilter, Box<dyn Error>> {
    let mut particles: ParticleVec<Pose> = Vec::with_capacity(INITIAL_PARTICLES);
    for _ in 0..INITIAL_PARTICLES {
        particles.push(Particle::new(
            map.random_free_pose(rng).ok_or("no free space in the map")?,
        ));
    }
    Ok(ParticleFilter::new(particles, StdRng::seed_from_u64(rng.next_u64()))?)
}

/// The particle filter's belief: its weighted mean and sample covariance, and its weight near the
/// truth and near the twin.
fn particle_belief(filter: &PoseFilter, truth: &Pose) -> Result<Belief, FilterError> {
    let estimate = filter.estimate()?;
    let samples = filter
        .belief()
        .iter()
        .map(|particle| (&particle.state, particle.log_weight.exp()));
    Ok(Belief {
        estimate: (estimate, weighted_covariance(&estimate, samples)),
        weights: (
            particle_weight_near(filter.belief(), truth),
            particle_weight_near(filter.belief(), &turned(truth, 180.0)),
        ),
    })
}

/// One epoch of a run: the truth and both filters' beliefs, and the snapshots for the figures.
#[derive(Clone, Debug)]
struct Epoch {
    /// Time, in seconds.
    time: f64,
    /// The true pose.
    truth: Pose,
    /// The grid filter's belief.
    grid: Belief,
    /// The particle filter's belief.
    particles: Belief,
    /// The grid's marginal over $(x, y)$, row by row, if figures are drawn.
    position_marginal: Vec<f64>,
    /// The grid's marginal over heading, if figures are drawn.
    heading_marginal: Vec<f64>,
    /// The posterior particles' positions, resampled and thinned, if figures are drawn.
    cloud: Vec<(f64, f64)>,
}

/// Each filter's scores over the runs.
#[derive(Debug)]
struct Scores {
    /// NEES and RMSE over the epochs where both filters are localized and settled, and runtime
    /// over every epoch.
    metrics: MonteCarlo,
    /// Sums of the squared position and heading errors over the scored epochs, and their count.
    squared_errors: (f64, f64, u32),
    /// When the filter localized for good, per run, in seconds.
    localized: Vec<Option<f64>>,
    /// The number of runs in which the belief had two modes.
    bimodal: u32,
    /// Scored epochs whose covariance was singular (a collapsed particle cloud).
    collapsed: u32,
}

impl Scores {
    /// Empty scores for `runs` runs of `steps` epochs.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            metrics: MonteCarlo::new(runs, steps),
            squared_errors: (0.0, 0.0, 0),
            localized: Vec::new(),
            bimodal: 0,
            collapsed: 0,
        }
    }

    /// Records one scored epoch's estimate against the truth.
    fn record(&mut self, step: usize, belief: &Belief, truth: &Pose) -> Result<(), FilterError> {
        let (estimate, covariance) = &belief.estimate;
        match self.metrics.record_estimate(step, estimate, covariance, truth) {
            Err(FilterError::NotPositiveDefinite) => self.collapsed = self.collapsed.saturating_add(1),
            result => result?,
        }
        let error = truth.boxminus(estimate);
        self.squared_errors.0 += error.fixed_rows::<2>(0).norm_squared();
        self.squared_errors.1 += error.z.powi(2);
        self.squared_errors.2 = self.squared_errors.2.saturating_add(1);
        Ok(())
    }

    /// Position RMSE in metres and heading RMSE in degrees over the scored epochs.
    fn rmse(&self) -> (f64, f64) {
        let (position, heading, count) = self.squared_errors;
        let count = f64::from(count);
        ((position / count).sqrt(), (heading / count).sqrt().to_degrees())
    }

    /// The number of runs that localized for good.
    fn localized_runs(&self) -> usize {
        self.localized.iter().flatten().count()
    }
}

/// Everything the Monte Carlo runs share.
#[derive(Debug)]
struct Experiment {
    /// The models.
    models: Models,
    /// Epochs per run.
    steps: usize,
    /// The truth's random stream.
    simulator: Simulator,
    /// The scans' random stream.
    scan_rng: StdRng,
    /// The particle filter's random stream: its initial particles, injection and generators.
    particle_rng: StdRng,
    /// The grid filter's scores.
    grid: Scores,
    /// The particle filter's scores.
    particles: Scores,
    /// Whether to keep snapshots for the figures.
    figure: bool,
    /// The first run whose grid belief shows two modes and in which both filters localize.
    figure_run: Option<(u32, Vec<Epoch>)>,
}

impl Experiment {
    /// One Monte Carlo run: simulates a drive, runs each filter over it, and scores the pair.
    ///
    /// The drive is simulated in full first, so both filters see the same odometry and scans.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let drive = Drive::simulate(&self.models, self.steps, &mut self.simulator, &mut self.scan_rng)?;
        let mut epochs = self.run_grid(&drive)?;
        self.run_particles(&drive, &mut epochs)?;
        self.score(run, epochs)
    }

    /// Runs the grid filter on a drive and returns its belief at every epoch.
    fn run_grid(&mut self, drive: &Drive) -> Result<Vec<Epoch>, Box<dyn Error>> {
        let models = &self.models;
        let grid = &models.grid;
        let mut filter = grid_filter(grid)?;
        let mut epochs = Vec::with_capacity(self.steps);
        let mut time = 0.0;
        for ((truth, reading), scan) in drive.truths.iter().zip(&drive.readings).zip(&drive.scans) {
            // Filter: predict over the stencil, update at every cell. Timed for the runtime column.
            self.grid
                .metrics
                .time(|| grid_step(&mut filter, models, reading.as_ref(), scan))?;
            if reading.is_some() {
                time += TIME_STEP;
            }
            let (position_marginal, heading_marginal) = if self.figure {
                grid_marginals(&filter, grid)?
            } else {
                (Vec::new(), Vec::new())
            };
            // Record: the belief's mean and covariance, and its probability near the truth and
            // near the twin. The particle filter's half is filled in by `run_particles`.
            epochs.push(Epoch {
                time,
                truth: *truth,
                grid: Belief {
                    estimate: grid.mean_and_covariance(filter.belief())?,
                    weights: (
                        grid_weight_near(grid, filter.belief(), truth),
                        grid_weight_near(grid, filter.belief(), &turned(truth, 180.0)),
                    ),
                },
                particles: Belief {
                    estimate: (*truth, Matrix3::identity()),
                    weights: (0.0, 0.0),
                },
                position_marginal,
                heading_marginal,
                cloud: Vec::new(),
            });
        }
        Ok(epochs)
    }

    /// Runs `navigation_pf`'s particle filter on the same drive, filling in its beliefs.
    fn run_particles(&mut self, drive: &Drive, epochs: &mut [Epoch]) -> Result<(), Box<dyn Error>> {
        let Models {
            unicycle, range_finder, ..
        } = &self.models;
        let map = &range_finder.map;
        let mut filter = particle_filter(map, &mut self.particle_rng)?;
        let mut recovery = Recovery::default();
        for (step, (epoch, (reading, scan))) in epochs
            .iter_mut()
            .zip(drive.readings.iter().zip(&drive.scans))
            .enumerate()
        {
            // Filter: sample the unicycle for every particle, then reweight with the scan.
            let report = self.particles.metrics.time(|| {
                if let Some(reading) = reading {
                    filter.predict(unicycle, reading)?;
                }
                filter.update(range_finder, scan)
            })?;
            let injection = recovery.observe(&report);
            // Record the posterior before anything edits the particle set.
            epoch.particles = particle_belief(&filter, &epoch.truth)?;
            if self.figure {
                // With its own generator, so drawing the figures does not change the results.
                let mut figure_rng = StdRng::seed_from_u64(u64::try_from(step)?);
                epoch.cloud = thin(&filter, DRAWN_PARTICLES, &mut figure_rng)?
                    .iter()
                    .map(|particle| (particle.state.position.x, particle.state.position.y))
                    .collect();
            }
            // Augmented MCL, as in `navigation_pf`: thin the first scan's cloud, and inject random
            // poses after a resampling if the evidence has dropped.
            if step == 0 {
                let thinned = thin(&filter, PARTICLES, &mut self.particle_rng)?;
                filter = ParticleFilter::new(thinned, StdRng::seed_from_u64(self.particle_rng.next_u64()))?;
            }
            if report.resampled() && injection > 0.0 {
                filter = inject(&filter, map, injection, &mut self.particle_rng)?;
            }
        }
        Ok(())
    }

    /// Scores a finished run: when each filter localized for good, and both filters' errors over
    /// the epochs where both are settled; writes the run's CSV.
    fn score(&mut self, run: u32, epochs: Vec<Epoch>) -> Result<(), Box<dyn Error>> {
        let grid_beliefs: Vec<Belief> = epochs.iter().map(|epoch| epoch.grid.clone()).collect();
        let particle_beliefs: Vec<Belief> = epochs.iter().map(|epoch| epoch.particles.clone()).collect();
        let grid_streak = final_streak(&grid_beliefs);
        let particle_streak = final_streak(&particle_beliefs);
        let mut csv = Csv::create("navigation_grid", &format!("run-{run}.csv"), &COLUMNS)?;
        for (step, epoch) in epochs.iter().enumerate() {
            if settled(grid_streak, step) && settled(particle_streak, step) {
                self.grid.record(step, &epoch.grid, &epoch.truth)?;
                self.particles.record(step, &epoch.particles, &epoch.truth)?;
            }
            let (grid_estimate, _) = &epoch.grid.estimate;
            let (particle_estimate, _) = &epoch.particles.estimate;
            csv.row(&[
                epoch.time,
                epoch.truth.position.x,
                epoch.truth.position.y,
                epoch.truth.heading.radians(),
                grid_estimate.position.x,
                grid_estimate.position.y,
                grid_estimate.heading.radians(),
                epoch.grid.weights.0,
                epoch.grid.weights.1,
                particle_estimate.position.x,
                particle_estimate.position.y,
                particle_estimate.heading.radians(),
                epoch.particles.weights.0,
                epoch.particles.weights.1,
            ])?;
        }
        csv.finish()?;
        let time_of = |streak: Option<usize>| streak.and_then(|first| epochs.get(first)).map(|epoch| epoch.time);
        self.grid.localized.push(time_of(grid_streak));
        self.particles.localized.push(time_of(particle_streak));
        let grid_bimodal = grid_beliefs.iter().any(Belief::bimodal);
        if grid_bimodal {
            self.grid.bimodal = self.grid.bimodal.saturating_add(1);
        }
        if particle_beliefs.iter().any(Belief::bimodal) {
            self.particles.bimodal = self.particles.bimodal.saturating_add(1);
        }
        let complete = grid_bimodal && grid_streak.is_some() && particle_streak.is_some();
        if self.figure && complete && self.figure_run.is_none() {
            self.figure_run = Some((run, epochs));
        }
        Ok(())
    }
}

/// The CSV columns, one row per epoch.
const COLUMNS: [&str; 14] = [
    "time",
    "true_x",
    "true_y",
    "true_heading",
    "grid_x",
    "grid_y",
    "grid_heading",
    "grid_weight_near_truth",
    "grid_weight_near_twin",
    "particle_x",
    "particle_y",
    "particle_heading",
    "particle_weight_near_truth",
    "particle_weight_near_twin",
];

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 7,
        runs: 20,
        steps: 150,
        figure: false,
    })?;
    let corridor = corridor(options.seed)?;
    println!();

    let steps = usize::try_from(options.steps)?;
    let mut experiment = Experiment {
        models: models()?,
        steps,
        simulator: Simulator::new(options.seed),
        scan_rng: StdRng::seed_from_u64(options.seed),
        particle_rng: StdRng::seed_from_u64(options.seed.wrapping_add(1)),
        grid: Scores::new(options.runs, options.steps),
        particles: Scores::new(options.runs, options.steps),
        figure: options.figure,
        figure_run: None,
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }
    report(&experiment, options);
    if options.figure {
        for path in figures(&experiment, &corridor.steps)? {
            println!("figure: {}", path.display());
        }
    }
    check(&experiment, &corridor)
}

/// Prints both filters' summaries, their time to localize, and their cost.
fn report(experiment: &Experiment, options: Options) {
    let Models {
        grid,
        grid_range_finder,
        casting,
        ..
    } = &experiment.models;
    println!(
        "2-D grid: {} × {} cells of {CELL_SIZE} m, {HEADING_BINS} heading bins of {:.0}°: {} cells, {} of them free",
        grid.columns(),
        grid.rows(),
        360.0 / f64::from(u32::try_from(HEADING_BINS).unwrap_or(1)),
        grid.cell_count(),
        (0..grid.cell_count()).filter(|cell| grid.is_free(*cell)).count(),
    );
    println!("{}", Summary::HEADER);
    let grid_summary = experiment.grid.metrics.summary("grid");
    let particle_summary = experiment.particles.metrics.summary("PF R²×SO(2)");
    println!("{grid_summary}\n{particle_summary}");
    for (name, scores) in [("grid", &experiment.grid), ("PF", &experiment.particles)] {
        let (position, heading) = scores.rmse();
        let localized: Vec<f64> = scores.localized.iter().flatten().copied().collect();
        println!(
            "  {name:<4} position RMSE {position:.3} m, heading RMSE {heading:.2}°; localized for good in {} of {} \
             runs, median {:.1} s, slowest {:.1} s; two modes in {} runs",
            localized.len(),
            options.runs,
            median(&localized),
            localized.iter().copied().fold(f64::NAN, f64::max),
            scores.bimodal,
        );
    }
    println!(
        "  errors and NEES over the {} epochs where both filters are localized and settled; {} with a collapsed \
         particle cloud",
        experiment.grid.squared_errors.2, experiment.particles.collapsed,
    );
    let belief = grid.cell_count().saturating_mul(size_of::<f64>());
    let particle = size_of::<Particle<Pose, f64>>();
    println!(
        "  memory: grid belief {:.2} MB (and a copy while predicting), ranges cast once {:.1} MB in {:.0} ms; PF \
         {:.1} kB for {PARTICLES} particles, {:.0} kB for the first {INITIAL_PARTICLES}",
        megabytes(belief),
        megabytes(grid_range_finder.table_bytes()),
        casting.as_secs_f64() * 1e3,
        megabytes(PARTICLES.saturating_mul(particle)) * 1e3,
        megabytes(INITIAL_PARTICLES.saturating_mul(particle)) * 1e3,
    );
}

/// A size in megabytes.
fn megabytes(bytes: usize) -> f64 {
    f64::from(u32::try_from(bytes).unwrap_or(u32::MAX)) / 1e6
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

/// Points along the walls and obstacles, for drawing the map: four panels of them, so sparser than
/// `navigation_pf`'s.
fn outline(map: &Map) -> Vec<(f64, f64)> {
    const SPACING: f64 = 0.2;
    let mut points = Vec::new();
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

/// The figures: the corridor's belief over time; the grid's belief over position at four epochs
/// of the figure run, with the particles at the same epochs; its belief over heading over time;
/// and the probability near the truth and its twin for both filters.
fn figures(experiment: &Experiment, corridor_steps: &[CorridorStep]) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let corridor = corridor_figure(corridor_steps)?;
    let (run, epochs) = experiment
        .figure_run
        .as_ref()
        .ok_or("no run showed two modes with both filters localizing")?;
    println!("figures from run {run}");
    let grid = &experiment.models.grid;
    let map = &experiment.models.range_finder.map;
    let snapshots = [
        ("first scan", epochs.first()),
        ("two modes", epochs.iter().find(|epoch| epoch.grid.bimodal())),
        ("localized", epochs.iter().find(|epoch| epoch.grid.localizes())),
        ("last epoch", epochs.last()),
    ];
    let walls = outline(map);
    let mut heat_map = HeatMap::new(
        "east (m)",
        "north (m)",
        map.lower.x..map.upper.x,
        map.lower.y..map.upper.y,
    )
    .panels_per_row(2)
    .equal_axes();
    for (label, epoch) in snapshots {
        let epoch = epoch.ok_or("a snapshot epoch is missing")?;
        let legend = |name: &str| {
            if label == "first scan" {
                name.to_owned()
            } else {
                String::new()
            }
        };
        heat_map = heat_map
            .panel(
                &format!("{label}, {:.1} s", epoch.time),
                grid.columns(),
                epoch.position_marginal.iter().copied(),
            )
            .dots("", Color::Grey, walls.iter().copied())
            .dots(&legend("particles"), Color::Orange, epoch.cloud.iter().copied())
            .dots(
                &legend("truth"),
                Color::Black,
                [(epoch.truth.position.x, epoch.truth.position.y)],
            );
    }
    let belief = heat_map.save("navigation_grid_belief")?;
    let heading = heading_figure(epochs, grid.headings())?;
    let weights = Figure::new("time (s)", "probability")
        .line(
            "PF: near the twin",
            Color::Green,
            epochs.iter().map(|epoch| (epoch.time, epoch.particles.weights.1)),
        )
        .line(
            "PF: near the truth",
            Color::Orange,
            epochs.iter().map(|epoch| (epoch.time, epoch.particles.weights.0)),
        )
        .line(
            "grid: near the twin",
            Color::Grey,
            epochs.iter().map(|epoch| (epoch.time, epoch.grid.weights.1)),
        )
        .line(
            "grid: near the truth",
            Color::Blue,
            epochs.iter().map(|epoch| (epoch.time, epoch.grid.weights.0)),
        )
        .legend(Corner::UpperRight)
        .save("navigation_grid_weights")?;
    Ok(vec![corridor, belief, heading, weights])
}

/// The corridor's belief at every step, a row per step, with the truth.
fn corridor_figure(steps: &[CorridorStep]) -> Result<PathBuf, Box<dyn Error>> {
    let cells = f64::from(u32::try_from(CORRIDOR_CELLS)?);
    let rows = f64::from(u32::try_from(steps.len())?);
    let doors = DOORS.map(|door| door.to_string()).join(", ");
    let truth: Vec<(f64, f64)> = steps
        .iter()
        .enumerate()
        .map(|(step, record)| -> Result<(f64, f64), Box<dyn Error>> {
            Ok((
                f64::from(u32::try_from(record.truth)?) + 0.5,
                f64::from(u32::try_from(step)?) + 0.5,
            ))
        })
        .collect::<Result<_, _>>()?;
    let seen: Vec<(f64, f64)> = steps
        .iter()
        .enumerate()
        .filter(|(_, record)| record.door_seen)
        .map(|(step, _)| -> Result<(f64, f64), Box<dyn Error>> { Ok((0.2, f64::from(u32::try_from(step)?) + 0.5)) })
        .collect::<Result<_, _>>()?;
    Ok(HeatMap::new("cell", "step", 0.0..cells, 0.0..rows)
        .panel(
            &format!("belief after each step's reading (doors at cells {doors})"),
            CORRIDOR_CELLS,
            steps.iter().flat_map(|record| record.belief),
        )
        .dots("door seen", Color::Orange, seen)
        .dots("truth", Color::Black, truth)
        .save("navigation_grid_corridor")?)
}

/// The grid's belief over heading at every epoch, with the true heading.
fn heading_figure(epochs: &[Epoch], headings: usize) -> Result<PathBuf, Box<dyn Error>> {
    let bins = u32::try_from(headings)?;
    let width = 360.0 / f64::from(bins);
    let duration = epochs.last().map_or(1.0, |epoch| epoch.time + TIME_STEP);
    // Rows run from -180° up to 180°: bins N/2 + 1, ..., N - 1, then 0, ..., N/2.
    let half = headings / 2;
    let order: Vec<usize> = (half.saturating_add(1)..headings).chain(0..=half).collect();
    let values = order.iter().flat_map(|bin| {
        epochs
            .iter()
            .map(move |epoch| epoch.heading_marginal.get(*bin).copied().unwrap_or(0.0))
    });
    let lowest = -180.0 + width / 2.0;
    Ok(
        HeatMap::new("time (s)", "heading (°)", 0.0..duration, lowest..(lowest + 360.0))
            .panel("belief over heading", epochs.len(), values)
            .dots(
                "truth",
                Color::Black,
                epochs
                    .iter()
                    .map(|epoch| (epoch.time + TIME_STEP / 2.0, epoch.truth.heading.degrees())),
            )
            .save("navigation_grid_heading")?,
    )
}

/// Fails if the corridor's belief does not end peaked on the truth or is not calibrated, if too few
/// runs localized, if no run's grid belief had two modes, or if the grid filter's mean NEES is out
/// of bounds.
fn check(experiment: &Experiment, corridor: &CorridorOutcome) -> Result<(), Box<dyn Error>> {
    if corridor.on_truth < CORRIDOR_PEAK {
        return Err(format!(
            "the corridor's final belief puts {:.3} on the true cell on average, below {CORRIDOR_PEAK}",
            corridor.on_truth
        )
        .into());
    }
    if corridor.nearby < CORRIDOR_NEARBY {
        return Err(format!(
            "the corridor's final peak is within one cell of the truth in {:.0}% of runs, below {:.0}%",
            100.0 * corridor.nearby,
            100.0 * CORRIDOR_NEARBY
        )
        .into());
    }
    if (corridor.on_truth - corridor.expected_on_truth).abs() > CORRIDOR_CALIBRATION {
        return Err(format!(
            "the corridor's filter is not calibrated: {:.3} on the truth against {:.3} expected",
            corridor.on_truth, corridor.expected_on_truth
        )
        .into());
    }
    let runs = u32::try_from(experiment.grid.localized.len())?;
    for (name, scores, required) in [
        ("grid", &experiment.grid, GRID_SUCCESS),
        ("particle", &experiment.particles, PARTICLE_SUCCESS),
    ] {
        let count = u32::try_from(scores.localized_runs())?;
        if f64::from(count) < required * f64::from(runs) {
            return Err(format!(
                "the {name} filter localized in only {count} of {runs} runs, below {:.0}%",
                100.0 * required
            )
            .into());
        }
    }
    if experiment.grid.bimodal == 0 {
        return Err("no run's grid belief showed two modes, so the example shows nothing".into());
    }
    let nees = experiment.grid.metrics.summary("").nees;
    let (lower, upper) = nees.bounds;
    // A NaN mean (nothing was recorded) fails too.
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!(
            "the grid filter's mean NEES {:.3} is outside [{lower:.3}, {upper:.3}]",
            nees.mean
        )
        .into());
    }
    Ok(())
}
