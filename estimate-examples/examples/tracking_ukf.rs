//! 2-D target tracking through a close pass: a UKF beside the EKF on the same radar data.
//!
//! The scenario is the radar variant of `tracking` (#23), unchanged: a target at nearly constant
//! velocity passes close to a range-bearing radar at the origin, from 1 km out. The UKF and the
//! EKF are handed the same `ConstantVelocity` process and the same `Radar` measurement; only the
//! filter type differs. See `docs/examples/tracking.md`.
//!
//! # The models
//!
//! No model is written for this example. They are the ones `tracking` uses, defined in
//! `estimate-examples/src/tracking.rs`:
//!
//! | Model | What it is | Traits it implements | Which of them the UKF calls |
//! |---|---|---|---|
//! | `ConstantVelocity` | the motion, $f$ and $Q$, with $\Delta t$ as its input | `ProcessModel`, `GaussianProcess`, `LinearizeProcess` | `GaussianProcess`: `transition` at each sigma point, `process_noise` once |
//! | `Radar` | range and bearing, $z = h(x) \boxplus v$ | `MeasurementModel`, `GaussianMeasurement`, `LinearizeMeasurement` | `GaussianMeasurement`: `observe` at each sigma point, `measurement_noise` once |
//! | `RangeBearing` | the radar's measurement space | `Manifold` | `boxminus`, to average the sigma points' bearings and to take the innovation |
//! | `position_sensor` | $z = H x + v$, a `LinearMeasurement` | none by hand | not called: no filter here uses it |
//!
//! The EKF calls the same methods at the mean alone, and the two Jacobians besides
//! (`LinearizeProcess::transition_jacobian`, `LinearizeMeasurement::observation_jacobian`). The
//! UKF never asks for a Jacobian, so a model without the `Linearize*` impls would still run in it.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the models from the constants below |
//! | `Trackers` | the two filters; `Trackers::step` is the predict/update recursion |
//! | `Scores` | RMSE, NEES and NIS over the runs, and the tallies by range to the radar |
//! | `track_target` | one Monte Carlo run: simulate, filter, record |
//! | `main` | runs every target, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example tracking_ukf`. It prints the harness
//! summary for each filter and both filters' NEES and position error by true range to the radar.
//! The random stream is drawn exactly as in `tracking`, so the EKF's numbers are that example's.
//! It writes one CSV per run under `target/examples/tracking_ukf/`, and `--figure` redraws
//! `docs/examples/figures/tracking_ukf_*.svg`. It exits with an error if the UKF's NEES or NIS
//! leave their bounds on too many steps.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::{chi_squared_bounds, chi_squared_quantile, nees};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, GaussianReport, Ukf};
use estimate::model::LinearMeasurement;
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::tracking::{ConstantVelocity, Radar, RangeBearing, position_sensor};
use estimate_examples::{Csv, MonteCarlo, Options, Record, Simulator, Summary};
use nalgebra::{Matrix4, U2, U4, Vector2, Vector4};

/// Seconds between steps, $\Delta t$.
const TIME_STEP: f64 = 1.0;
/// Acceleration noise power spectral density $\tilde q$, in m²/s³.
const ACCELERATION_DENSITY: f64 = 0.5;
/// The position sensor's noise $\sigma_p$, in metres. No filter here uses the sensor, but the
/// truth is drawn with it, exactly as in `tracking`, so the random stream is the same.
const POSITION_DEVIATION: f64 = 10.0;
/// Radar range noise $\sigma_r$, in metres.
const RANGE_DEVIATION: f64 = 10.0;
/// Radar bearing noise $\sigma_b$, in degrees.
const BEARING_DEVIATION_DEGREES: f64 = 1.0;
/// Target speed, in m/s.
const SPEED: f64 = 20.0;
/// Distance from the start to the nominal point of closest approach, along the track, in metres.
const APPROACH_DISTANCE: f64 = 1000.0;
/// Nominal closest approach to the radar, in metres.
const CLOSEST_APPROACH: f64 = 25.0;
/// Where the nominal track crosses the radar's ±π line (the negative $x$ axis), in metres behind
/// the radar.
const CROSSING_DISTANCE: f64 = 500.0;
/// Prior standard deviations of position (m) and velocity (m/s).
const PRIOR_DEVIATION: (f64, f64) = (50.0, 2.0);
/// The fraction of steps whose UKF NEES and NIS must lie in their 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// Upper edges of the range bins for the table, in metres; the last bin is open.
const RANGE_BINS: [f64; 6] = [25.0, 50.0, 100.0, 200.0, 500.0, f64::INFINITY];
/// The range figure's bins: this wide, in metres, and this many from the radar out.
const FIGURE_BINS: (f64, u32) = (10.0, 20);
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 4;

/// One filter's posterior at one step, scored against the truth.
#[derive(Clone, Copy, Debug)]
struct Scored {
    /// The posterior position.
    position: Vector2<f64>,
    /// The squared position error, in m².
    squared_error: f64,
    /// The NEES.
    nees: f64,
}

impl Scored {
    /// Scores a posterior mean and covariance against the true state.
    fn new(mean: &Vector4<f64>, covariance: &Matrix4<f64>, truth: &Vector4<f64>) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            position: mean.fixed_rows::<2>(0).into_owned(),
            squared_error: (truth - mean).fixed_rows::<2>(0).norm_squared(),
            nees: nees(mean, covariance, truth)?,
        })
    }
}

/// One step of one run: what the CSV, the range table and the figures need.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Time, in seconds.
    time: f64,
    /// The true position.
    truth: Vector2<f64>,
    /// The true range from the radar, in metres.
    range: f64,
    /// The EKF.
    extended: Scored,
    /// The UKF.
    unscented: Scored,
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 10] = [
        "time",
        "true_x",
        "true_y",
        "true_range",
        "ekf_x",
        "ekf_y",
        "ukf_x",
        "ukf_y",
        "ekf_nees",
        "ukf_nees",
    ];

    /// The CSV row.
    fn row(&self) -> [f64; 10] {
        [
            self.time,
            self.truth.x,
            self.truth.y,
            self.range,
            self.extended.position.x,
            self.extended.position.y,
            self.unscented.position.x,
            self.unscented.position.y,
            self.extended.nees,
            self.unscented.nees,
        ]
    }
}

/// One filter's NEES and position error in one range bin.
#[derive(Clone, Copy, Debug, Default)]
struct BinTotals {
    /// Sum of the NEES.
    nees: f64,
    /// Samples whose NEES is above the 99% quantile.
    above: u32,
    /// Sum of the squared position errors.
    squared_error: f64,
}

impl BinTotals {
    /// Adds one sample.
    fn add(&mut self, scored: &Scored, threshold: f64) {
        self.nees += scored.nees;
        self.above = self.above.saturating_add(u32::from(scored.nees > threshold));
        self.squared_error += scored.squared_error;
    }
}

/// Both filters' samples in one range bin.
#[derive(Clone, Copy, Debug, Default)]
struct RangeBin {
    /// The number of samples.
    samples: u32,
    /// The EKF's totals.
    extended: BinTotals,
    /// The UKF's totals.
    unscented: BinTotals,
}

/// Both filters' samples, binned by true range to the radar.
#[derive(Clone, Debug)]
struct RangeTable {
    /// The upper edge of each bin, in metres, increasing; a sample beyond the last is dropped.
    edges: Vec<f64>,
    /// One bin per edge.
    bins: Vec<RangeBin>,
}

impl RangeTable {
    /// Empty bins with the given upper edges.
    fn new(edges: Vec<f64>) -> Self {
        let bins = vec![RangeBin::default(); edges.len()];
        Self { edges, bins }
    }

    /// Adds one step of one run to the bin of its true range.
    fn add(&mut self, step: &Step, threshold: f64) {
        if let Some(bin) = self
            .edges
            .iter()
            .position(|&edge| step.range < edge)
            .and_then(|index| self.bins.get_mut(index))
        {
            bin.samples = bin.samples.saturating_add(1);
            bin.extended.add(&step.extended, threshold);
            bin.unscented.add(&step.unscented, threshold);
        }
    }

    /// Each bin with its lower and upper edges.
    fn rows(&self) -> impl Iterator<Item = (f64, f64, &RangeBin)> {
        let lower_edges = std::iter::once(0.0).chain(self.edges.iter().copied());
        lower_edges
            .zip(self.edges.iter().copied())
            .zip(&self.bins)
            .map(|((lower, upper), bin)| (lower, upper, bin))
    }
}

/// The models of the scenario: one process and one radar, shared by both filters.
struct Models {
    /// The target's motion, $f$ and $Q$.
    motion: ConstantVelocity,
    /// The range-bearing radar: the measurement model of both filters.
    radar: Radar,
    /// The Cartesian position sensor. No filter here reads it. The simulator does, so that the
    /// random stream is the one `tracking` draws.
    sensor: LinearMeasurement<f64, U2, U4>,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// These are the calls `tracking` makes. Nothing about a model says which filter will use it, so
/// there is no UKF version of either.
fn models() -> Result<Models, FilterError> {
    Ok(Models {
        motion: ConstantVelocity {
            acceleration_density: ACCELERATION_DENSITY,
        },
        radar: Radar {
            position: Vector2::zeros(),
            range_deviation: RANGE_DEVIATION,
            bearing_deviation: BEARING_DEVIATION_DEGREES.to_radians(),
        },
        sensor: position_sensor(POSITION_DEVIATION)?,
    })
}
// --8<-- [end:models]

/// The two filters that follow one target, on the same radar echoes.
struct Trackers {
    /// The EKF: linearizes the radar at the prior mean. `Ekf<X>` is another name for `Kf<X>`.
    extended: Ekf<Vector4<f64>>,
    /// The UKF: sends $2n + 1 = 9$ sigma points through the same radar model.
    unscented: Ukf<Vector4<f64>>,
}

/// What the two updates of one step reported: innovation, NIS and log-likelihood.
struct Reports {
    /// The EKF's update report.
    extended: GaussianReport<f64, U2>,
    /// The UKF's update report.
    unscented: GaussianReport<f64, U2>,
}

// --8<-- [start:filters]
impl Trackers {
    /// Starts both filters from the same prior $\mathcal{N}(\bar x_0, P_0)$.
    ///
    /// The filter type is the only difference between them: neither constructor is told which
    /// models it will be handed.
    fn new(prior_mean: Vector4<f64>, prior_covariance: Matrix4<f64>) -> Result<Self, FilterError> {
        Ok(Self {
            extended: Ekf::new(prior_mean, Dense::new(prior_covariance)?)?,
            unscented: Ukf::new(prior_mean, Dense::new(prior_covariance)?)?,
        })
    }

    /// One step of the recursion for each filter: predict through the motion model, then update
    /// on the radar echo. The two make the same calls with the same arguments.
    fn step(
        &mut self,
        models: &Models,
        time_step: f64,
        echo: &RangeBearing,
        scores: &mut Scores,
    ) -> Result<Reports, FilterError> {
        let (extended, unscented) = (&mut self.extended, &mut self.unscented);
        // The EKF evaluates f, F, h and H once each, at its mean.
        let extended_report = scores.extended.time(|| {
            extended.predict(&models.motion, &time_step)?;
            extended.update(&models.radar, echo)
        })?;
        // The UKF evaluates f and h at each of its nine sigma points, and never asks for F or H.
        let unscented_report = scores.unscented.time(|| {
            unscented.predict(&models.motion, &time_step)?;
            unscented.update(&models.radar, echo)
        })?;
        Ok(Reports {
            extended: extended_report,
            unscented: unscented_report,
        })
    }
}
// --8<-- [end:filters]

/// Everything accumulated over the Monte Carlo runs.
struct Scores {
    /// The EKF's RMSE, NEES, NIS and runtime.
    extended: MonteCarlo,
    /// The UKF's.
    unscented: MonteCarlo,
    /// Both filters' samples in the bins of the printed table.
    range_table: RangeTable,
    /// The same samples in the finer bins of the range figure.
    range_figure: RangeTable,
    /// The 99% quantile of $\chi^2_4$: a NEES above it counts as an outlier.
    threshold: f64,
}

impl Scores {
    /// Empty scores for `runs` runs of `steps` steps.
    fn new(runs: u32, steps: u32) -> Result<Self, FilterError> {
        let (figure_bin_width, figure_bins) = FIGURE_BINS;
        Ok(Self {
            extended: MonteCarlo::new(runs, steps),
            unscented: MonteCarlo::new(runs, steps),
            range_table: RangeTable::new(RANGE_BINS.to_vec()),
            range_figure: RangeTable::new((1..=figure_bins).map(|bin| figure_bin_width * f64::from(bin)).collect()),
            threshold: chi_squared_quantile(0.99, STATE_DIMENSION)?,
        })
    }

    /// Scores both posteriors against the truth at one step, and returns the step's record.
    ///
    /// The harness gets each posterior and its update report, for the RMSE, NEES and NIS over
    /// the runs. The range tables get the same posteriors under the step's true range, which is
    /// what shows where each filter stops being consistent.
    fn record(
        &mut self,
        index: usize,
        record: &Record<Vector4<f64>, f64, Vector2<f64>>,
        trackers: &Trackers,
        reports: &Reports,
        radar: &Radar,
    ) -> Result<Step, Box<dyn Error>> {
        let truth = &record.truth;
        let (extended_belief, unscented_belief) = (trackers.extended.belief(), trackers.unscented.belief());
        let extended_covariance = extended_belief.covariance().dense();
        let unscented_covariance = unscented_belief.covariance().dense();
        self.extended.record(
            index,
            extended_belief.mean(),
            &extended_covariance,
            truth,
            &reports.extended,
        )?;
        self.unscented.record(
            index,
            unscented_belief.mean(),
            &unscented_covariance,
            truth,
            &reports.unscented,
        )?;
        let step = Step {
            time: record.time * TIME_STEP,
            truth: truth.fixed_rows::<2>(0).into_owned(),
            range: (truth.fixed_rows::<2>(0) - radar.position).norm(),
            extended: Scored::new(extended_belief.mean(), &extended_covariance, truth)?,
            unscented: Scored::new(unscented_belief.mean(), &unscented_covariance, truth)?,
        };
        self.range_table.add(&step, self.threshold);
        self.range_figure.add(&step, self.threshold);
        Ok(step)
    }
}

/// One Monte Carlo run: simulates a target, tracks it with both filters, and writes the run's CSV.
///
/// Returns the run's steps, for the figures.
fn track_target(
    run: u32,
    models: &Models,
    time_steps: &[f64],
    simulator: &mut Simulator,
    scores: &mut Scores,
) -> Result<Vec<Step>, Box<dyn Error>> {
    let (prior_mean, prior_covariance) = prior();
    // The truth starts from a draw of the prior and is stepped with the filters' own motion
    // model. It is drawn exactly as in `tracking`, position fixes included, so the radar echoes
    // below are that example's.
    let start = prior_mean + simulator.tangent_noise(&prior_mean, &prior_covariance)?;
    let truth = simulator.simulate(&models.motion, &models.sensor, start, time_steps)?;

    let mut trackers = Trackers::new(prior_mean, prior_covariance)?;
    let mut csv = Csv::create("tracking_ukf", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let mut steps = Vec::with_capacity(truth.len());
    for (index, record) in truth.iter().enumerate() {
        // Measure: the radar looks at the true state. Both filters get this one echo.
        let echo = simulator.measure(&models.radar, &record.truth)?;
        // Filter: predict and update each tracker.
        let reports = trackers.step(models, record.input, &echo, scores)?;
        // Score: compare each posterior with the truth.
        let step = scores.record(index, record, &trackers, &reports, &models.radar)?;
        csv.row(&step.row())?;
        steps.push(step);
    }
    csv.finish()?;
    Ok(steps)
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 500,
        steps: 100,
        figure: false,
    })?;
    let models = models()?;
    // The process model's input is the time step, the same on every step.
    let time_steps = vec![TIME_STEP; usize::try_from(options.steps)?];

    let mut simulator = Simulator::new(options.seed);
    let mut scores = Scores::new(options.runs, options.steps)?;
    let mut run_zero = Vec::new();
    for run in 0..options.runs {
        let steps = track_target(run, &models, &time_steps, &mut simulator, &mut scores)?;
        if run == 0 {
            run_zero = steps;
        }
    }

    let extended_summary = scores.extended.summary("EKF radar");
    let unscented_summary = scores.unscented.summary("UKF radar");
    println!("{}\n{extended_summary}\n{unscented_summary}", Summary::HEADER);
    print_range_table(&scores.range_table, scores.threshold);
    if options.figure {
        for path in figures(
            &run_zero,
            &scores.extended,
            &scores.unscented,
            &scores.range_figure,
            options.runs,
        )? {
            println!("figure: {}", path.display());
        }
    }
    check(&unscented_summary)
}

/// The prior $\mathcal{N}(\bar x_0, P_0)$ of `tracking`: a target on the nominal track,
/// `APPROACH_DISTANCE` before its closest approach.
///
/// The nominal track crosses the negative $x$ axis `CROSSING_DISTANCE` behind the radar and passes
/// it at `CLOSEST_APPROACH`, so its heading is $\alpha = \arcsin(d / X_c)$ above the $x$ axis.
fn prior() -> (Vector4<f64>, Matrix4<f64>) {
    let heading = (CLOSEST_APPROACH / CROSSING_DISTANCE).asin();
    let direction = Vector2::new(heading.cos(), heading.sin());
    // The closest point to the radar is the foot of the perpendicular from the origin.
    let closest = Vector2::new(-direction.y, direction.x) * CLOSEST_APPROACH;
    let start = closest - direction * APPROACH_DISTANCE;
    let velocity = direction * SPEED;
    let (position_deviation, velocity_deviation) = PRIOR_DEVIATION;
    let covariance = Matrix4::from_diagonal(&Vector4::new(
        position_deviation.powi(2),
        position_deviation.powi(2),
        velocity_deviation.powi(2),
        velocity_deviation.powi(2),
    ));
    (Vector4::new(start.x, start.y, velocity.x, velocity.y), covariance)
}

/// Prints both filters' NEES and position error by true range to the radar: the mean NEES, the
/// percentage of samples above $\chi^2_4(0.99)$ (1% for a consistent filter), and the position
/// RMSE.
fn print_range_table(table: &RangeTable, threshold: f64) {
    println!(
        "\nBy true range to the radar: mean NEES (4 if consistent), the share of samples above \
         chi-squared(4) 99% = {threshold:.2} (1% if consistent), and position RMSE (m)"
    );
    println!("  range (m)       samples   EKF NEES  EKF >99%  EKF RMSE   UKF NEES  UKF >99%  UKF RMSE");
    for (lower, upper, bin) in table.rows() {
        if bin.samples > 0 {
            let count = f64::from(bin.samples);
            let columns = |totals: &BinTotals| {
                format!(
                    "{:>9.2}  {:>7.1}%  {:>8.2}",
                    totals.nees / count,
                    100.0 * f64::from(totals.above) / count,
                    (totals.squared_error / count).sqrt(),
                )
            };
            println!(
                "  {lower:>5.0} to {upper:>5.0}  {:>8}  {}  {}",
                bin.samples,
                columns(&bin.extended),
                columns(&bin.unscented),
            );
        }
    }
}

/// The figures, on a log scale: both filters' run-averaged NEES against the 95% bounds, and their
/// mean NEES by true range to the radar.
fn figures(
    run_zero: &[Step],
    extended_metrics: &MonteCarlo,
    unscented_metrics: &MonteCarlo,
    range_figure: &RangeTable,
    runs: u32,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95_f64)?;
    let times: Vec<f64> = run_zero.iter().map(|step| step.time).collect();
    let log_average = |metrics: &MonteCarlo| -> Vec<(f64, f64)> {
        times
            .iter()
            .copied()
            .zip(metrics.nees_per_step().into_iter().map(f64::log10))
            .collect()
    };
    let nees = Figure::new("time (s)", "log10 NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            times.iter().map(|&time| (time, lower.log10(), upper.log10())),
        )
        .line("EKF", Color::Orange, log_average(extended_metrics))
        .line("UKF", Color::Blue, log_average(unscented_metrics))
        .legend(Corner::UpperRight)
        .save("tracking_ukf_nees")?;
    // Each bin at its midpoint; empty bins are left out.
    let log_mean = |totals: fn(&RangeBin) -> &BinTotals| -> Vec<(f64, f64)> {
        range_figure
            .rows()
            .filter(|(_, _, bin)| bin.samples > 0)
            .map(|(lower, upper, bin)| {
                (
                    f64::midpoint(lower, upper),
                    (totals(bin).nees / f64::from(bin.samples)).log10(),
                )
            })
            .collect()
    };
    let far = range_figure.edges.last().copied().unwrap_or(0.0);
    let expected = f64::from(STATE_DIMENSION).log10();
    let range = Figure::new("true range to the radar (m)", "log10 mean NEES")
        .line("expected (n = 4)", Color::Grey, [(0.0, expected), (far, expected)])
        .line("EKF", Color::Orange, log_mean(|bin| &bin.extended))
        .line("UKF", Color::Blue, log_mean(|bin| &bin.unscented))
        .legend(Corner::UpperRight)
        .save("tracking_ukf_range")?;
    Ok(vec![nees, range])
}

/// Fails if the UKF's NEES or NIS is outside its bounds on too many steps.
fn check(unscented: &Summary) -> Result<(), Box<dyn Error>> {
    for (name, statistic) in [("UKF NEES", &unscented.nees), ("UKF NIS", &unscented.nis)] {
        // A NaN fraction (nothing was checked) fails too.
        if statistic.fraction_inside.is_nan() || statistic.fraction_inside < MINIMUM_FRACTION_INSIDE {
            return Err(format!(
                "{name} inside its bounds on {:.1}% of steps, below {:.0}%",
                100.0 * statistic.fraction_inside,
                100.0 * MINIMUM_FRACTION_INSIDE
            )
            .into());
        }
    }
    Ok(())
}
