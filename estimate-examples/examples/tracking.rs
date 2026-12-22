//! 2-D target tracking: a KF with a Cartesian position sensor and an EKF with a range-bearing
//! radar, on the same simulated targets.
//!
//! A target moves at nearly constant velocity past a radar at the origin, from 1 km out. Both
//! variants use the same process model and the same filter type, `Kf<Vector4<f64>>`; only the
//! measurement model differs. See `docs/examples/tracking.md` for the models.
//!
//! # The models
//!
//! The models are defined in `estimate-examples/src/tracking.rs`, where each `impl` block is the
//! code you would write for a model of your own:
//!
//! | Model | What it is | Traits it implements |
//! |---|---|---|
//! | `ConstantVelocity` | the motion, $f$ and $Q$, with $\Delta t$ as its input | `ProcessModel` (the input type), `GaussianProcess` (`transition`, `process_noise`), `LinearizeProcess` (`transition_jacobian`) |
//! | `position_sensor` | $z = H x + v$ | none by hand: the library's `LinearMeasurement`, from $H$ and $R$ |
//! | `Radar` | range and bearing, $z = h(x) \boxplus v$ | `MeasurementModel` (the measurement type), `GaussianMeasurement` (`observe`, `measurement_noise`), `LinearizeMeasurement` (`observation_jacobian`) |
//! | `RangeBearing` | the radar's measurement space | `Manifold` (`boxplus`, `boxminus`), so the bearing wraps |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the three models from the constants below |
//! | `Trackers` | the two filters; `Trackers::step` is the predict/update recursion |
//! | `Scores` | RMSE, NEES and NIS over the runs, and the range and bearing tallies |
//! | `track_target` | one Monte Carlo run: simulate, filter, record |
//! | `main` | runs every target, prints the tables, draws the figures and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example tracking`. It prints the harness summary
//! for each variant, both filters' NEES by true range to the radar, and the largest bearing
//! innovation seen while the target was near the radar's ±π line. It writes one CSV per run under
//! `target/examples/tracking/`, and `--figure` redraws `docs/examples/figures/tracking_*.svg`.
//! It exits with an error if the KF's NEES or NIS leave their bounds on too many steps, or if a
//! bearing innovation near ±π is a wrap-around spike.

use std::error::Error;
use std::f64::consts::PI;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::consistency::{chi_squared_bounds, chi_squared_quantile, nees};
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{GaussianReport, Kf};
use estimate::model::{GaussianMeasurement, LinearMeasurement};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::tracking::{ConstantVelocity, Radar, RangeBearing, position_sensor};
use estimate_examples::{Csv, MonteCarlo, Options, Record, Simulator, Summary};
use nalgebra::{Matrix4, U2, U4, Vector2, Vector4};

/// Seconds between steps, $\Delta t$.
const TIME_STEP: f64 = 1.0;
/// Acceleration noise power spectral density $\tilde q$, in m²/s³.
const ACCELERATION_DENSITY: f64 = 0.5;
/// Position sensor noise $\sigma_p$, in metres.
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
/// The fraction of steps whose KF NEES and NIS must lie in their 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// Within this angle of ±π, in degrees, the target counts as near the cut behind the radar.
const NEAR_CUT_DEGREES: f64 = 5.0;
/// A bearing innovation above this, in degrees, is a wrap-around spike: plain subtraction gives
/// about 360°, while a real innovation is a few $\sigma_b$.
const SPIKE_DEGREES: f64 = 90.0;
/// Upper edges of the range bins for the NEES table, in metres; the last bin is open.
const RANGE_BINS: [f64; 6] = [25.0, 50.0, 100.0, 200.0, 500.0, f64::INFINITY];
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 4;

/// One step of one run: what the CSV, the range table and the figures need.
#[derive(Clone, Copy, Debug)]
struct Step {
    /// Time, in seconds.
    time: f64,
    /// The true position.
    truth: Vector2<f64>,
    /// The KF's posterior position.
    kf: Vector2<f64>,
    /// The EKF's posterior position.
    ekf: Vector2<f64>,
    /// The true range from the radar, in metres.
    range: f64,
    /// The true bearing from the radar, in radians.
    bearing: f64,
    /// The measured bearing, in radians.
    measured_bearing: f64,
    /// The EKF's predicted bearing $h(x^-)$, in radians.
    predicted_bearing: f64,
    /// The bearing innovation $z \boxminus h(x^-)$, in radians.
    bearing_innovation: f64,
    /// The KF's NEES.
    kf_nees: f64,
    /// The EKF's NEES.
    ekf_nees: f64,
}

impl Step {
    /// The CSV header.
    const COLUMNS: [&str; 13] = [
        "time",
        "true_x",
        "true_y",
        "kf_x",
        "kf_y",
        "ekf_x",
        "ekf_y",
        "true_range",
        "measured_bearing",
        "predicted_bearing",
        "bearing_innovation",
        "kf_nees",
        "ekf_nees",
    ];

    /// The CSV row.
    fn row(&self) -> [f64; 13] {
        [
            self.time,
            self.truth.x,
            self.truth.y,
            self.kf.x,
            self.kf.y,
            self.ekf.x,
            self.ekf.y,
            self.range,
            self.measured_bearing,
            self.predicted_bearing,
            self.bearing_innovation,
            self.kf_nees,
            self.ekf_nees,
        ]
    }

    /// What plain subtraction would give for the bearing innovation, in radians.
    fn subtracted_bearing_innovation(&self) -> f64 {
        self.measured_bearing - self.predicted_bearing
    }
}

/// Both filters' NEES in one range bin.
#[derive(Clone, Copy, Debug, Default)]
struct RangeBin {
    /// The number of samples.
    samples: u32,
    /// Sum of the EKF's NEES.
    ekf_sum: f64,
    /// Samples whose EKF NEES is above the 99% quantile.
    ekf_above: u32,
    /// Sum of the KF's NEES.
    kf_sum: f64,
    /// Samples whose KF NEES is above the 99% quantile.
    kf_above: u32,
}

impl RangeBin {
    /// Adds one step's NEES values.
    fn add(&mut self, step: &Step, threshold: f64) {
        self.samples = self.samples.saturating_add(1);
        self.ekf_sum += step.ekf_nees;
        self.kf_sum += step.kf_nees;
        self.ekf_above = self.ekf_above.saturating_add(u32::from(step.ekf_nees > threshold));
        self.kf_above = self.kf_above.saturating_add(u32::from(step.kf_nees > threshold));
    }
}

/// The models of the scenario: one process, and two sensors that watch it.
struct Models {
    /// The target's motion, $f$ and $Q$. Shared by both filters.
    motion: ConstantVelocity,
    /// The Cartesian position sensor, linear: the KF's measurement model.
    sensor: LinearMeasurement<f64, U2, U4>,
    /// The range-bearing radar, nonlinear: the EKF's measurement model.
    radar: Radar,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// The models are defined in `estimate_examples::tracking`: `ConstantVelocity` and `Radar` are
/// structs with hand-written trait impls, and `position_sensor` fills in the library's
/// `LinearMeasurement` from its $H$ and $R$ matrices.
fn models() -> Result<Models, FilterError> {
    Ok(Models {
        motion: ConstantVelocity {
            acceleration_density: ACCELERATION_DENSITY,
        },
        sensor: position_sensor(POSITION_DEVIATION)?,
        radar: Radar {
            position: Vector2::zeros(),
            range_deviation: RANGE_DEVIATION,
            bearing_deviation: BEARING_DEVIATION_DEGREES.to_radians(),
        },
    })
}
// --8<-- [end:models]

/// The two filters that follow one target.
struct Trackers {
    /// Updated with position fixes. The models are linear, so this is the textbook KF.
    kf: Kf<Vector4<f64>>,
    /// Updated with radar echoes. The same type: a nonlinear model is what makes it an EKF.
    ekf: Kf<Vector4<f64>>,
}

/// What the two updates of one step reported.
struct Reports {
    /// The KF's update report: innovation, NIS and log-likelihood.
    kf: GaussianReport<f64, U2>,
    /// The EKF's update report.
    ekf: GaussianReport<f64, U2>,
    /// The EKF's predicted bearing $h(x^-)$, in radians, for the wrap-around check.
    predicted_bearing: f64,
}

// --8<-- [start:filters]
impl Trackers {
    /// Starts both filters from the same prior $\mathcal{N}(\bar x_0, P_0)$.
    fn new(prior_mean: Vector4<f64>, prior_covariance: Matrix4<f64>) -> Result<Self, FilterError> {
        Ok(Self {
            kf: Kf::new(prior_mean, Dense::new(prior_covariance)?)?,
            ekf: Kf::new(prior_mean, Dense::new(prior_covariance)?)?,
        })
    }

    /// One step of the recursion for each filter: predict through the motion model, then update
    /// on that filter's sensor. The calls are the same; only the measurement model differs.
    fn step(
        &mut self,
        models: &Models,
        time_step: f64,
        position_fix: &Vector2<f64>,
        echo: &RangeBearing,
        scores: &mut Scores,
    ) -> Result<Reports, FilterError> {
        let (kf, ekf) = (&mut self.kf, &mut self.ekf);
        let kf_report = scores.kf.time(|| {
            kf.predict(&models.motion, &time_step)?;
            kf.update(&models.sensor, position_fix)
        })?;
        // The innovation is taken at the prior, z ⊟ h(x⁻), so keep h(x⁻) for the record.
        let mut predicted_bearing = 0.0;
        let ekf_report = scores.ekf.time(|| {
            ekf.predict(&models.motion, &time_step)?;
            predicted_bearing = models.radar.observe(ekf.belief().mean()).bearing.radians();
            ekf.update(&models.radar, echo)
        })?;
        Ok(Reports {
            kf: kf_report,
            ekf: ekf_report,
            predicted_bearing,
        })
    }
}
// --8<-- [end:filters]

/// Everything accumulated over the Monte Carlo runs.
struct Scores {
    /// The KF's RMSE, NEES, NIS and runtime.
    kf: MonteCarlo,
    /// The EKF's.
    ekf: MonteCarlo,
    /// Both filters' NEES, binned by true range to the radar.
    range_bins: [RangeBin; RANGE_BINS.len()],
    /// The 99% quantile of $\chi^2_4$: a NEES above it counts as an outlier.
    threshold: f64,
    /// The largest bearing innovation seen while the target was near the ±π line, in degrees.
    largest_near_cut: f64,
}

impl Scores {
    /// Empty scores for `runs` runs of `steps` steps.
    fn new(runs: u32, steps: u32) -> Result<Self, FilterError> {
        Ok(Self {
            kf: MonteCarlo::new(runs, steps),
            ekf: MonteCarlo::new(runs, steps),
            range_bins: [RangeBin::default(); RANGE_BINS.len()],
            threshold: chi_squared_quantile(0.99, STATE_DIMENSION)?,
            largest_near_cut: 0.0,
        })
    }

    /// Scores both posteriors against the truth at one step, and returns the step's record.
    fn record(
        &mut self,
        index: usize,
        record: &Record<Vector4<f64>, f64, Vector2<f64>>,
        trackers: &Trackers,
        echo: &RangeBearing,
        reports: &Reports,
        radar: &Radar,
    ) -> Result<Step, FilterError> {
        let truth = &record.truth;
        let (kf_belief, ekf_belief) = (trackers.kf.belief(), trackers.ekf.belief());
        let (kf_covariance, ekf_covariance) = (kf_belief.covariance().dense(), ekf_belief.covariance().dense());
        self.kf
            .record(index, kf_belief.mean(), &kf_covariance, truth, &reports.kf)?;
        self.ekf
            .record(index, ekf_belief.mean(), &ekf_covariance, truth, &reports.ekf)?;
        let seen = radar.observe(truth);
        let step = Step {
            time: record.time * TIME_STEP,
            truth: truth.fixed_rows::<2>(0).into_owned(),
            kf: kf_belief.mean().fixed_rows::<2>(0).into_owned(),
            ekf: ekf_belief.mean().fixed_rows::<2>(0).into_owned(),
            range: seen.range,
            bearing: seen.bearing.radians(),
            measured_bearing: echo.bearing.radians(),
            predicted_bearing: reports.predicted_bearing,
            bearing_innovation: reports.ekf.innovation().y,
            kf_nees: nees(kf_belief.mean(), &kf_covariance, truth)?,
            ekf_nees: nees(ekf_belief.mean(), &ekf_covariance, truth)?,
        };
        if let Some(bin) = RANGE_BINS
            .iter()
            .position(|&edge| step.range < edge)
            .and_then(|bin| self.range_bins.get_mut(bin))
        {
            bin.add(&step, self.threshold);
        }
        if PI - step.bearing.abs() < NEAR_CUT_DEGREES.to_radians() {
            self.largest_near_cut = self.largest_near_cut.max(step.bearing_innovation.abs().to_degrees());
        }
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
    // The truth starts from a draw of the prior, so the filters' prior is the right one. The
    // simulator steps the truth with the same motion model, and reads the position sensor.
    let start = prior_mean + simulator.tangent_noise(&prior_mean, &prior_covariance)?;
    let truth = simulator.simulate(&models.motion, &models.sensor, start, time_steps)?;

    let mut trackers = Trackers::new(prior_mean, prior_covariance)?;
    let mut csv = Csv::create("tracking", &format!("run-{run}.csv"), &Step::COLUMNS)?;
    let mut steps = Vec::with_capacity(truth.len());
    for (index, record) in truth.iter().enumerate() {
        // The radar looks at the same true state the position sensor did.
        let echo = simulator.measure(&models.radar, &record.truth)?;
        let reports = trackers.step(models, record.input, &record.measurement, &echo, scores)?;
        let step = scores.record(index, record, &trackers, &echo, &reports, &models.radar)?;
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

    let kf_summary = scores.kf.summary("KF position");
    let ekf_summary = scores.ekf.summary("EKF radar");
    println!("{}\n{kf_summary}\n{ekf_summary}", Summary::HEADER);
    print_range_table(&scores.range_bins, scores.threshold);
    println!(
        "\nlargest bearing innovation within {NEAR_CUT_DEGREES}° of ±π: {:.2}° \
         (plain subtraction would show spikes of about 360°)",
        scores.largest_near_cut
    );
    if options.figure {
        for path in figures(&run_zero, &scores.kf, &scores.ekf, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&kf_summary, scores.largest_near_cut)
}

/// The prior $\mathcal{N}(\bar x_0, P_0)$: a target on the nominal track, `APPROACH_DISTANCE`
/// before its closest approach.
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

/// Prints both filters' NEES by true range to the radar: the mean, and the percentage of samples
/// above $\chi^2_4(0.99)$, which is 1% for a consistent filter.
fn print_range_table(bins: &[RangeBin], threshold: f64) {
    println!(
        "\nNEES by true range to the radar: the mean (4 if consistent) and the share of samples above \
         chi-squared(4) 99% = {threshold:.2} (1% if consistent)"
    );
    println!("  range (m)       samples   KF mean  KF >99%   EKF mean  EKF >99%");
    let mut lower = 0.0;
    for (upper, bin) in RANGE_BINS.iter().zip(bins) {
        if bin.samples > 0 {
            let count = f64::from(bin.samples);
            println!(
                "  {lower:>5.0} to {upper:>5.0}  {:>8}  {:>8.2}  {:>6.1}%  {:>9.2}  {:>7.1}%",
                bin.samples,
                bin.kf_sum / count,
                100.0 * f64::from(bin.kf_above) / count,
                bin.ekf_sum / count,
                100.0 * f64::from(bin.ekf_above) / count,
            );
        }
        lower = *upper;
    }
}

/// The figures: both filters' run-averaged NEES against the 95% bounds, and run 0's bearing
/// innovation next to what plain subtraction would have given.
fn figures(
    run_zero: &[Step],
    kf_metrics: &MonteCarlo,
    ekf_metrics: &MonteCarlo,
    runs: u32,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION, 0.95)?;
    let times: Vec<f64> = run_zero.iter().map(|step| step.time).collect();
    let average =
        |metrics: &MonteCarlo| -> Vec<(f64, f64)> { times.iter().copied().zip(metrics.nees_per_step()).collect() };
    let nees = Figure::new("time (s)", "NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            times.iter().map(|&time| (time, lower, upper)),
        )
        .line("KF, position sensor", Color::Blue, average(kf_metrics))
        .line("EKF, radar", Color::Orange, average(ekf_metrics))
        .save("tracking_nees")?;
    let bearing = Figure::new("time (s)", "bearing innovation (deg)")
        .line(
            "plain subtraction",
            Color::Orange,
            run_zero
                .iter()
                .map(|step| (step.time, step.subtracted_bearing_innovation().to_degrees())),
        )
        .line(
            "z ⊟ h(x)",
            Color::Blue,
            run_zero
                .iter()
                .map(|step| (step.time, step.bearing_innovation.to_degrees())),
        )
        .save("tracking_bearing")?;
    Ok(vec![nees, bearing])
}

/// Fails if the KF's NEES or NIS is outside its bounds on too many steps, or a bearing innovation
/// near ±π is a wrap-around spike.
fn check(kf: &Summary, largest_near_cut: f64) -> Result<(), Box<dyn Error>> {
    for (name, statistic) in [("KF NEES", &kf.nees), ("KF NIS", &kf.nis)] {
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
    if largest_near_cut > SPIKE_DEGREES {
        return Err(format!("bearing innovation of {largest_near_cut:.1}° near ±π: a wrap-around spike").into());
    }
    Ok(())
}
