//! 2-D target tracking: a KF with a Cartesian position sensor and an EKF with a range-bearing
//! radar, on the same simulated targets.
//!
//! A target moves at nearly constant velocity past a radar at the origin, from 1 km out. Both
//! variants use the same process model and the same filter type, `Kf<Vector4<f64>>`; only the
//! measurement model differs. See `docs/examples/tracking.md` for the models.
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

use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Kf;
use estimate::model::GaussianMeasurement;
use estimate_examples::figure::{Color, Figure};
use estimate_examples::tracking::{Radar, constant_velocity, position_sensor};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds, chi_squared_quantile, nees};
use nalgebra::{Matrix4, SVector, Vector2, Vector4};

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

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 500,
        steps: 100,
        figure: false,
    })?;
    // --8<-- [start:models]
    let motion = constant_velocity(TIME_STEP, ACCELERATION_DENSITY)?;
    let sensor = position_sensor(POSITION_DEVIATION)?;
    let radar = Radar {
        position: Vector2::zeros(),
        range_deviation: RANGE_DEVIATION,
        bearing_deviation: BEARING_DEVIATION_DEGREES.to_radians(),
    };
    // --8<-- [end:models]
    let inputs = vec![SVector::<f64, 0>::zeros(); usize::try_from(options.steps)?];
    let (prior_mean, prior_covariance) = prior();
    let threshold = chi_squared_quantile(0.99, f64::from(STATE_DIMENSION));

    let mut simulator = Simulator::new(options.seed);
    let mut kf_metrics = MonteCarlo::new(options.runs, options.steps);
    let mut ekf_metrics = MonteCarlo::new(options.runs, options.steps);
    let mut range_bins = [RangeBin::default(); RANGE_BINS.len()];
    let mut largest_near_cut = 0.0_f64;
    let mut run_zero = Vec::new();
    for run in 0..options.runs {
        // The truth starts from a draw of the prior, so the filters' prior is the right one.
        let start = prior_mean + simulator.tangent_noise(&prior_mean, &prior_covariance)?;
        let truth = simulator.simulate(&motion, &sensor, start, &inputs)?;
        // --8<-- [start:filters]
        let mut kf = Kf::new(prior_mean, Dense::new(prior_covariance)?)?;
        let mut ekf = Kf::new(prior_mean, Dense::new(prior_covariance)?)?;
        let mut csv = Csv::create("tracking", &format!("run-{run}.csv"), &Step::COLUMNS)?;
        for (index, record) in truth.iter().enumerate() {
            let echo = simulator.measure(&radar, &record.truth)?;
            let kf_report = kf_metrics.time(|| {
                kf.predict(&motion, &record.input)?;
                kf.update(&sensor, &record.measurement)
            })?;
            // The innovation is taken at the prior, z ⊟ h(x⁻), so keep h(x⁻) for the record.
            let mut predicted_bearing = 0.0;
            let ekf_report = ekf_metrics.time(|| {
                ekf.predict(&motion, &record.input)?;
                predicted_bearing = radar.observe(ekf.belief().mean()).bearing.radians();
                ekf.update(&radar, &echo)
            })?;
            // --8<-- [end:filters]
            let (kf_belief, ekf_belief) = (kf.belief(), ekf.belief());
            let (kf_covariance, ekf_covariance) = (kf_belief.covariance().dense(), ekf_belief.covariance().dense());
            kf_metrics.record(index, kf_belief.mean(), &kf_covariance, &record.truth, &kf_report)?;
            ekf_metrics.record(index, ekf_belief.mean(), &ekf_covariance, &record.truth, &ekf_report)?;
            let seen = radar.observe(&record.truth);
            let step = Step {
                time: record.time * TIME_STEP,
                truth: record.truth.fixed_rows::<2>(0).into_owned(),
                kf: kf_belief.mean().fixed_rows::<2>(0).into_owned(),
                ekf: ekf_belief.mean().fixed_rows::<2>(0).into_owned(),
                range: seen.range,
                bearing: seen.bearing.radians(),
                measured_bearing: echo.bearing.radians(),
                predicted_bearing,
                bearing_innovation: ekf_report.innovation().y,
                kf_nees: nees(kf_belief.mean(), &kf_covariance, &record.truth)?,
                ekf_nees: nees(ekf_belief.mean(), &ekf_covariance, &record.truth)?,
            };
            if let Some(bin) = RANGE_BINS
                .iter()
                .position(|&edge| step.range < edge)
                .and_then(|bin| range_bins.get_mut(bin))
            {
                bin.add(&step, threshold);
            }
            if PI - step.bearing.abs() < NEAR_CUT_DEGREES.to_radians() {
                largest_near_cut = largest_near_cut.max(step.bearing_innovation.abs().to_degrees());
            }
            csv.row(&step.row())?;
            if run == 0 {
                run_zero.push(step);
            }
        }
        csv.finish()?;
    }

    let kf_summary = kf_metrics.summary("KF position");
    let ekf_summary = ekf_metrics.summary("EKF radar");
    println!("{}\n{kf_summary}\n{ekf_summary}", Summary::HEADER);
    print_range_table(&range_bins, threshold);
    println!(
        "\nlargest bearing innovation within {NEAR_CUT_DEGREES}° of ±π: {largest_near_cut:.2}° \
         (plain subtraction would show spikes of about 360°)"
    );
    if options.figure {
        for path in figures(&run_zero, &kf_metrics, &ekf_metrics, options.runs)? {
            println!("figure: {}", path.display());
        }
    }
    check(&kf_summary, largest_near_cut)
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
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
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
