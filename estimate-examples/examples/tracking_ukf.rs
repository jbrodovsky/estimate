//! 2-D target tracking through a close pass: a UKF beside the EKF on the same radar data.
//!
//! The scenario is the radar variant of `tracking` (#23), unchanged: a target at nearly constant
//! velocity passes close to a range-bearing radar at the origin, from 1 km out. The UKF and the
//! EKF use the same `constant_velocity` process and the same `Radar` measurement; only the filter
//! type differs. The UKF calls only `GaussianProcess` and `GaussianMeasurement`, so the radar's
//! analytic Jacobian goes unused. See `docs/examples/tracking.md`.
//!
//! Run it with `cargo run -p estimate-examples --example tracking_ukf`. It prints the harness
//! summary for each filter and both filters' NEES and position error by true range to the radar.
//! The random stream is drawn exactly as in `tracking`, so the EKF's numbers are that example's.
//! It writes one CSV per run under `target/examples/tracking_ukf/`, and `--figure` redraws
//! `docs/examples/figures/tracking_ukf_*.svg`. It exits with an error if the UKF's NEES or NIS
//! leave their bounds on too many steps.

use std::error::Error;
use std::path::PathBuf;

use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, Ukf};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::tracking::{Radar, constant_velocity, position_sensor};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds, chi_squared_quantile, nees};
use nalgebra::{Matrix4, SVector, Vector2, Vector4};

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

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 500,
        steps: 100,
        figure: false,
    })?;
    let motion = constant_velocity(TIME_STEP, ACCELERATION_DENSITY)?;
    let radar = Radar {
        position: Vector2::zeros(),
        range_deviation: RANGE_DEVIATION,
        bearing_deviation: BEARING_DEVIATION_DEGREES.to_radians(),
    };
    let sensor = position_sensor(POSITION_DEVIATION)?;
    let inputs = vec![SVector::<f64, 0>::zeros(); usize::try_from(options.steps)?];
    let (prior_mean, prior_covariance) = prior();
    let threshold = chi_squared_quantile(0.99, f64::from(STATE_DIMENSION));

    let mut simulator = Simulator::new(options.seed);
    let mut extended_metrics = MonteCarlo::new(options.runs, options.steps);
    let mut unscented_metrics = MonteCarlo::new(options.runs, options.steps);
    let mut range_table = RangeTable::new(RANGE_BINS.to_vec());
    let (figure_bin_width, figure_bins) = FIGURE_BINS;
    let mut range_figure = RangeTable::new((1..=figure_bins).map(|bin| figure_bin_width * f64::from(bin)).collect());
    let mut run_zero = Vec::new();
    for run in 0..options.runs {
        // Drawn exactly as in `tracking`, position fixes included, so the radar echoes are the same.
        let start = prior_mean + simulator.tangent_noise(&prior_mean, &prior_covariance)?;
        let truth = simulator.simulate(&motion, &sensor, start, &inputs)?;
        // --8<-- [start:filters]
        let mut extended = Ekf::new(prior_mean, Dense::new(prior_covariance)?)?;
        let mut unscented = Ukf::new(prior_mean, Dense::new(prior_covariance)?)?;
        // --8<-- [end:filters]
        let mut csv = Csv::create("tracking_ukf", &format!("run-{run}.csv"), &Step::COLUMNS)?;
        for (index, record) in truth.iter().enumerate() {
            let echo = simulator.measure(&radar, &record.truth)?;
            // --8<-- [start:step]
            let extended_report = extended_metrics.time(|| {
                extended.predict(&motion, &record.input)?;
                extended.update(&radar, &echo)
            })?;
            let unscented_report = unscented_metrics.time(|| {
                unscented.predict(&motion, &record.input)?;
                unscented.update(&radar, &echo)
            })?;
            // --8<-- [end:step]
            let (extended_belief, unscented_belief) = (extended.belief(), unscented.belief());
            let extended_covariance = extended_belief.covariance().dense();
            let unscented_covariance = unscented_belief.covariance().dense();
            extended_metrics.record(
                index,
                extended_belief.mean(),
                &extended_covariance,
                &record.truth,
                &extended_report,
            )?;
            unscented_metrics.record(
                index,
                unscented_belief.mean(),
                &unscented_covariance,
                &record.truth,
                &unscented_report,
            )?;
            let step = Step {
                time: record.time * TIME_STEP,
                truth: record.truth.fixed_rows::<2>(0).into_owned(),
                range: (record.truth.fixed_rows::<2>(0) - radar.position).norm(),
                extended: Scored::new(extended_belief.mean(), &extended_covariance, &record.truth)?,
                unscented: Scored::new(unscented_belief.mean(), &unscented_covariance, &record.truth)?,
            };
            range_table.add(&step, threshold);
            range_figure.add(&step, threshold);
            csv.row(&step.row())?;
            if run == 0 {
                run_zero.push(step);
            }
        }
        csv.finish()?;
    }

    let extended_summary = extended_metrics.summary("EKF radar");
    let unscented_summary = unscented_metrics.summary("UKF radar");
    println!("{}\n{extended_summary}\n{unscented_summary}", Summary::HEADER);
    print_range_table(&range_table, threshold);
    if options.figure {
        for path in figures(
            &run_zero,
            &extended_metrics,
            &unscented_metrics,
            &range_figure,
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
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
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
