//! 2-D target tracking from no prior: an extended information filter fusing three radars.
//!
//! A target at nearly constant velocity crosses a field watched by three range-bearing radars. The
//! filter starts from $Y_0 = 0$, no information at all, which the covariance form cannot
//! represent. Each scan, each radar's contribution $(H_j^\top R_j^{-1} H_j, \dots)$ is computed on
//! its own and the three are fused as one sum. The example checks every scan that the sum gives
//! the same $(Y, y)$ as three ordinary updates one after another. See `docs/examples/tracking.md`.
//!
//! # The models
//!
//! No model is written for this example. The process and the radar are those of `tracking` (#23),
//! defined in `estimate-examples/src/tracking.rs`:
//!
//! | Model | What it is | Traits it implements | Which of them the information filter calls |
//! |---|---|---|---|
//! | `constant_velocity` | the motion at a fixed $\Delta t$, a `LinearProcess` built from $F$ and $Q$ | none by hand: `ProcessModel`, `GaussianProcess`, `LinearizeProcess` come with the type | `predict` calls `transition_jacobian` ($F$), `process_noise` ($Q$) and `transition` ($f$) |
//! | `Radar`, three of them | range and bearing, $z = h(x) \boxplus v$ | `MeasurementModel`, `GaussianMeasurement`, `LinearizeMeasurement` | `InformationContribution::from_measurement` calls `observe` ($h_j$), `observation_jacobian` ($H_j$) and `measurement_noise` ($R_j$), all at the point it is given |
//! | `RangeBearing` | the radar's measurement space | `Manifold` | `boxminus`, for the residual $z \boxminus h_j(\bar x)$ |
//! | `linearized` (in this file) | one radar as the linear sensor it is at $\bar x$, a `LinearMeasurement` built from $H_j$ and $R_j$ | none by hand | the ordinary `update`, in the check against sequential updates |
//!
//! The information filter needs the Jacobians, as the EKF does, so it takes models with the
//! `Linearize*` capabilities. It is the EKF's update written in $Y = P^{-1}$ and $y = Y \hat x$.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `models` | builds the process and the three radars from the constants below |
//! | `uninformed` | the filter at $Y_0 = 0$ |
//! | `linearization_guess`, `triangulate` | where to linearize while $Y$ is singular |
//! | `fuse_scan` | one predict and one fused update: the estimation step |
//! | `score` | the mean and covariance, once they exist, against the truth |
//! | `linearized`, `check_sum`, `relinearized_shift` | the fused update against sequential ones |
//! | `Experiment::track` | one Monte Carlo run: simulate, filter, check, record |
//! | `main`, `report` | runs every target, prints the results, draws the figures and checks them |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example tracking_eif`. It prints the harness
//! summary, what the filter knows after its first scans, and the largest difference between the
//! summed and the sequential updates. It writes one CSV per run under
//! `target/examples/tracking_eif/`, and `--figure` redraws `docs/examples/figures/tracking_eif_*.svg`.
//! It exits with an error if the sum and the sequential updates differ by more than rounding, or
//! if the NEES leaves its bounds on too many steps.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Information, InformationContribution, InformationFilter};
use estimate::manifold::Manifold;
use estimate::model::{GaussianMeasurement, LinearMeasurement, LinearProcess, LinearizeMeasurement};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::tracking::{Radar, RangeBearing, constant_velocity};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary, chi_squared_bounds};
use nalgebra::{Matrix2, Matrix4, SVector, U0, U2, U4, Vector2, Vector4};

/// Seconds between scans, $\Delta t$.
const TIME_STEP: f64 = 1.0;
/// Acceleration noise power spectral density $\tilde q$, in m²/s³.
const ACCELERATION_DENSITY: f64 = 0.5;
/// Radar range noise $\sigma_r$, in metres, the same for each radar.
const RANGE_DEVIATION: f64 = 10.0;
/// Radar bearing noise $\sigma_b$, in degrees, the same for each radar.
const BEARING_DEVIATION_DEGREES: f64 = 1.0;
/// The radars' positions $s_1, s_2, s_3$, in metres.
const RADAR_POSITIONS: [(f64, f64); 3] = [(-2000.0, 1000.0), (2000.0, 1000.0), (0.0, -1500.0)];
/// Where the target nominally starts, $(p_x, p_y, v_x, v_y)$ in metres and m/s: 1 km west of the
/// origin, heading east at 20 m/s. The filter is not told.
const NOMINAL_START: [f64; 4] = [-1000.0, 0.0, 20.0, 0.0];
/// Standard deviations of each run's true start about the nominal one: position (m) and velocity
/// (m/s).
const START_DEVIATION: (f64, f64) = (50.0, 2.0);
/// Scans before $Y$ is positive definite. A radar sees position only, so one scan leaves the
/// velocity unknown, and the second, after a prediction, pins it.
const SCANS_TO_FIX_VELOCITY: usize = 2;
/// The largest relative difference allowed between the summed and the sequential updates.
const ROUNDING_TOLERANCE: f64 = 1e-10;
/// The fraction of steps whose NEES must lie in its 95% bounds.
const MINIMUM_FRACTION_INSIDE: f64 = 0.8;
/// State dimension $n$, the NEES degrees of freedom.
const STATE_DIMENSION: u32 = 4;

/// A posterior mean $\hat x = Y^{-1} y$ and covariance $P = Y^{-1}$.
type Moments = (Vector4<f64>, Matrix4<f64>);

/// One scan of one run: what the CSV and the figures need.
#[derive(Clone, Copy, Debug)]
struct Scan {
    /// Time, in seconds.
    time: f64,
    /// The true state.
    truth: Vector4<f64>,
    /// The triangulated guess, while the radars are linearized at it.
    guess: Option<Vector2<f64>>,
    /// The posterior mean and covariance, once $Y$ is positive definite.
    posterior: Option<Moments>,
}

impl Scan {
    /// The CSV header.
    const COLUMNS: [&str; 15] = [
        "time",
        "true_x",
        "true_y",
        "true_vx",
        "true_vy",
        "guess_x",
        "guess_y",
        "eif_x",
        "eif_y",
        "eif_vx",
        "eif_vy",
        "position_deviation",
        "velocity_deviation",
        "information_trace",
        "nees",
    ];

    /// The CSV row, with NaN for what does not exist yet (or any more).
    fn row(&self, information: &Matrix4<f64>) -> Result<[f64; 15], FilterError> {
        let guess = self.guess.unwrap_or_else(|| Vector2::repeat(f64::NAN));
        let (mean, (position_deviation, velocity_deviation), nees) = match &self.posterior {
            Some((mean, covariance)) => (
                *mean,
                deviations(covariance),
                estimate_examples::nees(mean, covariance, &self.truth)?,
            ),
            None => (Vector4::repeat(f64::NAN), (f64::NAN, f64::NAN), f64::NAN),
        };
        Ok([
            self.time,
            self.truth.x,
            self.truth.y,
            self.truth.z,
            self.truth.w,
            guess.x,
            guess.y,
            mean.x,
            mean.y,
            mean.z,
            mean.w,
            position_deviation,
            velocity_deviation,
            information.trace(),
            nees,
        ])
    }
}

/// The root-mean-square standard deviation per axis of position (m) and of velocity (m/s).
fn deviations(covariance: &Matrix4<f64>) -> (f64, f64) {
    let variances = covariance.diagonal();
    (
        f64::midpoint(variances.x, variances.y).sqrt(),
        f64::midpoint(variances.z, variances.w).sqrt(),
    )
}

/// Accumulated over every run: what the first scans know, and how far the sum strays from the
/// sequential updates.
#[derive(Clone, Debug, Default)]
struct Totals {
    /// Sum of squared errors of the triangulated guesses, and their count.
    guess_error: (f64, f64),
    /// Sum of squared position errors after the scan that fixes the velocity, and the count.
    first_posterior_error: (f64, f64),
    /// The largest relative difference between the summed and the sequential updates.
    largest_difference: f64,
    /// The largest distance, in metres, between the summed update's position and that of the
    /// filter's own update applied radar by radar, which relinearizes between radars.
    largest_relinearized_shift: f64,
}

impl Totals {
    /// Adds one scan's guess error, and its estimate's error if it is the first estimate.
    fn add(&mut self, scan: &Scan, scan_number: usize) {
        let position_error = |estimate: Vector2<f64>| (estimate - scan.truth.fixed_rows::<2>(0)).norm_squared();
        if let Some(guess) = scan.guess {
            self.guess_error.0 += position_error(guess);
            self.guess_error.1 += 1.0;
        }
        if scan_number == SCANS_TO_FIX_VELOCITY
            && let Some((mean, _)) = &scan.posterior
        {
            self.first_posterior_error.0 += position_error(mean.fixed_rows::<2>(0).into_owned());
            self.first_posterior_error.1 += 1.0;
        }
    }
}

/// The models of the scenario: one process, and three radars that watch it.
#[derive(Debug)]
struct Models {
    /// The target's motion. The truth is stepped with it and the filter predicts with it.
    motion: LinearProcess<f64, U4, U0>,
    /// The three radars, each the `Radar` of `tracking` at its own position.
    radars: [Radar; 3],
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// `constant_velocity` is the ready-made `LinearProcess` at a fixed $\Delta t$, so its input is
/// the empty vector. The radars differ only in the `position` field: one model type, three
/// values.
fn models() -> Result<Models, FilterError> {
    Ok(Models {
        motion: constant_velocity(TIME_STEP, ACCELERATION_DENSITY)?,
        radars: RADAR_POSITIONS.map(|(east, north)| Radar {
            position: Vector2::new(east, north),
            range_deviation: RANGE_DEVIATION,
            bearing_deviation: BEARING_DEVIATION_DEGREES.to_radians(),
        }),
    })
}
// --8<-- [end:models]

/// The distribution each run's true start is drawn from: the nominal start and its covariance.
///
/// Only the simulator uses it. The filter is not given it as a prior.
fn start_distribution() -> (Vector4<f64>, Matrix4<f64>) {
    let [east, north, east_speed, north_speed] = NOMINAL_START;
    let (position_deviation, velocity_deviation) = START_DEVIATION;
    let covariance = Matrix4::from_diagonal(&Vector4::new(
        position_deviation.powi(2),
        position_deviation.powi(2),
        velocity_deviation.powi(2),
        velocity_deviation.powi(2),
    ));
    (Vector4::new(east, north, east_speed, north_speed), covariance)
}

// --8<-- [start:filter]
/// The filter before any measurement: $Y_0 = 0$, $y_0 = 0$.
///
/// Nothing is known about the target, not even roughly where it is. A Kalman filter cannot start
/// here, because $P_0 = Y_0^{-1}$ does not exist.
fn uninformed() -> Result<InformationFilter<f64, U4>, FilterError> {
    Ok(InformationFilter::new(Information::new(
        Vector4::zeros(),
        Matrix4::zeros(),
    )?))
}
// --8<-- [end:filter]

/// What one fused scan leaves behind, besides the filter's new belief.
#[derive(Debug)]
struct Fused {
    /// The linearization point $\bar x$ every radar shared.
    point: Vector4<f64>,
    /// The filter after the prediction and before the update, which the checks against
    /// sequential updates start from.
    before_fusion: InformationFilter<f64, U4>,
}

// --8<-- [start:scan]
/// Where to linearize the radars while the filter has no mean, or `None` once it has one.
///
/// $Y^-$ is singular until the velocity is fixed, so for the first scans the point is a guess
/// from that scan's bearings.
fn linearization_guess(
    scan_number: usize,
    radars: &[Radar],
    echoes: &[RangeBearing],
) -> Result<Option<Vector4<f64>>, Box<dyn Error>> {
    if scan_number <= SCANS_TO_FIX_VELOCITY {
        Ok(Some(triangulate(radars, echoes)?))
    } else {
        Ok(None)
    }
}

/// One scan of the estimation loop: predict to the scan's time, then fuse the three radars.
fn fuse_scan(
    filter: &mut InformationFilter<f64, U4>,
    models: &Models,
    echoes: &[RangeBearing],
    guess: Option<Vector4<f64>>,
) -> Result<Fused, Box<dyn Error>> {
    // Predict: Y and y through the motion model. This works on a singular Y.
    filter.predict(&models.motion, &SVector::zeros())?;
    // The linearization point: the prior mean when there is one, else the guess.
    let point = match guess {
        Some(guess) => guess,
        None => filter.belief().mean()?,
    };
    // Each radar's (ΔY, Δy) on its own, all linearized at the same point, as each radar's node
    // would compute and send it. This is where the radar model's h, H and R are called.
    let contributions = models
        .radars
        .iter()
        .zip(echoes)
        .map(|(radar, echo)| InformationContribution::from_measurement(radar, echo, &point))
        .collect::<Result<Vec<_>, _>>()?;
    let before_fusion = filter.clone();
    // Update: add the sum to (Y, y). In information form an update is an addition.
    filter.fuse(&sum(&contributions)?)?;
    Ok(Fused { point, before_fusion })
}
// --8<-- [end:scan]

// --8<-- [start:score]
/// The posterior mean and covariance against the truth, once they exist.
///
/// $Y$ is positive definite once the velocity is fixed; only then is there a mean and a
/// covariance to score. Before that, nothing asks for either.
fn score(
    filter: &InformationFilter<f64, U4>,
    index: usize,
    truth: &Vector4<f64>,
    metrics: &mut MonteCarlo,
) -> Result<Option<Moments>, FilterError> {
    let scan_number = index.saturating_add(1);
    if scan_number < SCANS_TO_FIX_VELOCITY {
        return Ok(None);
    }
    let belief = filter.belief();
    // x̂ = Y⁻¹ y and P = Y⁻¹: the information form is converted only to be scored.
    let (mean, covariance) = (belief.mean()?, belief.covariance()?);
    metrics.record_estimate(index, &mean, &covariance, truth)?;
    Ok(Some((mean, covariance)))
}
// --8<-- [end:score]

/// Everything the Monte Carlo runs share.
#[derive(Debug)]
struct Experiment {
    /// The process and the radars.
    models: Models,
    /// The distribution of each run's true start; the filter is not told it.
    start: (Vector4<f64>, Matrix4<f64>),
    /// Scans per run.
    steps: usize,
    /// The random stream.
    simulator: Simulator,
    /// NEES and RMSE.
    metrics: MonteCarlo,
    /// The first scans and the sum check, over every run.
    totals: Totals,
    /// Run 0, scan by scan, for the figures.
    run_zero: Vec<Scan>,
    /// Run 0's belief after each scan while $Y$ is singular, and after the one that fixes it.
    first_scans: Vec<Information<f64, U4>>,
}

impl Experiment {
    /// The experiment before its first run.
    fn new(options: &Options) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            models: models()?,
            start: start_distribution(),
            steps: usize::try_from(options.steps)?,
            simulator: Simulator::new(options.seed),
            metrics: MonteCarlo::new(options.runs, options.steps),
            totals: Totals::default(),
            run_zero: Vec::new(),
            first_scans: Vec::new(),
        })
    }

    /// Moves the truth one step and has every radar measure it.
    fn scan(&mut self, truth: &Vector4<f64>) -> Result<(Vector4<f64>, Vec<RangeBearing>), FilterError> {
        let truth = self.simulator.advance(&self.models.motion, truth, &SVector::zeros())?;
        let echoes = self
            .models
            .radars
            .iter()
            .map(|radar| self.simulator.measure(radar, &truth))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((truth, echoes))
    }

    /// Checks one fused update against the same radars applied one after another, and keeps the
    /// largest differences seen.
    ///
    /// * `fused` - The filter after the fused update.
    /// * `before_fusion` - The filter after the prediction, before the update.
    /// * `echoes` - The scan's measurements.
    /// * `point` - The linearization point $\bar x$ of the fused update.
    /// * `relinearize` - Whether the filter had a mean before the update, so that its own update
    ///   can be run radar by radar too.
    fn compare_with_sequential(
        &mut self,
        fused: &Information<f64, U4>,
        before_fusion: &InformationFilter<f64, U4>,
        echoes: &[RangeBearing],
        point: &Vector4<f64>,
        relinearize: bool,
    ) -> Result<(), Box<dyn Error>> {
        let radars = &self.models.radars;
        let difference = check_sum(fused, before_fusion, radars, echoes, point)?;
        self.totals.largest_difference = self.totals.largest_difference.max(difference);
        if relinearize {
            let shift = relinearized_shift(fused, before_fusion, radars, echoes)?;
            self.totals.largest_relinearized_shift = self.totals.largest_relinearized_shift.max(shift);
        }
        Ok(())
    }

    /// Tracks one simulated target from $Y_0 = 0$, recording into the metrics and the run's CSV.
    fn track(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let (nominal_start, start_covariance) = &self.start;
        let mut truth = nominal_start + self.simulator.tangent_noise(nominal_start, start_covariance)?;
        let mut filter = uninformed()?;
        let mut csv = Csv::create("tracking_eif", &format!("run-{run}.csv"), &Scan::COLUMNS)?;
        for index in 0..self.steps {
            let scan_number = index.saturating_add(1);
            // Simulate: the target moves, then every radar measures it.
            let (moved, echoes) = self.scan(&truth)?;
            truth = moved;
            // Filter: predict, then fuse the three radars' contributions as one sum.
            let guess = linearization_guess(scan_number, &self.models.radars, &echoes)?;
            let models = &self.models;
            let Fused { point, before_fusion } =
                self.metrics.time(|| fuse_scan(&mut filter, models, &echoes, guess))?;
            // Check: the sum against the radars applied one at a time.
            self.compare_with_sequential(filter.belief(), &before_fusion, &echoes, &point, guess.is_none())?;
            // Score and record.
            let posterior = score(&filter, index, &truth, &mut self.metrics)?;
            let scan = Scan {
                time: f64::from(u32::try_from(scan_number)?) * TIME_STEP,
                truth,
                guess: guess.map(|guess| guess.fixed_rows::<2>(0).into_owned()),
                posterior,
            };
            self.totals.add(&scan, scan_number);
            csv.row(&scan.row(filter.belief().matrix())?)?;
            if run == 0 {
                self.run_zero.push(scan);
                if scan_number <= SCANS_TO_FIX_VELOCITY {
                    self.first_scans.push(filter.belief().clone());
                }
            }
        }
        csv.finish()?;
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 42,
        runs: 500,
        steps: 100,
        figure: false,
    })?;
    let mut experiment = Experiment::new(&options)?;
    for run in 0..options.runs {
        experiment.track(run)?;
    }

    let summary = report(&experiment)?;
    if options.figure {
        for path in figures(
            &experiment.run_zero,
            &experiment.models.radars,
            &experiment.metrics,
            options.runs,
        )? {
            println!("figure: {}", path.display());
        }
    }
    check(&summary)
}

/// Prints the harness summary, what the first scans know, and the sum check.
///
/// Returns the summary, for the final check.
fn report(experiment: &Experiment) -> Result<Summary, FilterError> {
    let summary = experiment.metrics.summary("EIF 3 radars");
    println!("{}\n{summary}", Summary::HEADER);
    print_first_scans(&experiment.first_scans, &experiment.totals)?;
    println!(
        "\nlargest relative difference between the summed and the sequential updates: {:.1e}",
        experiment.totals.largest_difference
    );
    println!(
        "largest shift if the filter's own update relinearizes between radars instead: {:.2} m",
        experiment.totals.largest_relinearized_shift
    );
    Ok(summary)
}

// --8<-- [start:triangulate]
/// A coarse state from the bearings alone, to linearize the radars at while $Y$ is singular.
///
/// Radar $j$ at $s_j$ sees bearing $b_j$, so the target lies on the line $n_j^\top (p - s_j) = 0$
/// with normal $n_j = (-\sin b_j, \cos b_j)$. The guess is the point nearest every line in least
/// squares:
///
/// ```math
/// \hat p = \Big( \sum_j n_j n_j^\top \Big)^{-1} \sum_j n_j n_j^\top s_j
/// ```
///
/// Its velocity is zero: no radar sees velocity, so $h_j$ and $H_j$ do not depend on it. The guess
/// carries zero weight. It is only where $h_j$ and $H_j$ are evaluated, and it adds nothing to
/// $Y$; the information comes from the measurements alone.
fn triangulate(radars: &[Radar], echoes: &[RangeBearing]) -> Result<Vector4<f64>, Box<dyn Error>> {
    let (normals, weighted_positions) = radars.iter().zip(echoes).fold(
        (Matrix2::<f64>::zeros(), Vector2::<f64>::zeros()),
        |(normals, weighted_positions), (radar, echo)| {
            let bearing = echo.bearing.radians();
            let normal = Vector2::new(-bearing.sin(), bearing.cos());
            let projection = normal * normal.transpose();
            (normals + projection, weighted_positions + projection * radar.position)
        },
    );
    let position = normals
        .cholesky()
        .ok_or("the bearing lines are parallel, so they cannot be triangulated")?
        .solve(&weighted_positions);
    Ok(Vector4::new(position.x, position.y, 0.0, 0.0))
}
// --8<-- [end:triangulate]

/// The sum of the radars' contributions, fused as one: $\left(\sum_j \Delta Y_j, \sum_j \Delta y_j\right)$.
fn sum(contributions: &[InformationContribution<f64, U4>]) -> Result<InformationContribution<f64, U4>, Box<dyn Error>> {
    let (first, rest) = contributions.split_first().ok_or("no radars")?;
    Ok(rest
        .iter()
        .try_fold(first.clone(), |total, next| total.combined(next))?)
}

/// A radar as the linear sensor it is at one linearization point.
type LinearSensor = LinearMeasurement<f64, U2, U4>;

// --8<-- [start:linearized]
/// Radar $j$ linearized at $\bar x$: a linear sensor with $H_j$ and $R_j$ taken at $\bar x$, and
/// the pseudo-measurement it sees.
///
/// ```math
/// \tilde z_j = \left( z_j \boxminus h_j(\bar x) \right) + H_j \bar x
/// ```
///
/// An ordinary information-filter update with this linear sensor adds $H_j^\top R_j^{-1} H_j$ to
/// $Y$ and $H_j^\top R_j^{-1} \tilde z_j$ to $y$, wherever the filter itself would linearize: that
/// is radar $j$'s term of the extended information filter's sum.
fn linearized(
    radar: &Radar,
    echo: &RangeBearing,
    point: &Vector4<f64>,
) -> Result<(LinearSensor, Vector2<f64>), FilterError> {
    let jacobian = radar.observation_jacobian(point)?;
    let sensor = LinearMeasurement::new(jacobian, radar.measurement_noise(point))?;
    let pseudo_measurement = echo.boxminus(&radar.observe(point)) + jacobian * point;
    Ok((sensor, pseudo_measurement))
}
// --8<-- [end:linearized]

/// Applies the three radars one after another to the filter as it was before the fused update,
/// and returns the largest relative difference from `fused`:
/// $\lVert Y_{\text{sum}} - Y_{\text{seq}} \rVert / \lVert Y_{\text{sum}} \rVert$, and the same
/// for $y$.
///
/// Each radar is the linear sensor of [`linearized`] at the shared point $\bar x$, so the ordinary
/// `Update` adds exactly that radar's term. The filter's own update on the radar would
/// relinearize at the mean left by the previous radar, and the sum holds only for a common $\bar x$.
fn check_sum(
    fused: &Information<f64, U4>,
    before_fusion: &InformationFilter<f64, U4>,
    radars: &[Radar],
    echoes: &[RangeBearing],
    point: &Vector4<f64>,
) -> Result<f64, Box<dyn Error>> {
    let mut sequential = before_fusion.clone();
    for (radar, echo) in radars.iter().zip(echoes) {
        let (sensor, pseudo_measurement) = linearized(radar, echo, point)?;
        sequential.update(&sensor, &pseudo_measurement)?;
    }
    let sequential = sequential.belief();
    let matrix = (fused.matrix() - sequential.matrix()).norm() / fused.matrix().norm();
    let vector = (fused.vector() - sequential.vector()).norm() / fused.vector().norm();
    // A NaN difference fails too.
    if matrix <= ROUNDING_TOLERANCE && vector <= ROUNDING_TOLERANCE {
        Ok(matrix.max(vector))
    } else {
        Err(format!(
            "the summed contributions differ from three sequential updates by {matrix:.2e} in Y and \
             {vector:.2e} in y, above {ROUNDING_TOLERANCE:.0e}"
        )
        .into())
    }
}

/// How far the filter's own update, applied to the radars one after another, lands from the
/// summed update: the distance between the two positions, in metres.
///
/// The ordinary `Update` linearizes each radar at the mean the previous one left, so the radars
/// do not share $\bar x$ and the result is not the sum. It differs at second order. This needs a
/// mean before the first radar, so call it only once $Y^-$ is positive definite.
fn relinearized_shift(
    fused: &Information<f64, U4>,
    before_fusion: &InformationFilter<f64, U4>,
    radars: &[Radar],
    echoes: &[RangeBearing],
) -> Result<f64, Box<dyn Error>> {
    let mut relinearized = before_fusion.clone();
    for (radar, echo) in radars.iter().zip(echoes) {
        relinearized.update(radar, echo)?;
    }
    Ok((relinearized.belief().mean()? - fused.mean()?)
        .fixed_rows::<2>(0)
        .norm())
}

/// Prints what run 0's filter knows after its first scans, and the error of the first estimates
/// over every run.
///
/// While $Y$ is singular only its position block holds information, so that block alone is
/// inverted; the mean and covariance are asked for only once $Y$ is positive definite.
fn print_first_scans(first_scans: &[Information<f64, U4>], totals: &Totals) -> Result<(), FilterError> {
    println!("\nRun 0, after each of the first scans (Y starts at 0):");
    for (scan_number, belief) in (1_usize..).zip(first_scans) {
        let information = belief.matrix();
        let rank = information.rank(1e-9 * information.norm());
        if scan_number < SCANS_TO_FIX_VELOCITY {
            let position = information
                .fixed_view::<2, 2>(0, 0)
                .into_owned()
                .try_inverse()
                .map_or(f64::NAN, |covariance| (0.5 * covariance.trace()).sqrt());
            let velocity_information = information.fixed_view::<2, 2>(2, 2).norm();
            println!(
                "  scan {scan_number}: Y has rank {rank}; position sd {position:.1} m from its position block, \
                 velocity information {velocity_information:.1e}: no mean or covariance yet"
            );
        } else {
            let (position, velocity) = deviations(&belief.covariance()?);
            println!(
                "  scan {scan_number}: Y has rank {rank}; position sd {position:.1} m, velocity sd {velocity:.1} m/s"
            );
        }
    }
    let rms = |(sum, count): (f64, f64)| (sum / count).sqrt();
    println!(
        "Over every run: the triangulated guesses are {:.1} m off (RMS); the first estimate, after scan \
         {SCANS_TO_FIX_VELOCITY}, is {:.1} m off",
        rms(totals.guess_error),
        rms(totals.first_posterior_error),
    );
    Ok(())
}

/// The figures: run 0's geometry, the run-averaged NEES against its 95% bounds, and run 0's
/// standard deviations.
fn figures(
    run_zero: &[Scan],
    radars: &[Radar],
    metrics: &MonteCarlo,
    runs: u32,
) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let estimates = || {
        run_zero
            .iter()
            .filter_map(|scan| scan.posterior.map(|(mean, covariance)| (scan.time, mean, covariance)))
    };
    let geometry = Figure::new("east (m)", "north (m)")
        .dots(
            "radars",
            Color::Black,
            radars.iter().map(|radar| (radar.position.x, radar.position.y)),
        )
        .line(
            "truth",
            Color::Black,
            run_zero.iter().map(|scan| (scan.truth.x, scan.truth.y)),
        )
        .line("EIF", Color::Blue, estimates().map(|(_, mean, _)| (mean.x, mean.y)))
        .dots(
            "triangulated guesses",
            Color::Orange,
            run_zero
                .iter()
                .filter_map(|scan| scan.guess.map(|guess| (guess.x, guess.y))),
        )
        .legend(Corner::LowerRight)
        .save("tracking_eif_geometry")?;
    let (lower, upper) = chi_squared_bounds(runs, STATE_DIMENSION);
    let averaged: Vec<(f64, f64)> = run_zero
        .iter()
        .map(|scan| scan.time)
        .zip(metrics.nees_per_step())
        .filter(|(_, nees)| nees.is_finite())
        .collect();
    let nees = Figure::new("time (s)", "NEES, averaged over runs")
        .band(
            "95% bounds",
            Color::Grey,
            averaged.iter().map(|&(time, _)| (time, lower, upper)),
        )
        .line("EIF", Color::Blue, averaged.iter().copied())
        .save("tracking_eif_nees")?;
    let deviation = Figure::new("time (s)", "standard deviation per axis")
        .line(
            "position (m)",
            Color::Blue,
            estimates().map(|(time, _, covariance)| (time, deviations(&covariance).0)),
        )
        .line(
            "velocity (m/s)",
            Color::Orange,
            estimates().map(|(time, _, covariance)| (time, deviations(&covariance).1)),
        )
        .legend(Corner::UpperRight)
        .save("tracking_eif_deviation")?;
    Ok(vec![geometry, nees, deviation])
}

/// Fails if the NEES is outside its bounds on too many steps.
fn check(summary: &Summary) -> Result<(), Box<dyn Error>> {
    let statistic = &summary.nees;
    // A NaN fraction (nothing was checked) fails too.
    if statistic.fraction_inside.is_nan() || statistic.fraction_inside < MINIMUM_FRACTION_INSIDE {
        return Err(format!(
            "EIF NEES inside its bounds on {:.1}% of steps, below {:.0}%",
            100.0 * statistic.fraction_inside,
            100.0 * MINIMUM_FRACTION_INSIDE
        )
        .into());
    }
    Ok(())
}
