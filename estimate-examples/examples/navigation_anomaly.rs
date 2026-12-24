//! Navigation on an anomaly map: a particle filter whose particles share one covariance.
//!
//! An aircraft flies with an inertial navigation system that drifts, and a magnetometer. The
//! filter estimates the errors of the inertial solution. The position error $x^n = \delta p$ goes
//! through a map, so particles carry it; the errors in velocity and acceleration and the two parts
//! of the magnetometer's bias, $x^l = (\delta v, \delta a, V, c)$, are linear with the same matrices
//! for every particle. So the particles can share one covariance
//! (`rao_blackwell::SharedCovarianceParticleFilter`), instead of a Kalman filter each
//! (`rao_blackwell::RaoBlackwellizedParticleFilter`). This is the marginalized particle filter of
//! Canciani and Raquet (2017) in a small form. See `docs/examples/navigation.md`.
//!
//! The example is also the benchmark of the two filters. They run on the same models, readings and
//! random numbers, and each step is timed.
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example navigation_anomaly`. It prints
//! the harness summary for both filters over $x^l$, the position error, the largest difference
//! between the two filters and the ratio of their times. It writes one CSV per run under
//! `target/examples/navigation_anomaly/`. It exits with an error if the filters differ by more than
//! rounding, or if the mean NEES leaves its bounds. The times are only printed, because they depend
//! on the machine and the build. It draws no figure.

use std::error::Error;

use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Estimate, Filter, Predict, Update};
use estimate::gaussian::Kf;
use estimate::model::{MeasurementModel, ProcessModel};
use estimate::particle::Particle;
use estimate::rao_blackwell::{
    Conditional, MeanParticle, PerParticle, RaoBlackwellizedParticleFilter, SharedCovarianceParticleFilter,
    SharedLinearMeasurement, SharedLinearProcess, SharedObservation, SharedStep,
};
use estimate_examples::{Csv, MonteCarlo, Options, Summary};
use nalgebra::{Matrix1, Matrix2, Matrix6, RowVector6, SMatrix, U2, U6, Vector1, Vector2, Vector6};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// Seconds between magnetometer readings, $\Delta t$.
const TIME_STEP: f64 = 1.0;
/// The number of particles $N$, the same for both filters.
///
/// With 1000 and a position walk of 1 m/√s, resampling leaves too few distinct paths and both filters
/// are overconfident: the mean NEES is about 8 instead of 6. With 16 000 it is 6.
const PARTICLES: usize = 2000;
/// The aircraft's velocity (east, north), in m/s.
const VELOCITY: (f64, f64) = (90.0, 40.0);
/// The random walk of the position error, in m/√s.
const POSITION_WALK: f64 = 3.0;
/// The random walk of the velocity error, in m/s/√s.
const VELOCITY_WALK: f64 = 0.01;
/// The acceleration error is a Gauss-Markov process: its deviation (m/s²) and correlation time (s).
const ACCELERATION_ERROR: (f64, f64) = (2e-3, 600.0);
/// The varying part $V$ of the magnetometer's bias, a Gauss-Markov process: its deviation (nT) and
/// correlation time (s).
const VARIATION: (f64, f64) = (5.0, 300.0);
/// The magnetometer's noise, in nT.
const READING_DEVIATION: f64 = 2.0;
/// Prior deviations of the position error (m), the velocity error (m/s) and the constant bias $c$
/// (nT). The acceleration error and $V$ start from their stationary distributions.
const PRIOR_DEVIATION: (f64, f64, f64) = (200.0, 0.5, 20.0);
/// The two filters may differ by this much in any particle's state, in its own unit.
const ROUNDING: f64 = 1e-6;

// --8<-- [start:map]
/// The anomaly map $m(p)$, in nT: a sum of waves, $\sum_j a_j \sin(\kappa_j^\top p + \phi_j)$.
fn anomaly(position: &Vector2<f64>) -> f64 {
    // Amplitude (nT), wavelength (m) and direction (rad) of each wave; its index is its phase.
    const WAVES: [(f64, f64, f64); 5] = [
        (60.0, 9000.0, 0.3),
        (40.0, 5200.0, 1.9),
        (30.0, 3700.0, 2.8),
        (25.0, 2900.0, 1.1),
        (15.0, 2100.0, 0.7),
    ];
    let mut phase = 0.0;
    WAVES
        .iter()
        .map(|&(amplitude, wavelength, direction)| {
            phase += 1.0;
            let along = position.dot(&Vector2::new(f64::cos(direction), f64::sin(direction)));
            amplitude * (core::f64::consts::TAU * along / wavelength + phase).sin()
        })
        .sum()
}
// --8<-- [end:map]

// --8<-- [start:process]
/// The errors of the inertial solution: $\delta p$ sampled, $x^l = (\delta v, \delta a, V, c)$ linear.
///
/// ```math
/// \delta p_{k+1} = \delta p_k + \Delta t\, \delta v_k + \tfrac{1}{2} \Delta t^2\, \delta a_k + w^n_k
/// ```
///
/// and $\delta v$ integrates $\delta a$, while $\delta a$ and $V$ decay and $c$ is constant.
#[derive(Clone, Copy, Debug)]
struct InertialErrors;

impl ProcessModel<(Vector2<f64>, Vector6<f64>)> for InertialErrors {
    type Input = ();
}

impl SharedLinearProcess<Vector2<f64>, f64, U6> for InertialErrors {
    type Coupling = U2;

    /// $A^n$, $Q^n$, $A^l$ and $Q^l$. None depends on $\delta p$.
    fn shared_step(&self, _input: &()) -> Result<SharedStep<f64, U2, U6>, FilterError> {
        let mut coupling = SMatrix::<f64, 2, 6>::zeros();
        coupling
            .fixed_view_mut::<2, 2>(0, 0)
            .copy_from(&(Matrix2::identity() * TIME_STEP));
        coupling
            .fixed_view_mut::<2, 2>(0, 2)
            .copy_from(&(Matrix2::identity() * (0.5 * TIME_STEP * TIME_STEP)));
        let (acceleration_decay, acceleration_noise) = gauss_markov(ACCELERATION_ERROR);
        let (variation_decay, variation_noise) = gauss_markov(VARIATION);
        let mut transition = Matrix6::from_diagonal(&Vector6::new(
            1.0,
            1.0,
            acceleration_decay,
            acceleration_decay,
            variation_decay,
            1.0,
        ));
        transition
            .fixed_view_mut::<2, 2>(0, 2)
            .copy_from(&(Matrix2::identity() * TIME_STEP));
        let velocity_noise = VELOCITY_WALK * VELOCITY_WALK * TIME_STEP;
        Ok(SharedStep {
            coupling,
            nonlinear_noise: Matrix2::identity() * (POSITION_WALK * POSITION_WALK * TIME_STEP),
            transition,
            linear_noise: Matrix6::from_diagonal(&Vector6::new(
                velocity_noise,
                velocity_noise,
                acceleration_noise,
                acceleration_noise,
                variation_noise,
                0.0,
            )),
        })
    }

    fn nonlinear_base<R: Rng + ?Sized>(
        &self,
        position_error: &Vector2<f64>,
        _input: &(),
        _rng: &mut R,
    ) -> Result<Vector2<f64>, FilterError> {
        Ok(*position_error)
    }

    fn couple(&self, base: &Vector2<f64>, increment: &Vector2<f64>) -> Vector2<f64> {
        base + increment
    }

    fn linear_offset(
        &self,
        _previous: &Vector2<f64>,
        _next: &Vector2<f64>,
        _input: &(),
    ) -> Result<Vector6<f64>, FilterError> {
        Ok(Vector6::zeros())
    }
}

/// The decay $e^{-\Delta t / \tau}$ of a Gauss-Markov process, and the noise that keeps its variance
/// at $\sigma^2$.
fn gauss_markov((deviation, correlation_time): (f64, f64)) -> (f64, f64) {
    let decay = (-TIME_STEP / correlation_time).exp();
    (decay, deviation * deviation * (1.0 - decay * decay))
}
// --8<-- [end:process]

// --8<-- [start:measurement]
/// The magnetometer: $z = m(\bar p + \delta p) + V + c + e$, with $\bar p$ the inertial position.
#[derive(Clone, Copy, Debug)]
struct Magnetometer {
    /// The position $\bar p$ that the inertial system reports, in metres.
    inertial_position: Vector2<f64>,
}

impl MeasurementModel<(Vector2<f64>, Vector6<f64>)> for Magnetometer {
    type Z = Vector1<f64>;
}

impl SharedLinearMeasurement<Vector2<f64>, f64, U6> for Magnetometer {
    /// $C$ picks $V + c$.
    fn shared_observation(&self) -> Result<SharedObservation<f64, nalgebra::U1, U6>, FilterError> {
        Ok(SharedObservation {
            matrix: RowVector6::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
            noise: Matrix1::new(READING_DEVIATION * READING_DEVIATION),
        })
    }

    /// $h(\delta p)$, read off the map: the only place that needs particles.
    fn observation_offset(&self, position_error: &Vector2<f64>) -> Result<Vector1<f64>, FilterError> {
        Ok(Vector1::new(anomaly(&(self.inertial_position + position_error))))
    }
}
// --8<-- [end:measurement]

/// The prior covariance of $x^l$.
fn prior_covariance() -> Matrix6<f64> {
    let (_, velocity, bias) = PRIOR_DEVIATION;
    let (acceleration, variation) = (ACCELERATION_ERROR.0, VARIATION.0);
    Matrix6::from_diagonal(
        &Vector6::new(velocity, velocity, acceleration, acceleration, variation, bias)
            .map(|deviation| deviation * deviation),
    )
}

/// The filter with one covariance.
type Shared = SharedCovarianceParticleFilter<
    f64,
    Vector2<f64>,
    U6,
    Dense<f64, U6>,
    Vec<MeanParticle<f64, Vector2<f64>, U6>>,
    StdRng,
>;

/// A particle with a Kalman filter of its own.
type KalmanParticle = Particle<Conditional<Vector2<f64>, Kf<Vector6<f64>>>, f64>;

/// The filter with a covariance per particle.
type Separate = RaoBlackwellizedParticleFilter<f64, Vector2<f64>, Kf<Vector6<f64>>, Vec<KalmanParticle>, StdRng>;

/// The two filters, with the same particles and the same random numbers.
struct Filters {
    /// One covariance for all particles.
    shared: Shared,
    /// A Kalman filter in each particle.
    separate: Separate,
}

impl Filters {
    // --8<-- [start:filters]
    /// Draws the position errors from the prior and gives both filters the same ones.
    fn new(rng: &mut StdRng) -> Result<Self, FilterError> {
        let covariance = Dense::new(prior_covariance())?;
        let start = Kf::new(Vector6::zeros(), covariance.clone())?;
        let (mut means, mut filters) = (Vec::with_capacity(PARTICLES), Vec::with_capacity(PARTICLES));
        for _ in 0..PARTICLES {
            let nonlinear = Vector2::from_fn(|_, _| PRIOR_DEVIATION.0 * standard_normal(rng));
            means.push(Particle {
                state: Conditional {
                    nonlinear,
                    linear: Vector6::zeros(),
                },
                log_weight: 0.0,
            });
            filters.push(Particle {
                state: Conditional {
                    nonlinear,
                    linear: start.clone(),
                },
                log_weight: 0.0,
            });
        }
        let seed = rng.next_u64();
        Ok(Self {
            shared: SharedCovarianceParticleFilter::new(means, covariance, StdRng::seed_from_u64(seed))?,
            separate: RaoBlackwellizedParticleFilter::new(filters, StdRng::seed_from_u64(seed))?,
        })
    }
    // --8<-- [end:filters]

    // --8<-- [start:updates]
    /// One epoch for each filter, timed. `PerParticle` gives every particle the shared matrices, so
    /// that the filter with separate covariances runs the same model.
    fn step(
        &mut self,
        magnetometer: &Magnetometer,
        reading: Vector1<f64>,
        scores: &mut Scores,
    ) -> Result<(), FilterError> {
        let Self { shared, separate } = self;
        scores.shared.time(|| {
            shared.predict(&InertialErrors, &())?;
            shared.update(magnetometer, &reading)
        })?;
        scores.separate.time(|| {
            separate.predict(&PerParticle(&InertialErrors), &())?;
            separate.update(&PerParticle(magnetometer), &reading)
        })?;
        Ok(())
    }
    // --8<-- [end:updates]

    /// The largest difference between the two filters, in any particle's state or in the covariance.
    fn difference(&self) -> f64 {
        let covariance = self.shared.covariance().dense();
        self.shared
            .particles()
            .iter()
            .zip(self.separate.particles())
            .map(|(shared, separate)| {
                let belief = separate.state.linear.belief();
                (shared.state.nonlinear - separate.state.nonlinear)
                    .amax()
                    .max((shared.state.linear - belief.mean()).amax())
                    .max((covariance - belief.covariance().dense()).amax())
            })
            .fold(0.0, f64::max)
    }
}

/// The record over all runs.
struct Scores {
    /// RMSE and NEES of $x^l$, and the runtime, with one covariance.
    shared: MonteCarlo,
    /// The same with a covariance per particle.
    separate: MonteCarlo,
    /// The sum of the squared position errors, in m².
    position_squared_error: f64,
    /// The largest difference between the filters.
    difference: f64,
}

/// One run: simulates a flight from the model, follows it with both filters, and writes its CSV.
fn fly(run: u32, steps: u32, rng: &mut StdRng, scores: &mut Scores) -> Result<(), Box<dyn Error>> {
    let step_matrices = InertialErrors.shared_step(&())?;
    let mut position_error = Vector2::from_fn(|_, _| PRIOR_DEVIATION.0 * standard_normal(rng));
    let mut linear = diagonal_noise(&prior_covariance(), rng);
    let mut filters = Filters::new(rng)?;
    let mut csv = Csv::create("navigation_anomaly", &format!("run-{run}.csv"), &COLUMNS)?;
    for step in 0..steps {
        // Simulate: the truth moves as the model says, and the magnetometer reads the field there.
        let position_noise = Vector2::from_fn(|_, _| POSITION_WALK * TIME_STEP.sqrt() * standard_normal(rng));
        position_error += step_matrices.coupling * linear + position_noise;
        linear = step_matrices.transition * linear + diagonal_noise(&step_matrices.linear_noise, rng);
        let time = f64::from(step.saturating_add(1)) * TIME_STEP;
        let magnetometer = Magnetometer {
            inertial_position: Vector2::new(VELOCITY.0, VELOCITY.1) * time,
        };
        let observation = magnetometer.shared_observation()?;
        let reading = magnetometer.observation_offset(&position_error)?
            + observation.matrix * linear
            + Vector1::new(READING_DEVIATION * standard_normal(rng));

        filters.step(&magnetometer, reading, scores)?;

        // Score: both filters against the truth, and against each other.
        let (position_estimate, linear_estimate) = filters.shared.estimate()?;
        let (_, covariance) = filters.shared.linear_mixture()?;
        let index = usize::try_from(step)?;
        scores
            .shared
            .record_estimate(index, &linear_estimate, &covariance, &linear)?;
        let (mean, covariance) = filters.separate.linear_mixture()?;
        scores.separate.record_estimate(index, &mean, &covariance, &linear)?;
        scores.position_squared_error += (position_estimate - position_error).norm_squared();
        scores.difference = scores.difference.max(filters.difference());
        csv.row(&[
            time,
            position_error.x,
            position_error.y,
            position_estimate.x,
            position_estimate.y,
            linear.x,
            linear.y,
            linear_estimate.x,
            linear_estimate.y,
        ])?;
    }
    csv.finish()?;
    Ok(())
}

/// The CSV columns: the errors in position (m) and velocity (m/s), and their estimates.
const COLUMNS: [&str; 9] = [
    "time",
    "true_east",
    "true_north",
    "east",
    "north",
    "true_velocity_east",
    "true_velocity_north",
    "velocity_east",
    "velocity_north",
];

/// A standard normal draw.
fn standard_normal(rng: &mut StdRng) -> f64 {
    StandardNormal.sample(rng)
}

/// A draw of $\mathcal{N}(0, \Sigma)$ for a diagonal $\Sigma$.
fn diagonal_noise(covariance: &Matrix6<f64>, rng: &mut StdRng) -> Vector6<f64> {
    covariance
        .diagonal()
        .map(|variance| variance.sqrt() * standard_normal(rng))
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 7,
        runs: 20,
        steps: 300,
        figure: false,
    })?;
    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut scores = Scores {
        shared: MonteCarlo::new(options.runs, options.steps),
        separate: MonteCarlo::new(options.runs, options.steps),
        position_squared_error: 0.0,
        difference: 0.0,
    };
    for run in 0..options.runs {
        fly(run, options.steps, &mut rng, &mut scores)?;
    }

    let shared = scores.shared.summary("shared");
    let separate = scores.separate.summary("per particle");
    println!("{}", Summary::HEADER);
    println!("{shared}");
    println!("{separate}");
    let epochs = f64::from(options.runs) * f64::from(options.steps);
    println!(
        "  {PARTICLES} particles each; position RMSE {:.1} m, from {:.0} m per axis at the start",
        (scores.position_squared_error / epochs).sqrt(),
        PRIOR_DEVIATION.0
    );
    println!("  largest difference between the filters: {:.1e}", scores.difference);
    if let (Some(shared), Some(separate)) = (shared.runtime_per_step, separate.runtime_per_step) {
        println!(
            "  a covariance per particle takes {:.1} times as long",
            separate.as_secs_f64() / shared.as_secs_f64()
        );
    }
    if scores.difference.is_nan() || scores.difference > ROUNDING {
        return Err(format!("the filters differ by {:.1e}", scores.difference).into());
    }
    let (lower, upper) = shared.nees.bounds;
    if !(lower..=upper).contains(&shared.nees.mean) {
        return Err(format!(
            "the mean NEES {:.3} is outside [{lower:.3}, {upper:.3}]",
            shared.nees.mean
        )
        .into());
    }
    Ok(())
}
