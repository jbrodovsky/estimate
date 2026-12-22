//! The code shown on the user guide's "Models" page.
//!
//! `docs/concepts/models.md` includes the regions between the `--8<--` markers, so the page always
//! shows code that compiles and passes. The system is a pendulum: the state is its angle and
//! angular rate, and a sensor reads the bob's horizontal displacement.

use estimate::FilterError;
use estimate::covariance::Dense;
use estimate::filter::{Estimate, Filter, Predict, Update};
use estimate::gaussian::{Ekf, Ukf};
use estimate::model::{
    GaussianMeasurement, GaussianProcess, Likelihood, LinearizeMeasurement, LinearizeProcess, MeasurementModel,
    ProcessModel, SampleProcess,
};
use estimate::particle::{Particle, ParticleFilter};
use nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector1, Vector2};
use rand_core::Rng;
use rand_pcg::Pcg64Mcg;

/// Gravitational acceleration $g$, in m/s².
const GRAVITY: f64 = 9.81;

// --8<-- [start:process_base]
/// A pendulum of a given length. The state is (angle, angular rate), in rad and rad/s.
struct Pendulum {
    /// The length $L$, in metres.
    length: f64,
    /// The power spectral density $q$ of the unmodelled angular acceleration, in rad²/s³.
    acceleration_density: f64,
}

// Layer 1: what the model is. The state type is `Vector2<f64>`, and each step is driven by one
// input, the time step Δt in seconds.
impl ProcessModel<Vector2<f64>> for Pendulum {
    type Input = f64;
}
// --8<-- [end:process_base]

// --8<-- [start:gaussian_process]
// Layer 2: what the model can compute. A Gaussian description is a mean and a covariance:
// x' ~ N(f(x, u), Q(x, u)).
impl GaussianProcess<Vector2<f64>> for Pendulum {
    /// $f(x, \Delta t) = (\theta + \omega \Delta t,\ \omega - (g / L) \sin\theta\, \Delta t)$.
    fn transition(&self, state: &Vector2<f64>, time_step: &f64) -> Vector2<f64> {
        let (angle, rate) = (state.x, state.y);
        Vector2::new(
            angle + rate * time_step,
            rate - GRAVITY / self.length * angle.sin() * time_step,
        )
    }

    /// $Q(\Delta t) = q \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}$.
    fn process_noise(&self, _state: &Vector2<f64>, time_step: &f64) -> Matrix2<f64> {
        let cross = time_step.powi(2) / 2.0;
        Matrix2::new(time_step.powi(3) / 3.0, cross, cross, *time_step) * self.acceleration_density
    }
}
// --8<-- [end:gaussian_process]

// --8<-- [start:linearize_process]
// The EKF also needs F. An empty impl takes the central-difference default.
impl LinearizeProcess<Vector2<f64>> for Pendulum {}
// --8<-- [end:linearize_process]

// --8<-- [start:gaussian_measurement]
/// A sensor that reads the bob's horizontal displacement, $z = L \sin\theta + v$.
struct Displacement {
    /// The pendulum's length $L$, in metres.
    length: f64,
    /// The noise standard deviation $\sigma$, in metres.
    deviation: f64,
}

// Layer 1: the measurement is one number, held in a 1-vector.
impl MeasurementModel<Vector2<f64>> for Displacement {
    type Z = Vector1<f64>;
}

// Layer 2: z ~ N(h(x), R(x)).
impl GaussianMeasurement<Vector2<f64>> for Displacement {
    /// $h(x) = L \sin\theta$.
    fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
        Vector1::new(self.length * state.x.sin())
    }

    /// $R = \sigma^2$.
    fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
        Matrix1::new(self.deviation.powi(2))
    }
}
// --8<-- [end:gaussian_measurement]

// --8<-- [start:linearize_measurement]
// Here the Jacobian is easy to derive, so the default is overridden with the exact one.
impl LinearizeMeasurement<Vector2<f64>> for Displacement {
    /// $H = \begin{bmatrix} L \cos\theta & 0 \end{bmatrix}$.
    fn observation_jacobian(&self, state: &Vector2<f64>) -> Result<Matrix1x2<f64>, FilterError> {
        Ok(Matrix1x2::new(self.length * state.x.cos(), 0.0))
    }
}
// --8<-- [end:linearize_measurement]

// --8<-- [start:likelihood]
/// The same sensor with glitches: a reading is garbage with probability `glitch_probability`,
/// uniform over the sensor's span.
struct GlitchyDisplacement {
    /// The well-behaved sensor.
    sensor: Displacement,
    /// The probability $\epsilon$ that a reading is a glitch.
    glitch_probability: f64,
    /// The width of the range a glitch is drawn from, in metres.
    span: f64,
}

// Layer 1: without the Gaussian capability, the measurement need not be a manifold. A plain
// `f64` will do.
impl MeasurementModel<Vector2<f64>> for GlitchyDisplacement {
    type Z = f64;
}

// Layer 2: no single R describes this noise, so the model gives its density instead.
impl Likelihood<Vector2<f64>> for GlitchyDisplacement {
    type Scalar = f64;

    /// $\log p(z \mid x) = \log\left[(1 - \epsilon)\, \mathcal{N}(z;\ h(x),\ \sigma^2) + \epsilon / \text{span}\right]$.
    fn log_likelihood(&self, state: &Vector2<f64>, reading: &f64) -> Result<f64, FilterError> {
        let variance = self.sensor.deviation.powi(2);
        let residual = reading - self.sensor.observe(state).x;
        let gaussian = (-0.5 * residual.powi(2) / variance).exp() / (2.0 * core::f64::consts::PI * variance).sqrt();
        let density = (1.0 - self.glitch_probability) * gaussian + self.glitch_probability / self.span;
        Ok(density.ln())
    }
}
// --8<-- [end:likelihood]

// --8<-- [start:sample]
/// A pendulum that is sometimes bumped: with probability `bump_probability` per step, its rate
/// jumps by `bump` in a random direction.
struct BumpedPendulum {
    /// The pendulum between bumps.
    pendulum: Pendulum,
    /// The probability of a bump in one step.
    bump_probability: f64,
    /// The size of a bump, in rad/s.
    bump: f64,
}

impl ProcessModel<Vector2<f64>> for BumpedPendulum {
    type Input = f64;
}

// Layer 2: the noise is not Gaussian, so there is no Q to return. The model says how to draw
// the next state instead, using the random number generator the filter hands it.
impl SampleProcess<Vector2<f64>> for BumpedPendulum {
    fn sample<R: Rng + ?Sized>(
        &self,
        state: &Vector2<f64>,
        time_step: &f64,
        rng: &mut R,
    ) -> Result<Vector2<f64>, FilterError> {
        // The smooth part of the motion is the Gaussian model's own sampler.
        let mut next = self.pendulum.sample(state, time_step, rng)?;
        let uniform = f64::from(rng.next_u32()) / 4_294_967_296.0;
        if uniform < self.bump_probability {
            let direction = if rng.next_u32().is_multiple_of(2) { 1.0 } else { -1.0 };
            next.y += direction * self.bump;
        }
        Ok(next)
    }
}
// --8<-- [end:sample]

/// The filters' prior: hanging near the bottom, at rest, unsure of both.
fn prior() -> Result<(Vector2<f64>, Dense<f64, nalgebra::U2>), FilterError> {
    Ok((Vector2::zeros(), Dense::new(Matrix2::new(0.25, 0.0, 0.0, 0.25))?))
}

/// A cloud of particles on a grid over the prior: angles and rates within one unit of zero.
fn prior_particles() -> Vec<Particle<Vector2<f64>, f64>> {
    let mut particles = Vec::new();
    for angle_index in 0..30_u32 {
        for rate_index in 0..30_u32 {
            let angle = -1.0 + f64::from(angle_index) / 14.5;
            let rate = -1.0 + f64::from(rate_index) / 14.5;
            particles.push(Particle::new(Vector2::new(angle, rate)));
        }
    }
    particles
}

// --8<-- [start:three_filters]
/// Runs the same two models through three filters, and returns each one's final estimate.
fn estimate_three_ways(readings: &[f64], time_step: f64) -> Result<[Vector2<f64>; 3], FilterError> {
    let pendulum = Pendulum {
        length: 1.0,
        acceleration_density: 0.01,
    };
    let sensor = Displacement {
        length: 1.0,
        deviation: 0.05,
    };
    let (mean, covariance) = prior()?;

    // The EKF calls f, Q, F and h, R, H.
    let mut extended = Ekf::new(mean, covariance.clone())?;
    // The UKF calls only f, Q and h, R: it never asks for a Jacobian.
    let mut unscented = Ukf::new(mean, covariance)?;
    // The particle filter calls `sample` and `log_likelihood`, which every Gaussian model has.
    let mut particle = ParticleFilter::new(prior_particles(), Pcg64Mcg::new(42))?;

    for reading in readings {
        let measurement = Vector1::new(*reading);
        extended.predict(&pendulum, &time_step)?;
        extended.update(&sensor, &measurement)?;
        unscented.predict(&pendulum, &time_step)?;
        unscented.update(&sensor, &measurement)?;
        particle.predict(&pendulum, &time_step)?;
        particle.update(&sensor, &measurement)?;
    }
    Ok([
        *extended.belief().mean(),
        *unscented.belief().mean(),
        particle.estimate()?,
    ])
}
// --8<-- [end:three_filters]

// --8<-- [start:non_gaussian]
/// Runs the non-Gaussian models, which only a sampling filter can take.
fn estimate_through_glitches(readings: &[f64], time_step: f64) -> Result<Vector2<f64>, FilterError> {
    let pendulum = BumpedPendulum {
        pendulum: Pendulum {
            length: 1.0,
            acceleration_density: 0.01,
        },
        bump_probability: 0.02,
        bump: 0.5,
    };
    let sensor = GlitchyDisplacement {
        sensor: Displacement {
            length: 1.0,
            deviation: 0.05,
        },
        glitch_probability: 0.05,
        span: 2.0,
    };
    let mut particle = ParticleFilter::new(prior_particles(), Pcg64Mcg::new(42))?;
    for reading in readings {
        particle.predict(&pendulum, &time_step)?;
        particle.update(&sensor, reading)?;
    }
    // `Ekf::new(..)?.update(&sensor, reading)` does not compile: `GlitchyDisplacement` is not a
    // `GaussianMeasurement`, so the mismatch is caught by the compiler, not at run time.
    particle.estimate()
}
// --8<-- [end:non_gaussian]

/// The pendulum's true states and noise-free displacement readings, released from 0.5 rad.
fn swing(steps: usize, time_step: f64) -> (Vector2<f64>, Vec<f64>) {
    let pendulum = Pendulum {
        length: 1.0,
        acceleration_density: 0.0,
    };
    let mut truth = Vector2::new(0.5, 0.0);
    let mut readings = Vec::new();
    for _ in 0..steps {
        truth = pendulum.transition(&truth, &time_step);
        readings.push(truth.x.sin());
    }
    (truth, readings)
}

#[test]
fn three_filters_agree_on_the_same_models() {
    let (truth, readings) = swing(200, 0.01);
    for estimate in estimate_three_ways(&readings, 0.01).unwrap() {
        assert!(
            (estimate.x - truth.x).abs() < 0.05,
            "angle {} against {}",
            estimate.x,
            truth.x
        );
        assert!(
            (estimate.y - truth.y).abs() < 0.3,
            "rate {} against {}",
            estimate.y,
            truth.y
        );
    }
}

#[test]
fn the_likelihood_model_shrugs_off_a_glitch() {
    let (truth, mut readings) = swing(200, 0.01);
    if let Some(reading) = readings.get_mut(150) {
        *reading = -0.9;
    }
    let estimate = estimate_through_glitches(&readings, 0.01).unwrap();
    assert!(
        (estimate.x - truth.x).abs() < 0.05,
        "angle {} against {}",
        estimate.x,
        truth.x
    );
}

#[test]
fn the_analytic_jacobian_matches_central_differences() {
    /// The same sensor, linearized by the default.
    struct Numeric(Displacement);
    impl MeasurementModel<Vector2<f64>> for Numeric {
        type Z = Vector1<f64>;
    }
    impl GaussianMeasurement<Vector2<f64>> for Numeric {
        fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
            self.0.observe(state)
        }
        fn measurement_noise(&self, state: &Vector2<f64>) -> Matrix1<f64> {
            self.0.measurement_noise(state)
        }
    }
    impl LinearizeMeasurement<Vector2<f64>> for Numeric {}

    let state = Vector2::new(0.4, -0.2);
    let sensor = Displacement {
        length: 1.3,
        deviation: 0.05,
    };
    let analytic = sensor.observation_jacobian(&state).unwrap();
    let numeric = Numeric(sensor).observation_jacobian(&state).unwrap();
    assert!((analytic - numeric).norm() < 1e-8);
}
