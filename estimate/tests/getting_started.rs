//! The program shown on the user guide's "Getting started" page.
//!
//! `docs/getting-started.md` includes the region between the `--8<--` markers, so the page always
//! shows code that compiles and passes.

// --8<-- [start:program]
use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update, UpdateReport};
use estimate::gaussian::Kf;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use nalgebra::{Matrix1, Matrix2, Vector1, Vector2};

// 1. Describe the problem. Models own the dynamics, the sensor and the noise, and never see a
//    filter. The state is (position, velocity); the input is the time step in seconds.
struct ConstantVelocity {
    acceleration_variance: f64,
}

impl ProcessModel<Vector2<f64>> for ConstantVelocity {
    type Input = f64;
}

impl GaussianProcess<Vector2<f64>> for ConstantVelocity {
    fn transition(&self, state: &Vector2<f64>, time_step: &f64) -> Vector2<f64> {
        Vector2::new(state.x + state.y * time_step, state.y)
    }

    fn process_noise(&self, _state: &Vector2<f64>, time_step: &f64) -> Matrix2<f64> {
        let noise_gain = Vector2::new(0.5 * time_step * time_step, *time_step);
        noise_gain * noise_gain.transpose() * self.acceleration_variance
    }
}

// The EKF needs a Jacobian. Writing none uses the central-difference default.
impl LinearizeProcess<Vector2<f64>> for ConstantVelocity {}

struct PositionSensor {
    variance: f64,
}

impl MeasurementModel<Vector2<f64>> for PositionSensor {
    type Z = Vector1<f64>;
}

impl GaussianMeasurement<Vector2<f64>> for PositionSensor {
    fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
        Vector1::new(state.x)
    }

    fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
        Matrix1::new(self.variance)
    }
}

impl LinearizeMeasurement<Vector2<f64>> for PositionSensor {}

/// Tracks a target from position readings taken one second apart, and returns the final state
/// estimate and the NIS of every update.
fn track(readings: &[f64]) -> Result<(Vector2<f64>, Vec<f64>), FilterError> {
    let motion = ConstantVelocity {
        acceleration_variance: 0.01,
    };
    let sensor = PositionSensor { variance: 0.25 };

    // 2. Pick a filter: a Kalman filter starting at rest at the origin, unsure of both.
    //    (`Ekf` is the same type: there is one Kalman filter.)
    let mut filter = Kf::new(Vector2::new(0.0, 0.0), Dense::new(Matrix2::identity())?)?;

    // 3. Run the recursion. Errors never panic, and a failed step leaves the belief unchanged.
    let mut normalized_innovations = Vec::new();
    let mut log_likelihood = 0.0;
    for reading in readings {
        filter.predict(&motion, &1.0)?;
        let report = filter.update(&sensor, &Vector1::new(*reading))?;
        // NIS, the normalized innovation squared: about 1 on average for a consistent filter.
        normalized_innovations.push(report.nis());
        // log p(z_1:k), summed from each update's log p(z_k | z_1:k-1): for comparing models.
        log_likelihood += report.log_marginal_likelihood();
    }
    println!("log-likelihood of the readings: {log_likelihood:.2}");

    // The belief is a mean and a covariance, whose diagonal holds the variances.
    let mean = filter.belief().mean();
    let variances = filter.belief().covariance().dense().diagonal();
    for (name, (value, variance)) in ["position", "velocity"].iter().zip(mean.iter().zip(variances.iter())) {
        println!("{name}: {value:.2} ± {:.2}", variance.sqrt());
    }
    Ok((*filter.belief().mean(), normalized_innovations))
}

fn main() -> Result<(), FilterError> {
    track(&[1.1, 1.9, 3.2, 3.9, 5.1, 6.0])?;
    Ok(())
}
// --8<-- [end:program]

#[test]
fn tracks_a_target_moving_at_one_metre_per_second() {
    let (estimate, normalized_innovations) = track(&[1.1, 1.9, 3.2, 3.9, 5.1, 6.0]).unwrap();
    assert!((estimate.x - 6.0).abs() < 0.5);
    assert!((estimate.y - 1.0).abs() < 0.2);
    assert!(normalized_innovations.iter().all(|nis| *nis < 10.0));
}
