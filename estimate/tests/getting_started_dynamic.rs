//! The dynamically sized twin of the program on the user guide's "Getting started" page.
//!
//! `docs/getting-started.md` shows the region between the `--8<--` markers in its "Dynamic" tab,
//! beside `getting_started.rs` in the "Fixed size" tab. The test checks that the two agree.
//!
//! Needs `alloc`: the dynamically sized types and `Vec`-backed particles are heap-allocated.

#![cfg(feature = "alloc")]

// --8<-- [start:program]
use estimate::FilterError;
use estimate::covariance::{Covariance, Dense};
use estimate::filter::{Filter, Predict, Update, UpdateReport};
use estimate::gaussian::EkfDyn;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use nalgebra::{DMatrix, DVector};

// 1. Describe the problem. Models own the dynamics, the sensor and the noise, and never see a
//    filter. The state is (position, velocity) in a heap-allocated `DVector`; the input is the
//    time step in seconds.
struct ConstantVelocity {
    acceleration_variance: f64,
}

impl ProcessModel<DVector<f64>> for ConstantVelocity {
    type Input = f64;
}

impl GaussianProcess<DVector<f64>> for ConstantVelocity {
    fn transition(&self, state: &DVector<f64>, time_step: &f64) -> DVector<f64> {
        // x' = F x, with F = [1 Δt; 0 1]. Sizes are checked when the product runs, not by the
        // compiler.
        DMatrix::from_row_slice(2, 2, &[1.0, *time_step, 0.0, 1.0]) * state
    }

    fn process_noise(&self, _state: &DVector<f64>, time_step: &f64) -> DMatrix<f64> {
        let noise_gain = DVector::from_vec(vec![0.5 * time_step * time_step, *time_step]);
        &noise_gain * noise_gain.transpose() * self.acceleration_variance
    }
}

// The EKF needs a Jacobian. Writing none uses the central-difference default.
impl LinearizeProcess<DVector<f64>> for ConstantVelocity {}

struct PositionSensor {
    variance: f64,
}

impl MeasurementModel<DVector<f64>> for PositionSensor {
    type Z = DVector<f64>;
}

impl GaussianMeasurement<DVector<f64>> for PositionSensor {
    fn observe(&self, state: &DVector<f64>) -> DVector<f64> {
        // z = H x, with H = [1 0].
        DMatrix::from_row_slice(1, 2, &[1.0, 0.0]) * state
    }

    fn measurement_noise(&self, _state: &DVector<f64>) -> DMatrix<f64> {
        DMatrix::from_element(1, 1, self.variance)
    }
}

impl LinearizeMeasurement<DVector<f64>> for PositionSensor {}

/// Tracks a target from position readings taken one second apart, and returns the final state
/// estimate and the NIS of every update.
fn track(readings: &[f64]) -> Result<(DVector<f64>, Vec<f64>), FilterError> {
    let motion = ConstantVelocity {
        acceleration_variance: 0.01,
    };
    let sensor = PositionSensor { variance: 0.25 };

    // 2. Pick a filter: a Kalman filter starting at rest at the origin, unsure of both. The
    //    prior's length sets the state dimension; `EkfDyn` is `Ekf<DVector<f64>>`.
    let mut filter = EkfDyn::new(DVector::zeros(2), Dense::new(DMatrix::identity(2, 2))?)?;

    // 3. Run the recursion. Errors never panic, and a failed step leaves the belief unchanged.
    let mut normalized_innovations = Vec::new();
    let mut log_likelihood = 0.0;
    for reading in readings {
        filter.predict(&motion, &1.0)?;
        let report = filter.update(&sensor, &DVector::from_vec(vec![*reading]))?;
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
    Ok((filter.belief().mean().clone(), normalized_innovations))
}

fn main() -> Result<(), FilterError> {
    track(&[1.1, 1.9, 3.2, 3.9, 5.1, 6.0])?;
    Ok(())
}
// --8<-- [end:program]

#[test]
fn tracks_a_target_moving_at_one_metre_per_second() {
    let (estimate, normalized_innovations) = track(&[1.1, 1.9, 3.2, 3.9, 5.1, 6.0]).unwrap();
    // Looser than the filter's own uncertainty: position within 0.5 m, velocity within 0.2 m/s.
    let error = estimate - DVector::from_vec(vec![6.0, 1.0]);
    assert!(error.iter().zip([0.5, 0.2]).all(|(error, bound)| error.abs() < bound));
    assert!(normalized_innovations.iter().all(|nis| *nis < 10.0));
}
