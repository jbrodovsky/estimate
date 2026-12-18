//! The dynamically sized twin of the pendulum on the user guide's "Models" page.
//!
//! `docs/concepts/models.md` shows the regions between the `--8<--` markers in its "Dynamic" tabs,
//! beside `models_guide.rs` in the "Fixed size" tabs. Everything here is heap-allocated:
//! `DVector` states and measurements, `DMatrix` covariances and Jacobians.
//!
//! Needs `alloc`: the dynamically sized types and `Vec`-backed particles are heap-allocated.

#![cfg(feature = "alloc")]

use estimate::FilterError;
use estimate::covariance::Dense;
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{EkfDyn, Ukf};
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use nalgebra::{DMatrix, DVector};

/// Gravitational acceleration $g$, in m/s².
const GRAVITY: f64 = 9.81;

// --8<-- [start:gaussian_process]
/// A pendulum of a given length. The state is (angle, angular rate), in rad and rad/s.
struct Pendulum {
    /// The length $L$, in metres.
    length: f64,
    /// The power spectral density $q$ of the unmodelled angular acceleration, in rad²/s³.
    acceleration_density: f64,
}

// Layer 1: the state type is a `DVector<f64>`. Its length is not part of the type.
impl ProcessModel<DVector<f64>> for Pendulum {
    type Input = f64;
}

// Layer 2: x' ~ N(f(x, u), Q(x, u)), with heap-allocated results.
impl GaussianProcess<DVector<f64>> for Pendulum {
    /// $f(x, \Delta t) = (\theta + \omega \Delta t,\ \omega - (g / L) \sin\theta\, \Delta t)$.
    fn transition(&self, state: &DVector<f64>, time_step: &f64) -> DVector<f64> {
        // The compiler cannot check the length, so the model does. A NaN result makes the
        // filter report `FilterError::NonFinite` instead of using a wrong answer.
        let &[angle, rate] = state.as_slice() else {
            return DVector::from_element(state.len(), f64::NAN);
        };
        DVector::from_vec(vec![
            angle + rate * time_step,
            rate - GRAVITY / self.length * angle.sin() * time_step,
        ])
    }

    /// $Q(\Delta t) = q \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}$.
    fn process_noise(&self, _state: &DVector<f64>, time_step: &f64) -> DMatrix<f64> {
        let cross = time_step.powi(2) / 2.0;
        DMatrix::from_row_slice(2, 2, &[time_step.powi(3) / 3.0, cross, cross, *time_step]) * self.acceleration_density
    }
}

// The central-difference default works for any state length.
impl LinearizeProcess<DVector<f64>> for Pendulum {}
// --8<-- [end:gaussian_process]

// --8<-- [start:gaussian_measurement]
/// A sensor that reads the bob's horizontal displacement, $z = L \sin\theta + v$.
struct Displacement {
    /// The pendulum's length $L$, in metres.
    length: f64,
    /// The noise standard deviation $\sigma$, in metres.
    deviation: f64,
}

// Layer 1: the measurement is a `DVector` too, here of length one.
impl MeasurementModel<DVector<f64>> for Displacement {
    type Z = DVector<f64>;
}

// Layer 2: z ~ N(h(x), R(x)).
impl GaussianMeasurement<DVector<f64>> for Displacement {
    /// $h(x) = L \sin\theta$.
    fn observe(&self, state: &DVector<f64>) -> DVector<f64> {
        let &[angle, _] = state.as_slice() else {
            return DVector::from_element(1, f64::NAN);
        };
        DVector::from_element(1, self.length * angle.sin())
    }

    /// $R = \sigma^2$.
    fn measurement_noise(&self, _state: &DVector<f64>) -> DMatrix<f64> {
        DMatrix::from_element(1, 1, self.deviation.powi(2))
    }
}
// --8<-- [end:gaussian_measurement]

// --8<-- [start:linearize_measurement]
impl LinearizeMeasurement<DVector<f64>> for Displacement {
    /// $H = \begin{bmatrix} L \cos\theta & 0 \end{bmatrix}$, as a 1-by-2 `DMatrix`.
    fn observation_jacobian(&self, state: &DVector<f64>) -> Result<DMatrix<f64>, FilterError> {
        let &[angle, _] = state.as_slice() else {
            return Err(FilterError::NonFinite);
        };
        Ok(DMatrix::from_row_slice(1, 2, &[self.length * angle.cos(), 0.0]))
    }
}
// --8<-- [end:linearize_measurement]

// --8<-- [start:filters]
/// Runs the same two models through two filters, and returns each one's final estimate.
fn estimate_two_ways(readings: &[f64], time_step: f64) -> Result<[DVector<f64>; 2], FilterError> {
    let pendulum = Pendulum {
        length: 1.0,
        acceleration_density: 0.01,
    };
    let sensor = Displacement {
        length: 1.0,
        deviation: 0.05,
    };
    // The prior's length sets the state dimension for the life of the filter.
    let mean = DVector::zeros(2);
    let covariance = Dense::new(DMatrix::identity(2, 2) * 0.25)?;

    // `EkfDyn` is `Ekf<DVector<f64>>`.
    let mut extended = EkfDyn::new(mean.clone(), covariance.clone())?;
    let mut unscented = Ukf::new(mean, covariance)?;

    for reading in readings {
        let measurement = DVector::from_element(1, *reading);
        extended.predict(&pendulum, &time_step)?;
        extended.update(&sensor, &measurement)?;
        unscented.predict(&pendulum, &time_step)?;
        unscented.update(&sensor, &measurement)?;
    }
    Ok([extended.belief().mean().clone(), unscented.belief().mean().clone()])
}
// --8<-- [end:filters]

#[test]
fn the_dynamic_filters_follow_the_pendulum() {
    // The same swing as `models_guide.rs`: released from 0.5 rad, read without noise.
    let pendulum = Pendulum {
        length: 1.0,
        acceleration_density: 0.0,
    };
    let mut truth = DVector::from_vec(vec![0.5, 0.0]);
    let mut readings = Vec::new();
    for _ in 0..200 {
        truth = pendulum.transition(&truth, &0.01);
        readings.push(truth.iter().next().copied().unwrap().sin());
    }
    for estimate in estimate_two_ways(&readings, 0.01).unwrap() {
        let error = estimate - &truth;
        assert!(error.iter().zip([0.05, 0.3]).all(|(error, bound)| error.abs() < bound));
    }
}

#[test]
fn a_state_of_the_wrong_length_is_an_error() {
    let pendulum = Pendulum {
        length: 1.0,
        acceleration_density: 0.01,
    };
    let mut filter = EkfDyn::new(DVector::zeros(3), Dense::new(DMatrix::identity(3, 3)).unwrap()).unwrap();
    assert!(filter.predict(&pendulum, &0.01).is_err());
}
