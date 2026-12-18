//! The tracking example's models and filters on dynamically sized states.
//!
//! `docs/examples/tracking.md` shows the regions between the `--8<--` markers in its "Dynamic"
//! tabs, beside `examples/tracking.rs` in the "Fixed size" tabs. The test runs both flavours on
//! the same simulated target and checks that they agree.

use estimate::FilterError;
use estimate::covariance::Dense;
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{EkfDyn, Kf};
use estimate::model::LinearMeasurement;
use estimate_examples::Simulator;
use estimate_examples::tracking::{ConstantVelocity, Radar, RangeBearing, position_sensor};
use nalgebra::{DMatrix, DVector, Dyn, Matrix4, Vector2, Vector4};

// --8<-- [start:models]
/// The models of the scenario, for a heap-allocated state.
struct Models {
    /// The target's motion. The same struct as the fixed-size example: `ConstantVelocity`
    /// implements the process traits for `Vector4<f64>` and for `DVector<f64>`.
    motion: ConstantVelocity,
    /// The Cartesian position sensor, with its $H$ and $R$ as `DMatrix`.
    sensor: LinearMeasurement<f64, Dyn, Dyn>,
    /// The range-bearing radar. Also the same struct as the fixed-size example.
    radar: Radar,
}

/// Builds the models. Only the position sensor is constructed differently: its matrices are
/// sized at run time.
fn models() -> Result<Models, FilterError> {
    let observation_matrix = DMatrix::from_row_slice(2, 4, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let measurement_noise = DMatrix::identity(2, 2) * 10.0_f64.powi(2);
    Ok(Models {
        motion: ConstantVelocity {
            acceleration_density: 0.5,
        },
        sensor: LinearMeasurement::new(observation_matrix, measurement_noise)?,
        radar: Radar {
            position: Vector2::zeros(),
            range_deviation: 10.0,
            bearing_deviation: 1.0_f64.to_radians(),
        },
    })
}
// --8<-- [end:models]

// --8<-- [start:filters]
/// The two filters that follow one target, on dynamic states.
struct Trackers {
    /// Updated with position fixes.
    kf: EkfDyn,
    /// Updated with radar echoes.
    ekf: EkfDyn,
}

impl Trackers {
    /// Starts both filters from the same prior. The prior's length sets the state dimension.
    fn new(prior_mean: &DVector<f64>, prior_covariance: &DMatrix<f64>) -> Result<Self, FilterError> {
        Ok(Self {
            kf: EkfDyn::new(prior_mean.clone(), Dense::new(prior_covariance.clone())?)?,
            ekf: EkfDyn::new(prior_mean.clone(), Dense::new(prior_covariance.clone())?)?,
        })
    }

    /// One step of the recursion for each filter. The calls are the same as in the fixed-size
    /// example; a wrongly sized vector would come back here as an error.
    fn step(
        &mut self,
        models: &Models,
        time_step: f64,
        position_fix: &DVector<f64>,
        echo: &RangeBearing,
    ) -> Result<(), FilterError> {
        self.kf.predict(&models.motion, &time_step)?;
        self.kf.update(&models.sensor, position_fix)?;
        self.ekf.predict(&models.motion, &time_step)?;
        self.ekf.update(&models.radar, echo)?;
        Ok(())
    }
}
// --8<-- [end:filters]

#[test]
fn the_dynamic_filters_match_the_fixed_ones() {
    let models = models().unwrap();
    let fixed_sensor = position_sensor(10.0).unwrap();
    let prior_mean = Vector4::new(-1000.0, 25.0, 20.0, 1.0);
    let prior_covariance = Matrix4::from_diagonal(&Vector4::new(2500.0, 2500.0, 4.0, 4.0));

    let mut simulator = Simulator::new(42);
    let truth = simulator
        .simulate(&models.motion, &fixed_sensor, prior_mean, &[1.0; 60])
        .unwrap();

    let mut fixed_kf = Kf::new(prior_mean, Dense::new(prior_covariance).unwrap()).unwrap();
    let mut fixed_ekf = Kf::new(prior_mean, Dense::new(prior_covariance).unwrap()).unwrap();
    let dynamic_mean = DVector::from_column_slice(prior_mean.as_slice());
    let dynamic_covariance = DMatrix::from_column_slice(4, 4, prior_covariance.as_slice());
    let mut trackers = Trackers::new(&dynamic_mean, &dynamic_covariance).unwrap();

    for record in &truth {
        let echo = simulator.measure(&models.radar, &record.truth).unwrap();
        fixed_kf.predict(&models.motion, &record.input).unwrap();
        fixed_kf.update(&fixed_sensor, &record.measurement).unwrap();
        fixed_ekf.predict(&models.motion, &record.input).unwrap();
        fixed_ekf.update(&models.radar, &echo).unwrap();
        let position_fix = DVector::from_column_slice(record.measurement.as_slice());
        trackers.step(&models, record.input, &position_fix, &echo).unwrap();
    }

    let agree = |dynamic: &EkfDyn, fixed: &Kf<Vector4<f64>>| {
        let mean = DVector::from_column_slice(fixed.belief().mean().as_slice());
        (dynamic.belief().mean() - mean).norm() < 1e-9
    };
    assert!(agree(&trackers.kf, &fixed_kf));
    assert!(agree(&trackers.ekf, &fixed_ekf));
}

#[test]
fn a_state_of_the_wrong_length_is_an_error() {
    let models = models().unwrap();
    let mut filter = EkfDyn::new(DVector::zeros(3), Dense::new(DMatrix::identity(3, 3)).unwrap()).unwrap();
    assert!(filter.predict(&models.motion, &1.0).is_err());
}
