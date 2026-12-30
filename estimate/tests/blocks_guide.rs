//! The code shown on the user guide's "States made of blocks" page.
//!
//! `docs/concepts/blocks.md` includes the regions between the `--8<--` markers. A cart on a rail is first
//! tracked with its motion alone, and then with the bias of its accelerometer as a second block.

use estimate::FilterError;
use estimate::blocks::{
    BaseProcess, Block, Component, ComposedProcess, Contains, Joined, Label, Layout, NoBlocks, RandomWalk,
};
use estimate::covariance::{Considered, Covariance, Dense};
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::{Ekf, KalmanFilter};
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, Matrix2, Matrix3, Vector1, Vector2};

// --8<-- [start:labels]
struct Motion;
impl Label for Motion {
    const NAME: &'static str = "motion";
    const COMPONENTS: &'static [Component] = &[Component::new("position", "m"), Component::new("velocity", "m/s")];
}

type Cart = Block<Motion, Vector2<f64>>;
// --8<-- [end:labels]

/// The acceleration of the cart in m/s², as measured, and the time step in s.
type Input = (f64, f64);

/// The cart after a step.
fn accelerate(motion: &Vector2<f64>, acceleration: f64, time_step: f64) -> Cart {
    Block::new(Vector2::new(
        motion.x + motion.y * time_step,
        motion.y + acceleration * time_step,
    ))
}

/// The noise of the measured acceleration.
fn acceleration_noise(time_step: f64) -> Matrix2<f64> {
    Matrix2::new(0.0, 0.0, 0.0, 1e-4 * time_step)
}

/// Whether the cart stands still at `position`, by a sensor that sees any state with a [`Motion`].
struct PositionSensor;

macro_rules! position_sensor_for {
    ($state:ty) => {
        impl MeasurementModel<$state> for PositionSensor {
            type Z = Vector1<f64>;
        }
        impl GaussianMeasurement<$state> for PositionSensor {
            fn observe(&self, state: &$state) -> Vector1<f64> {
                Vector1::new(state.block::<Motion, _>().x)
            }
            fn measurement_noise(&self, _state: &$state) -> Matrix1<f64> {
                Matrix1::new(0.01)
            }
        }
        impl LinearizeMeasurement<$state> for PositionSensor {}
    };
}

mod motion_alone {
    use super::*;

    // --8<-- [start:before]
    type State = Joined<Cart, NoBlocks<f64>>;

    struct Accelerate;
    impl BaseProcess<State> for Accelerate {
        type Base = Cart;
        type Input = Input;
        fn time_step(&self, input: &Input) -> f64 {
            input.1
        }
        fn transition(&self, state: &State, &(measured, time_step): &Input) -> Cart {
            accelerate(state.block::<Motion, _>(), measured, time_step)
        }
        fn process_noise(&self, _state: &State, &(_, time_step): &Input) -> Matrix2<f64> {
            acceleration_noise(time_step)
        }
    }

    /// Where the filter thinks the cart is after a minute at rest.
    fn drift() -> Result<f64, FilterError> {
        let model = ComposedProcess::new(Accelerate, NoBlocks::new());
        let start: State = Joined::new(Block::new(Vector2::zeros()), NoBlocks::new());
        let mut filter = Ekf::new(start, Dense::new(Matrix2::identity())?)?;
        // --8<-- [end:before]
        for _ in 0..600 {
            filter.predict(&model, &(0.2, 0.1))?;
            filter.update(&PositionSensor, &Vector1::new(0.0))?;
        }
        Ok(filter.belief().mean().block::<Motion, _>().x)
    }

    position_sensor_for!(State);

    #[test]
    fn the_filter_follows_the_bias() {
        assert!(drift().unwrap().abs() > 0.1);
    }
}

mod with_a_bias {
    use super::*;

    // --8<-- [start:after]
    struct AccelerometerBias;
    impl Label for AccelerometerBias {
        const NAME: &'static str = "accelerometer bias";
        const COMPONENTS: &'static [Component] = &[Component::new("forward", "m/s²")];
    }

    // The new block takes the place of `NoBlocks`. To add another, join it to this one.
    type State = Joined<Cart, Block<AccelerometerBias, Vector1<f64>>>;

    struct Accelerate;
    impl BaseProcess<State> for Accelerate {
        type Base = Cart;
        type Input = Input;
        fn time_step(&self, input: &Input) -> f64 {
            input.1
        }
        fn transition(&self, state: &State, &(measured, time_step): &Input) -> Cart {
            let bias = state.block::<AccelerometerBias, _>().x;
            accelerate(state.block::<Motion, _>(), measured - bias, time_step)
        }
        fn process_noise(&self, _state: &State, &(_, time_step): &Input) -> Matrix2<f64> {
            acceleration_noise(time_step)
        }
        // --8<-- [start:jacobian]
        fn transition_jacobian(
            &self,
            _state: &State,
            &(_, time_step): &Input,
        ) -> Result<nalgebra::Matrix2x3<f64>, FilterError> {
            let mut jacobian = nalgebra::Matrix2x3::zeros();
            let by_motion = Matrix2::new(1.0, time_step, 0.0, 1.0);
            <State as Contains<Motion, _>>::set_columns(&mut jacobian, &by_motion);
            let by_bias = Vector2::new(0.0, -time_step);
            <State as Contains<AccelerometerBias, _>>::set_columns(&mut jacobian, &by_bias);
            Ok(jacobian)
        }
        // --8<-- [end:jacobian]
    }

    /// The bias that the filter finds, and where it thinks the cart is, after a minute at rest.
    fn bias_and_drift() -> Result<(f64, f64), FilterError> {
        let wander = RandomWalk::new(Vector1::new(1e-6))?;
        let model = ComposedProcess::new(Accelerate, Block::new(wander));
        let start: State = Joined::new(Block::new(Vector2::zeros()), Block::new(Vector1::zeros()));
        let mut filter = Ekf::new(start, Dense::new(Matrix3::identity())?)?;
        // --8<-- [end:after]
        for _ in 0..600 {
            filter.predict(&model, &(0.2, 0.1))?;
            filter.update(&PositionSensor, &Vector1::new(0.0))?;
        }
        let state = filter.belief().mean();
        Ok((state.block::<AccelerometerBias, _>().x, state.block::<Motion, _>().x))
    }

    position_sensor_for!(State);

    fn describe() -> Vec<String> {
        // --8<-- [start:layout]
        let mut rows = Vec::new();
        for block in State::blocks() {
            for (row, component) in (block.start..).zip(block.components) {
                rows.push(format!(
                    "{row}: {}, {} ({})",
                    block.name, component.name, component.unit
                ));
            }
        }
        // --8<-- [end:layout]
        rows
    }

    #[test]
    fn the_bias_is_found() {
        let (bias, drift) = bias_and_drift().unwrap();
        assert!((bias - 0.2).abs() < 0.01, "{bias}");
        assert!(drift.abs() < 0.01, "{drift}");
    }

    /// The bias and its variance after ten seconds, when it is considered and not estimated.
    fn considered_bias() -> Result<(f64, f64), FilterError> {
        let model = ComposedProcess::new(Accelerate, Block::new(RandomWalk::new(Vector1::new(0.0))?));
        let start: State = Joined::new(Block::new(Vector2::zeros()), Block::new(Vector1::zeros()));
        let uncertainty = Matrix3::from_diagonal(&nalgebra::Vector3::new(1.0, 1.0, 0.04));
        // --8<-- [start:considered]
        let bias = <State as Contains<AccelerometerBias, _>>::rows();
        let covariance = Considered::new(Dense::new(uncertainty)?).considering(&bias);
        let mut filter = KalmanFilter::new(start, covariance)?;
        // --8<-- [end:considered]
        for _ in 0..100 {
            filter.predict(&model, &(0.2, 0.1))?;
            filter.update(&PositionSensor, &Vector1::new(0.0))?;
        }
        let belief = filter.belief();
        let bias = belief.mean().block::<AccelerometerBias, _>().x;
        Ok((bias, belief.covariance().dense().m33))
    }

    #[test]
    fn a_considered_bias_stays() {
        assert_eq!(considered_bias().unwrap(), (0.0, 0.04));
    }

    #[test]
    fn the_layout_names_each_row() {
        let expected = [
            "0: motion, position (m)",
            "1: motion, velocity (m/s)",
            "2: accelerometer bias, forward (m/s²)",
        ];
        assert_eq!(describe(), expected);
    }
}
