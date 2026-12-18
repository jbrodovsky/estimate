//! Models for attitude estimation (an AHRS) on $SO(3)$: a gyroscope and vector sensors.
//!
//! The state is a rotation $R \in SO(3)$, body to world, with an East-North-Up world frame:
//! [`So3<f64, P>`](estimate::manifold::so3::So3), where `P` is the perturbation side,
//! [`Right`] (body frame) or [`Left`] (world frame).
//!
//! | Item | What it is |
//! |---|---|
//! | [`Gyroscope`] | the process model, $R_{k+1} = R_k \operatorname{Exp}(\tilde\omega_k \Delta t)$, driven by a measured body rate |
//! | [`VectorSensor`] | a known world vector seen in the body frame, $z = R^\top \mathbf{v} + n$: an accelerometer ($\mathbf{v} = \mathbf{g}_0$) or a magnetometer ($\mathbf{v} = \mathbf{m}_0$) |
//!
//! $f$, $h$, $Q$ and $R$ do not depend on the perturbation side, so they are implemented once for
//! any `P` and serve sampling filters unchanged. The Jacobians do depend on it, so
//! [`LinearizeProcess`] and [`LinearizeMeasurement`] are implemented once per side, each with its
//! analytic form:
//!
//! ```math
//! F = \begin{cases} \operatorname{Exp}(\tilde\omega\Delta t)^\top & \text{right} \\ I_3 & \text{left} \end{cases}
//! \qquad
//! H = \begin{cases} \left[ R^\top \mathbf{v} \right]_\times & \text{right} \\
//!   R^\top [\mathbf{v}]_\times & \text{left} \end{cases}
//! ```
//!
//! The models are shared by the attitude examples: the EKF here (#25) and the UKF comparison
//! (#31).
//!
//! # Examples
//!
//! One gyro step, then an accelerometer update, with the left perturbation:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Ekf;
//! use estimate::manifold::so3::{Left, So3};
//! use estimate::nalgebra::{Matrix3, Vector3};
//! use estimate_examples::attitude::{Gyroscope, VectorSensor};
//!
//! let gyroscope = Gyroscope { time_step: 0.01, noise_density: 0.005 };
//! let accelerometer = VectorSensor { reference: Vector3::new(0.0, 0.0, 9.81), deviation: 0.05 };
//! let level: So3<f64, Left> = So3::identity();
//! let mut filter = Ekf::new(level, Dense::new(Matrix3::identity() * 0.01)?)?;
//! filter.predict(&gyroscope, &Vector3::new(0.0, 0.0, 0.1))?;
//! // A level body reads gravity straight up its z axis.
//! let report = filter.update(&accelerometer, &Vector3::new(0.0, 0.0, 9.81))?;
//! assert!(report.nis() < 1e-6);
//! # Ok::<(), FilterError>(())
//! ```

use estimate::FilterError;
use estimate::manifold::so3::{Left, Perturbation, Right, So3};
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use nalgebra::{Matrix3, UnitQuaternion, Vector3};

/// Gyro integration over a fixed step $\Delta t$, driven by the measured body rate $\tilde\omega$.
///
/// ```math
/// f(R, \tilde\omega) = R \operatorname{Exp}(\tilde\omega\, \Delta t), \qquad
/// Q = \sigma_g^2\, \Delta t\, I_3
/// ```
///
/// The gyro measures $\tilde\omega = \omega + n_g$, with white noise of spectral density
/// $\sigma_g^2$. Its noise enters in the body frame, so $Q$ is the right-perturbation covariance;
/// in the world frame of the left perturbation it is $R Q R^\top$, which is the same matrix
/// because $Q$ is isotropic. One `impl` therefore serves both sides.
///
/// # Examples
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use estimate::manifold::so3::{Right, So3};
/// use estimate::model::GaussianProcess;
/// use estimate::nalgebra::Vector3;
/// use estimate_examples::attitude::Gyroscope;
///
/// let gyroscope = Gyroscope { time_step: 1.0, noise_density: 0.005 };
/// let level: So3<f64, Right> = So3::identity();
/// let turned = gyroscope.transition(&level, &Vector3::new(0.0, 0.0, FRAC_PI_2));
/// assert!((turned.rotation_vector() - Vector3::new(0.0, 0.0, FRAC_PI_2)).norm() < 1e-12);
/// ```
// --8<-- [start:gyroscope]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gyroscope {
    /// The gyro sample period $\Delta t$, in seconds.
    pub time_step: f64,
    /// The rate noise density $\sigma_g$, in rad/s/√Hz.
    pub noise_density: f64,
}

// What the model is: a process on a rotation, driven by a gyro reading. The reading is the
// model's input, not a measurement: it goes into `predict`. The impl is generic over the
// perturbation side `P`, so one `Gyroscope` serves `So3<Right>` and `So3<Left>`.
impl<P: Perturbation> ProcessModel<So3<f64, P>> for Gyroscope {
    /// The measured body rate $\tilde\omega$, in rad/s.
    type Input = Vector3<f64>;
}

// What it can compute for a Gaussian filter: the mean f(R, ω̃) and the covariance Q. The EKF calls
// `transition` once per prediction, at its mean. The UKF calls it once per sigma point. Neither
// f nor Q depends on the side, so this impl is generic over `P` too.
impl<P: Perturbation> GaussianProcess<So3<f64, P>> for Gyroscope {
    /// $f(R, \tilde\omega) = R \operatorname{Exp}(\tilde\omega \Delta t)$: the body turns, whatever
    /// the perturbation side.
    fn transition(&self, state: &So3<f64, P>, rate: &Vector3<f64>) -> So3<f64, P> {
        let turn = UnitQuaternion::from_scaled_axis(rate * self.time_step);
        let mut rotation = state.unit_quaternion() * turn;
        rotation.renormalize();
        So3::from_unit_quaternion(rotation)
    }

    /// $Q = \sigma_g^2 \Delta t I_3$, the same on either side.
    fn process_noise(&self, _state: &So3<f64, P>, _rate: &Vector3<f64>) -> Matrix3<f64> {
        Matrix3::identity() * (self.noise_density.powi(2) * self.time_step)
    }
}

// What the EKF also needs: the Jacobian F. It is the derivative with respect to the tangent
// perturbation δ, so it depends on which side δ is applied, and there is one impl per side.
// Only the EKF's `predict` calls these; the UKF never does.
impl LinearizeProcess<So3<f64, Right>> for Gyroscope {
    /// $F = \operatorname{Exp}(\tilde\omega\Delta t)^\top$: a body-frame error is carried into
    /// the new body frame.
    fn transition_jacobian(&self, _state: &So3<f64, Right>, rate: &Vector3<f64>) -> Result<Matrix3<f64>, FilterError> {
        let turn = UnitQuaternion::from_scaled_axis(rate * self.time_step);
        Ok(turn.to_rotation_matrix().matrix().transpose())
    }
}

impl LinearizeProcess<So3<f64, Left>> for Gyroscope {
    /// $F = I_3$: a world-frame error is untouched when the body turns.
    fn transition_jacobian(&self, _state: &So3<f64, Left>, _rate: &Vector3<f64>) -> Result<Matrix3<f64>, FilterError> {
        Ok(Matrix3::identity())
    }
}
// --8<-- [end:gyroscope]

/// A known world-frame vector $\mathbf{v}$, measured in the body frame with white noise.
///
/// ```math
/// h(R) = R^\top \mathbf{v}, \qquad z = h(R) + n, \qquad n \sim \mathcal{N}(0, \sigma^2 I_3)
/// ```
///
/// An accelerometer at rest measures the reaction to gravity, $\mathbf{v} = \mathbf{g}_0 =
/// (0, 0, g)$ in East-North-Up; linear acceleration is not modeled. A magnetometer measures the
/// local field direction, $\mathbf{v} = \mathbf{m}_0 = (0, \cos I, -\sin I)$ for dip angle $I$.
///
/// The Jacobian follows from $\operatorname{Exp}(\delta) \approx I + [\delta]_\times$ and
/// $-[\delta]_\times \mathbf{a} = [\mathbf{a}]_\times \delta$:
///
/// ```math
/// \text{right:}\quad h(R \operatorname{Exp}(\delta)) \approx R^\top \mathbf{v}
///   + \left[ R^\top \mathbf{v} \right]_\times \delta,
/// \qquad
/// \text{left:}\quad h(\operatorname{Exp}(\delta) R) \approx R^\top \mathbf{v}
///   + R^\top [\mathbf{v}]_\times \delta
/// ```
///
/// Either $H$ annihilates rotation about $\mathbf{v}$ itself, so one vector sensor leaves that
/// rotation unobservable: gravity alone cannot see yaw.
///
/// # Examples
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use estimate::manifold::so3::{Left, So3};
/// use estimate::model::GaussianMeasurement;
/// use estimate::nalgebra::{Unit, Vector3};
/// use estimate_examples::attitude::VectorSensor;
///
/// let accelerometer = VectorSensor { reference: Vector3::new(0.0, 0.0, 9.81), deviation: 0.05 };
/// // Pitched nose-up by 90° about the body y axis, gravity lies along body -x.
/// let pitched: So3<f64, Left> = So3::from_axis_radians(&Unit::new_normalize(Vector3::y()), FRAC_PI_2);
/// let reading = accelerometer.observe(&pitched);
/// assert!((reading - Vector3::new(-9.81, 0.0, 0.0)).norm() < 1e-12);
/// ```
// --8<-- [start:vector_sensor]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VectorSensor {
    /// The world-frame vector $\mathbf{v}$: $\mathbf{g}_0$ in m/s², or the unit $\mathbf{m}_0$.
    pub reference: Vector3<f64>,
    /// The noise $\sigma$ on each body axis, in the units of `reference`.
    pub deviation: f64,
}

// What the model is: a sensor on a rotation whose reading is a 3-vector in the body frame. The
// reading is a plain vector, so the innovation z ⊟ h(R) is a subtraction.
impl<P: Perturbation> MeasurementModel<So3<f64, P>> for VectorSensor {
    type Z = Vector3<f64>;
}

// What it can compute for a Gaussian filter: the expected reading h(R) and its covariance R.
// The EKF calls `observe` once per update, at its mean. The UKF calls it once per sigma point.
impl<P: Perturbation> GaussianMeasurement<So3<f64, P>> for VectorSensor {
    /// $h(R) = R^\top \mathbf{v}$.
    fn observe(&self, state: &So3<f64, P>) -> Vector3<f64> {
        state.unit_quaternion().inverse_transform_vector(&self.reference)
    }

    /// $R = \sigma^2 I_3$.
    fn measurement_noise(&self, _state: &So3<f64, P>) -> Matrix3<f64> {
        Matrix3::identity() * self.deviation.powi(2)
    }
}

// What the EKF also needs: the Jacobian H, once per perturbation side, as for the gyroscope.
// Only the EKF's `update` calls these.
impl LinearizeMeasurement<So3<f64, Right>> for VectorSensor {
    /// $H = [R^\top \mathbf{v}]_\times$.
    fn observation_jacobian(&self, state: &So3<f64, Right>) -> Result<Matrix3<f64>, FilterError> {
        Ok(self.observe(state).cross_matrix())
    }
}

impl LinearizeMeasurement<So3<f64, Left>> for VectorSensor {
    /// $H = R^\top [\mathbf{v}]_\times$.
    fn observation_jacobian(&self, state: &So3<f64, Left>) -> Result<Matrix3<f64>, FilterError> {
        let body_from_world = state.unit_quaternion().inverse().to_rotation_matrix();
        Ok(body_from_world.matrix() * self.reference.cross_matrix())
    }
}
// --8<-- [end:vector_sensor]

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::FilterError;
    use estimate::manifold::Manifold;
    use estimate::manifold::so3::{Left, Perturbation, Right, So3};
    use estimate::model::{
        GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
    };
    use nalgebra::{Matrix3, UnitQuaternion, Vector3};
    use proptest::prelude::*;

    use super::{Gyroscope, VectorSensor};

    /// A rotation vector with angle below $\pi$.
    fn rotation_vector(max_angle: f64) -> impl Strategy<Value = Vector3<f64>> {
        (-1.0..1.0_f64, 0.0..(2.0 * PI), 0.0..max_angle).prop_map(|(z, azimuth, angle)| {
            let radius = (1.0 - z * z).sqrt();
            Vector3::new(radius * azimuth.cos(), radius * azimuth.sin(), z) * angle
        })
    }

    /// Any rotation, through nalgebra's own exponential.
    fn rotation<P: Perturbation>() -> impl Strategy<Value = So3<f64, P>> {
        rotation_vector(PI)
            .prop_map(|rotation_vector| So3::from_unit_quaternion(UnitQuaternion::from_scaled_axis(rotation_vector)))
    }

    const GYROSCOPE: Gyroscope = Gyroscope {
        time_step: 0.01,
        noise_density: 0.005,
    };

    /// A model with the central-difference default Jacobians instead of the analytic ones.
    struct Numeric<M>(M);

    impl<P: Perturbation> ProcessModel<So3<f64, P>> for Numeric<Gyroscope> {
        type Input = Vector3<f64>;
    }

    impl<P: Perturbation> GaussianProcess<So3<f64, P>> for Numeric<Gyroscope> {
        fn transition(&self, state: &So3<f64, P>, rate: &Vector3<f64>) -> So3<f64, P> {
            self.0.transition(state, rate)
        }
        fn process_noise(&self, state: &So3<f64, P>, rate: &Vector3<f64>) -> Matrix3<f64> {
            self.0.process_noise(state, rate)
        }
    }

    impl<P: Perturbation> LinearizeProcess<So3<f64, P>> for Numeric<Gyroscope> {}

    impl<P: Perturbation> MeasurementModel<So3<f64, P>> for Numeric<VectorSensor> {
        type Z = Vector3<f64>;
    }

    impl<P: Perturbation> GaussianMeasurement<So3<f64, P>> for Numeric<VectorSensor> {
        fn observe(&self, state: &So3<f64, P>) -> Vector3<f64> {
            self.0.observe(state)
        }
        fn measurement_noise(&self, state: &So3<f64, P>) -> Matrix3<f64> {
            self.0.measurement_noise(state)
        }
    }

    impl<P: Perturbation> LinearizeMeasurement<So3<f64, P>> for Numeric<VectorSensor> {}

    /// An analytic Jacobian and its central-difference counterpart.
    type Pair = (Matrix3<f64>, Matrix3<f64>);

    /// The analytic and central-difference $F$ and $H$ on side `P`, at one state.
    fn jacobians<P: Perturbation>(
        state: &So3<f64, P>,
        rate: &Vector3<f64>,
        sensor: VectorSensor,
    ) -> Result<[Pair; 2], FilterError>
    where
        Gyroscope: LinearizeProcess<So3<f64, P>, Input = Vector3<f64>>,
        VectorSensor: LinearizeMeasurement<So3<f64, P>, Z = Vector3<f64>>,
    {
        Ok([
            (
                GYROSCOPE.transition_jacobian(state, rate)?,
                Numeric(GYROSCOPE).transition_jacobian(state, rate)?,
            ),
            (
                sensor.observation_jacobian(state)?,
                Numeric(sensor).observation_jacobian(state)?,
            ),
        ])
    }

    proptest! {
        /// The analytic $F$ and $H$ match central differences to $10^{-6}$, right side.
        #[test]
        fn right_jacobians_match_finite_differences(
            state in rotation::<Right>(), rate in rotation_vector(5.0), reference in rotation_vector(10.0),
        ) {
            let sensor = VectorSensor { reference, deviation: 0.05 };
            for (analytic, numeric) in jacobians(&state, &rate, sensor)? {
                prop_assert!((analytic - numeric).norm() < 1e-6, "{analytic} vs {numeric}");
            }
        }

        /// The analytic $F$ and $H$ match central differences to $10^{-6}$, left side.
        #[test]
        fn left_jacobians_match_finite_differences(
            state in rotation::<Left>(), rate in rotation_vector(5.0), reference in rotation_vector(10.0),
        ) {
            let sensor = VectorSensor { reference, deviation: 0.05 };
            for (analytic, numeric) in jacobians(&state, &rate, sensor)? {
                prop_assert!((analytic - numeric).norm() < 1e-6, "{analytic} vs {numeric}");
            }
        }

        /// The process is the same rotation on both sides; only the tangent space differs.
        #[test]
        fn transition_is_side_independent(state in rotation::<Right>(), rate in rotation_vector(5.0)) {
            let left = So3::<f64, Left>::from_unit_quaternion(*state.unit_quaternion());
            let right_moved = GYROSCOPE.transition(&state, &rate);
            let left_moved = GYROSCOPE.transition(&left, &rate);
            prop_assert!(right_moved.unit_quaternion().angle_to(left_moved.unit_quaternion()) < 1e-12);
        }
    }

    proptest! {
        /// A vector sensor cannot see rotation about its own reference: $H \delta = 0$ for
        /// $\delta$ along $\mathbf{v}$ (left) or $R^\top \mathbf{v}$ (right), and turning about
        /// the world vertical leaves the accelerometer reading unchanged.
        #[test]
        fn rotation_about_the_reference_is_unobservable(rotation_vector in rotation_vector(PI), turn in -3.0..3.0_f64) {
            let accelerometer = VectorSensor { reference: Vector3::new(0.0, 0.0, 9.81), deviation: 0.05 };
            let left: So3<f64, Left> = So3::from_rotation_vector(&rotation_vector);
            let right: So3<f64, Right> = So3::from_rotation_vector(&rotation_vector);
            let vertical = Vector3::z();
            prop_assert!((accelerometer.observation_jacobian(&left)? * vertical).norm() < 1e-12);
            let body_vertical = right.unit_quaternion().inverse_transform_vector(&vertical);
            prop_assert!((accelerometer.observation_jacobian(&right)? * body_vertical).norm() < 1e-12);
            let yawed = left.boxplus(&(vertical * turn));
            prop_assert!((accelerometer.observe(&yawed) - accelerometer.observe(&left)).norm() < 1e-12);
        }
    }
}
