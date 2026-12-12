//! Models for 2-D ground-vehicle navigation: a pose on $\mathbb{R}^2 \times SO(2)$ and its sensors.
//!
//! A wheeled vehicle's pose is propagated by odometry and corrected by GNSS and a compass. The
//! state is not a vector, so this module is also the walkthrough for implementing
//! [`Manifold`] yourself, until `#[derive(Manifold)]` exists:
//!
//! | Item | What it is |
//! |---|---|
//! | [`Pose`] | the state $x = (p, \theta) \in \mathbb{R}^2 \times SO(2)$, with a hand-written [`Manifold`] impl |
//! | [`Unicycle`] | the process model, driven by an [`Odometry`] reading, with the analytic $F$ |
//! | [`Gnss`] | a position fix, $z = p + v$ |
//! | [`Compass`] | a heading, $z = \theta \boxplus v \in SO(2)$ |
//!
//! The models are shared by every navigation example: the EKF here (#24) and the UKF, particle,
//! histogram, delayed-GNSS and RBPF variants that follow (#28, #29, #30, #39).
//!
//! # Examples
//!
//! One odometry step, then a GNSS fix and a compass reading:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Ekf;
//! use estimate::manifold::so2::So2;
//! use estimate::nalgebra::{Matrix3, Vector2};
//! use estimate_examples::navigation::{Compass, Gnss, Odometry, Pose, Unicycle};
//!
//! let unicycle = Unicycle {
//!     time_step: 0.01,
//!     speed_deviation: 0.05,
//!     turn_rate_deviation: 0.01,
//!     slip: Matrix3::identity() * 1e-8,
//! };
//! let start = Pose { position: Vector2::zeros(), heading: So2::from_degrees(179.0) };
//! let mut filter = Ekf::new(start, Dense::new(Matrix3::identity() * 0.01)?)?;
//! filter.predict(&unicycle, &Odometry { speed: 5.0, turn_rate: 0.5 })?;
//! filter.update(&Gnss { deviation: 2.0 }, &Vector2::new(-0.05, 0.0))?;
//! // The heading has turned past 180°; a compass reading of -179° is 1° away, not 359°.
//! let report = filter.update(&Compass { deviation: 0.05 }, &So2::from_degrees(-179.0))?;
//! assert!(report.innovation().x.abs() < 2.0_f64.to_radians());
//! # Ok::<(), FilterError>(())
//! ```

use estimate::FilterError;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
};
use nalgebra::{Matrix1, Matrix1x3, Matrix2, Matrix2x3, Matrix3, Matrix3x2, U3, Vector1, Vector2, Vector3};

// --8<-- [start:pose]
/// A vehicle pose $x = (p, \theta) \in \mathbb{R}^2 \times SO(2)$: position and heading.
///
/// The tangent space is $\mathbb{R}^3$, ordered $(\delta_p, \delta_\theta)$, and $\boxplus$ and
/// $\boxminus$ act componentwise, delegating to each part's own [`Manifold`] impl:
///
/// ```math
/// (p, \theta) \boxplus \begin{bmatrix} \delta_p \\ \delta_\theta \end{bmatrix}
///   = \left(p + \delta_p,\ \theta \boxplus \delta_\theta\right),
/// \qquad
/// (p_1, \theta_1) \boxminus (p_2, \theta_2)
///   = \begin{bmatrix} p_1 - p_2 \\ \theta_1 \boxminus \theta_2 \end{bmatrix}
/// ```
///
/// This is the product manifold, not $SE(2)$: the position perturbation is in the world frame and
/// is not coupled to the heading. The heading difference $\theta_1 \boxminus \theta_2$ lies in
/// $(-\pi, \pi]$, which is what keeps a filter right when the heading crosses $\pm\pi$.
///
/// # Examples
///
/// ```
/// use estimate::manifold::Manifold;
/// use estimate::manifold::so2::So2;
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::Pose;
///
/// let estimate = Pose { position: Vector2::new(1.0, 2.0), heading: So2::from_degrees(179.0) };
/// let truth = Pose { position: Vector2::new(1.5, 2.0), heading: So2::from_degrees(-179.0) };
/// let error = truth.boxminus(&estimate);
/// assert!((error.x - 0.5).abs() < 1e-12);
/// // 2°, the short way round, not -358°.
/// assert!((error.z.to_degrees() - 2.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// The position $p$, in metres, in the world frame.
    pub position: Vector2<f64>,
    /// The heading $\theta$, anticlockwise from the world $x$ axis.
    pub heading: So2<f64>,
}

impl Manifold for Pose {
    type Scalar = f64;
    // Two position components and one heading component.
    type Dim = U3;

    fn tangent_dim(&self) -> usize {
        3
    }

    /// $(p, \theta) \boxplus \delta = (p + \delta_p,\ \theta \boxplus \delta_\theta)$.
    fn boxplus(&self, delta: &Vector3<f64>) -> Self {
        Self {
            position: self.position + delta.fixed_rows::<2>(0),
            heading: self.heading.boxplus(&Vector1::new(delta.z)),
        }
    }

    /// $(p_1, \theta_1) \boxminus (p_2, \theta_2) = (p_1 - p_2,\ \theta_1 \boxminus \theta_2)$.
    fn boxminus(&self, base: &Self) -> Vector3<f64> {
        let position = self.position - base.position;
        Vector3::new(position.x, position.y, self.heading.boxminus(&base.heading).x)
    }

    /// $G = I$: both parts are commutative, so a correction never rotates the tangent space.
    fn reset_jacobian(&self, _correction: &Vector3<f64>) -> Option<Matrix3<f64>> {
        Some(Matrix3::identity())
    }
}
// --8<-- [end:pose]

/// An odometry reading $\tilde u = (\tilde v, \tilde\omega)$: measured forward speed and yaw rate.
///
/// The [`Unicycle`] model's input.
///
/// # Examples
///
/// ```
/// use estimate_examples::navigation::Odometry;
///
/// let reading = Odometry { speed: 5.0, turn_rate: -0.2 };
/// assert!(reading.turn_rate < 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Odometry {
    /// The measured forward speed $\tilde v$, in m/s.
    pub speed: f64,
    /// The measured yaw rate $\tilde\omega$, in rad/s, anticlockwise positive.
    pub turn_rate: f64,
}

/// The unicycle process: a pose driven by odometry over a fixed step $\Delta t$.
///
/// ```math
/// f(x, \tilde u) = \left( p + \tilde v\, \Delta t \begin{bmatrix} \cos\theta \\ \sin\theta \end{bmatrix},\ \
///   \theta \boxplus \tilde\omega\, \Delta t \right)
/// ```
///
/// The odometry noise $\Sigma_u = \operatorname{diag}(\sigma_v^2, \sigma_\omega^2)$ maps into the
/// tangent space through $G = \partial f / \partial u$, and a small additive $Q_0$ covers wheel
/// slip:
///
/// ```math
/// G = \begin{bmatrix} \Delta t \cos\theta & 0 \\ \Delta t \sin\theta & 0 \\ 0 & \Delta t \end{bmatrix},
/// \qquad
/// Q = G\, \Sigma_u\, G^\top + Q_0,
/// \qquad
/// F = \begin{bmatrix} 1 & 0 & -\tilde v\, \Delta t \sin\theta \\
///   0 & 1 & \tilde v\, \Delta t \cos\theta \\ 0 & 0 & 1 \end{bmatrix}
/// ```
///
/// The input noise enters $f$ linearly, so $f(x, u + n) = f(x, u) \boxplus G n$ exactly: the
/// Gaussian $Q$ is not an approximation here.
///
/// # Examples
///
/// ```
/// use estimate::manifold::so2::So2;
/// use estimate::model::GaussianProcess;
/// use estimate::nalgebra::{Matrix3, Vector2};
/// use estimate_examples::navigation::{Odometry, Pose, Unicycle};
///
/// let unicycle = Unicycle { time_step: 0.1, speed_deviation: 0.05, turn_rate_deviation: 0.01, slip: Matrix3::zeros() };
/// let north = Pose { position: Vector2::zeros(), heading: So2::from_degrees(90.0) };
/// let moved = unicycle.transition(&north, &Odometry { speed: 10.0, turn_rate: 0.0 });
/// assert!((moved.position - Vector2::new(0.0, 1.0)).norm() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unicycle {
    /// The odometry step $\Delta t$, in seconds.
    pub time_step: f64,
    /// The speed noise $\sigma_v$, in m/s.
    pub speed_deviation: f64,
    /// The yaw-rate noise $\sigma_\omega$, in rad/s.
    pub turn_rate_deviation: f64,
    /// The additive slip noise $Q_0$ per step, in the tangent space.
    pub slip: Matrix3<f64>,
}

impl Unicycle {
    /// The input Jacobian $G = \partial f / \partial u$ at heading $\theta$.
    fn input_jacobian(&self, state: &Pose) -> Matrix3x2<f64> {
        let (sine, cosine) = state.heading.radians().sin_cos();
        let time_step = self.time_step;
        Matrix3x2::new(time_step * cosine, 0.0, time_step * sine, 0.0, 0.0, time_step)
    }
}

// --8<-- [start:unicycle]
impl ProcessModel<Pose> for Unicycle {
    type Input = Odometry;
}

impl GaussianProcess<Pose> for Unicycle {
    /// $f(x, \tilde u) = (p + \tilde v \Delta t (\cos\theta, \sin\theta),\ \theta \boxplus \tilde\omega \Delta t)$.
    fn transition(&self, state: &Pose, odometry: &Odometry) -> Pose {
        let (sine, cosine) = state.heading.radians().sin_cos();
        let distance = odometry.speed * self.time_step;
        Pose {
            position: state.position + Vector2::new(cosine, sine) * distance,
            heading: state
                .heading
                .boxplus(&Vector1::new(odometry.turn_rate * self.time_step)),
        }
    }

    /// $Q = G \Sigma_u G^\top + Q_0$.
    fn process_noise(&self, state: &Pose, _odometry: &Odometry) -> Matrix3<f64> {
        let input_jacobian = self.input_jacobian(state);
        let input_noise = Matrix2::new(self.speed_deviation.powi(2), 0.0, 0.0, self.turn_rate_deviation.powi(2));
        input_jacobian * input_noise * input_jacobian.transpose() + self.slip
    }
}

impl LinearizeProcess<Pose> for Unicycle {
    /// The analytic $F$: only the heading moves the position.
    fn transition_jacobian(&self, state: &Pose, odometry: &Odometry) -> Result<Matrix3<f64>, FilterError> {
        let (sine, cosine) = state.heading.radians().sin_cos();
        let distance = odometry.speed * self.time_step;
        Ok(Matrix3::new(
            1.0,
            0.0,
            -distance * sine,
            0.0,
            1.0,
            distance * cosine,
            0.0,
            0.0,
            1.0,
        ))
    }
}
// --8<-- [end:unicycle]

/// A GNSS position fix: $z = p + v$, with $v \sim \mathcal{N}(0, \sigma_g^2 I_2)$.
///
/// ```math
/// H = \begin{bmatrix} I_2 & 0 \end{bmatrix}
/// ```
///
/// # Examples
///
/// ```
/// use estimate::manifold::so2::So2;
/// use estimate::model::GaussianMeasurement;
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::{Gnss, Pose};
///
/// let pose = Pose { position: Vector2::new(3.0, 4.0), heading: So2::identity() };
/// assert_eq!(Gnss { deviation: 2.0 }.observe(&pose), Vector2::new(3.0, 4.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gnss {
    /// The noise $\sigma_g$ on each axis, in metres.
    pub deviation: f64,
}

impl MeasurementModel<Pose> for Gnss {
    type Z = Vector2<f64>;
}

impl GaussianMeasurement<Pose> for Gnss {
    /// $h(x) = p$.
    fn observe(&self, state: &Pose) -> Vector2<f64> {
        state.position
    }

    /// $R = \sigma_g^2 I_2$.
    fn measurement_noise(&self, _state: &Pose) -> Matrix2<f64> {
        Matrix2::identity() * self.deviation.powi(2)
    }
}

impl LinearizeMeasurement<Pose> for Gnss {
    /// $H = [I_2 \quad 0]$.
    fn observation_jacobian(&self, _state: &Pose) -> Result<Matrix2x3<f64>, FilterError> {
        Ok(Matrix2x3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    }
}

/// A compass: $z = \theta \boxplus v \in SO(2)$, with $v \sim \mathcal{N}(0, \sigma_c^2)$.
///
/// The measurement is itself on $SO(2)$, so the filter's innovation is $z \boxminus \theta$, in
/// $(-\pi, \pi]$: a heading of $179°$ against a reading of $-179°$ is an innovation of $2°$.
///
/// ```math
/// H = \begin{bmatrix} 0 & 0 & 1 \end{bmatrix}
/// ```
///
/// # Examples
///
/// ```
/// use estimate::manifold::Manifold;
/// use estimate::manifold::so2::So2;
/// use estimate::model::GaussianMeasurement;
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::{Compass, Pose};
///
/// let pose = Pose { position: Vector2::zeros(), heading: So2::from_degrees(179.0) };
/// let predicted = Compass { deviation: 0.05 }.observe(&pose);
/// let innovation = So2::from_degrees(-179.0).boxminus(&predicted);
/// assert!((innovation.x.to_degrees() - 2.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compass {
    /// The noise $\sigma_c$, in radians.
    pub deviation: f64,
}

impl MeasurementModel<Pose> for Compass {
    type Z = So2<f64>;
}

impl GaussianMeasurement<Pose> for Compass {
    /// $h(x) = \theta$.
    fn observe(&self, state: &Pose) -> So2<f64> {
        state.heading
    }

    /// $R = \sigma_c^2$.
    fn measurement_noise(&self, _state: &Pose) -> Matrix1<f64> {
        Matrix1::new(self.deviation.powi(2))
    }
}

impl LinearizeMeasurement<Pose> for Compass {
    /// $H = [0 \quad 0 \quad 1]$.
    fn observation_jacobian(&self, _state: &Pose) -> Result<Matrix1x3<f64>, FilterError> {
        Ok(Matrix1x3::new(0.0, 0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::manifold::so2::So2;
    use estimate::manifold::{Manifold, axioms};
    use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
    use nalgebra::{Matrix3, Vector2, Vector3};
    use proptest::prelude::*;

    use super::{Odometry, Pose, Unicycle};

    /// Headings anywhere in $(-\pi, \pi]$, with half the samples within $10^{-3}$ of $\pm\pi$.
    fn heading() -> impl Strategy<Value = f64> {
        prop_oneof![-PI..=PI, (PI - 1e-3)..=PI, -PI..(-PI + 1e-3)]
    }

    fn pose() -> impl Strategy<Value = Pose> {
        (-1e3..1e3_f64, -1e3..1e3_f64, heading()).prop_map(|(east, north, heading)| Pose {
            position: Vector2::new(east, north),
            heading: So2::from_radians(heading),
        })
    }

    fn unicycle() -> Unicycle {
        Unicycle {
            time_step: 0.1,
            speed_deviation: 0.05,
            turn_rate_deviation: 0.01,
            slip: Matrix3::identity() * 1e-6,
        }
    }

    /// The [`Unicycle`], with the central-difference default Jacobian instead of the analytic one.
    struct NumericUnicycle(Unicycle);

    impl ProcessModel<Pose> for NumericUnicycle {
        type Input = Odometry;
    }

    impl GaussianProcess<Pose> for NumericUnicycle {
        fn transition(&self, state: &Pose, odometry: &Odometry) -> Pose {
            self.0.transition(state, odometry)
        }
        fn process_noise(&self, state: &Pose, odometry: &Odometry) -> Matrix3<f64> {
            self.0.process_noise(state, odometry)
        }
    }

    impl LinearizeProcess<Pose> for NumericUnicycle {}

    proptest! {
        // --8<-- [start:axioms]
        /// The axioms hold everywhere, including across ±π.
        #[test]
        fn pose_satisfies_axioms(
            base in pose(),
            target in pose(),
            step in (-100.0..100.0_f64, -100.0..100.0_f64, -3.1..3.1_f64),
        ) {
            axioms::check(&base, &target, &Vector3::new(step.0, step.1, step.2), 1e-9)?;
        }
        // --8<-- [end:axioms]

        /// The analytic $F$ matches central differences to $10^{-7}$.
        #[test]
        fn analytic_jacobian_matches_finite_differences(
            state in pose(), speed in -20.0..20.0_f64, turn_rate in -2.0..2.0_f64,
        ) {
            let odometry = Odometry { speed, turn_rate };
            let analytic = unicycle().transition_jacobian(&state, &odometry)?;
            let numeric = NumericUnicycle(unicycle()).transition_jacobian(&state, &odometry)?;
            prop_assert!((analytic - numeric).norm() < 1e-7, "{analytic} vs {numeric}");
        }

        /// Input noise enters linearly: $f(x, u + n) = f(x, u) \boxplus G n$.
        #[test]
        fn input_noise_is_exactly_linear(
            state in pose(), speed in -20.0..20.0_f64, turn_rate in -2.0..2.0_f64,
            speed_noise in -1.0..1.0_f64, turn_noise in -0.5..0.5_f64,
        ) {
            let model = unicycle();
            let noisy = model.transition(&state, &Odometry { speed: speed + speed_noise, turn_rate: turn_rate + turn_noise });
            let nominal = model.transition(&state, &Odometry { speed, turn_rate });
            let mapped = model.input_jacobian(&state) * nalgebra::Vector2::new(speed_noise, turn_noise);
            prop_assert!((noisy.boxminus(&nominal) - mapped).norm() < 1e-9);
        }
    }

    #[test]
    fn reset_jacobian_is_exact() {
        let state = Pose {
            position: Vector2::new(1.0, -2.0),
            heading: So2::from_radians(PI - 0.01),
        };
        let correction = Vector3::new(0.3, -0.2, 0.05);
        let moved = state.boxplus(&correction);
        for column in 0..3 {
            let mut step = Vector3::zeros();
            step[column] = 1e-6;
            let difference = state.boxplus(&(correction + step)).boxminus(&moved) / 1e-6;
            assert!((difference - step / 1e-6).norm() < 1e-6);
        }
        assert_eq!(state.reset_jacobian(&correction), Some(Matrix3::identity()));
    }
}
