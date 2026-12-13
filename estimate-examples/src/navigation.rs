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
//! | [`Landmark`] | the range and bearing to a known landmark, $z \in \mathbb{R} \times SO(2)$ ([`RangeBearing`]) |
//! | [`Map`] | a known occupancy map of rectangular walls and obstacles, with a ray caster |
//! | [`RangeFinder`] | $B$ beams cast into the [`Map`]: a [`Likelihood`] only, with no Gaussian form |
//! | [`Weave`] | the v0.1 scenario's commanded drive, a westward weave across $\pm\pi$ |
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

use core::borrow::Borrow;
use core::f64::consts::PI;

use estimate::FilterError;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, Likelihood, LinearizeMeasurement, LinearizeProcess, MeasurementModel,
    ProcessModel, StateMatrix,
};
use nalgebra::allocator::Allocator;
use nalgebra::{
    DefaultAllocator, Matrix1, Matrix1x3, Matrix2, Matrix2x3, Matrix3, Matrix3x2, OMatrix, SVector, U2, U3, Vector1,
    Vector2, Vector3,
};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal, StandardUniform};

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
    ///
    /// ```math
    /// G = \begin{bmatrix} \Delta t \cos\theta & 0 \\ \Delta t \sin\theta & 0 \\ 0 & \Delta t \end{bmatrix}
    /// ```
    ///
    /// It maps an odometry error into the tangent space, $f(x, u + n) = f(x, u) \boxplus G n$. The
    /// RBPF example uses it for the coupling of the odometry biases to the pose.
    ///
    /// # Arguments
    ///
    /// * `state` - The pose $x$; only its heading matters.
    ///
    /// # Returns
    ///
    /// $G$, $3 \times 2$, ordered (speed, yaw rate).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so2::So2;
    /// use estimate::nalgebra::{Matrix3, Vector2};
    /// use estimate_examples::navigation::{Pose, Unicycle};
    ///
    /// let unicycle = Unicycle { time_step: 0.1, speed_deviation: 0.05, turn_rate_deviation: 0.01, slip: Matrix3::zeros() };
    /// let north = Pose { position: Vector2::zeros(), heading: So2::from_degrees(90.0) };
    /// let jacobian = unicycle.input_jacobian(&north);
    /// // A speed error moves the pose north; a yaw-rate error turns it.
    /// assert!((jacobian.m21 - 0.1).abs() < 1e-12 && (jacobian.m32 - 0.1).abs() < 1e-12);
    /// ```
    pub fn input_jacobian(&self, state: &Pose) -> Matrix3x2<f64> {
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

/// The commanded drive of the v0.1 scenario: a steady speed, weaving about due west.
///
/// The heading follows $\theta(t) = \pi + A \sin(2\pi t / T + \phi)$, so it crosses $\pm\pi$ twice
/// per period $T$, first at $t_0$, which sets the phase $\phi$:
///
/// ```math
/// \phi = -\frac{2\pi t_0}{T}, \qquad
/// \omega(t) = \dot\theta(t) = A \frac{2\pi}{T} \cos\!\left(\frac{2\pi t}{T} + \phi\right)
/// ```
///
/// # Examples
///
/// ```
/// use estimate_examples::navigation::Weave;
///
/// let weave = Weave { speed: 5.0, amplitude: 1.5, period: 20.0, first_crossing: 2.0 };
/// // At the first crossing the heading is π and turning fastest.
/// assert!((weave.command(2.0).turn_rate - 1.5 * 2.0 * core::f64::consts::PI / 20.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weave {
    /// The speed $v$, in m/s.
    pub speed: f64,
    /// The heading's amplitude $A$ about due west, in radians.
    pub amplitude: f64,
    /// The weave's period $T$, in seconds.
    pub period: f64,
    /// The time $t_0$ of the first crossing of $\pm\pi$, in seconds.
    pub first_crossing: f64,
}

impl Weave {
    /// The weave's phase $\phi = -2\pi t_0 / T$.
    ///
    /// # Returns
    ///
    /// $\phi$, in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::navigation::Weave;
    ///
    /// let weave = Weave { speed: 5.0, amplitude: 1.5, period: 20.0, first_crossing: 5.0 };
    /// assert!((weave.phase() + core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    /// ```
    pub fn phase(&self) -> f64 {
        -2.0 * PI * self.first_crossing / self.period
    }

    /// The commanded speed and yaw rate at time $t$, with $\omega(t) = \dot\theta(t)$.
    ///
    /// # Arguments
    ///
    /// * `time` - The time $t$, in seconds.
    ///
    /// # Returns
    ///
    /// The commanded (noise-free) [`Odometry`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::navigation::Weave;
    ///
    /// let weave = Weave { speed: 5.0, amplitude: 1.5, period: 20.0, first_crossing: 2.0 };
    /// assert_eq!(weave.command(0.0).speed, 5.0);
    /// ```
    pub fn command(&self, time: f64) -> Odometry {
        let frequency = 2.0 * PI / self.period;
        Odometry {
            speed: self.speed,
            turn_rate: self.amplitude * frequency * frequency.mul_add(time, self.phase()).cos(),
        }
    }

    /// The heading at $t = 0$, $\theta(0) = \pi + A \sin\phi$.
    ///
    /// # Returns
    ///
    /// $\theta(0)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::navigation::Weave;
    ///
    /// let weave = Weave { speed: 5.0, amplitude: 1.5, period: 20.0, first_crossing: 0.0 };
    /// assert!((weave.initial_heading().degrees().abs() - 180.0).abs() < 1e-9);
    /// ```
    pub fn initial_heading(&self) -> So2<f64> {
        So2::from_radians(self.amplitude.mul_add(self.phase().sin(), PI))
    }
}

/// A range and a bearing, $z = (r, \beta) \in \mathbb{R} \times SO(2)$.
///
/// The [`Landmark`] measurement. The tangent space is $\mathbb{R}^2$, ordered
/// $(\delta_r, \delta_\beta)$, and $\boxplus$ and $\boxminus$ act componentwise, like [`Pose`]'s, so
/// the bearing innovation wraps:
///
/// ```math
/// (r, \beta) \boxplus \begin{bmatrix} \delta_r \\ \delta_\beta \end{bmatrix}
///   = \left(r + \delta_r,\ \beta \boxplus \delta_\beta\right),
/// \qquad
/// (r_1, \beta_1) \boxminus (r_2, \beta_2)
///   = \begin{bmatrix} r_1 - r_2 \\ \beta_1 \boxminus \beta_2 \end{bmatrix}
/// ```
///
/// # Examples
///
/// ```
/// use estimate::manifold::Manifold;
/// use estimate::manifold::so2::So2;
/// use estimate_examples::navigation::RangeBearing;
///
/// let predicted = RangeBearing { range: 10.0, bearing: So2::from_degrees(179.0) };
/// let measured = RangeBearing { range: 10.5, bearing: So2::from_degrees(-179.0) };
/// let innovation = measured.boxminus(&predicted);
/// assert!((innovation.x - 0.5).abs() < 1e-12 && (innovation.y.to_degrees() - 2.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeBearing {
    /// The range $r$, in metres.
    pub range: f64,
    /// The bearing $\beta$, anticlockwise from the vehicle's heading.
    pub bearing: So2<f64>,
}

impl Manifold for RangeBearing {
    type Scalar = f64;
    // One range component and one bearing component.
    type Dim = U2;

    fn tangent_dim(&self) -> usize {
        2
    }

    /// $(r, \beta) \boxplus \delta = (r + \delta_r,\ \beta \boxplus \delta_\beta)$.
    fn boxplus(&self, delta: &Vector2<f64>) -> Self {
        Self {
            range: self.range + delta.x,
            bearing: self.bearing.boxplus(&Vector1::new(delta.y)),
        }
    }

    /// $(r_1, \beta_1) \boxminus (r_2, \beta_2) = (r_1 - r_2,\ \beta_1 \boxminus \beta_2)$.
    fn boxminus(&self, base: &Self) -> Vector2<f64> {
        Vector2::new(self.range - base.range, self.bearing.boxminus(&base.bearing).x)
    }

    /// $G = I$: both parts are commutative.
    fn reset_jacobian(&self, _correction: &Vector2<f64>) -> Option<Matrix2<f64>> {
        Some(Matrix2::identity())
    }
}

// --8<-- [start:landmark]
/// The range and bearing to a known landmark $m$, with a known correspondence.
///
/// With $\Delta = m - p$:
///
/// ```math
/// z = h(x) \boxplus v, \qquad
/// h(x) = \begin{bmatrix} \lVert \Delta \rVert \\
///   \operatorname{atan2}(\Delta_y, \Delta_x) \boxminus \theta \end{bmatrix}
///   \in \mathbb{R} \times SO(2), \qquad
/// v \sim \mathcal{N}\!\left(0, \operatorname{diag}(\sigma_r^2, \sigma_b^2)\right)
/// ```
///
/// Only $h$ and $R$ are written: the UKF needs nothing else, and the EKF takes the
/// central-difference default for $H$.
///
/// # Examples
///
/// ```
/// use estimate::manifold::so2::So2;
/// use estimate::model::GaussianMeasurement;
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::{Landmark, Pose};
///
/// let landmark = Landmark { position: Vector2::new(0.0, 10.0), range_deviation: 0.3, bearing_deviation: 0.03 };
/// // Facing east, a landmark due north is 90° to the left.
/// let pose = Pose { position: Vector2::zeros(), heading: So2::identity() };
/// let predicted = landmark.observe(&pose);
/// assert!((predicted.range - 10.0).abs() < 1e-12 && (predicted.bearing.degrees() - 90.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landmark {
    /// The landmark's position $m$, in metres, in the world frame.
    pub position: Vector2<f64>,
    /// The range noise $\sigma_r$, in metres.
    pub range_deviation: f64,
    /// The bearing noise $\sigma_b$, in radians.
    pub bearing_deviation: f64,
}

impl MeasurementModel<Pose> for Landmark {
    type Z = RangeBearing;
}

impl GaussianMeasurement<Pose> for Landmark {
    /// $h(x) = (\lVert \Delta \rVert,\ \operatorname{atan2}(\Delta_y, \Delta_x) \boxminus \theta)$.
    fn observe(&self, state: &Pose) -> RangeBearing {
        let offset = self.position - state.position;
        let direction = So2::from_radians(offset.y.atan2(offset.x));
        RangeBearing {
            range: offset.norm(),
            bearing: So2::from_radians(direction.boxminus(&state.heading).x),
        }
    }

    /// $R = \operatorname{diag}(\sigma_r^2, \sigma_b^2)$.
    fn measurement_noise(&self, _state: &Pose) -> Matrix2<f64> {
        Matrix2::new(self.range_deviation.powi(2), 0.0, 0.0, self.bearing_deviation.powi(2))
    }
}

/// $H$ by central differences through $\boxplus$ and $\boxminus$, for the EKF.
impl LinearizeMeasurement<Pose> for Landmark {}
// --8<-- [end:landmark]

/// An axis-aligned rectangular obstacle, $[l_x, u_x] \times [l_y, u_y]$.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::Obstacle;
///
/// let pillar = Obstacle { lower: Vector2::new(1.0, 1.0), upper: Vector2::new(2.0, 2.0) };
/// assert!(pillar.contains(&Vector2::new(1.5, 1.5)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obstacle {
    /// The lower-left corner $(l_x, l_y)$, in metres.
    pub lower: Vector2<f64>,
    /// The upper-right corner $(u_x, u_y)$, in metres.
    pub upper: Vector2<f64>,
}

impl Obstacle {
    /// Whether a point lies inside the obstacle, edges included.
    ///
    /// # Arguments
    ///
    /// * `position` - The point $p$.
    ///
    /// # Returns
    ///
    /// `true` if $l \le p \le u$ on both axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::Obstacle;
    ///
    /// let pillar = Obstacle { lower: Vector2::new(1.0, 1.0), upper: Vector2::new(2.0, 2.0) };
    /// assert!(!pillar.contains(&Vector2::new(2.5, 1.5)));
    /// ```
    pub fn contains(&self, position: &Vector2<f64>) -> bool {
        (self.lower.x..=self.upper.x).contains(&position.x) && (self.lower.y..=self.upper.y).contains(&position.y)
    }
}

/// The ray parameters $(t_{\text{near}}, t_{\text{far}})$ between which $o + t d$ lies in
/// $[l, u]$ on one axis; everything or nothing for a ray parallel to the axis.
fn slab(origin: f64, direction: f64, lower: f64, upper: f64) -> (f64, f64) {
    if direction.abs() > 0.0 {
        let first = (lower - origin) / direction;
        let second = (upper - origin) / direction;
        (first.min(second), first.max(second))
    } else if (lower..=upper).contains(&origin) {
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    }
}

/// A known occupancy map: a rectangular room with rectangular obstacles inside.
///
/// Free space is inside the room and outside every obstacle. [`raycast`](Map::raycast) gives the
/// exact distance to the first wall or obstacle along a ray, which the [`RangeFinder`] uses for
/// its expected ranges $\hat r_i(x)$.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::{Map, Obstacle};
///
/// let map = Map {
///     lower: Vector2::zeros(),
///     upper: Vector2::new(10.0, 5.0),
///     obstacles: vec![Obstacle { lower: Vector2::new(6.0, 2.0), upper: Vector2::new(7.0, 3.0) }],
/// };
/// // Looking east from (1, 2.5), the obstacle is 5 m away; looking west, the wall is 1 m away.
/// assert!((map.raycast(&Vector2::new(1.0, 2.5), 0.0, 20.0) - 5.0).abs() < 1e-12);
/// assert!((map.raycast(&Vector2::new(1.0, 2.5), core::f64::consts::PI, 20.0) - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Map {
    /// The room's lower-left corner, in metres.
    pub lower: Vector2<f64>,
    /// The room's upper-right corner, in metres.
    pub upper: Vector2<f64>,
    /// The obstacles inside the room.
    pub obstacles: Vec<Obstacle>,
}

impl Map {
    /// The room of the localization examples.
    ///
    /// It is 20 m by 12 m, and symmetric under a half turn but for one block on the south wall.
    ///
    /// Five rectangular pillars are placed symmetrically about the centre $(10, 6)$, so a pose
    /// and its half turn about the centre see the same scan, unless the block at
    /// $[11, 14] \times [0, 1.5]$ (or the empty place where its twin would be) is in view. A
    /// particle filter started with no idea of the pose therefore keeps two modes until then.
    ///
    /// # Returns
    ///
    /// The map.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::Map;
    ///
    /// let room = Map::localization_room();
    /// assert!(room.is_free(&Vector2::new(6.0, 6.0)) && !room.is_free(&Vector2::new(10.0, 6.0)));
    /// // The block on the south wall has no twin: a half turn of it is free space.
    /// assert!(!room.is_free(&Vector2::new(12.5, 1.0)) && room.is_free(&Vector2::new(7.5, 11.0)));
    /// ```
    pub fn localization_room() -> Self {
        let block = |lower: (f64, f64), upper: (f64, f64)| Obstacle {
            lower: Vector2::new(lower.0, lower.1),
            upper: Vector2::new(upper.0, upper.1),
        };
        Self {
            lower: Vector2::zeros(),
            upper: Vector2::new(20.0, 12.0),
            obstacles: vec![
                block((8.5, 5.0), (11.5, 7.0)),
                block((2.0, 2.0), (4.0, 4.0)),
                block((16.0, 8.0), (18.0, 10.0)),
                block((2.0, 8.0), (4.0, 10.0)),
                block((16.0, 2.0), (18.0, 4.0)),
                block((11.0, 0.0), (14.0, 1.5)),
            ],
        }
    }

    /// Whether a point is in free space: inside the room and outside every obstacle.
    ///
    /// # Arguments
    ///
    /// * `position` - The point $p$.
    ///
    /// # Returns
    ///
    /// `true` if a vehicle could be at $p$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::Map;
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(10.0, 5.0), obstacles: vec![] };
    /// assert!(room.is_free(&Vector2::new(5.0, 2.0)) && !room.is_free(&Vector2::new(11.0, 2.0)));
    /// ```
    pub fn is_free(&self, position: &Vector2<f64>) -> bool {
        let inside = self.lower.x < position.x
            && position.x < self.upper.x
            && self.lower.y < position.y
            && position.y < self.upper.y;
        inside && !self.obstacles.iter().any(|obstacle| obstacle.contains(position))
    }

    /// The distance from a point to the first wall or obstacle along a ray.
    ///
    /// ```math
    /// \operatorname{raycast}(p, \alpha) = \min\left(r_{\max},\ \min \lbrace t \ge 0 : p + t (\cos\alpha, \sin\alpha) \text{ is occupied} \rbrace\right)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `origin` - The ray's start $p$; a point outside free space has range 0.
    /// * `angle` - The ray's direction $\alpha$ in the world frame, in radians.
    /// * `max_range` - The range $r_{\max}$ returned when nothing is hit sooner.
    ///
    /// # Returns
    ///
    /// The range, in $[0, r_{\max}]$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::Map;
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(10.0, 5.0), obstacles: vec![] };
    /// // North from (5, 1): the wall is 4 m away, beyond a 3 m range limit.
    /// assert_eq!(room.raycast(&Vector2::new(5.0, 1.0), core::f64::consts::FRAC_PI_2, 3.0), 3.0);
    /// ```
    pub fn raycast(&self, origin: &Vector2<f64>, angle: f64, max_range: f64) -> f64 {
        if self.is_free(origin) {
            self.cast_from_free(origin.x, origin.y, angle, max_range)
        } else {
            0.0
        }
    }

    /// [`raycast`](Map::raycast) from a point already known to be free, in plain numbers so a
    /// scan of many beams stays cheap in a debug build.
    fn cast_from_free(&self, east: f64, north: f64, angle: f64, max_range: f64) -> f64 {
        let (sine, cosine) = angle.sin_cos();
        // From inside the room, the ray leaves through the far side of the room's slab.
        let (_, x_exit) = slab(east, cosine, self.lower.x, self.upper.x);
        let (_, y_exit) = slab(north, sine, self.lower.y, self.upper.y);
        let mut range = max_range.min(x_exit).min(y_exit);
        for obstacle in &self.obstacles {
            let (x_near, x_far) = slab(east, cosine, obstacle.lower.x, obstacle.upper.x);
            let (y_near, y_far) = slab(north, sine, obstacle.lower.y, obstacle.upper.y);
            let near = x_near.max(y_near);
            if near <= x_far.min(y_far) && near >= 0.0 {
                range = range.min(near);
            }
        }
        range
    }

    /// A pose drawn uniformly over free space, with a uniform heading.
    ///
    /// Positions are drawn uniformly over the room and rejected inside obstacles.
    ///
    /// # Arguments
    ///
    /// * `rng` - The random number generator.
    ///
    /// # Returns
    ///
    /// The pose, or `None` if 1000 draws in a row all landed in obstacles.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::Map;
    /// use rand::SeedableRng;
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(10.0, 5.0), obstacles: vec![] };
    /// let pose = room.random_free_pose(&mut rand::rngs::StdRng::seed_from_u64(1));
    /// assert!(pose.is_some_and(|pose| room.is_free(&pose.position)));
    /// ```
    pub fn random_free_pose<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<Pose> {
        let extent = self.upper - self.lower;
        (0..1000).find_map(|_| {
            let east: f64 = StandardUniform.sample(rng);
            let north: f64 = StandardUniform.sample(rng);
            let turn: f64 = StandardUniform.sample(rng);
            let position = self.lower + Vector2::new(east * extent.x, north * extent.y);
            self.is_free(&position).then(|| Pose {
                position,
                heading: So2::from_radians(PI * 2.0f64.mul_add(turn, -1.0)),
            })
        })
    }
}

// --8<-- [start:range_finder]
/// A range finder in a known [`Map`]: `BEAMS` beams at fixed angles $\alpha_i$ from the heading.
///
/// Each beam's expected range is cast into the map,
/// $\hat r_i(x) = \operatorname{raycast}(p,\ \theta + \alpha_i)$, capped at $r_{\max}$. A reading is a hit with probability $w_{\mathrm{hit}}$,
/// Gaussian about $\hat r_i$, and otherwise clutter, uniform on $[0, r_{\max}]$. The beams are
/// independent:
///
/// ```math
/// p(z \mid x) = \prod_{i=1}^{B} \left[ w_{\mathrm{hit}}\,
///   \mathcal{N}\!\left(z_i;\ \hat r_i(x), \sigma_{\mathrm{hit}}^2\right)
///   + \frac{1 - w_{\mathrm{hit}}}{r_{\max}} \right]
/// ```
///
/// It is a [`Likelihood`] only: there is no Gaussian form to linearize, so it serves the particle
/// and histogram filters. With $w_{\mathrm{hit}} = 1$ it is exactly Gaussian,
/// $z = \hat r(x) + v$ with $v \sim \mathcal{N}(0, \sigma_{\mathrm{hit}}^2 I)$, which is how the
/// RBPF example uses it.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::manifold::so2::So2;
/// use estimate::model::Likelihood;
/// use estimate::nalgebra::{Vector2, Vector4};
/// use estimate_examples::navigation::{Map, Pose, RangeFinder};
///
/// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(10.0, 6.0), obstacles: vec![] };
/// let finder: RangeFinder<4> = RangeFinder {
///     map: room,
///     beam_angles: RangeFinder::<4>::evenly_spaced(),
///     max_range: 8.0,
///     hit_deviation: 0.1,
///     hit_weight: 0.9,
/// };
/// let pose = Pose { position: Vector2::new(2.0, 3.0), heading: So2::identity() };
/// // East, north, west, south: 8 m (capped), 3 m, 2 m and 3 m.
/// let ranges = finder.expected_ranges(&pose);
/// assert!((ranges - Vector4::new(8.0, 3.0, 2.0, 3.0)).norm() < 1e-12);
/// // A pose that explains the scan beats one that does not.
/// let elsewhere = Pose { position: Vector2::new(5.0, 3.0), heading: So2::identity() };
/// assert!(finder.log_likelihood(&pose, &ranges)? > finder.log_likelihood(&elsewhere, &ranges)?);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RangeFinder<const BEAMS: usize> {
    /// The map the beams are cast into.
    pub map: Map,
    /// The beam angles $\alpha_i$, in radians, anticlockwise from the heading.
    pub beam_angles: [f64; BEAMS],
    /// The largest range $r_{\max}$, in metres; a beam that hits nothing reads about this.
    pub max_range: f64,
    /// The hit noise $\sigma_{\mathrm{hit}}$, in metres.
    pub hit_deviation: f64,
    /// The probability $w_{\mathrm{hit}} \in (0, 1]$ that a reading is a hit, not clutter.
    pub hit_weight: f64,
}

impl<const BEAMS: usize> RangeFinder<BEAMS> {
    /// `BEAMS` beam angles evenly spaced around the vehicle, the first straight ahead.
    ///
    /// # Returns
    ///
    /// $\alpha_i = 2\pi i / B$ for $i = 0, \dots, B - 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::navigation::RangeFinder;
    ///
    /// let angles = RangeFinder::<4>::evenly_spaced();
    /// assert!((angles[1] - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    /// ```
    pub fn evenly_spaced() -> [f64; BEAMS] {
        let beams = u32::try_from(BEAMS).map_or(1.0, f64::from);
        core::array::from_fn(|index| 2.0 * PI * u32::try_from(index).map_or(0.0, f64::from) / beams)
    }

    /// The expected ranges $\hat r_i(x) = \operatorname{raycast}(p,\ \theta + \alpha_i)$.
    ///
    /// # Arguments
    ///
    /// * `state` - The pose $x$.
    ///
    /// # Returns
    ///
    /// $\hat r(x)$, one range per beam, each in $[0, r_{\max}]$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so2::So2;
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::{Map, Pose, RangeFinder};
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(10.0, 6.0), obstacles: vec![] };
    /// let finder: RangeFinder<1> = RangeFinder { map: room, beam_angles: [0.0], max_range: 20.0, hit_deviation: 0.1, hit_weight: 1.0 };
    /// let pose = Pose { position: Vector2::new(4.0, 3.0), heading: So2::identity() };
    /// assert!((finder.expected_ranges(&pose).x - 6.0).abs() < 1e-12);
    /// ```
    pub fn expected_ranges(&self, state: &Pose) -> SVector<f64, BEAMS> {
        let mut ranges = SVector::<f64, BEAMS>::zeros();
        if self.map.is_free(&state.position) {
            let heading = state.heading.radians();
            let (east, north) = (state.position.x, state.position.y);
            for (range, angle) in ranges.iter_mut().zip(self.beam_angles) {
                *range = self.map.cast_from_free(east, north, heading + angle, self.max_range);
            }
        }
        ranges
    }

    /// Draws a scan from a true pose.
    ///
    /// Each beam is a hit or, with probability $1 - w_{\mathrm{hit}}$, uniform clutter.
    ///
    /// ```math
    /// z_i = \begin{cases} \hat r_i(x) + \sigma_{\mathrm{hit}} \xi_i, & \xi_i \sim \mathcal{N}(0, 1),
    ///   \text{ with probability } w_{\mathrm{hit}} \\
    ///   \mathcal{U}(0, r_{\max}) & \text{otherwise} \end{cases}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - The true pose $x$.
    /// * `rng` - The random number generator.
    ///
    /// # Returns
    ///
    /// The scan $z$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::so2::So2;
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::{Map, Pose, RangeFinder};
    /// use rand::SeedableRng;
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(10.0, 6.0), obstacles: vec![] };
    /// let finder: RangeFinder<8> =
    ///     RangeFinder { map: room, beam_angles: RangeFinder::<8>::evenly_spaced(), max_range: 8.0, hit_deviation: 0.1, hit_weight: 1.0 };
    /// let pose = Pose { position: Vector2::new(4.0, 3.0), heading: So2::identity() };
    /// let scan = finder.scan(&pose, &mut rand::rngs::StdRng::seed_from_u64(3));
    /// assert!((scan - finder.expected_ranges(&pose)).amax() < 0.6);
    /// ```
    pub fn scan<R: Rng + ?Sized>(&self, state: &Pose, rng: &mut R) -> SVector<f64, BEAMS> {
        self.expected_ranges(state).map(|expected| {
            let draw: f64 = StandardUniform.sample(rng);
            if draw < self.hit_weight {
                let noise: f64 = StandardNormal.sample(rng);
                self.hit_deviation.mul_add(noise, expected)
            } else {
                let clutter: f64 = StandardUniform.sample(rng);
                self.max_range * clutter
            }
        })
    }
}

impl<const BEAMS: usize> MeasurementModel<Pose> for RangeFinder<BEAMS> {
    type Z = SVector<f64, BEAMS>;
}

impl<const BEAMS: usize> Likelihood<Pose> for RangeFinder<BEAMS> {
    type Scalar = f64;

    /// $\log p(z \mid x) = \sum_i \log\left[ w_{\mathrm{hit}} \mathcal{N}(z_i; \hat r_i, \sigma^2) +
    /// (1 - w_{\mathrm{hit}}) / r_{\max} \right]$, each term by log-sum-exp.
    fn log_likelihood(&self, state: &Pose, ranges: &SVector<f64, BEAMS>) -> Result<f64, FilterError> {
        let log_hit_scale = self.hit_weight.ln() - (self.hit_deviation * (2.0 * PI).sqrt()).ln();
        let log_clutter = (1.0 - self.hit_weight).ln() - self.max_range.ln();
        let expected = self.expected_ranges(state);
        let total = ranges
            .iter()
            .zip(expected.iter())
            .fold(0.0, |total, (reading, expected)| {
                let standardized = (reading - expected) / self.hit_deviation;
                let log_hit = (-0.5f64).mul_add(standardized.powi(2), log_hit_scale);
                total + log_sum_exp(log_hit, log_clutter)
            });
        if total.is_nan() {
            Err(FilterError::NonFinite)
        } else {
            Ok(total)
        }
    }
}
// --8<-- [end:range_finder]

/// $\log(e^a + e^b)$, without overflow, and $-\infty$ when both are.
fn log_sum_exp(first: f64, second: f64) -> f64 {
    let top = first.max(second);
    if top.is_infinite() && top < 0.0 {
        return f64::NEG_INFINITY;
    }
    top + ((first - top).exp() + (second - top).exp()).ln()
}

/// The weighted covariance of samples about a mean, in the tangent space at the mean.
///
/// ```math
/// P = \sum_i w^i \left(x^i \boxminus \hat x\right) \left(x^i \boxminus \hat x\right)^\top
/// ```
///
/// The particle examples use it for the NEES of a particle belief.
///
/// # Arguments
///
/// * `mean` - The mean $\hat x$, whose tangent space $P$ lives in.
/// * `samples` - The samples $x^i$ with their normalized weights $w^i$.
///
/// # Returns
///
/// $P$, $n \times n$.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::weighted_covariance;
///
/// let samples = [(Vector2::new(1.0, 0.0), 0.5), (Vector2::new(-1.0, 0.0), 0.5)];
/// let covariance = weighted_covariance(&Vector2::zeros(), samples);
/// assert!((covariance.m11 - 1.0).abs() < 1e-12 && covariance.m22.abs() < 1e-12);
/// ```
pub fn weighted_covariance<X, P, I>(mean: &X, samples: I) -> StateMatrix<X>
where
    X: Manifold<Scalar = f64>,
    P: Borrow<X>,
    I: IntoIterator<Item = (P, f64)>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let (rows, _) = mean.boxminus(mean).shape_generic();
    let mut covariance = OMatrix::zeros_generic(rows, rows);
    for (sample, weight) in samples {
        let deviation = sample.borrow().boxminus(mean);
        covariance.ger(weight, &deviation, &deviation, 1.0);
    }
    covariance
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
