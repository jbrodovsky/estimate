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
//! | [`Grid`] | cells over the room and heading bins, for the histogram filter |
//! | [`GridMotion`] | the [`Unicycle`] on the grid, a [`TransitionDensity<usize>`](TransitionDensity) stencil that wraps in heading |
//! | [`GridRangeFinder`] | the [`RangeFinder`] at each cell's centre, a [`Likelihood<usize>`](Likelihood) |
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
use estimate::discrete::Neighbourhood;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, Likelihood, LinearizeMeasurement, LinearizeProcess, MeasurementModel,
    ProcessModel, StateMatrix, TransitionDensity,
};
use nalgebra::allocator::Allocator;
use nalgebra::{
    DefaultAllocator, Matrix1, Matrix1x3, Matrix2, Matrix2x3, Matrix3, Matrix3x2, OMatrix, SVector, U2, U3, Vector1,
    Vector2, Vector3,
};
use num_traits::ToPrimitive;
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

// The state's geometry, written once. Every filter moves a pose with ⊞ and compares two poses with
// ⊟, so no filter and no model below has to know that the heading wraps.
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
// --8<-- [start:odometry]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Odometry {
    /// The measured forward speed $\tilde v$, in m/s.
    pub speed: f64,
    /// The measured yaw rate $\tilde\omega$, in rad/s, anticlockwise positive.
    pub turn_rate: f64,
}
// --8<-- [end:odometry]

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
// --8<-- [start:unicycle_struct]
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
// --8<-- [end:unicycle_struct]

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
// Layer 1, what the model is: a process on a `Pose`, driven by one odometry reading per step.
// Every capability below inherits these two types.
impl ProcessModel<Pose> for Unicycle {
    type Input = Odometry;
}

// Layer 2, what it can compute for a Gaussian filter: the mean f(x, ũ) and the covariance Q.
// The EKF and the UKF call both in `predict`. The particle filter draws its samples from them
// too, through the library's blanket `SampleProcess` for every `GaussianProcess`.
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

// Layer 2, what the EKF also needs: the Jacobian F, in tangent coordinates. Only the EKF's
// `predict` calls it. Leaving the impl empty would compute F by central differences.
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
// --8<-- [start:gnss]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gnss {
    /// The noise $\sigma_g$ on each axis, in metres.
    pub deviation: f64,
}

// Layer 1, what the model is: a sensor on a `Pose` whose reading is a position in the plane.
impl MeasurementModel<Pose> for Gnss {
    type Z = Vector2<f64>;
}

// Layer 2, what it can compute for a Gaussian filter: the expected reading h(x) and its
// covariance R. The EKF and the UKF call both in `update`.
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

// Layer 2, what the EKF also needs: the Jacobian H. A fix reads the position and not the heading.
impl LinearizeMeasurement<Pose> for Gnss {
    /// $H = [I_2 \quad 0]$.
    fn observation_jacobian(&self, _state: &Pose) -> Result<Matrix2x3<f64>, FilterError> {
        Ok(Matrix2x3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    }
}
// --8<-- [end:gnss]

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
// --8<-- [start:compass]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compass {
    /// The noise $\sigma_c$, in radians.
    pub deviation: f64,
}

// Layer 1, what the model is: a sensor on a `Pose` whose reading is an angle. Declaring the
// reading as `So2`, not `f64`, is what makes the filter's innovation z ⊟ h(x) wrap.
impl MeasurementModel<Pose> for Compass {
    type Z = So2<f64>;
}

// Layer 2, what it can compute for a Gaussian filter: h(x) and R, called in `update`.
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

// Layer 2, what the EKF also needs: the Jacobian H. A compass reads the heading and nothing else.
impl LinearizeMeasurement<Pose> for Compass {
    /// $H = [0 \quad 0 \quad 1]$.
    fn observation_jacobian(&self, _state: &Pose) -> Result<Matrix1x3<f64>, FilterError> {
        Ok(Matrix1x3::new(0.0, 0.0, 1.0))
    }
}
// --8<-- [end:compass]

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
// --8<-- [start:range_bearing]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeBearing {
    /// The range $r$, in metres.
    pub range: f64,
    /// The bearing $\beta$, anticlockwise from the vehicle's heading.
    pub bearing: So2<f64>,
}

// A measurement type needs ⊞ and ⊟ as a state does: the filter takes the innovation as
// z ⊟ h(x), and the UKF averages predicted readings with them.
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
// --8<-- [end:range_bearing]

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

// Layer 1, what the model is: a sensor on a `Pose` whose reading is a range and a bearing.
impl MeasurementModel<Pose> for Landmark {
    type Z = RangeBearing;
}

// Layer 2, what it can compute for a Gaussian filter: h(x) and R. This is all the UKF calls.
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

// Layer 2, what the EKF also needs. The impl is empty, so `observation_jacobian` is the trait's
// default.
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
// --8<-- [end:range_finder]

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

// --8<-- [start:range_finder_likelihood]
// Layer 1, what the model is: a sensor on a `Pose` whose reading is one range per beam.
impl<const BEAMS: usize> MeasurementModel<Pose> for RangeFinder<BEAMS> {
    type Z = SVector<f64, BEAMS>;
}

// Layer 2, the only capability this model has: the number log p(z | x). The particle filter
// calls it once per particle in `update`. There is no `GaussianMeasurement` impl, because the
// clutter term leaves no R to return, so handing this model to an EKF or a UKF does not compile.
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
// --8<-- [end:range_finder_likelihood]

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

/// A count as a float, for grid arithmetic; exact below $2^{53}$.
fn count_to_f64(count: usize) -> f64 {
    count.to_f64().unwrap_or(f64::NAN)
}

// --8<-- [start:grid]
/// A grid over the pose for the histogram filter: square cells and heading bins.
///
/// The cells cover a [`Map`]'s room.
/// The room is cut into $C \times R$ square cells of side $\Delta_{xy}$, and the heading into
/// $N_\theta$ bins of width $\Delta_\theta = 2\pi / N_\theta$. Cell $j$ of the flattened grid has
/// column $c$, row $r$ and heading bin $h$, with the heading outermost, and stands for the pose at
/// its centre:
///
/// ```math
/// j = (h R + r)\, C + c, \qquad
/// x_j = \left(l + \Delta_{xy} \begin{bmatrix} c + \tfrac{1}{2} \\ r + \tfrac{1}{2} \end{bmatrix},\
///   h \Delta_\theta \right)
/// ```
///
/// A cell is free when its centre is in the map's free space; the others are impossible states.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::{Grid, Map};
///
/// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(4.0, 2.0), obstacles: vec![] };
/// let grid = Grid::new(&room, 0.5, 8)?;
/// // 8 columns, 4 rows and 8 heading bins.
/// assert_eq!(grid.cell_count(), 8 * 4 * 8);
/// let centre = grid.centre(0).ok_or(FilterError::Degenerate)?;
/// assert_eq!(centre.position, Vector2::new(0.25, 0.25));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    /// The room's lower-left corner $l$, in metres.
    lower: Vector2<f64>,
    /// The side $\Delta_{xy}$ of a cell, in metres.
    cell_size: f64,
    /// The number of columns $C$.
    columns: usize,
    /// The number of rows $R$.
    rows: usize,
    /// The number of heading bins $N_\theta$.
    headings: usize,
    /// $C R N_\theta$.
    cell_count: usize,
    /// Whether each $(x, y)$ cell's centre is free, row by row.
    free: Vec<bool>,
}
// --8<-- [end:grid]

impl Grid {
    /// A grid over a map's room.
    ///
    /// # Arguments
    ///
    /// * `map` - The map; its room is covered by whole cells.
    /// * `cell_size` - The side $\Delta_{xy}$ of a cell, in metres; it should divide the room.
    /// * `headings` - The number of heading bins $N_\theta$, at least 3.
    ///
    /// # Returns
    ///
    /// The grid, with the free cells marked.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] for a cell size that is not positive and finite, and
    /// [`FilterError::Degenerate`] for fewer than 3 heading bins or a grid too large to index.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// assert_eq!((grid.columns(), grid.rows(), grid.headings()), (40, 24, 36));
    /// assert!(Grid::new(&Map::localization_room(), 0.0, 36).is_err());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(map: &Map, cell_size: f64, headings: usize) -> Result<Self, FilterError> {
        if !(cell_size.is_finite() && cell_size > 0.0) {
            return Err(FilterError::NonFinite);
        }
        if headings < 3 {
            return Err(FilterError::Degenerate);
        }
        let extent = (map.upper - map.lower) / cell_size;
        let columns = extent.x.round().to_usize().ok_or(FilterError::Degenerate)?;
        let rows = extent.y.round().to_usize().ok_or(FilterError::Degenerate)?;
        let positions = columns.checked_mul(rows).ok_or(FilterError::Degenerate)?;
        let cell_count = positions.checked_mul(headings).ok_or(FilterError::Degenerate)?;
        if cell_count == 0 {
            return Err(FilterError::Degenerate);
        }
        let mut free = Vec::with_capacity(positions);
        for row in 0..rows {
            for column in 0..columns {
                let offset = Vector2::new(count_to_f64(column) + 0.5, count_to_f64(row) + 0.5) * cell_size;
                free.push(map.is_free(&(map.lower + offset)));
            }
        }
        Ok(Self {
            lower: map.lower,
            cell_size,
            columns,
            rows,
            headings,
            cell_count,
            free,
        })
    }

    /// The number of cells $C R N_\theta$.
    ///
    /// # Returns
    ///
    /// The length of the histogram filter's belief.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// assert_eq!(Grid::new(&Map::localization_room(), 0.5, 36)?.cell_count(), 40 * 24 * 36);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn cell_count(&self) -> usize {
        self.cell_count
    }

    /// The number of columns $C$, along $x$.
    ///
    /// # Returns
    ///
    /// $C$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// assert_eq!(Grid::new(&Map::localization_room(), 0.25, 36)?.columns(), 80);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The number of rows $R$, along $y$.
    ///
    /// # Returns
    ///
    /// $R$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// assert_eq!(Grid::new(&Map::localization_room(), 0.25, 36)?.rows(), 48);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The number of heading bins $N_\theta$.
    ///
    /// # Returns
    ///
    /// $N_\theta$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// assert_eq!(Grid::new(&Map::localization_room(), 0.5, 36)?.headings(), 36);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn headings(&self) -> usize {
        self.headings
    }

    /// The width of a heading bin, $\Delta_\theta = 2\pi / N_\theta$.
    fn heading_step(&self) -> f64 {
        2.0 * PI / count_to_f64(self.headings)
    }

    /// The variance of a pose spread uniformly over one cell,
    /// $S = \operatorname{diag}(\Delta_{xy}^2, \Delta_{xy}^2, \Delta_\theta^2) / 12$.
    fn cell_variance(&self) -> Matrix3<f64> {
        Matrix3::from_diagonal(&Vector3::new(
            self.cell_size.powi(2),
            self.cell_size.powi(2),
            self.heading_step().powi(2),
        )) / 12.0
    }

    /// The cell at a column, row and heading bin, if they are inside the grid.
    fn index(&self, column: usize, row: usize, heading: usize) -> Option<usize> {
        if column >= self.columns || row >= self.rows || heading >= self.headings {
            return None;
        }
        heading
            .checked_mul(self.rows)?
            .checked_add(row)?
            .checked_mul(self.columns)?
            .checked_add(column)
    }

    /// The column $c$, row $r$ and heading bin $h$ of a cell.
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell $j = (h R + r) C + c$.
    ///
    /// # Returns
    ///
    /// $(c, r, h)$, or `None` for a cell outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// // One full heading layer of 40 × 24 cells, then 41 more: row 1, column 1, heading 1.
    /// assert_eq!(grid.coordinates(40 * 24 + 41), Some((1, 1, 1)));
    /// assert_eq!(grid.coordinates(grid.cell_count()), None);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn coordinates(&self, cell: usize) -> Option<(usize, usize, usize)> {
        if cell >= self.cell_count {
            return None;
        }
        let column = cell.checked_rem(self.columns)?;
        let layer_row = cell.checked_div(self.columns)?;
        let row = layer_row.checked_rem(self.rows)?;
        let heading = layer_row.checked_div(self.rows)?;
        Some((column, row, heading))
    }

    /// The $(x, y)$ cell of a cell, $r C + c$, whatever its heading.
    ///
    /// For the marginal over position, with
    /// [`HistogramFilter::marginal`](estimate::discrete::HistogramFilter::marginal).
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell $j$.
    ///
    /// # Returns
    ///
    /// $r C + c$, below $C R$, or `None` for a cell outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// assert_eq!(grid.position_cell(40 * 24 + 41), Some(41));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn position_cell(&self, cell: usize) -> Option<usize> {
        let (column, row, _) = self.coordinates(cell)?;
        row.checked_mul(self.columns)?.checked_add(column)
    }

    /// Whether a cell's centre is in free space.
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell $j$.
    ///
    /// # Returns
    ///
    /// `true` if the vehicle could be in the cell; `false` inside an obstacle or outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// // Column 20, row 12: (10.25, 6.25), inside the central pillar.
    /// assert!(grid.is_free(0) && !grid.is_free(12 * 40 + 20));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn is_free(&self, cell: usize) -> bool {
        self.position_cell(cell)
            .and_then(|position| self.free.get(position))
            .copied()
            .unwrap_or(false)
    }

    /// The pose at a cell's centre.
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell $j$.
    ///
    /// # Returns
    ///
    /// $x_j$, or `None` for a cell outside the grid.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// let centre = grid.centre(40 * 24 + 41).ok_or(FilterError::Degenerate)?;
    /// assert_eq!(centre.position, Vector2::new(0.75, 0.75));
    /// assert!((centre.heading.degrees() - 10.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn centre(&self, cell: usize) -> Option<Pose> {
        let (column, row, heading) = self.coordinates(cell)?;
        let offset = Vector2::new(count_to_f64(column) + 0.5, count_to_f64(row) + 0.5) * self.cell_size;
        Some(Pose {
            position: self.lower + offset,
            heading: So2::from_radians(count_to_f64(heading) * self.heading_step()),
        })
    }

    /// The cell a pose falls in.
    ///
    /// # Arguments
    ///
    /// * `pose` - The pose $x$.
    ///
    /// # Returns
    ///
    /// The cell whose square holds $p$ and whose heading bin is nearest $\theta$, or `None` for a
    /// position outside the room.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::manifold::so2::So2;
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::{Grid, Map, Pose};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// // Heading -1° rounds to bin 0, not bin 35.
    /// let pose = Pose { position: Vector2::new(0.7, 0.7), heading: So2::from_degrees(-1.0) };
    /// assert_eq!(grid.cell_of(&pose), Some(41));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn cell_of(&self, pose: &Pose) -> Option<usize> {
        let offset = (pose.position - self.lower) / self.cell_size;
        let column = offset.x.floor().to_usize()?;
        let row = offset.y.floor().to_usize()?;
        let bin = (pose.heading.radians() / self.heading_step()).round();
        let heading = bin.rem_euclid(count_to_f64(self.headings)).to_usize()?;
        // A heading a hair under 2π rounds up to N_θ, which is bin 0.
        self.index(column, row, heading.checked_rem(self.headings)?)
    }

    /// The uniform prior over the free cells, as log-probabilities up to a constant.
    ///
    /// # Returns
    ///
    /// $0$ for every free cell and $-\infty$ for every other, to pass to
    /// [`HistogramFilter::new`](estimate::discrete::HistogramFilter::new).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// let prior = grid.uniform_prior();
    /// assert_eq!(prior.len(), grid.cell_count());
    /// assert!(prior.iter().any(|log_probability| log_probability.is_infinite()));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn uniform_prior(&self) -> Vec<f64> {
        (0..self.cell_count)
            .map(|cell| if self.is_free(cell) { 0.0 } else { f64::NEG_INFINITY })
            .collect()
    }

    /// The mean and covariance of a belief over the grid, in the tangent space at the mean.
    ///
    /// Each cell stands for a pose spread uniformly over the cell, so the covariance is that of
    /// the centres, plus the variance $S$ of one cell. The mean is taken in the tangent space at
    /// the most probable cell $x_m$, so the heading averages the short way round:
    ///
    /// ```math
    /// \hat x = x_m \boxplus \sum_j P(j) \left(x_j \boxminus x_m\right), \qquad
    /// P = \sum_j P(j) \left(x_j \boxminus \hat x\right) \left(x_j \boxminus \hat x\right)^\top + S,
    /// \qquad S = \tfrac{1}{12} \operatorname{diag}\left(\Delta_{xy}^2, \Delta_{xy}^2, \Delta_\theta^2\right)
    /// ```
    ///
    /// Only meaningful for a unimodal belief: the mean of two modes lies between them.
    ///
    /// # Arguments
    ///
    /// * `log_probabilities` - $\log P(j)$ for every cell, normalized: the histogram filter's
    ///   belief.
    ///
    /// # Returns
    ///
    /// $(\hat x, P)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if there is not one log-probability per cell.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::nalgebra::Vector2;
    /// use estimate_examples::navigation::{Grid, Map};
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(2.0, 1.0), obstacles: vec![] };
    /// let grid = Grid::new(&room, 0.5, 4)?;
    /// // Half the mass on each of the first two cells, side by side.
    /// let mut belief = vec![f64::NEG_INFINITY; grid.cell_count()];
    /// belief[0] = 0.5_f64.ln();
    /// belief[1] = 0.5_f64.ln();
    /// let (mean, covariance) = grid.mean_and_covariance(&belief)?;
    /// assert!((mean.position - Vector2::new(0.5, 0.25)).norm() < 1e-12);
    /// // 0.25² from the two centres, plus 0.5² / 12 for the cells' own width.
    /// assert!((covariance.m11 - (0.0625 + 0.25 / 12.0)).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn mean_and_covariance(&self, log_probabilities: &[f64]) -> Result<(Pose, Matrix3<f64>), FilterError> {
        // Cells with less than this probability are left out: they move nothing.
        const NEGLIGIBLE: f64 = 1e-15;
        if log_probabilities.len() != self.cell_count {
            return Err(FilterError::DimensionMismatch {
                expected: self.cell_count,
                found: log_probabilities.len(),
            });
        }
        let weighted: Vec<(Pose, f64)> = log_probabilities
            .iter()
            .enumerate()
            .filter_map(|(cell, log_probability)| {
                let probability = log_probability.exp();
                (probability > NEGLIGIBLE)
                    .then(|| self.centre(cell).map(|centre| (centre, probability)))
                    .flatten()
            })
            .collect();
        let most_probable = weighted
            .iter()
            .max_by(|first, second| first.1.total_cmp(&second.1))
            .map(|(centre, _)| *centre)
            .ok_or(FilterError::Degenerate)?;
        let step = weighted.iter().fold(Vector3::zeros(), |sum, (centre, probability)| {
            sum + centre.boxminus(&most_probable) * *probability
        });
        let mean = most_probable.boxplus(&step);
        let covariance = weighted_covariance(&mean, weighted.iter().map(|(centre, weight)| (centre, *weight)));
        Ok((mean, covariance + self.cell_variance()))
    }
}

/// Sources within this Mahalanobis distance of the stencil's mean are kept: $d^2 \le 9$, three
/// standard deviations, which leaves out 3% of a 3-D Gaussian's mass. Normalizing over the
/// stencil gives it back; $d^2 \le 16$ costs twice as much and moved the example's errors by
/// under 1%.
const STENCIL_MAHALANOBIS_SQUARED: f64 = 9.0;

/// One source of a target cell's stencil: where it sits relative to the target, and its heading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Source {
    /// The source's column minus the target's.
    column: isize,
    /// The source's row minus the target's.
    row: isize,
    /// The source's heading bin.
    heading: usize,
}

/// The transitions from one source heading bin, $\log T$ tabulated over a box of whole-cell
/// moves that holds the bin's stencil.
#[derive(Clone, Debug, PartialEq)]
struct Kernel {
    /// The box's smallest move: columns, rows and heading bins.
    lowest: [isize; 3],
    /// The box's size along each axis.
    extent: [usize; 3],
    /// $\log T$ for every move in the box, columns fastest, then rows, then turns; $-\infty$
    /// outside the stencil.
    log_transitions: Vec<f64>,
}

impl Kernel {
    /// Tabulates a Gaussian over the moves, normalized over those within the stencil.
    ///
    /// The box holds every whole-cell move $\delta$ within $d^2 \le$
    /// `STENCIL_MAHALANOBIS_SQUARED` of the mean, where $d^2 = (\delta - \mu_h)^\top \Sigma_h^{-1}
    /// (\delta - \mu_h)$; it fails with [`FilterError::Degenerate`] if its turns reach `half_ring`
    /// bins either way.
    fn tabulate(
        mean: &Vector3<f64>,
        covariance: &Matrix3<f64>,
        scale: &Vector3<f64>,
        half_ring: isize,
    ) -> Result<Self, FilterError> {
        let information = covariance.try_inverse().ok_or(FilterError::NotPositiveDefinite)?;
        // Every move within the stencil's ellipsoid lies within this box of whole cells.
        let reach = covariance
            .diagonal()
            .map(|variance| (STENCIL_MAHALANOBIS_SQUARED * variance).sqrt());
        let lowest = (mean - reach).component_div(scale).map(f64::floor);
        let highest = (mean + reach).component_div(scale).map(f64::ceil);
        let mut kernel = Self {
            lowest: [0; 3],
            extent: [0; 3],
            log_transitions: Vec::new(),
        };
        for (axis, (low, extent)) in kernel.lowest.iter_mut().zip(&mut kernel.extent).enumerate() {
            let bound = |value: Option<&f64>| value.and_then(ToPrimitive::to_isize).ok_or(FilterError::NonFinite);
            let (first, last) = (bound(lowest.get(axis))?, bound(highest.get(axis))?);
            *low = first;
            *extent = last
                .checked_sub(first)
                .and_then(|span| usize::try_from(span).ok())
                .and_then(|span| span.checked_add(1))
                .ok_or(FilterError::Degenerate)?;
            if axis == 2 && (first.saturating_neg() >= half_ring || last >= half_ring) {
                return Err(FilterError::Degenerate);
            }
        }
        let distances: Vec<f64> = kernel
            .moves()
            .map(|offset| {
                let error = Vector3::from(offset.map(signed_to_f64)).component_mul(scale) - mean;
                (error.transpose() * information * error).x
            })
            .collect();
        let within = |distance: &&f64| **distance <= STENCIL_MAHALANOBIS_SQUARED;
        // log Z_h, over the stencil.
        let log_normalizer = distances
            .iter()
            .filter(within)
            .map(|distance| (-0.5 * distance).exp())
            .sum::<f64>()
            .ln();
        kernel.log_transitions = distances
            .iter()
            .map(|distance| {
                if within(&distance) {
                    (-0.5f64).mul_add(*distance, -log_normalizer)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        Ok(kernel)
    }

    /// Every move in the box, in the table's order.
    fn moves(&self) -> impl Iterator<Item = [isize; 3]> + '_ {
        let [width, height, depth] = self.extent;
        let [first_column, first_row, first_turn] = self.lowest;
        let offset =
            |first: isize, place: usize| isize::try_from(place).ok().and_then(|place| first.checked_add(place));
        (0..depth).flat_map(move |turn| {
            (0..height).flat_map(move |row| {
                (0..width).filter_map(move |column| {
                    Some([
                        offset(first_column, column)?,
                        offset(first_row, row)?,
                        offset(first_turn, turn)?,
                    ])
                })
            })
        })
    }

    /// $\log T$ for a move of `offset` columns, rows and heading bins; $-\infty$ outside the box.
    fn log_transition(&self, offset: [isize; 3]) -> f64 {
        self.position(offset)
            .and_then(|position| self.log_transitions.get(position))
            .copied()
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Where a move sits in the table, if it is in the box.
    fn position(&self, offset: [isize; 3]) -> Option<usize> {
        let mut along = [0_usize; 3];
        for (((place, offset), lowest), extent) in along.iter_mut().zip(offset).zip(self.lowest).zip(self.extent) {
            *place = usize::try_from(offset.checked_sub(lowest)?)
                .ok()
                .filter(|place| *place < extent)?;
        }
        let [column, row, turn] = along;
        let [width, height, _] = self.extent;
        turn.checked_mul(height)?
            .checked_add(row)?
            .checked_mul(width)?
            .checked_add(column)
    }
}

// --8<-- [start:grid_motion]
/// The [`Unicycle`] on a [`Grid`] for one odometry reading.
///
/// It is a [`TransitionDensity<usize>`](TransitionDensity) whose stencil wraps in heading.
/// A move from cell $i$ to cell $j$ is the tangent step between their centres,
/// $\delta = x_j \boxminus x_i$: a whole number of cells in $x$ and $y$, and of bins in $\theta$.
/// Its probability is a Gaussian about the unicycle's mean move from the source's heading bin
/// $h$, normalized over the stencil:
///
/// ```math
/// T(j \mid i, \tilde u) = \frac{1}{Z_h} \exp\left(-\tfrac{1}{2}
///   (\delta - \mu_h)^\top \Sigma_h^{-1} (\delta - \mu_h)\right), \qquad
/// \mu_h = f(x_h, \tilde u) \boxminus x_h, \qquad
/// \Sigma_h = F_h S F_h^\top + Q_h + S
/// ```
///
/// where $x_h$ is a pose with heading $h \Delta_\theta$, and $F_h$ and $Q_h$ are the unicycle's
/// Jacobian and process noise there. $S$ is the variance of a pose spread over one cell
/// ([`Grid::mean_and_covariance`]): a cell stands for anywhere in its square and bin, so the
/// source's spread, carried through $F_h$, and the target's both widen the unicycle's Gaussian.
/// $Z_h$ sums the weights of every move within $d^2 \le 9$ of $\mu_h$, so each source passes on
/// all its probability. A target inside an obstacle has no sources, and probability that would
/// move into one is lost and taken back by the filter's normalization.
///
/// The mean move, the covariance and the stencil depend on the heading bin and the reading
/// only, not on $(x, y)$, so building the model tabulates $\log T$ over $N_\theta$ small
/// stencils, which the prediction then looks up; build one per reading. Heading bins are a ring: the source of a target in bin 0 turning left by one bin is
/// in bin $N_\theta - 1$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::discrete::HistogramFilter;
/// use estimate::filter::Predict;
/// use estimate::manifold::so2::So2;
/// use estimate::nalgebra::{Matrix3, Vector2};
/// use estimate_examples::navigation::{Grid, GridMotion, Map, Odometry, Pose, Unicycle};
///
/// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(6.0, 6.0), obstacles: vec![] };
/// let grid = Grid::new(&room, 0.5, 36)?;
/// let unicycle = Unicycle { time_step: 1.0, speed_deviation: 0.01, turn_rate_deviation: 0.01, slip: Matrix3::zeros() };
/// // Start in the cell at (1.25, 3.25), heading east.
/// let start = Pose { position: Vector2::new(1.25, 3.25), heading: So2::identity() };
/// let mut belief = vec![f64::NEG_INFINITY; grid.cell_count()];
/// belief[grid.cell_of(&start).ok_or(FilterError::Degenerate)?] = 0.0;
/// let mut filter = HistogramFilter::new(belief)?;
/// // Drive 2 m east.
/// filter.predict(&GridMotion::new(&grid, &unicycle, &Odometry { speed: 2.0, turn_rate: 0.0 })?, &())?;
/// let moved = Pose { position: Vector2::new(3.25, 3.25), heading: So2::identity() };
/// assert!(filter.probability(grid.cell_of(&moved).ok_or(FilterError::Degenerate)?)? > 0.5);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GridMotion<'grid> {
    /// The grid.
    grid: &'grid Grid,
    /// One kernel per source heading bin.
    kernels: Vec<Kernel>,
    /// For each target heading bin, the sources that can reach a cell in it.
    stencils: Vec<Vec<Source>>,
}
// --8<-- [end:grid_motion]

impl<'grid> GridMotion<'grid> {
    /// The unicycle's transition on the grid for one odometry reading.
    ///
    /// # Arguments
    ///
    /// * `grid` - The grid.
    /// * `unicycle` - The process model; its $f$, $F$ and $Q$ give each heading bin's Gaussian.
    /// * `reading` - The odometry reading $\tilde u$.
    ///
    /// # Returns
    ///
    /// The model, with the stencil of every heading bin built.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if a covariance $\Sigma_h$ cannot be inverted,
    /// [`FilterError::NonFinite`] for a NaN in the model or the reading, and
    /// [`FilterError::Degenerate`] if the stencil spans half the heading ring or more, where a
    /// turn left and a turn right would be the same move.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::discrete::Neighbourhood;
    /// use estimate::manifold::so2::So2;
    /// use estimate::nalgebra::{Matrix3, Vector2};
    /// use estimate_examples::navigation::{Grid, GridMotion, Map, Odometry, Pose, Unicycle};
    ///
    /// let grid = Grid::new(&Map::localization_room(), 0.5, 36)?;
    /// let unicycle = Unicycle { time_step: 0.4, speed_deviation: 0.05, turn_rate_deviation: 0.02, slip: Matrix3::zeros() };
    /// let motion = GridMotion::new(&grid, &unicycle, &Odometry { speed: 2.0, turn_rate: 0.5 })?;
    /// // A free cell has a few dozen sources, out of 34 560 cells.
    /// let open_floor = Pose { position: Vector2::new(6.0, 6.0), heading: So2::identity() };
    /// let cell = grid.cell_of(&open_floor).ok_or(FilterError::Degenerate)?;
    /// let sources = motion.sources(cell, grid.cell_count(), &()).count();
    /// assert!(sources > 0 && sources < 100);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(grid: &'grid Grid, unicycle: &Unicycle, reading: &Odometry) -> Result<Self, FilterError> {
        let steps = (grid.cell_size, grid.heading_step());
        let scale = Vector3::new(steps.0, steps.0, steps.1);
        let cell = grid.cell_variance();
        let mut kernels = Vec::with_capacity(grid.headings);
        let mut stencils = vec![Vec::new(); grid.headings];
        let half_ring = grid
            .headings
            .checked_div(2)
            .and_then(|half| isize::try_from(half).ok())
            .ok_or(FilterError::Degenerate)?;
        // --8<-- [start:grid_motion_kernels]
        for heading in 0..grid.headings {
            let centre = Pose {
                position: Vector2::zeros(),
                heading: So2::from_radians(count_to_f64(heading) * steps.1),
            };
            // μ_h = f(x_h, ũ) ⊟ x_h and Σ_h = F S Fᵀ + Q + S.
            let mean = unicycle.transition(&centre, reading).boxminus(&centre);
            let jacobian = unicycle.transition_jacobian(&centre, reading)?;
            let covariance = jacobian * cell * jacobian.transpose() + unicycle.process_noise(&centre, reading) + cell;
            if !(mean.iter().all(|value| value.is_finite()) && covariance.iter().all(|value| value.is_finite())) {
                return Err(FilterError::NonFinite);
            }
            let kernel = Kernel::tabulate(&mean, &covariance, &scale, half_ring)?;
            for (offset, log_transition) in kernel.moves().zip(&kernel.log_transitions) {
                let [column, row, turn] = offset;
                if log_transition.is_finite() {
                    let target_heading = wrap_bin(heading, turn, grid.headings).ok_or(FilterError::Degenerate)?;
                    stencils
                        .get_mut(target_heading)
                        .ok_or(FilterError::Degenerate)?
                        .push(Source {
                            column: column.checked_neg().ok_or(FilterError::Degenerate)?,
                            row: row.checked_neg().ok_or(FilterError::Degenerate)?,
                            heading,
                        });
                }
            }
            kernels.push(kernel);
        }
        // --8<-- [end:grid_motion_kernels]
        Ok(Self {
            grid,
            kernels,
            stencils,
        })
    }
}

// --8<-- [start:grid_motion_density]
// Layer 1, what the model is: a process on a cell index. The odometry reading was used to build
// the stencils, so nothing is left to pass in as the input.
impl ProcessModel<usize> for GridMotion<'_> {
    type Input = ();
}

// Layer 2, what the histogram filter asks of a process: the number log T(j | i), for a pair of
// cells. `predict` sums it over the sources of every cell.
impl TransitionDensity<usize> for GridMotion<'_> {
    type Scalar = f64;

    /// $\log T(j \mid i) = -\frac{1}{2} d^2 - \log Z_h$ inside the stencil, $-\infty$ outside it.
    fn log_transition(&self, next: &usize, cell: &usize, _input: &()) -> Result<f64, FilterError> {
        if !self.grid.is_free(*next) {
            return Ok(f64::NEG_INFINITY);
        }
        let mismatch = || FilterError::DimensionMismatch {
            expected: self.grid.cell_count,
            found: (*next).max(*cell),
        };
        let (target_column, target_row, target_heading) = self.grid.coordinates(*next).ok_or_else(mismatch)?;
        let (source_column, source_row, source_heading) = self.grid.coordinates(*cell).ok_or_else(mismatch)?;
        let offset = signed_difference(target_column, source_column)
            .zip(signed_difference(target_row, source_row))
            .zip(signed_bin_difference(
                target_heading,
                source_heading,
                self.grid.headings,
            ))
            .map(|((column, row), turn)| [column, row, turn])
            .ok_or(FilterError::Degenerate)?;
        let kernel = self.kernels.get(source_heading).ok_or(FilterError::Degenerate)?;
        Ok(kernel.log_transition(offset))
    }
}

// Not a model capability but a hint to the histogram filter: which sources can reach a cell at
// all. With it `predict` visits a few dozen pairs per cell, not every pair.
impl Neighbourhood for GridMotion<'_> {
    /// The cells whose stencil reaches `cell`; none for a cell inside an obstacle.
    fn sources(&self, cell: usize, _cell_count: usize, _input: &()) -> impl Iterator<Item = usize> {
        let target = self.grid.coordinates(cell).filter(|_| self.grid.is_free(cell));
        let stencil = target
            .and_then(|(_, _, heading)| self.stencils.get(heading))
            .map_or_else(Default::default, Vec::as_slice);
        stencil.iter().filter_map(move |source| {
            let (column, row, _) = target?;
            let column = column.checked_add_signed(source.column)?;
            let row = row.checked_add_signed(source.row)?;
            self.grid.index(column, row, source.heading)
        })
    }
}
// --8<-- [end:grid_motion_density]

/// $a - b$ for two counts, as a signed number.
fn signed_difference(first: usize, second: usize) -> Option<isize> {
    isize::try_from(first).ok()?.checked_sub(isize::try_from(second).ok()?)
}

/// A signed whole number as a float.
fn signed_to_f64(value: isize) -> f64 {
    value.to_f64().unwrap_or(f64::NAN)
}

/// Heading bin $h + k$ on a ring of `headings` bins.
fn wrap_bin(heading: usize, turn: isize, headings: usize) -> Option<usize> {
    let ring = isize::try_from(headings).ok()?;
    let moved = isize::try_from(heading)
        .ok()?
        .checked_add(turn)?
        .checked_rem_euclid(ring)?;
    usize::try_from(moved).ok()
}

/// The turn $k$ from bin $h_i$ to bin $h_j$ on a ring of `headings` bins, the short way round:
/// $k \equiv h_j - h_i$, in $(-N_\theta / 2, N_\theta / 2]$.
fn signed_bin_difference(target: usize, source: usize, headings: usize) -> Option<isize> {
    let ring = isize::try_from(headings).ok()?;
    let difference = isize::try_from(target)
        .ok()?
        .checked_sub(isize::try_from(source).ok()?)?
        .checked_rem_euclid(ring)?;
    if difference.checked_mul(2)? > ring {
        difference.checked_sub(ring)
    } else {
        Some(difference)
    }
}

// --8<-- [start:grid_range_finder]
/// A [`RangeFinder`] on a [`Grid`]: the beam model at each cell's centre.
///
/// It is a [`Likelihood<usize>`](Likelihood).
/// Ray casting is the expensive part of the beam model, and the map does not change, so every
/// free cell's expected ranges $\hat r(x_j)$ are cast once, here, and stored. An update then
/// evaluates only the beam model at every cell:
///
/// ```math
/// p(z \mid j) = p(z \mid x_j) = \prod_{i=1}^{B} \left[ w_{\mathrm{hit}}\,
///   \mathcal{N}\!\left(z_i;\ \hat r_i(x_j), \sigma_{\mathrm{hit}}^2\right)
///   + \frac{1 - w_{\mathrm{hit}}}{r_{\max}} \right]
/// ```
///
/// That is [`RangeFinder`]'s density, but evaluated as the product it is, with one logarithm per
/// cell: the update visits every cell, and taking each beam's logarithm by log-sum-exp, as the
/// particle filter's few hundred evaluations can afford to, tripled its cost. Each factor is at
/// least the clutter density $(1 - w_{\mathrm{hit}}) / r_{\max}$, so the product stays far from
/// underflow; it is moved into the logarithm whenever it gets small, and a factor that underflows
/// (only without clutter) is taken in logs. A cell inside an obstacle has likelihood zero.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::Likelihood;
/// use estimate::nalgebra::Vector2;
/// use estimate_examples::navigation::{Grid, GridRangeFinder, Map, RangeFinder};
///
/// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(6.0, 4.0), obstacles: vec![] };
/// let finder: RangeFinder<4> =
///     RangeFinder { map: room.clone(), beam_angles: RangeFinder::<4>::evenly_spaced(), max_range: 8.0, hit_deviation: 0.1, hit_weight: 0.9 };
/// let grid = Grid::new(&room, 0.5, 4)?;
/// let on_grid = GridRangeFinder::new(&finder, &grid);
/// // A scan taken at cell 9's centre is likelier there than at cell 0's.
/// let centre = grid.centre(9).ok_or(FilterError::Degenerate)?;
/// let scan = finder.expected_ranges(&centre);
/// assert!(on_grid.log_likelihood(&9, &scan)? > on_grid.log_likelihood(&0, &scan)?);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GridRangeFinder<const BEAMS: usize> {
    /// The hit noise $\sigma_{\mathrm{hit}}$.
    hit_deviation: f64,
    /// The hit term's scale $w_{\mathrm{hit}} / (\sigma_{\mathrm{hit}} \sqrt{2\pi})$.
    hit_scale: f64,
    /// The clutter density $(1 - w_{\mathrm{hit}}) / r_{\max}$.
    clutter: f64,
    /// $\hat r(x_j)$ for every cell; `None` inside an obstacle.
    expected: Vec<Option<SVector<f64, BEAMS>>>,
}
// --8<-- [end:grid_range_finder]

impl<const BEAMS: usize> GridRangeFinder<BEAMS> {
    /// Casts every free cell's expected ranges.
    ///
    /// # Arguments
    ///
    /// * `range_finder` - The range finder; its map should be the grid's.
    /// * `grid` - The grid.
    ///
    /// # Returns
    ///
    /// The model, with $B$ ranges stored per free cell.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::nalgebra::{SVector, Vector2};
    /// use estimate_examples::navigation::{Grid, GridRangeFinder, Map, RangeFinder};
    ///
    /// let room = Map { lower: Vector2::zeros(), upper: Vector2::new(6.0, 4.0), obstacles: vec![] };
    /// let finder: RangeFinder<4> =
    ///     RangeFinder { map: room.clone(), beam_angles: RangeFinder::<4>::evenly_spaced(), max_range: 8.0, hit_deviation: 0.1, hit_weight: 0.9 };
    /// let on_grid = GridRangeFinder::new(&finder, &Grid::new(&room, 0.5, 4)?);
    /// // 12 × 8 cells, 4 heading bins.
    /// assert_eq!(on_grid.table_bytes(), 12 * 8 * 4 * core::mem::size_of::<Option<SVector<f64, 4>>>());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(range_finder: &RangeFinder<BEAMS>, grid: &Grid) -> Self {
        let expected = (0..grid.cell_count())
            .map(|cell| {
                grid.centre(cell)
                    .filter(|_| grid.is_free(cell))
                    .map(|centre| range_finder.expected_ranges(&centre))
            })
            .collect();
        Self {
            hit_deviation: range_finder.hit_deviation,
            hit_scale: range_finder.hit_weight / (range_finder.hit_deviation * (2.0 * PI).sqrt()),
            clutter: (1.0 - range_finder.hit_weight) / range_finder.max_range,
            expected,
        }
    }

    /// The memory the stored ranges take.
    ///
    /// # Returns
    ///
    /// The size of the table of $\hat r(x_j)$, in bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::navigation::{Grid, GridRangeFinder, Map, RangeFinder};
    ///
    /// let room = Map::localization_room();
    /// let finder: RangeFinder<2> =
    ///     RangeFinder { map: room.clone(), beam_angles: [0.0, 3.0], max_range: 4.0, hit_deviation: 0.3, hit_weight: 0.9 };
    /// let on_grid = GridRangeFinder::new(&finder, &Grid::new(&room, 1.0, 4)?);
    /// assert!(on_grid.table_bytes() > 20 * 12 * 4 * 2 * 8);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn table_bytes(&self) -> usize {
        self.expected
            .len()
            .saturating_mul(core::mem::size_of::<Option<SVector<f64, BEAMS>>>())
    }
}

// --8<-- [start:grid_range_finder_likelihood]
// Layer 1, what the model is: a sensor on a cell index, with the range finder's reading.
impl<const BEAMS: usize> MeasurementModel<usize> for GridRangeFinder<BEAMS> {
    type Z = SVector<f64, BEAMS>;
}

// Layer 2, what the histogram filter asks of a sensor: the number log p(z | j), for one cell.
// `update` calls it at every cell.
impl<const BEAMS: usize> Likelihood<usize> for GridRangeFinder<BEAMS> {
    type Scalar = f64;

    /// $\log p(z \mid j)$ from the stored $\hat r(x_j)$; $-\infty$ inside an obstacle.
    fn log_likelihood(&self, cell: &usize, ranges: &SVector<f64, BEAMS>) -> Result<f64, FilterError> {
        /// Below this the running product is moved into the logarithm, long before it underflows.
        const SMALL: f64 = 1e-150;
        let expected = match self.expected.get(*cell) {
            Some(Some(expected)) => expected,
            Some(None) => return Ok(f64::NEG_INFINITY),
            None => {
                return Err(FilterError::DimensionMismatch {
                    expected: self.expected.len(),
                    found: *cell,
                });
            }
        };
        let (mut log_total, mut product) = (0.0, 1.0);
        for (reading, expected) in ranges.iter().zip(expected.iter()) {
            let squared = ((reading - expected) / self.hit_deviation).powi(2);
            // w N(z_i; r̂_i, σ²) + (1 − w) / r_max.
            let factor = self.hit_scale.mul_add((-0.5 * squared).exp(), self.clutter);
            if factor < f64::MIN_POSITIVE {
                log_total += (-0.5f64).mul_add(squared, self.hit_scale.ln());
            } else {
                product *= factor;
                if product < SMALL {
                    log_total += product.ln();
                    product = 1.0;
                }
            }
        }
        let total = log_total + product.ln();
        if total.is_nan() {
            Err(FilterError::NonFinite)
        } else {
            Ok(total)
        }
    }
}
// --8<-- [end:grid_range_finder_likelihood]

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::manifold::so2::So2;
    use estimate::manifold::{Manifold, axioms};
    use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel, TransitionDensity};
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

    /// An open 6 m × 6 m room on a 0.5 m, 36-bin grid, and a unicycle with little noise.
    fn open_grid() -> (super::Grid, Unicycle) {
        let room = super::Map {
            lower: Vector2::zeros(),
            upper: Vector2::new(6.0, 6.0),
            obstacles: vec![],
        };
        let unicycle = Unicycle {
            time_step: 1.0,
            speed_deviation: 0.01,
            turn_rate_deviation: 0.01,
            slip: Matrix3::zeros(),
        };
        (super::Grid::new(&room, 0.5, 36).unwrap(), unicycle)
    }

    /// The cell at a position and heading in degrees.
    fn cell_at(grid: &super::Grid, east: f64, north: f64, degrees: f64) -> usize {
        grid.cell_of(&Pose {
            position: Vector2::new(east, north),
            heading: So2::from_degrees(degrees),
        })
        .unwrap()
    }

    /// Turning on the spot moves probability from bin 35 (350°) to bin 0 and from bin 0 to bin 35:
    /// the heading bins are a ring.
    #[test]
    fn grid_motion_wraps_in_heading() {
        use estimate::discrete::HistogramFilter;
        use estimate::filter::Predict;

        let (grid, unicycle) = open_grid();
        for (start, turn, end) in [(350.0, 10.0, 0.0), (0.0, -10.0, 350.0), (180.0, 10.0, 190.0)] {
            let mut belief = vec![f64::NEG_INFINITY; grid.cell_count()];
            belief[cell_at(&grid, 3.25, 3.25, start)] = 0.0;
            let mut filter = HistogramFilter::new(belief).unwrap();
            let reading = Odometry {
                speed: 0.0,
                turn_rate: f64::to_radians(turn),
            };
            let motion = super::GridMotion::new(&grid, &unicycle, &reading).unwrap();
            filter.predict(&motion, &()).unwrap();
            let landed = filter.probability(cell_at(&grid, 3.25, 3.25, end)).unwrap();
            assert!(landed > 0.6, "{start}° turning {turn}°: {landed} in {end}°");
            let mut headings = vec![0.0; 36];
            filter
                .marginal(|cell| grid.coordinates(cell).unwrap().2, &mut headings)
                .unwrap();
            // The rest is in the bins either side of the target, not spread round the ring.
            let target = grid.coordinates(cell_at(&grid, 3.25, 3.25, end)).unwrap().2;
            let near: f64 = [35, 0, 1].iter().map(|offset| headings[(target + offset) % 36]).sum();
            assert!(near > 0.999, "{start}° turning {turn}°: {near}");
        }
    }

    /// Each source passes on all of its probability: its transitions sum to one over the targets.
    #[test]
    fn grid_motion_transitions_sum_to_one() {
        let (grid, unicycle) = open_grid();
        for reading in [
            Odometry {
                speed: 1.3,
                turn_rate: 0.3,
            },
            Odometry {
                speed: 0.7,
                turn_rate: -0.2,
            },
        ] {
            let motion = super::GridMotion::new(&grid, &unicycle, &reading).unwrap();
            for degrees in [0.0, 50.0, 180.0, 350.0] {
                let source = cell_at(&grid, 3.25, 3.25, degrees);
                let total: f64 = (0..grid.cell_count())
                    .map(|target| motion.log_transition(&target, &source, &()).unwrap().exp())
                    .sum();
                assert!((total - 1.0).abs() < 1e-12, "{degrees}°: {total}");
            }
        }
    }

    /// The stencil names exactly the sources with a non-zero transition.
    #[test]
    fn grid_motion_sources_match_its_density() {
        use estimate::discrete::Neighbourhood;

        let (grid, unicycle) = open_grid();
        let reading = Odometry {
            speed: 1.1,
            turn_rate: 0.25,
        };
        let motion = super::GridMotion::new(&grid, &unicycle, &reading).unwrap();
        for target in (0..grid.cell_count()).step_by(97) {
            let mut stencil: Vec<usize> = motion.sources(target, grid.cell_count(), &()).collect();
            stencil.sort_unstable();
            let reachable: Vec<usize> = (0..grid.cell_count())
                .filter(|source| motion.log_transition(&target, source, &()).unwrap().is_finite())
                .collect();
            assert_eq!(stencil, reachable, "target {target}");
        }
    }

    /// The grid's model matches the pose model it is built from at a cell's centre.
    #[test]
    fn grid_range_finder_matches_the_range_finder_at_cell_centres() {
        use estimate::model::Likelihood;

        let room = super::Map::localization_room();
        let finder: super::RangeFinder<8> = super::RangeFinder {
            map: room.clone(),
            beam_angles: super::RangeFinder::<8>::evenly_spaced(),
            max_range: 4.0,
            hit_deviation: 0.3,
            hit_weight: 0.9,
        };
        let grid = super::Grid::new(&room, 1.0, 12).unwrap();
        let on_grid = super::GridRangeFinder::new(&finder, &grid);
        let scan = finder.expected_ranges(&Pose {
            position: Vector2::new(6.3, 6.1),
            heading: So2::from_degrees(20.0),
        });
        for cell in 0..grid.cell_count() {
            let on_grid = on_grid.log_likelihood(&cell, &scan).unwrap();
            if grid.is_free(cell) {
                let direct = finder.log_likelihood(&grid.centre(cell).unwrap(), &scan).unwrap();
                assert!(
                    (on_grid - direct).abs() <= 1e-12 * direct.abs().max(1.0),
                    "{on_grid} != {direct}"
                );
            } else {
                assert_eq!(on_grid, f64::NEG_INFINITY);
            }
        }
    }

    #[test]
    fn grid_range_finder_matches_without_clutter_far_from_the_expected_ranges() {
        use estimate::model::Likelihood;

        let room = super::Map::localization_room();
        let finder: super::RangeFinder<4> = super::RangeFinder {
            map: room.clone(),
            beam_angles: super::RangeFinder::<4>::evenly_spaced(),
            max_range: 4.0,
            hit_deviation: 0.01,
            hit_weight: 1.0,
        };
        let grid = super::Grid::new(&room, 1.0, 4).unwrap();
        let on_grid = super::GridRangeFinder::new(&finder, &grid);
        let cell = grid.cell_of(&Pose {
            position: Vector2::new(6.5, 6.5),
            heading: So2::identity(),
        });
        let cell = cell.unwrap();
        // Every reading 2 m (200 σ) from its expected range: each Gaussian factor underflows.
        let scan = finder.expected_ranges(&grid.centre(cell).unwrap()).add_scalar(2.0);
        let direct = finder.log_likelihood(&grid.centre(cell).unwrap(), &scan).unwrap();
        let on_grid = on_grid.log_likelihood(&cell, &scan).unwrap();
        assert!(direct.is_finite() && direct < -1e4);
        assert!(
            (on_grid - direct).abs() <= 1e-12 * direct.abs(),
            "{on_grid} != {direct}"
        );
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
