//! Models: what the problem is.
//!
//! Models own $f$, $h$ and the noise; they never see a filter. Base traits carry only types
//! ([`ProcessModel<X>`](ProcessModel) with an `Input`, [`MeasurementModel<X>`](MeasurementModel)
//! with a measurement type `Z`); capabilities layer on top, and each filter's `impl` names only the
//! ones it needs. The state `X` is a type parameter, so one model type can serve several state
//! types.
//!
//! | Capability               | Provides                                   | Required by         | Milestone |
//! |--------------------------|--------------------------------------------|---------------------|-----------|
//! | [`GaussianProcess`]      | $f(x, u)$, $Q(x, u)$                       | KF, EKF, UKF, IF    | v0.1      |
//! | [`GaussianMeasurement`]  | $h(x)$, $R(x)$                             | KF, EKF, UKF, IF    | v0.1      |
//! | [`LinearizeProcess`]     | $F = \partial f / \partial \delta$         | EKF, IF             | v0.1      |
//! | [`LinearizeMeasurement`] | $H = \partial h / \partial \delta$         | EKF, IF             | v0.1      |
//! | `SampleProcess`          | $x' \sim p(\cdot \mid x, u)$               | PF, RBPF, EnKF      | v0.2      |
//! | `TransitionDensity`      | $\log p(x' \mid x, u)$                     | Histogram           | v0.2      |
//! | `Likelihood`             | $\log p(z \mid x)$                         | PF, Histogram, RBPF | v0.2      |
//!
//! Time enters through `Input`: a model that needs $\Delta t$ takes it there, so the filter
//! never knows about time.
//!
//! Jacobians are with respect to the tangent perturbation at zero:
//!
//! ```math
//! F = \left.
//!   \frac{\partial \left[ f(x \boxplus \delta, u) \boxminus f(x, u) \right]}{\partial \delta}
//!   \right|_{\delta = 0},
//! \qquad
//! H = \left.
//!   \frac{\partial \left[ h(x \boxplus \delta) \boxminus h(x) \right]}{\partial \delta}
//!   \right|_{\delta = 0}
//! ```
//!
//! The linearization traits default to central finite differences of that definition, so a
//! model gets a working EKF before anyone derives a Jacobian; overriding the method supplies an
//! analytic one.
//!
//! # Examples
//!
//! A constant-velocity process and a position sensor on $\mathbb{R}^2$ (position, velocity):
//!
//! ```
//! use estimate::FilterError;
//! use estimate::model::{
//!     GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel,
//!     ProcessModel,
//! };
//! use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector1, Vector2};
//!
//! /// x' = [p + v Δt, v]; Δt is the input.
//! struct ConstantVelocity {
//!     acceleration_variance: f64,
//! }
//!
//! impl ProcessModel<Vector2<f64>> for ConstantVelocity {
//!     type Input = f64;
//! }
//!
//! impl GaussianProcess<Vector2<f64>> for ConstantVelocity {
//!     fn transition(&self, state: &Vector2<f64>, time_step: &f64) -> Vector2<f64> {
//!         Vector2::new(state.x + state.y * time_step, state.y)
//!     }
//!     fn process_noise(&self, _state: &Vector2<f64>, time_step: &f64) -> Matrix2<f64> {
//!         let noise_gain = Vector2::new(0.5 * time_step * time_step, *time_step);
//!         noise_gain * noise_gain.transpose() * self.acceleration_variance
//!     }
//! }
//!
//! // No Jacobian written: the finite-difference default is used.
//! impl LinearizeProcess<Vector2<f64>> for ConstantVelocity {}
//!
//! /// z = p.
//! struct PositionSensor {
//!     variance: f64,
//! }
//!
//! impl MeasurementModel<Vector2<f64>> for PositionSensor {
//!     type Z = Vector1<f64>;
//! }
//!
//! impl GaussianMeasurement<Vector2<f64>> for PositionSensor {
//!     fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
//!         Vector1::new(state.x)
//!     }
//!     fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
//!         Matrix1::new(self.variance)
//!     }
//! }
//!
//! impl LinearizeMeasurement<Vector2<f64>> for PositionSensor {}
//!
//! let motion = ConstantVelocity { acceleration_variance: 0.1 };
//! let state = Vector2::new(0.0, 2.0);
//! let transition_matrix = motion.transition_jacobian(&state, &0.5)?;
//! assert!((transition_matrix - Matrix2::new(1.0, 0.5, 0.0, 1.0)).norm() < 1e-9);
//!
//! let observation_matrix = PositionSensor { variance: 1.0 }.observation_jacobian(&state)?;
//! assert!((observation_matrix - Matrix1x2::new(1.0, 0.0)).norm() < 1e-9);
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, Dim, OMatrix, OVector, RealField, U1};

use crate::FilterError;
use crate::manifold::{Manifold, Tangent};

/// The process (motion) model for state type `X`: names only the input type.
///
/// ```math
/// x_k \sim p(x_k \mid x_{k-1}, u_k)
/// ```
///
/// Capabilities such as [`GaussianProcess`] say how the transition is described. `X` has no bound
/// here, because a histogram filter's states are not manifolds.
///
/// # Examples
///
/// ```
/// use estimate::model::ProcessModel;
///
/// /// A random walk, driven by nothing.
/// struct RandomWalk;
///
/// impl ProcessModel<f64> for RandomWalk {
///     type Input = ();
/// }
///
/// let _: <RandomWalk as ProcessModel<f64>>::Input = ();
/// ```
pub trait ProcessModel<X> {
    /// The input $u_k$: controls, time step $\Delta t$, or `()` if none.
    type Input;
}

/// The measurement model for state type `X`: names only the measurement type.
///
/// ```math
/// z_k \sim p(z_k \mid x_k)
/// ```
///
/// Capabilities such as [`GaussianMeasurement`] say how the measurement is described. One filter
/// accepts updates from every measurement model it supports, so GNSS, compass and range sensors
/// are just different model types.
///
/// # Examples
///
/// ```
/// use estimate::model::MeasurementModel;
/// use estimate::nalgebra::{Vector1, Vector2};
///
/// struct PositionSensor;
///
/// impl MeasurementModel<Vector2<f64>> for PositionSensor {
///     type Z = Vector1<f64>;
/// }
///
/// let _: <PositionSensor as MeasurementModel<Vector2<f64>>>::Z = Vector1::new(1.0);
/// ```
pub trait MeasurementModel<X> {
    /// The measurement $z_k$.
    type Z;
}

/// An $n \times n$ matrix over the tangent space of `X`: $Q$ and $F$.
///
/// # Examples
///
/// ```
/// use estimate::model::StateMatrix;
/// use estimate::nalgebra::{Matrix3, Vector3};
///
/// let process_noise: StateMatrix<Vector3<f64>> = Matrix3::identity();
/// assert_eq!(process_noise.shape(), (3, 3));
/// ```
pub type StateMatrix<X> = OMatrix<<X as Manifold>::Scalar, <X as Manifold>::Dim, <X as Manifold>::Dim>;

/// An $m \times n$ matrix from the tangent space of `X` to that of `Z`: $H$.
///
/// # Examples
///
/// ```
/// use estimate::model::MeasurementMatrix;
/// use estimate::nalgebra::{Matrix1x3, Vector1, Vector3};
///
/// let observation_matrix: MeasurementMatrix<Vector3<f64>, Vector1<f64>> = Matrix1x3::new(1.0, 0.0, 0.0);
/// assert_eq!(observation_matrix.shape(), (1, 3));
/// ```
pub type MeasurementMatrix<X, Z> = OMatrix<<X as Manifold>::Scalar, <Z as Manifold>::Dim, <X as Manifold>::Dim>;

/// A process with additive Gaussian noise in the tangent space.
///
/// ```math
/// x_k = f(x_{k-1}, u_k) \boxplus w_k, \qquad w_k \sim \mathcal{N}(0, Q(x_{k-1}, u_k))
/// ```
///
/// $f$ and $Q$ return values, not `Result`: a model is plain math. The filter checks their
/// outputs and reports a NaN or $\pm\infty$ as [`FilterError::NonFinite`].
///
/// # Examples
///
/// ```
/// use estimate::model::{GaussianProcess, ProcessModel};
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// /// x' = a x, with Q = σ².
/// struct Decay {
///     factor: f64,
///     variance: f64,
/// }
///
/// impl ProcessModel<Vector1<f64>> for Decay {
///     type Input = ();
/// }
///
/// impl GaussianProcess<Vector1<f64>> for Decay {
///     fn transition(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
///         state * self.factor
///     }
///     fn process_noise(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
///         Matrix1::new(self.variance)
///     }
/// }
///
/// let model = Decay { factor: 0.5, variance: 0.1 };
/// assert_eq!(model.transition(&Vector1::new(4.0), &()), Vector1::new(2.0));
/// ```
pub trait GaussianProcess<X: Manifold>: ProcessModel<X>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// The transition function $f(x, u)$: the noise-free next state.
    ///
    /// # Arguments
    ///
    /// * `state` - The current state $x_{k-1}$.
    /// * `input` - The input $u_k$.
    ///
    /// # Returns
    ///
    /// The predicted state $f(x_{k-1}, u_k)$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::model::{GaussianProcess, ProcessModel};
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Drift;
    /// # impl ProcessModel<Vector1<f64>> for Drift {
    /// #     type Input = f64;
    /// # }
    /// # impl GaussianProcess<Vector1<f64>> for Drift {
    /// #     fn transition(&self, state: &Vector1<f64>, time_step: &f64) -> Vector1<f64> {
    /// #         state.add_scalar(*time_step)
    /// #     }
    /// #     fn process_noise(&self, _state: &Vector1<f64>, time_step: &f64) -> Matrix1<f64> {
    /// #         Matrix1::new(*time_step)
    /// #     }
    /// # }
    /// // x' = x + Δt
    /// assert_eq!(Drift.transition(&Vector1::new(1.0), &0.5), Vector1::new(1.5));
    /// ```
    fn transition(&self, state: &X, input: &Self::Input) -> X;

    /// The process noise covariance $Q(x, u)$ in the tangent space at $f(x, u)$.
    ///
    /// # Arguments
    ///
    /// * `state` - The current state $x_{k-1}$.
    /// * `input` - The input $u_k$.
    ///
    /// # Returns
    ///
    /// $Q$, $n \times n$, symmetric positive semi-definite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::model::{GaussianProcess, ProcessModel};
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Drift;
    /// # impl ProcessModel<Vector1<f64>> for Drift {
    /// #     type Input = f64;
    /// # }
    /// # impl GaussianProcess<Vector1<f64>> for Drift {
    /// #     fn transition(&self, state: &Vector1<f64>, time_step: &f64) -> Vector1<f64> {
    /// #         state.add_scalar(*time_step)
    /// #     }
    /// #     fn process_noise(&self, _state: &Vector1<f64>, time_step: &f64) -> Matrix1<f64> {
    /// #         Matrix1::new(*time_step)
    /// #     }
    /// # }
    /// // Q = Δt: variance grows linearly with time.
    /// assert_eq!(Drift.process_noise(&Vector1::new(1.0), &0.5), Matrix1::new(0.5));
    /// ```
    fn process_noise(&self, state: &X, input: &Self::Input) -> StateMatrix<X>;
}

/// A measurement with additive Gaussian noise in the tangent space of the measurement.
///
/// ```math
/// z_k = h(x_k) \boxplus v_k, \qquad v_k \sim \mathcal{N}(0, R(x_k))
/// ```
///
/// The measurement `Z` is a [`Manifold`] too, so the innovation is $z \boxminus h(x)$: a bearing
/// on $SO(2)$ wraps through $\pm\pi$ instead of jumping by $2\pi$. $h$ and $R$ return values;
/// the filter checks them for NaN and $\pm\infty$.
///
/// # Examples
///
/// ```
/// use estimate::model::{GaussianMeasurement, MeasurementModel};
/// use estimate::nalgebra::{Matrix1, Vector1, Vector2};
///
/// /// Range to the origin.
/// struct Range {
///     variance: f64,
/// }
///
/// impl MeasurementModel<Vector2<f64>> for Range {
///     type Z = Vector1<f64>;
/// }
///
/// impl GaussianMeasurement<Vector2<f64>> for Range {
///     fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
///         Vector1::new(state.norm())
///     }
///     fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
///         Matrix1::new(self.variance)
///     }
/// }
///
/// assert_eq!(Range { variance: 1.0 }.observe(&Vector2::new(3.0, 4.0)), Vector1::new(5.0));
/// ```
pub trait GaussianMeasurement<X: Manifold>: MeasurementModel<X, Z: Manifold<Scalar = X::Scalar>>
where
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<<Self::Z as Manifold>::Dim>
        + Allocator<<Self::Z as Manifold>::Dim, <Self::Z as Manifold>::Dim>,
{
    /// The measurement function $h(x)$: the noise-free measurement of a state.
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x_k$.
    ///
    /// # Returns
    ///
    /// The predicted measurement $h(x_k)$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::model::{GaussianMeasurement, MeasurementModel};
    /// # use estimate::nalgebra::{Matrix1, Vector1, Vector2};
    /// # struct Position;
    /// # impl MeasurementModel<Vector2<f64>> for Position {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// # impl GaussianMeasurement<Vector2<f64>> for Position {
    /// #     fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
    /// #         Vector1::new(state.x)
    /// #     }
    /// #     fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
    /// #         Matrix1::new(0.25)
    /// #     }
    /// # }
    /// assert_eq!(Position.observe(&Vector2::new(3.0, -1.0)), Vector1::new(3.0));
    /// ```
    fn observe(&self, state: &X) -> Self::Z;

    /// The measurement noise covariance $R(x)$ in the tangent space at $h(x)$.
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x_k$.
    ///
    /// # Returns
    ///
    /// $R$, $m \times m$, symmetric positive definite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::model::{GaussianMeasurement, MeasurementModel};
    /// # use estimate::nalgebra::{Matrix1, Vector1, Vector2};
    /// # struct Position;
    /// # impl MeasurementModel<Vector2<f64>> for Position {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// # impl GaussianMeasurement<Vector2<f64>> for Position {
    /// #     fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
    /// #         Vector1::new(state.x)
    /// #     }
    /// #     fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
    /// #         Matrix1::new(0.25)
    /// #     }
    /// # }
    /// assert_eq!(Position.measurement_noise(&Vector2::zeros()), Matrix1::new(0.25));
    /// ```
    fn measurement_noise(&self, state: &X) -> StateMatrix<Self::Z>;
}

/// A [`GaussianProcess`] that can be linearized: provides the Jacobian $F$.
///
/// ```math
/// F = \left.
///   \frac{\partial \left[ f(x \boxplus \delta, u) \boxminus f(x, u) \right]}{\partial \delta}
///   \right|_{\delta = 0}
/// ```
///
/// An empty `impl` uses central finite differences (see
/// [`transition_jacobian`](LinearizeProcess::transition_jacobian)); implement the method to supply an analytic
/// Jacobian instead.
///
/// # Examples
///
/// An analytic Jacobian for $f(x) = a x$:
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// struct Decay {
///     factor: f64,
/// }
/// # impl ProcessModel<Vector1<f64>> for Decay {
/// #     type Input = ();
/// # }
/// # impl GaussianProcess<Vector1<f64>> for Decay {
/// #     fn transition(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
/// #         state * self.factor
/// #     }
/// #     fn process_noise(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
/// #         Matrix1::new(0.1)
/// #     }
/// # }
///
/// impl LinearizeProcess<Vector1<f64>> for Decay {
///     /// F = a
///     fn transition_jacobian(&self, _state: &Vector1<f64>, _input: &()) -> Result<Matrix1<f64>, FilterError> {
///         Ok(Matrix1::new(self.factor))
///     }
/// }
///
/// assert_eq!(Decay { factor: 0.5 }.transition_jacobian(&Vector1::new(2.0), &())?, Matrix1::new(0.5));
/// # Ok::<(), FilterError>(())
/// ```
pub trait LinearizeProcess<X: Manifold>: GaussianProcess<X>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// The Jacobian $F$ of $f$ at $(x, u)$, by central finite differences unless overridden.
    ///
    /// Column $j$ is
    ///
    /// ```math
    /// F_{:,j} \approx \frac{
    ///   \left[ f(x \boxplus \epsilon e_j, u) \boxminus f(x, u) \right]
    ///   - \left[ f(x \boxplus (-\epsilon e_j), u) \boxminus f(x, u) \right]
    /// }{2 \epsilon},
    /// \qquad \epsilon = \sqrt[3]{\varepsilon}
    /// ```
    ///
    /// Both sides are measured from the nominal $f(x, u)$, so they live in one tangent space.
    /// $\epsilon = \varepsilon^{1/3}$ ($6 \times 10^{-6}$ in `f64`, $5 \times 10^{-3}$ in
    /// `f32`) balances the $O(\epsilon^2)$ truncation error against rounding. The step is
    /// absolute, in tangent units, so it suits states whose tangent coordinates are of order
    /// one; for widely scaled states, override with an analytic Jacobian. The default costs
    /// $2n + 1$ calls to $f$.
    ///
    /// # Arguments
    ///
    /// * `state` - The linearization point $x$.
    /// * `input` - The input $u$.
    ///
    /// # Returns
    ///
    /// $F$, $n \times n$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if $f$ produces a NaN or $\pm\infty$ at any of the evaluation
    /// points, so a broken model is reported rather than turned into a NaN Jacobian.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// /// A pendulum, x = [θ, ω]: θ' = θ + ω Δt, ω' = ω − sin(θ) Δt.
    /// struct Pendulum;
    /// # impl ProcessModel<Vector2<f64>> for Pendulum {
    /// #     type Input = f64;
    /// # }
    /// impl GaussianProcess<Vector2<f64>> for Pendulum {
    ///     fn transition(&self, state: &Vector2<f64>, time_step: &f64) -> Vector2<f64> {
    ///         Vector2::new(state.x + state.y * time_step, state.y - state.x.sin() * time_step)
    ///     }
    ///     fn process_noise(&self, _state: &Vector2<f64>, time_step: &f64) -> Matrix2<f64> {
    ///         Matrix2::identity() * *time_step
    ///     }
    /// }
    /// impl LinearizeProcess<Vector2<f64>> for Pendulum {}
    ///
    /// let (state, time_step) = (Vector2::new(0.3_f64, 1.0), 0.1);
    /// let analytic = Matrix2::new(1.0, time_step, -state.x.cos() * time_step, 1.0);
    /// assert!((Pendulum.transition_jacobian(&state, &time_step)? - analytic).norm() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn transition_jacobian(&self, state: &X, input: &Self::Input) -> Result<StateMatrix<X>, FilterError> {
        central_difference(state, |state| self.transition(state, input))
    }
}

/// A [`GaussianMeasurement`] that can be linearized: provides the Jacobian $H$.
///
/// ```math
/// H = \left.
///   \frac{\partial \left[ h(x \boxplus \delta) \boxminus h(x) \right]}{\partial \delta}
///   \right|_{\delta = 0}
/// ```
///
/// An empty `impl` uses central finite differences (see
/// [`observation_jacobian`](LinearizeMeasurement::observation_jacobian)); implement the method to supply an analytic
/// Jacobian instead.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector1, Vector2};
///
/// /// Range to the origin: h(x) = ‖x‖.
/// struct Range;
/// # impl MeasurementModel<Vector2<f64>> for Range {
/// #     type Z = Vector1<f64>;
/// # }
/// impl GaussianMeasurement<Vector2<f64>> for Range {
///     fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
///         Vector1::new(state.norm())
///     }
///     fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
///         Matrix1::new(1.0)
///     }
/// }
/// impl LinearizeMeasurement<Vector2<f64>> for Range {}
///
/// // H = xᵀ / ‖x‖
/// let observation_matrix = Range.observation_jacobian(&Vector2::new(3.0, 4.0))?;
/// assert!((observation_matrix - Matrix1x2::new(0.6, 0.8)).norm() < 1e-9);
/// # Ok::<(), FilterError>(())
/// ```
pub trait LinearizeMeasurement<X: Manifold>: GaussianMeasurement<X>
where
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<<Self::Z as Manifold>::Dim>
        + Allocator<<Self::Z as Manifold>::Dim, <Self::Z as Manifold>::Dim>
        + Allocator<<Self::Z as Manifold>::Dim, X::Dim>,
{
    /// The Jacobian $H$ of $h$ at $x$, by central finite differences unless overridden.
    ///
    /// Column $j$ is
    ///
    /// ```math
    /// H_{:,j} \approx \frac{
    ///   \left[ h(x \boxplus \epsilon e_j) \boxminus h(x) \right]
    ///   - \left[ h(x \boxplus (-\epsilon e_j)) \boxminus h(x) \right]
    /// }{2 \epsilon},
    /// \qquad \epsilon = \sqrt[3]{\varepsilon}
    /// ```
    ///
    /// The step and its limits are as for [`LinearizeProcess::transition_jacobian`]. The default costs
    /// $2n + 1$ calls to $h$.
    ///
    /// # Arguments
    ///
    /// * `state` - The linearization point $x$.
    ///
    /// # Returns
    ///
    /// $H$, $m \times n$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if $h$ produces a NaN or $\pm\infty$ at any of the evaluation
    /// points.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    /// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector1, Vector2};
    ///
    /// /// h(x) = x₀ x₁.
    /// struct Product;
    /// # impl MeasurementModel<Vector2<f64>> for Product {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// impl GaussianMeasurement<Vector2<f64>> for Product {
    ///     fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
    ///         Vector1::new(state.x * state.y)
    ///     }
    ///     fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
    ///         Matrix1::new(1.0)
    ///     }
    /// }
    /// impl LinearizeMeasurement<Vector2<f64>> for Product {}
    ///
    /// let observation_matrix = Product.observation_jacobian(&Vector2::new(2.0, 3.0))?;
    /// assert!((observation_matrix - Matrix1x2::new(3.0, 2.0)).norm() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn observation_jacobian(&self, state: &X) -> Result<MeasurementMatrix<X, Self::Z>, FilterError> {
        central_difference(state, |state| self.observe(state))
    }
}

/// A linear-Gaussian process on $\mathbb{R}^n$: $x' = F x + B u + w$.
///
/// ```math
/// f(x, u) = F x + B u, \qquad Q(x, u) = Q, \qquad
/// \frac{\partial f}{\partial \delta} = F
/// ```
///
/// The common case of the KF, ready-made: it implements [`GaussianProcess`] and
/// [`LinearizeProcess`] with the exact $F$, so a Kalman filter on it is the textbook KF. The input
/// $u$ is an $\mathbb{R}^p$ vector; use `U0` (`p = 0`) for a model with no input.
///
/// # Dimensions
///
/// The shapes are checked once, in [`new`](LinearProcess::new). With `Dyn` dimensions, an input
/// $u$ of the wrong length cannot be reported through the infallible $f$; it makes $f$ return
/// NaN, which the filter reports as [`FilterError::NonFinite`] instead of panicking.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{GaussianProcess, LinearProcess};
/// use estimate::nalgebra::{Matrix2, Matrix2x1, Vector1, Vector2};
///
/// // Constant velocity with an acceleration input, Δt = 1.
/// let time_step = 1.0;
/// let model = LinearProcess::new(
///     Matrix2::new(1.0, time_step, 0.0, 1.0),
///     Matrix2x1::new(0.5 * time_step * time_step, time_step),
///     Matrix2::identity() * 0.01,
/// )?;
/// let next = model.transition(&Vector2::new(0.0, 1.0), &Vector1::new(2.0));
/// assert_eq!(next, Vector2::new(2.0, 3.0));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearProcess<T: RealField, N: Dim, U: Dim>
where
    DefaultAllocator: Allocator<N, N> + Allocator<N, U>,
{
    /// $F$, $n \times n$.
    transition_matrix: OMatrix<T, N, N>,
    /// $B$, $n \times p$.
    input_matrix: OMatrix<T, N, U>,
    /// $Q$, $n \times n$.
    process_noise: OMatrix<T, N, N>,
}

impl<T: RealField, N: Dim, U: Dim> LinearProcess<T, N, U>
where
    DefaultAllocator: Allocator<N, N> + Allocator<N, U>,
{
    /// A linear process from its matrices.
    ///
    /// # Arguments
    ///
    /// * `transition_matrix` - The transition matrix $F$, $n \times n$.
    /// * `input_matrix` - The input matrix $B$, $n \times p$.
    /// * `process_noise` - The process noise covariance $Q$, $n \times n$.
    ///
    /// # Returns
    ///
    /// The model $x' = F x + B u + w$, $w \sim \mathcal{N}(0, Q)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if the shapes do not agree (only possible with `Dyn`),
    /// and [`FilterError::NonFinite`] if any entry is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearProcess;
    /// use estimate::nalgebra::{Matrix1, SMatrix};
    ///
    /// // A random walk with no input.
    /// let walk = LinearProcess::new(Matrix1::new(1.0), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.1))?;
    /// assert_eq!(walk.transition_matrix(), &Matrix1::new(1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(
        transition_matrix: OMatrix<T, N, N>,
        input_matrix: OMatrix<T, N, U>,
        process_noise: OMatrix<T, N, N>,
    ) -> Result<Self, FilterError> {
        let state_dim = transition_matrix.nrows();
        check_dims(transition_matrix.ncols(), state_dim)?;
        check_dims(input_matrix.nrows(), state_dim)?;
        check_dims(process_noise.nrows(), state_dim)?;
        check_dims(process_noise.ncols(), state_dim)?;
        check_finite(
            transition_matrix
                .iter()
                .chain(input_matrix.iter())
                .chain(process_noise.iter()),
        )?;
        Ok(Self {
            transition_matrix,
            input_matrix,
            process_noise,
        })
    }

    /// The transition matrix $F$.
    ///
    /// # Returns
    ///
    /// $F$, $n \times n$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::LinearProcess;
    /// # use estimate::nalgebra::{Matrix1, SMatrix};
    /// let walk = LinearProcess::new(Matrix1::new(0.9), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.1))?;
    /// assert_eq!(walk.transition_matrix(), &Matrix1::new(0.9));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn transition_matrix(&self) -> &OMatrix<T, N, N> {
        &self.transition_matrix
    }
}

impl<T: RealField, N: Dim, U: Dim> ProcessModel<OVector<T, N>> for LinearProcess<T, N, U>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N> + Allocator<N, U> + Allocator<U>,
{
    type Input = OVector<T, U>;
}

impl<T: RealField, N: Dim, U: Dim> GaussianProcess<OVector<T, N>> for LinearProcess<T, N, U>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N> + Allocator<N, U> + Allocator<U>,
{
    /// $f(x, u) = F x + B u$, or NaN if a `Dyn` shape does not match.
    fn transition(&self, state: &OVector<T, N>, input: &OVector<T, U>) -> OVector<T, N> {
        if state.nrows() == self.transition_matrix.ncols() && input.nrows() == self.input_matrix.ncols() {
            &self.transition_matrix * state + &self.input_matrix * input
        } else {
            state.map(|_| nalgebra::convert(f64::NAN))
        }
    }
    /// $Q$.
    fn process_noise(&self, _state: &OVector<T, N>, _input: &OVector<T, U>) -> OMatrix<T, N, N> {
        self.process_noise.clone()
    }
}

impl<T: RealField, N: Dim, U: Dim> LinearizeProcess<OVector<T, N>> for LinearProcess<T, N, U>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N> + Allocator<N, U> + Allocator<U>,
{
    /// $F$, exactly.
    fn transition_jacobian(
        &self,
        _state: &OVector<T, N>,
        _input: &OVector<T, U>,
    ) -> Result<OMatrix<T, N, N>, FilterError> {
        Ok(self.transition_matrix.clone())
    }
}

/// A linear-Gaussian measurement of $\mathbb{R}^n$: $z = H x + v$.
///
/// ```math
/// h(x) = H x, \qquad R(x) = R, \qquad \frac{\partial h}{\partial \delta} = H
/// ```
///
/// Implements [`GaussianMeasurement`] and [`LinearizeMeasurement`] with the exact $H$. A
/// `Dyn` state of the wrong length makes $h$ return NaN, which the filter reports as
/// [`FilterError::NonFinite`].
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{GaussianMeasurement, LinearMeasurement};
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector1, Vector2};
///
/// // Measure position out of (position, velocity).
/// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;
/// assert_eq!(sensor.observe(&Vector2::new(3.0, -1.0)), Vector1::new(3.0));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearMeasurement<T: RealField, M: Dim, N: Dim>
where
    DefaultAllocator: Allocator<M, N> + Allocator<M, M>,
{
    /// $H$, $m \times n$.
    observation_matrix: OMatrix<T, M, N>,
    /// $R$, $m \times m$.
    measurement_noise: OMatrix<T, M, M>,
}

impl<T: RealField, M: Dim, N: Dim> LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<M, N> + Allocator<M, M>,
{
    /// A linear measurement from its matrices.
    ///
    /// # Arguments
    ///
    /// * `observation_matrix` - The measurement matrix $H$, $m \times n$.
    /// * `measurement_noise` - The measurement noise covariance $R$, $m \times m$.
    ///
    /// # Returns
    ///
    /// The model $z = H x + v$, $v \sim \mathcal{N}(0, R)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $R$ is not $m \times m$ (only possible with `Dyn`),
    /// and [`FilterError::NonFinite`] if any entry is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Matrix1x2};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(f64::NAN));
    /// assert_eq!(sensor, Err(FilterError::NonFinite));
    /// ```
    pub fn new(observation_matrix: OMatrix<T, M, N>, measurement_noise: OMatrix<T, M, M>) -> Result<Self, FilterError> {
        let measurement_dim = observation_matrix.nrows();
        check_dims(measurement_noise.nrows(), measurement_dim)?;
        check_dims(measurement_noise.ncols(), measurement_dim)?;
        check_finite(observation_matrix.iter().chain(measurement_noise.iter()))?;
        Ok(Self {
            observation_matrix,
            measurement_noise,
        })
    }

    /// The measurement matrix $H$.
    ///
    /// # Returns
    ///
    /// $H$, $m \times n$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Matrix1x2};
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;
    /// assert_eq!(sensor.observation_matrix(), &Matrix1x2::new(1.0, 0.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn observation_matrix(&self) -> &OMatrix<T, M, N> {
        &self.observation_matrix
    }
}

impl<T: RealField, M: Dim, N: Dim> MeasurementModel<OVector<T, N>> for LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, N> + Allocator<M, M>,
{
    type Z = OVector<T, M>;
}

impl<T: RealField, M: Dim, N: Dim> GaussianMeasurement<OVector<T, N>> for LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, N> + Allocator<M, M>,
{
    /// $h(x) = H x$, or NaN if a `Dyn` shape does not match.
    fn observe(&self, state: &OVector<T, N>) -> OVector<T, M> {
        if state.nrows() == self.observation_matrix.ncols() {
            &self.observation_matrix * state
        } else {
            OVector::<T, M>::from_element_generic(
                self.observation_matrix.shape_generic().0,
                nalgebra::U1,
                nalgebra::convert(f64::NAN),
            )
        }
    }
    /// $R$.
    fn measurement_noise(&self, _state: &OVector<T, N>) -> OMatrix<T, M, M> {
        self.measurement_noise.clone()
    }
}

impl<T: RealField, M: Dim, N: Dim> LinearizeMeasurement<OVector<T, N>> for LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, N> + Allocator<M, M>,
{
    /// $H$, exactly.
    fn observation_jacobian(&self, _state: &OVector<T, N>) -> Result<OMatrix<T, M, N>, FilterError> {
        Ok(self.observation_matrix.clone())
    }
}

/// `Ok` if a `Dyn` size matches the expected one.
const fn check_dims(found: usize, expected: usize) -> Result<(), FilterError> {
    if found == expected {
        Ok(())
    } else {
        Err(FilterError::DimensionMismatch { expected, found })
    }
}

/// `Ok` if every value is finite.
fn check_finite<'a, T: RealField>(mut values: impl Iterator<Item = &'a T>) -> Result<(), FilterError> {
    if values.all(T::is_finite) {
        Ok(())
    } else {
        Err(FilterError::NonFinite)
    }
}

/// The central-difference Jacobian of $g: \mathcal{X} \to \mathcal{Y}$ in tangent coordinates.
///
/// ```math
/// J_{:,j} = \frac{
///   \left[ g(x \boxplus \epsilon e_j) \boxminus g(x) \right]
///   - \left[ g(x \boxplus (-\epsilon e_j)) \boxminus g(x) \right]
/// }{2 \epsilon},
/// \qquad \epsilon = \sqrt[3]{\varepsilon}
/// ```
///
/// The dimensions come from $x \boxminus x$ and $g(x) \boxminus g(x)$, so a `Dyn` manifold needs
/// no size conversion (and so no panic path).
pub(crate) fn central_difference<T, X, Y, G>(state: &X, function: G) -> Result<OMatrix<T, Y::Dim, X::Dim>, FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    Y: Manifold<Scalar = T>,
    G: Fn(&X) -> Y,
    DefaultAllocator: Allocator<X::Dim> + Allocator<Y::Dim> + Allocator<Y::Dim, X::Dim>,
{
    let epsilon = T::default_epsilon().cbrt();
    let two_epsilon = epsilon.clone() + epsilon.clone();
    let nominal = function(state);
    let output_dim = nominal.tangent_dim();
    let zero_state: Tangent<X> = state.boxminus(state);
    let zero_output: Tangent<Y> = nominal.boxminus(&nominal);
    let (state_dim, _) = zero_state.shape_generic();
    let (measurement_dim, _) = zero_output.shape_generic();
    if !zero_output.iter().all(T::is_finite) {
        return Err(FilterError::NonFinite);
    }
    // A `Dyn` output that changes length would make ⊟ panic, so check before subtracting.
    let checked = |output: Y| {
        if output.tangent_dim() == output_dim {
            Ok(output)
        } else {
            Err(FilterError::DimensionMismatch {
                expected: output_dim,
                found: output.tangent_dim(),
            })
        }
    };
    let mut jacobian = OMatrix::<T, Y::Dim, X::Dim>::zeros_generic(measurement_dim, state_dim);
    for (column_index, mut column) in jacobian.column_iter_mut().enumerate() {
        // ε e_j
        let step = Tangent::<X>::from_fn_generic(state_dim, U1, |row, _| {
            if row == column_index {
                epsilon.clone()
            } else {
                T::zero()
            }
        });
        let forward = checked(function(&state.boxplus(&step)))?.boxminus(&nominal);
        let backward = checked(function(&state.boxplus(&(-step))))?.boxminus(&nominal);
        let derivative = (forward - backward) / two_epsilon.clone();
        if !derivative.iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        column.copy_from(&derivative);
    }
    Ok(jacobian)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use nalgebra::{Matrix1, Matrix2, Matrix3, Vector1, Vector2, Vector3};
    use proptest::prelude::*;

    use super::{
        GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
    };
    use crate::FilterError;
    use crate::manifold::Manifold;
    use crate::manifold::so3::{Right, So3};

    /// A nonlinear process on $\mathbb{R}^2$: $f(x) = [x_0 + \sin(x_1) \Delta t,\ x_0 x_1]$.
    struct Nonlinear;

    impl ProcessModel<Vector2<f64>> for Nonlinear {
        type Input = f64;
    }

    impl GaussianProcess<Vector2<f64>> for Nonlinear {
        fn transition(&self, state: &Vector2<f64>, time_step: &f64) -> Vector2<f64> {
            Vector2::new(state.x + state.y.sin() * time_step, state.x * state.y)
        }
        fn process_noise(&self, _x: &Vector2<f64>, _time_step: &f64) -> Matrix2<f64> {
            Matrix2::identity()
        }
    }

    impl LinearizeProcess<Vector2<f64>> for Nonlinear {}

    proptest! {
        #[test]
        fn euclidean_fd_matches_analytic(x0 in -3.0..3.0_f64, x1 in -3.0..3.0_f64, time_step in 0.0..1.0_f64) {
            let state = Vector2::new(x0, x1);
            let analytic = Matrix2::new(1.0, x1.cos() * time_step, x1, x0);
            let finite_difference = Nonlinear.transition_jacobian(&state, &time_step)?;
            prop_assert!((finite_difference - analytic).norm() < 1e-8, "{finite_difference} vs {analytic}");
        }

        /// On $SO(3)$ with right perturbation: $f(R) = R \operatorname{Exp}(\omega \Delta t)$ has
        /// $F = \operatorname{Exp}(\omega \Delta t)^\top$, and $h(R) = R^\top g$ has
        /// $H = [R^\top g]_\times$.
        #[test]
        fn so3_fd_matches_analytic(
            phi in prop::array::uniform3(-1.0..1.0_f64),
            omega in prop::array::uniform3(-2.0..2.0_f64),
        ) {
            let attitude = So3::<f64, Right>::from_rotation_vector(&Vector3::from(phi));
            let omega = Vector3::from(omega);
            let time_step = 0.1;
            let rotation = So3::<f64, Right>::from_rotation_vector(&(omega * time_step));
            let analytic_transition = rotation.unit_quaternion().to_rotation_matrix().matrix().transpose();
            let finite_difference_f = Gyro.transition_jacobian(&attitude, &(omega, time_step))?;
            prop_assert!((finite_difference_f - analytic_transition).norm() < 1e-8, "{finite_difference_f} vs {analytic_transition}");

            let g_body = attitude.unit_quaternion().inverse() * GRAVITY;
            let analytic_observation = g_body.cross_matrix();
            let finite_difference_h = Accelerometer.observation_jacobian(&attitude)?;
            prop_assert!((finite_difference_h - analytic_observation).norm() < 1e-7, "{finite_difference_h} vs {analytic_observation}");
        }
    }

    const GRAVITY: Vector3<f64> = Vector3::new(0.0, 0.0, -9.81);

    /// Attitude propagated by a gyro rate: $f(R, \omega) = R \operatorname{Exp}(\omega \Delta t)$.
    struct Gyro;

    impl ProcessModel<So3<f64, Right>> for Gyro {
        type Input = (Vector3<f64>, f64);
    }

    impl GaussianProcess<So3<f64, Right>> for Gyro {
        fn transition(&self, state: &So3<f64, Right>, (omega, time_step): &(Vector3<f64>, f64)) -> So3<f64, Right> {
            state.boxplus(&(omega * *time_step))
        }
        fn process_noise(&self, _x: &So3<f64, Right>, _input: &(Vector3<f64>, f64)) -> Matrix3<f64> {
            Matrix3::identity()
        }
    }

    impl LinearizeProcess<So3<f64, Right>> for Gyro {}

    /// Gravity seen in the body frame: $h(R) = R^\top g$.
    struct Accelerometer;

    impl MeasurementModel<So3<f64, Right>> for Accelerometer {
        type Z = Vector3<f64>;
    }

    impl GaussianMeasurement<So3<f64, Right>> for Accelerometer {
        fn observe(&self, state: &So3<f64, Right>) -> Vector3<f64> {
            state.unit_quaternion().inverse() * GRAVITY
        }
        fn measurement_noise(&self, _x: &So3<f64, Right>) -> Matrix3<f64> {
            Matrix3::identity()
        }
    }

    impl LinearizeMeasurement<So3<f64, Right>> for Accelerometer {}

    /// A model that breaks for $x_0 > 1$.
    struct Broken;

    impl ProcessModel<Vector1<f64>> for Broken {
        type Input = ();
    }

    impl GaussianProcess<Vector1<f64>> for Broken {
        fn transition(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
            Vector1::new((1.0 - state.x).sqrt())
        }
        fn process_noise(&self, _x: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
            Matrix1::identity()
        }
    }

    impl LinearizeProcess<Vector1<f64>> for Broken {}

    impl MeasurementModel<Vector1<f64>> for Broken {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector1<f64>> for Broken {
        fn observe(&self, state: &Vector1<f64>) -> Vector1<f64> {
            Vector1::new(state.x.ln())
        }
        fn measurement_noise(&self, _x: &Vector1<f64>) -> Matrix1<f64> {
            Matrix1::identity()
        }
    }

    impl LinearizeMeasurement<Vector1<f64>> for Broken {}

    #[test]
    fn nan_model_is_an_error_not_a_nan_jacobian() {
        // NaN at the nominal point, and NaN only on one side of the stencil.
        assert_eq!(
            Broken.transition_jacobian(&Vector1::new(2.0), &()),
            Err(FilterError::NonFinite)
        );
        assert_eq!(
            Broken.transition_jacobian(&Vector1::new(1.0), &()),
            Err(FilterError::NonFinite)
        );
        assert_eq!(
            Broken.observation_jacobian(&Vector1::new(0.0)),
            Err(FilterError::NonFinite)
        );
        assert!(Broken.transition_jacobian(&Vector1::new(0.0), &()).is_ok());
    }

    /// Wrapping on the measurement manifold: near $\pm\pi$ a bearing's Jacobian is still the
    /// smooth one, because the difference is taken with $\boxminus$.
    #[test]
    fn measurement_on_so2_wraps() {
        use crate::manifold::so2::So2;

        /// Bearing of a 2-D position: $h(p) = \operatorname{atan2}(p_y, p_x) \in SO(2)$.
        struct Bearing;
        impl MeasurementModel<Vector2<f64>> for Bearing {
            type Z = So2<f64>;
        }
        impl GaussianMeasurement<Vector2<f64>> for Bearing {
            fn observe(&self, position: &Vector2<f64>) -> So2<f64> {
                So2::from_radians(position.y.atan2(position.x))
            }
            fn measurement_noise(&self, _p: &Vector2<f64>) -> Matrix1<f64> {
                Matrix1::identity()
            }
        }
        impl LinearizeMeasurement<Vector2<f64>> for Bearing {}

        // On the negative x axis the bearing is ±π: a raw difference would jump by 2π.
        let position = Vector2::new(-2.0, 0.0);
        let observation_matrix = Bearing.observation_jacobian(&position).unwrap();
        let analytic = nalgebra::Matrix1x2::new(-position.y, position.x) / position.norm_squared();
        assert!(
            (observation_matrix - analytic).norm() < 1e-8,
            "{observation_matrix} vs {analytic}"
        );
        assert!((Bearing.observe(&position).radians() - PI).abs() < 1e-12);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn dyn_state_linearizes() {
        use nalgebra::{DMatrix, DVector};

        struct Scale;
        impl ProcessModel<DVector<f64>> for Scale {
            type Input = ();
        }
        impl GaussianProcess<DVector<f64>> for Scale {
            fn transition(&self, state: &DVector<f64>, _input: &()) -> DVector<f64> {
                state * 2.0
            }
            fn process_noise(&self, state: &DVector<f64>, _input: &()) -> DMatrix<f64> {
                DMatrix::identity(state.len(), state.len())
            }
        }
        impl LinearizeProcess<DVector<f64>> for Scale {}

        let transition_matrix = Scale
            .transition_jacobian(&DVector::from_vec(vec![1.0, 2.0, 3.0]), &())
            .unwrap();
        assert!((transition_matrix - DMatrix::identity(3, 3) * 2.0).norm() < 1e-9);
    }

    /// A `Dyn` function whose output length changes off the nominal point is a shape error, not
    /// a panic inside ⊟.
    #[cfg(feature = "alloc")]
    #[test]
    fn central_difference_reports_changing_output_length() {
        use nalgebra::DVector;
        let state = DVector::from_vec(vec![0.0_f64, 0.0]);
        let result = super::central_difference(&state, |point: &DVector<f64>| {
            if point.iter().all(|component| *component == 0.0) {
                DVector::zeros(1)
            } else {
                DVector::zeros(2)
            }
        });
        assert_eq!(result, Err(FilterError::DimensionMismatch { expected: 1, found: 2 }));
    }
}
