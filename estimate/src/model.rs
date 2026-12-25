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
//! | [`GaussianMeasurement`]  | $h(x)$, $R(x)$                             | KF, EKF, UKF, IF, EnKF | v0.1   |
//! | [`LinearizeProcess`]     | $F = \partial f / \partial \delta$         | EKF, IF             | v0.1      |
//! | [`LinearizeMeasurement`] | $H = \partial h / \partial \delta$         | EKF, IF             | v0.1      |
//! | [`SampleProcess`]        | $x' \sim p(\cdot \mid x, u)$               | PF, RBPF, EnKF      | v0.2      |
//! | [`TransitionDensity`]    | $\log p(x' \mid x, u)$                     | Histogram           | v0.2      |
//! | [`Likelihood`]           | $\log p(z \mid x)$                         | PF, Histogram, RBPF | v0.2      |
//!
//! The two layers do different jobs. A base trait says what the model is: which state it is
//! about, and what its input or measurement type is. A capability says what the model can
//! compute: a mean and covariance, a random draw, or a log-density. They are separate traits
//! because not every problem has every capability (a count has no $R$, a discrete mode has no
//! Jacobian), so a model implements only the ones that are true of it, and handing it to a
//! filter that needs another is a compile error. Every [`GaussianProcess`] is also a
//! [`SampleProcess`], and every [`GaussianMeasurement`] a [`Likelihood`], through blanket impls,
//! so a model written for the EKF runs unchanged in a particle filter.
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
use nalgebra::{Cholesky, DefaultAllocator, DimName, OMatrix, OVector, RealField};
use rand_core::Rng;

use crate::FilterError;
use crate::covariance::{squared_mahalanobis, symmetrize};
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

/// A process model that can draw the next state: $x' \sim p(\cdot \mid x, u)$.
///
/// The capability the particle filter, RBPF and EnKF need. A model with any noise, Gaussian or
/// not, implements it directly: count data, jumps between modes, heavy tails.
///
/// Every [`GaussianProcess`] already is one, through a blanket impl that draws the noise in the
/// tangent space:
///
/// ```math
/// x' = f(x, u) \boxplus L \xi, \qquad L L^\top = Q(x, u), \qquad \xi \sim \mathcal{N}(0, I)
/// ```
///
/// $L$ is a Cholesky factor that tolerates a positive semi-definite $Q$ (a rank-deficient $Q$ is
/// common, for example white-noise acceleration). Because of the blanket impl, a model that is
/// also a `GaussianProcess` cannot supply its own `sample`: its sampler is fixed by $f$ and $Q$.
///
/// The model never owns a random number generator; the filter passes its own, so the core stays
/// `no_std` and runs are reproducible from a seed.
///
/// # Examples
///
/// A Poisson-like birth process on counts, sampled by inversion:
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{ProcessModel, SampleProcess};
/// use estimate::nalgebra::Vector1;
/// use estimate::rand_core::Rng;
/// use rand_pcg::Pcg64Mcg;
///
/// /// x' = x + 1 with probability p, else x.
/// struct Births {
///     probability: f64,
/// }
///
/// impl ProcessModel<Vector1<f64>> for Births {
///     type Input = ();
/// }
///
/// impl SampleProcess<Vector1<f64>> for Births {
///     fn sample<R: Rng + ?Sized>(
///         &self,
///         state: &Vector1<f64>,
///         _input: &(),
///         rng: &mut R,
///     ) -> Result<Vector1<f64>, FilterError> {
///         let uniform = f64::from(rng.next_u32()) / 4_294_967_296.0;
///         let births = if uniform < self.probability { 1.0 } else { 0.0 };
///         Ok(state.add_scalar(births))
///     }
/// }
///
/// let mut rng = Pcg64Mcg::new(7);
/// let model = Births { probability: 1.0 };
/// let next = model.sample(&Vector1::new(3.0), &(), &mut rng)?;
/// assert_eq!(next, Vector1::new(4.0));
/// # Ok::<(), FilterError>(())
/// ```
pub trait SampleProcess<X: Manifold>: ProcessModel<X>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// Draws the next state from the transition density.
    ///
    /// ```math
    /// x' \sim p(\cdot \mid x, u)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - The current state $x_{k-1}$.
    /// * `input` - The input $u_k$.
    /// * `rng` - The random number generator to draw from.
    ///
    /// # Returns
    ///
    /// One draw $x_k \sim p(\cdot \mid x_{k-1}, u_k)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if the noise covariance is not positive
    /// semi-definite, and [`FilterError::NonFinite`] if the draw contains a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// A [`GaussianProcess`] samples through the blanket impl:
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::{LinearProcess, SampleProcess};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    /// use rand_pcg::Pcg64Mcg;
    ///
    /// // x' = x + w, w ~ N(0, 1).
    /// let model = LinearProcess::new(Matrix1::new(1.0_f64), Matrix1::new(0.0), Matrix1::new(1.0))?;
    /// let mut rng = Pcg64Mcg::new(42);
    /// let next = model.sample(&Vector1::new(10.0), &Vector1::new(0.0), &mut rng)?;
    /// assert!((next.x - 10.0).abs() < 6.0);
    ///
    /// // The same seed gives the same draw.
    /// let again = model.sample(&Vector1::new(10.0), &Vector1::new(0.0), &mut Pcg64Mcg::new(42))?;
    /// assert_eq!(next, again);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn sample<R: Rng + ?Sized>(&self, state: &X, input: &Self::Input, rng: &mut R) -> Result<X, FilterError>;
}

impl<T, X, M> SampleProcess<X> for M
where
    T: RealField,
    X: Manifold<Scalar = T>,
    M: GaussianProcess<X>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// x' = f(x, u) ⊞ L ξ, with L Lᵀ = Q and ξ ~ N(0, I).
    fn sample<R: Rng + ?Sized>(&self, state: &X, input: &Self::Input, rng: &mut R) -> Result<X, FilterError> {
        let predicted = self.transition(state, input);
        let process_noise = self.process_noise(state, input);
        let zero = predicted.boxminus(&predicted);
        if !zero.iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        let factor = semidefinite_cholesky(&process_noise)?;
        let standard = Tangent::<X>::from_fn(|_, _| standard_normal(rng));
        let noise = factor * standard;
        let next = predicted.boxplus(&noise);
        if next.boxminus(&next).iter().all(T::is_finite) {
            Ok(next)
        } else {
            Err(FilterError::NonFinite)
        }
    }
}

/// A process model with a transition density: $\log p(x' \mid x, u)$.
///
/// The capability the histogram filter needs: it evaluates the density between every pair of
/// cells it visits. The state is unconstrained, so a cell index (`usize`) works as well as a
/// vector; the density's scalar type is the associated [`Scalar`](Self::Scalar).
///
/// There is no blanket impl from [`GaussianProcess`]. On a manifold, the density of
/// $f(x, u) \boxplus w$ at $x'$ is only approximately the tangent Gaussian at
/// $x' \boxminus f(x, u)$: it ignores the Jacobian of $\boxplus$. A Gaussian model that wants the
/// approximation implements this trait itself and documents it.
///
/// # Examples
///
/// A three-mode machine that degrades one step at a time:
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{ProcessModel, TransitionDensity};
///
/// /// Healthy (0) → worn (1) → failed (2), with a 10 % chance of degrading per step.
/// struct Wear;
///
/// impl ProcessModel<usize> for Wear {
///     type Input = ();
/// }
///
/// impl TransitionDensity<usize> for Wear {
///     type Scalar = f64;
///     fn log_transition(&self, next: &usize, state: &usize, _input: &()) -> Result<f64, FilterError> {
///         let probability = match (*state, *next) {
///             (2, 2) => 1.0,
///             (from, to) if to == from => 0.9,
///             (from, to) if to == from + 1 => 0.1,
///             _ => 0.0,
///         };
///         Ok(f64::ln(probability))
///     }
/// }
///
/// assert_eq!(Wear.log_transition(&1, &0, &())?, 0.1_f64.ln());
/// assert_eq!(Wear.log_transition(&0, &1, &())?, f64::NEG_INFINITY);
/// # Ok::<(), FilterError>(())
/// ```
pub trait TransitionDensity<X>: ProcessModel<X> {
    /// The scalar type of the log-density, e.g. `f32` or `f64`.
    type Scalar: RealField;

    /// The log transition density.
    ///
    /// ```math
    /// \log p(x' \mid x, u)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `next` - The next state $x'$.
    /// * `state` - The current state $x$.
    /// * `input` - The input $u$.
    ///
    /// # Returns
    ///
    /// $\log p(x' \mid x, u)$; $-\infty$ for an impossible transition.
    ///
    /// # Errors
    ///
    /// A [`FilterError`] if the density cannot be evaluated, for example
    /// [`FilterError::NonFinite`] for a NaN parameter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::{ProcessModel, TransitionDensity};
    /// /// Stays put with probability 0.8, else moves to the other of two cells.
    /// struct Flip;
    /// # impl ProcessModel<usize> for Flip {
    /// #     type Input = ();
    /// # }
    /// impl TransitionDensity<usize> for Flip {
    ///     type Scalar = f64;
    ///     fn log_transition(&self, next: &usize, state: &usize, _input: &()) -> Result<f64, FilterError> {
    ///         Ok(if next == state { 0.8_f64.ln() } else { 0.2_f64.ln() })
    ///     }
    /// }
    ///
    /// let total: f64 = (0..2).map(|next| Flip.log_transition(&next, &0, &()).map(f64::exp)).sum::<Result<_, _>>()?;
    /// assert!((total - 1.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn log_transition(&self, next: &X, state: &X, input: &Self::Input) -> Result<Self::Scalar, FilterError>;
}

/// A measurement model with a likelihood: $\log p(z \mid x)$.
///
/// The capability the particle, histogram and Rao-Blackwellized filters need to weight a state
/// by a measurement. Densities are always in log space: products of small likelihoods underflow
/// to zero within a few dozen steps otherwise.
///
/// Every [`GaussianMeasurement`] already is one, through a blanket impl on the residual
/// $r = z \boxminus h(x)$:
///
/// ```math
/// \log p(z \mid x) = -\tfrac{1}{2}\left( r^\top R^{-1} r + \log \lvert 2\pi R \rvert \right),
/// \qquad r = z \boxminus h(x)
/// ```
///
/// $R$ is symmetrized first, as the Gaussian filters do with $S$. A finite residual so far out that
/// $r^\top R^{-1} r$ overflows the scalar has a likelihood of zero: the result is $-\infty$, not an
/// error, so one distant particle does not fail a particle filter's update.
///
/// A model with non-Gaussian noise (counts, outliers, several peaks) implements it directly.
///
/// # Examples
///
/// A Poisson count of events at rate $x$:
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{Likelihood, MeasurementModel};
/// use estimate::nalgebra::Vector1;
///
/// /// z ~ Poisson(x).
/// struct Counts;
///
/// impl MeasurementModel<Vector1<f64>> for Counts {
///     type Z = u32;
/// }
///
/// impl Likelihood<Vector1<f64>> for Counts {
///     type Scalar = f64;
///     /// log p(z | λ) = z log λ − λ − log z!
///     fn log_likelihood(&self, state: &Vector1<f64>, count: &u32) -> Result<f64, FilterError> {
///         let rate = state.x;
///         let log_factorial: f64 = (1..=*count).map(|k| f64::from(k).ln()).sum();
///         Ok(f64::from(*count) * rate.ln() - rate - log_factorial)
///     }
/// }
///
/// // Two events are more likely at rate 2 than at rate 10.
/// let near = Counts.log_likelihood(&Vector1::new(2.0), &2)?;
/// let far = Counts.log_likelihood(&Vector1::new(10.0), &2)?;
/// assert!(near > far);
/// # Ok::<(), FilterError>(())
/// ```
pub trait Likelihood<X>: MeasurementModel<X> {
    /// The scalar type of the log-likelihood, e.g. `f32` or `f64`.
    type Scalar: RealField;

    /// The log-likelihood of a measurement.
    ///
    /// ```math
    /// \log p(z \mid x)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x$.
    /// * `measurement` - The measurement $z$.
    ///
    /// # Returns
    ///
    /// $\log p(z \mid x)$; $-\infty$ for an impossible measurement.
    ///
    /// # Errors
    ///
    /// For the Gaussian blanket impl, [`FilterError::NotPositiveDefinite`] if $R$ is not
    /// positive definite, and [`FilterError::NonFinite`] if $R$ or the residual $z \boxminus h(x)$
    /// holds a NaN or $\pm\infty$, or if the result is a NaN or $+\infty$.
    ///
    /// # Examples
    ///
    /// A [`GaussianMeasurement`] has a likelihood through the blanket impl:
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::{LinearMeasurement, Likelihood};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// // z = x + v, v ~ N(0, 1).
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let log_likelihood = sensor.log_likelihood(&Vector1::new(0.0), &Vector1::new(0.0))?;
    /// assert!((log_likelihood + 0.5 * (2.0 * core::f64::consts::PI).ln()).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn log_likelihood(&self, state: &X, measurement: &Self::Z) -> Result<Self::Scalar, FilterError>;
}

impl<T, X, H> Likelihood<X> for H
where
    T: RealField,
    X: Manifold<Scalar = T>,
    H: GaussianMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
{
    type Scalar = T;

    /// log p(z | x) = −½ (rᵀ R⁻¹ r + log |2π R|), r = z ⊟ h(x).
    fn log_likelihood(&self, state: &X, measurement: &H::Z) -> Result<T, FilterError> {
        let predicted = self.observe(state);
        let measurement_noise = self.measurement_noise(state);
        check_finite(measurement_noise.iter())?;
        let residual = measurement.boxminus(&predicted);
        check_finite(residual.iter())?;
        let cholesky = Cholesky::new(symmetrize(&measurement_noise)).ok_or(FilterError::NotPositiveDefinite)?;
        let Some(squared_distance) = squared_mahalanobis(&residual, &cholesky) else {
            // The residual is finite, so its distance overflowed: exp(−½ rᵀ R⁻¹ r) is zero.
            return Ok(nalgebra::convert(f64::NEG_INFINITY));
        };
        let log_2pi = T::two_pi().ln();
        // m log 2π, summed rather than multiplied so that m (a usize) needs no cast.
        let m_log_2pi = (0..<H::Z as Manifold>::Dim::DIM).fold(T::zero(), |sum, _| sum + log_2pi.clone());
        let half: T = nalgebra::convert(0.5);
        let log_likelihood = -half * (squared_distance + cholesky.ln_determinant() + m_log_2pi);
        if log_likelihood.is_finite() {
            Ok(log_likelihood)
        } else {
            Err(FilterError::NonFinite)
        }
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
pub struct LinearProcess<T: RealField, N: DimName, U: DimName>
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

impl<T: RealField, N: DimName, U: DimName> LinearProcess<T, N, U>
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
    /// [`FilterError::NonFinite`] if any entry is a NaN or $\pm\infty$.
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

impl<T: RealField, N: DimName, U: DimName> ProcessModel<OVector<T, N>> for LinearProcess<T, N, U>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N> + Allocator<N, U> + Allocator<U>,
{
    type Input = OVector<T, U>;
}

impl<T: RealField, N: DimName, U: DimName> GaussianProcess<OVector<T, N>> for LinearProcess<T, N, U>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N> + Allocator<N, U> + Allocator<U>,
{
    /// $f(x, u) = F x + B u$.
    fn transition(&self, state: &OVector<T, N>, input: &OVector<T, U>) -> OVector<T, N> {
        &self.transition_matrix * state + &self.input_matrix * input
    }
    /// $Q$.
    fn process_noise(&self, _state: &OVector<T, N>, _input: &OVector<T, U>) -> OMatrix<T, N, N> {
        self.process_noise.clone()
    }
}

impl<T: RealField, N: DimName, U: DimName> LinearizeProcess<OVector<T, N>> for LinearProcess<T, N, U>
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
/// Implements [`GaussianMeasurement`] and [`LinearizeMeasurement`] with the exact $H$.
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
pub struct LinearMeasurement<T: RealField, M: DimName, N: DimName>
where
    DefaultAllocator: Allocator<M, N> + Allocator<M, M>,
{
    /// $H$, $m \times n$.
    observation_matrix: OMatrix<T, M, N>,
    /// $R$, $m \times m$.
    measurement_noise: OMatrix<T, M, M>,
}

impl<T: RealField, M: DimName, N: DimName> LinearMeasurement<T, M, N>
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
    /// [`FilterError::NonFinite`] if any entry is a NaN or $\pm\infty$.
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

impl<T: RealField, M: DimName, N: DimName> MeasurementModel<OVector<T, N>> for LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, N> + Allocator<M, M>,
{
    type Z = OVector<T, M>;
}

impl<T: RealField, M: DimName, N: DimName> GaussianMeasurement<OVector<T, N>> for LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, N> + Allocator<M, M>,
{
    /// $h(x) = H x$.
    fn observe(&self, state: &OVector<T, N>) -> OVector<T, M> {
        &self.observation_matrix * state
    }
    /// $R$.
    fn measurement_noise(&self, _state: &OVector<T, N>) -> OMatrix<T, M, M> {
        self.measurement_noise.clone()
    }
}

impl<T: RealField, M: DimName, N: DimName> LinearizeMeasurement<OVector<T, N>> for LinearMeasurement<T, M, N>
where
    DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, N> + Allocator<M, M>,
{
    /// $H$, exactly.
    fn observation_jacobian(&self, _state: &OVector<T, N>) -> Result<OMatrix<T, M, N>, FilterError> {
        Ok(self.observation_matrix.clone())
    }
}

/// `Ok` if every value is finite.
pub(crate) fn check_finite<'a, T: RealField>(mut values: impl Iterator<Item = &'a T>) -> Result<(), FilterError> {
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
    if !nominal.boxminus(&nominal).iter().all(T::is_finite) {
        return Err(FilterError::NonFinite);
    }
    let mut jacobian = OMatrix::<T, Y::Dim, X::Dim>::zeros();
    for (column_index, mut column) in jacobian.column_iter_mut().enumerate() {
        // ε e_j
        let step = Tangent::<X>::from_fn(|row, _| {
            if row == column_index {
                epsilon.clone()
            } else {
                T::zero()
            }
        });
        let forward = function(&state.boxplus(&step)).boxminus(&nominal);
        let backward = function(&state.boxplus(&(-step))).boxminus(&nominal);
        let derivative = (forward - backward) / two_epsilon.clone();
        if !derivative.iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        column.copy_from(&derivative);
    }
    Ok(jacobian)
}

/// A uniform integer on $[0, 2^{53})$, as an `f64` (exactly representable).
fn random_53_bits<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let bits = rng.next_u64() >> 11;
    let high = u32::try_from(bits >> 32).unwrap_or(0);
    let low = u32::try_from(bits & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

/// A uniform draw on $[0, 1)$ with 53 random bits.
///
/// The draws nearest one would round up to it in `f32`. They become the largest `T` below one,
/// $1 - \epsilon / 2$, which in `f64` is the largest draw anyway.
pub(crate) fn uniform<T: RealField, R: Rng + ?Sized>(rng: &mut R) -> T {
    let draw: T = nalgebra::convert(random_53_bits(rng) / 9_007_199_254_740_992.0);
    let half_epsilon = T::default_epsilon() * nalgebra::convert(0.5);
    draw.min(T::one() - half_epsilon)
}

/// A uniform draw on $(0, 1]$ with 53 random bits, so its logarithm is always finite.
pub(crate) fn uniform_open_closed<T: RealField, R: Rng + ?Sized>(rng: &mut R) -> T {
    // (k + 1) / 2⁵³ for k uniform on [0, 2⁵³).
    nalgebra::convert((random_53_bits(rng) + 1.0) / 9_007_199_254_740_992.0)
}

/// A standard normal draw $\xi \sim \mathcal{N}(0, 1)$, by Box–Muller.
///
/// ```math
/// \xi = \sqrt{-2 \log u_1} \cos(2 \pi u_2), \qquad u_1, u_2 \sim \mathcal{U}(0, 1]
/// ```
pub(crate) fn standard_normal<T: RealField, R: Rng + ?Sized>(rng: &mut R) -> T {
    let first: T = uniform_open_closed(rng);
    let second: T = uniform_open_closed(rng);
    let two: T = nalgebra::convert(2.0);
    (-two * first.ln()).sqrt() * (T::two_pi() * second).cos()
}

/// A lower-triangular $L$ with $L L^\top = A$, for a symmetric positive semi-definite $A$.
///
/// Plain Cholesky fails on a singular $A$, and rank-deficient process noise is common (white-noise
/// acceleration has rank one). Here a pivot within rounding of zero leaves its column of $L$ at zero
/// instead. Each pivot is compared with its own $A_{ii}$, not with the largest, so what counts as zero
/// does not depend on the units of the components. An asymmetric $A$ stands for its symmetric part.
///
/// # Errors
///
/// [`FilterError::NotPositiveDefinite`] if $A$ is not positive semi-definite: a negative variance, a
/// covariance beside a zero variance, or a correlation matrix that is indefinite by more than rounding
/// error. [`FilterError::NonFinite`] for a NaN or infinite entry.
pub(crate) fn semidefinite_cholesky<T: RealField, N: DimName>(
    matrix: &OMatrix<T, N, N>,
) -> Result<OMatrix<T, N, N>, FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    let symmetric = symmetrize(matrix);
    // The usual case. The error of a pivot, relative to its Aᵢᵢ, is about ε over the smallest relative
    // pivot before it, so if all are above √ε then none is a rounding error.
    let clear_of_rounding = T::default_epsilon().sqrt();
    if let Some(cholesky) = Cholesky::new(symmetric.clone()) {
        let factor = cholesky.unpack();
        let positive_definite = (0..N::DIM).all(|index| {
            matches!(
                (factor.get((index, index)), symmetric.get((index, index))),
                (Some(root), Some(variance))
                    if root.clone().powi(2) > clear_of_rounding.clone() * variance.clone()
            )
        });
        if positive_definite {
            return Ok(factor);
        }
    }
    pivoted_cholesky(&symmetric)
}

/// [`semidefinite_cholesky`] for a symmetric matrix that may be singular.
///
/// ```math
/// C_{ij} = \frac{A_{ij}}{\sqrt{A_{ii} A_{jj}}}, \qquad C = B B^\top, \qquad
/// L = \operatorname{diag}\left(\sqrt{A_{ii}}\right) B Q
/// ```
///
/// $B$ comes from eliminating the largest pivot of the correlation matrix $C$ first. In the given
/// order, a pivot's error grows with the inverse of the pivots before it, so with two nearly dependent
/// rows a singular matrix looks indefinite. The rotation $Q$ then makes the factor lower triangular.
fn pivoted_cholesky<T: RealField, N: DimName>(symmetric: &OMatrix<T, N, N>) -> Result<OMatrix<T, N, N>, FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    let tolerance = correlation_tolerance::<T, N>();
    let mut residual = correlation_matrix(symmetric)?;
    let mut factor = OMatrix::<T, N, N>::zeros();
    for _ in 0..N::DIM {
        if eliminate_largest_pivot(&mut residual, &mut factor, &tolerance).is_none() {
            break;
        }
    }
    check_eliminated(&residual, &tolerance)?;
    rotate_to_lower_triangular(&mut factor, &tolerance);
    for (index, mut row) in factor.row_iter_mut().enumerate() {
        if let Some(variance) = symmetric.get((index, index)) {
            row.scale_mut(variance.clone().sqrt());
        }
    }
    Ok(factor)
}

/// $16 n \varepsilon$: the rounding error to expect in an $n \times n$ correlation matrix and its
/// pivots.
///
/// A computed $G D G^\top$ with $D \succeq 0$ diagonal is off by a few $\varepsilon$ of
/// $\sqrt{A_{ii} A_{jj}}$ per term, by Cauchy–Schwarz, and so is each step of the elimination.
pub(crate) fn correlation_tolerance<T: RealField, N: DimName>() -> T {
    let sixteen_epsilon: T = T::default_epsilon() * nalgebra::convert::<f64, T>(16.0);
    (0..N::DIM).fold(T::zero(), |sum, _| sum + sixteen_epsilon.clone())
}

/// The correlation matrix of a covariance, which must be exactly symmetric.
///
/// ```math
/// C_{ij} = \frac{A_{ij}}{\sqrt{A_{ii} A_{jj}}}
/// ```
///
/// A component with zero variance has a zero row and column. It has no scale to judge its
/// covariances by, so they must be exactly zero.
///
/// # Errors
///
/// [`FilterError::NonFinite`] for a NaN or infinite entry, and [`FilterError::NotPositiveDefinite`]
/// for a negative variance or a covariance beside a zero variance.
pub(crate) fn correlation_matrix<T: RealField, N: DimName>(
    covariance: &OMatrix<T, N, N>,
) -> Result<OMatrix<T, N, N>, FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    check_finite(covariance.iter())?;
    let mut correlation = covariance.clone();
    for index in 0..N::DIM {
        let variance = covariance.get((index, index)).cloned().unwrap_or_else(T::zero);
        if variance < T::zero() {
            return Err(FilterError::NotPositiveDefinite);
        }
        let deviation = variance.sqrt();
        if let Some(mut row) = correlation.row_iter_mut().nth(index) {
            if deviation.is_zero() {
                if row.iter().all(T::is_zero) {
                    continue;
                }
                return Err(FilterError::NotPositiveDefinite);
            }
            row.unscale_mut(deviation.clone());
        }
        if let Some(mut column) = correlation.column_iter_mut().nth(index) {
            column.unscale_mut(deviation);
        }
        if let Some(diagonal) = correlation.get_mut((index, index)) {
            *diagonal = T::one();
        }
    }
    // |Aᵢⱼ| ≤ √(Aᵢᵢ Aⱼⱼ) for a covariance, so a quotient that overflows does not belong to one.
    if correlation.iter().all(T::is_finite) {
        Ok(correlation)
    } else {
        Err(FilterError::NotPositiveDefinite)
    }
}

/// One step of a Cholesky factorization with diagonal pivoting.
///
/// ```math
/// p = \arg\max_i S_{ii}, \qquad b = \frac{S e_p}{\sqrt{S_{pp}}}, \qquad S \leftarrow S - b b^\top
/// ```
///
/// $b$ becomes column $p$ of `factor`, and row and column $p$ of the residual $S$ become exactly
/// zero. Returns $p$, or `None`, with nothing changed, once no pivot is above `null_below`.
pub(crate) fn eliminate_largest_pivot<T: RealField, N: DimName>(
    residual: &mut OMatrix<T, N, N>,
    factor: &mut OMatrix<T, N, N>,
    null_below: &T,
) -> Option<usize>
where
    DefaultAllocator: Allocator<N, N>,
{
    let mut largest = null_below.clone();
    let mut pivot = None;
    for (index, column) in residual.column_iter().enumerate() {
        if let Some(diagonal) = column.get(index)
            && *diagonal > largest
        {
            largest = diagonal.clone();
            pivot = Some(index);
        }
    }
    let index = pivot?;
    let mut direction = factor.column_iter_mut().nth(index)?;
    direction.copy_from(&residual.column_iter().nth(index)?);
    direction.unscale_mut(largest.sqrt());
    residual.ger(-T::one(), &direction, &direction, T::one());
    residual.column_iter_mut().nth(index)?.fill(T::zero());
    residual.row_iter_mut().nth(index)?.fill(T::zero());
    Some(index)
}

/// What the elimination leaves of a positive semi-definite matrix is zero up to rounding, off the
/// diagonal as well as on it.
///
/// # Errors
///
/// [`FilterError::NotPositiveDefinite`] if an entry is larger than `tolerance`.
pub(crate) fn check_eliminated<T: RealField, N: DimName>(
    residual: &OMatrix<T, N, N>,
    tolerance: &T,
) -> Result<(), FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    // Written so that a NaN, from an entry too large to square, fails.
    if residual.iter().all(|entry| entry.clone().abs() <= *tolerance) {
        Ok(())
    } else {
        Err(FilterError::NotPositiveDefinite)
    }
}

/// Rotates the columns of $B$ until it is lower triangular, which leaves $B B^\top$ as it was.
///
/// An entry above the diagonal within `tolerance` of zero is dropped rather than rotated away, so
/// that the column of a null pivot stays zero.
fn rotate_to_lower_triangular<T: RealField, N: DimName>(factor: &mut OMatrix<T, N, N>, tolerance: &T)
where
    DefaultAllocator: Allocator<N, N>,
{
    for row in 0..N::DIM {
        let mut columns = factor.column_iter_mut().skip(row);
        let Some(mut diagonal_column) = columns.next() else {
            return;
        };
        for mut column in columns {
            let (Some(diagonal), Some(above)) = (diagonal_column.get(row).cloned(), column.get_mut(row)) else {
                return;
            };
            if above.clone().abs() <= *tolerance {
                *above = T::zero();
                continue;
            }
            let radius = (diagonal.clone() * diagonal.clone() + above.clone() * above.clone()).sqrt();
            let (cosine, sine) = (diagonal / radius.clone(), above.clone() / radius);
            for (kept, cancelled) in diagonal_column.iter_mut().zip(column.iter_mut()) {
                let (first, second) = (kept.clone(), cancelled.clone());
                *kept = cosine.clone() * first.clone() + sine.clone() * second.clone();
                *cancelled = cosine.clone() * second - sine.clone() * first;
            }
            // Exactly zero, not a rounding error away from it.
            if let Some(above) = column.get_mut(row) {
                *above = T::zero();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use nalgebra::{
        Cholesky, Const, Matrix1, Matrix2, Matrix3, Matrix4, Matrix6, RealField, SMatrix, Vector1, Vector2, Vector3,
        Vector4, Vector6,
    };
    use proptest::prelude::*;

    use nalgebra::{Matrix1x2, Matrix2x1};
    use rand_pcg::Pcg64Mcg;

    use super::{
        GaussianMeasurement, GaussianProcess, Likelihood, LinearMeasurement, LinearProcess, LinearizeMeasurement,
        LinearizeProcess, MeasurementModel, ProcessModel, SampleProcess, TransitionDensity, standard_normal, uniform,
        uniform_open_closed,
    };
    use crate::FilterError;
    use crate::filter::{Filter, Update};
    use crate::manifold::so3::{Right, So3};
    use crate::manifold::{Manifold, Tangent};
    use crate::particle::{Particle, ParticleFilter};
    use crate::test_models::{StuckRng, scalar};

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

    /// Sample mean and covariance of the tangent residuals `x' ⊟ f(x, u)` over many draws.
    fn residual_moments<X, P>(
        model: &P,
        state: &X,
        input: &P::Input,
        draws: u32,
    ) -> (Tangent<X>, nalgebra::OMatrix<f64, X::Dim, X::Dim>)
    where
        X: Manifold<Scalar = f64>,
        P: GaussianProcess<X>,
        nalgebra::DefaultAllocator:
            nalgebra::allocator::Allocator<X::Dim> + nalgebra::allocator::Allocator<X::Dim, X::Dim>,
    {
        let mut rng = Pcg64Mcg::new(0x5EED);
        let predicted = model.transition(state, input);
        let mut sum = Tangent::<X>::zeros();
        let mut outer = nalgebra::OMatrix::<f64, X::Dim, X::Dim>::zeros();
        for _ in 0..draws {
            let residual = model.sample(state, input, &mut rng).unwrap().boxminus(&predicted);
            outer.ger(1.0, &residual, &residual, 1.0);
            sum += residual;
        }
        let count = f64::from(draws);
        let mean = sum / count;
        let mut covariance = outer / count;
        covariance.ger(-1.0, &mean, &mean, 1.0);
        (mean, covariance)
    }

    /// x' = x ⊞ ω Δt on SO(3), with a diagonal Q.
    struct NoisyGyro;
    impl ProcessModel<So3<f64, Right>> for NoisyGyro {
        type Input = Vector3<f64>;
    }
    impl GaussianProcess<So3<f64, Right>> for NoisyGyro {
        fn transition(&self, state: &So3<f64, Right>, rotation: &Vector3<f64>) -> So3<f64, Right> {
            state.boxplus(rotation)
        }
        fn process_noise(&self, _x: &So3<f64, Right>, _rotation: &Vector3<f64>) -> Matrix3<f64> {
            Matrix3::from_diagonal(&Vector3::new(0.01, 0.02, 0.04))
        }
    }

    #[test]
    fn gaussian_samples_have_mean_zero_and_covariance_q_on_rn() {
        let process_noise = Matrix2::new(2.0, 0.6, 0.6, 1.0);
        let model = LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), Matrix2x1::zeros(), process_noise).unwrap();
        let (mean, covariance) = residual_moments(&model, &Vector2::new(1.0, -2.0), &Vector1::zeros(), 40_000);
        // Standard error of each moment is about √(Q/N) ≈ 0.007; allow 5σ.
        assert!(mean.norm() < 0.04, "mean {mean}");
        assert!(
            (covariance - process_noise).abs().max() < 0.05,
            "covariance vs {process_noise}"
        );
    }

    #[test]
    fn gaussian_samples_have_mean_zero_and_covariance_q_on_so3() {
        // Start near θ = π so the draws cross the antipodal wrap.
        let attitude = So3::<f64, Right>::from_rotation_vector(&Vector3::new(0.0, 0.0, PI - 0.05));
        let (mean, covariance) = residual_moments(&NoisyGyro, &attitude, &Vector3::new(0.0, 0.0, 0.02), 40_000);
        assert!(mean.norm() < 0.005, "mean {mean}");
        let expected = Matrix3::from_diagonal(&Vector3::new(0.01, 0.02, 0.04));
        assert!((covariance - expected).abs().max() < 0.002, "covariance vs {expected}");
    }

    #[test]
    fn rank_deficient_process_noise_samples_along_its_range() {
        // White-noise acceleration: Q = g gᵀ σ², rank one.
        let gain = Vector2::new(0.5_f64, 1.0);
        let model =
            LinearProcess::new(Matrix2::<f64>::identity(), Matrix2x1::zeros(), gain * gain.transpose()).unwrap();
        let mut rng = Pcg64Mcg::new(3);
        for _ in 0..100 {
            let draw = model.sample(&Vector2::zeros(), &Vector1::zeros(), &mut rng).unwrap();
            // Every draw is a multiple of g.
            assert!((draw.x - 0.5 * draw.y).abs() < 1e-12, "{draw}");
        }
    }

    #[test]
    fn sampling_is_reproducible_from_a_seed() {
        let model = LinearProcess::new(Matrix2::<f64>::identity(), Matrix2x1::zeros(), Matrix2::identity()).unwrap();
        let draws = |seed| {
            let mut rng = Pcg64Mcg::new(seed);
            (0..10)
                .map(|_| model.sample(&Vector2::zeros(), &Vector1::zeros(), &mut rng).unwrap())
                .collect::<std::vec::Vec<_>>()
        };
        assert_eq!(draws(11), draws(11));
        assert_ne!(draws(11), draws(12));
    }

    #[test]
    fn indefinite_or_nan_process_noise_is_an_error() {
        let mut rng = Pcg64Mcg::new(1);
        let indefinite = LinearProcess::new(
            Matrix2::identity(),
            Matrix2x1::zeros(),
            Matrix2::new(1.0, 0.0, 0.0, -1.0),
        )
        .unwrap();
        assert_eq!(
            indefinite.sample(&Vector2::zeros(), &Vector1::zeros(), &mut rng),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(
            Broken.sample(&Vector1::new(2.0), &(), &mut rng),
            Err(FilterError::NonFinite)
        );
    }

    #[test]
    fn semidefinite_cholesky_reconstructs() {
        let factor = Matrix3::new(2.0, 0.0, 0.0, 0.5, 1.0, 0.0, -1.0, 0.3, 0.7);
        let matrix = factor * factor.transpose();
        let recovered = super::semidefinite_cholesky(&matrix).unwrap();
        assert!((recovered * recovered.transpose() - matrix).norm() < 1e-12);
        assert_eq!(
            super::semidefinite_cholesky(&Matrix1::new(f64::NAN)),
            Err(FilterError::NonFinite)
        );
        assert_eq!(super::semidefinite_cholesky(&Matrix1::new(0.0)), Ok(Matrix1::new(0.0)));
    }

    /// A zero variance with a covariance beside it, a correlation above one and a negative variance:
    /// none is a covariance, however small the offending entry is next to the largest one (#117).
    #[test]
    fn semidefinite_cholesky_rejects_indefinite_matrices() {
        for indefinite in [
            Matrix2::new(0.0, 1.0, 1.0, 0.0),
            Matrix2::new(0.0, 10.0, 10.0, 1.0),
            Matrix2::new(1.0, 10.0, 10.0, 0.0),
            Matrix2::new(1.0, 2.0, 2.0, 1.0),
            Matrix2::new(1e-12, 2e-6, 2e-6, 1.0),
            Matrix2::new(1.0, 0.0, 0.0, -1e-20),
            Matrix2::new(1e-300, 1e300, 1e300, 1.0),
        ] {
            assert_eq!(
                super::semidefinite_cholesky(&indefinite),
                Err(FilterError::NotPositiveDefinite),
                "{indefinite}"
            );
        }
        let negative = Matrix2::from_diagonal(&Vector2::new(100.0_f32, -3e-4));
        assert_eq!(
            super::semidefinite_cholesky(&negative),
            Err(FilterError::NotPositiveDefinite)
        );

        let model = LinearProcess::new(
            Matrix2::identity(),
            Matrix2x1::zeros(),
            Matrix2::new(0.0, 1.0, 1.0, 0.0),
        )
        .unwrap();
        assert_eq!(
            model.sample(&Vector2::zeros(), &Vector1::zeros(), &mut Pcg64Mcg::new(42)),
            Err(FilterError::NotPositiveDefinite)
        );
    }

    /// Position in metres beside attitude in radians, in `f32`: the small variances are data, not
    /// rounding error (#117).
    #[test]
    fn semidefinite_cholesky_keeps_variances_of_every_scale() {
        let variances = Vector6::new(100.0_f32, 100.0, 100.0, 1e-4, 1e-4, 1e-4);
        assert_eq!(
            super::semidefinite_cholesky(&Matrix6::from_diagonal(&variances)),
            Ok(Matrix6::from_diagonal(&variances.map(f32::sqrt)))
        );
        let variances = Vector3::new(1e-30, 0.0, 1e30);
        assert_eq!(
            super::semidefinite_cholesky(&Matrix3::from_diagonal(&variances)),
            Ok(Matrix3::from_diagonal(&variances.map(f64::sqrt)))
        );
    }

    /// An asymmetric matrix means its symmetric part, as in the covariance form (#117).
    #[test]
    fn semidefinite_cholesky_uses_both_triangles() {
        assert_eq!(
            super::semidefinite_cholesky(&Matrix2::new(1.0, 5.0, 0.0, 1.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        let symmetric = super::semidefinite_cholesky(&Matrix2::new(1.0, 0.25, 0.25, 1.0));
        assert!(symmetric.is_ok());
        assert_eq!(
            super::semidefinite_cholesky(&Matrix2::new(1.0, 0.5, 0.0, 1.0)),
            symmetric
        );
        assert_eq!(
            super::semidefinite_cholesky(&Matrix2::new(1.0, 0.0, 0.5, 1.0)),
            symmetric
        );
    }

    #[test]
    fn semidefinite_cholesky_of_singular_matrices() {
        let empty = SMatrix::<f64, 0, 0>::zeros();
        assert_eq!(super::semidefinite_cholesky(&empty), Ok(empty));
        assert_eq!(
            super::semidefinite_cholesky(&Matrix3::zeros()),
            Ok(Matrix3::<f64>::zeros())
        );
        // White-noise acceleration, whose products are rounded: some of the second pivots come out
        // slightly above zero and some below, and the second column stays zero all the same.
        for step in 1..=200_u16 {
            let time_step = f32::from(step) * 1.3e-3;
            let gain = Vector2::new(0.5 * time_step * time_step, time_step);
            let factor = super::semidefinite_cholesky(&(gain * 0.3 * gain.transpose())).unwrap();
            let expected = gain * 0.3_f32.sqrt();
            assert_eq!(factor.column(1), Vector2::zeros(), "time step {time_step}");
            assert!((factor.column(0) - expected).component_div(&expected).amax() < 1e-6);
        }
        // Three rows of rank two, the first two alike to 1e-7. Eliminating them in order would divide
        // the rounding error of the third pivot by 1e-14.
        let gain = SMatrix::<f64, 3, 2>::new(1.0, 0.0, 1.0, 1e-7, 0.0, 1.0);
        let matrix = gain * gain.transpose();
        let factor = super::semidefinite_cholesky(&matrix).unwrap();
        assert!((factor * factor.transpose() - matrix).amax() < 1e-14);
    }

    /// The entry of $L L^\top - A$ that is largest next to its $\sqrt{A_{ii} A_{jj}}$.
    fn relative_error<T: RealField, const N: usize>(factor: &SMatrix<T, N, N>, matrix: &SMatrix<T, N, N>) -> T {
        let deviations = matrix.diagonal().map(T::sqrt);
        (factor * factor.transpose() - matrix)
            .component_div(
                &(&deviations * deviations.transpose()).map(|scale| if scale.is_zero() { T::one() } else { scale }),
            )
            .amax()
    }

    /// Factors $G G^\top$, with `rank` columns in $G$, and checks that the result is a square root of it.
    fn check_square_root<T: RealField, const N: usize>(
        gain: &SMatrix<f64, N, N>,
        rank: usize,
        units: [i32; N],
    ) -> Result<(), TestCaseError> {
        let gain = SMatrix::<T, N, N>::from_fn(|row, column| {
            let kept = if column < rank { gain[(row, column)] } else { 0.0 };
            nalgebra::convert(kept * 10.0_f64.powi(units[row]))
        });
        let matrix = &gain * gain.transpose();
        let factor = super::semidefinite_cholesky(&matrix)?;
        for row in 0..N {
            prop_assert!(factor[(row, row)] >= T::zero());
            for column in (row..N).skip(1) {
                prop_assert!(factor[(row, column)].is_zero(), "{factor}");
            }
        }
        // What is dropped as null is within the tolerance; the arithmetic adds a little.
        let bound = super::correlation_tolerance::<T, Const<N>>() * nalgebra::convert(2.0);
        let error = relative_error(&factor, &matrix);
        prop_assert!(error <= bound, "{error} for {matrix}");
        Ok(())
    }

    proptest! {
        /// Every rank, any units, and rows that are nearly dependent, which rounding turns into
        /// slightly indefinite matrices.
        #[test]
        fn semidefinite_cholesky_reconstructs_every_rank(
            entries in prop::array::uniform::<_, 25>(-1.0..1.0_f64),
            rank in 0..=5_usize,
            closeness in -9..=0_i32,
            units in prop::array::uniform5(-6..=6_i32),
        ) {
            let mut gain = SMatrix::<f64, 5, 5>::from_column_slice(&entries);
            let near = gain.row(0) + gain.row(2) * 10.0_f64.powi(closeness);
            gain.set_row(2, &near);
            check_square_root::<f64, 5>(&gain, rank, units)?;
            check_square_root::<f32, 5>(&gain, rank, units)?;
        }

        /// A change of units changes the factor by the same units, to the last bit when they are
        /// powers of two.
        #[test]
        fn semidefinite_cholesky_does_not_depend_on_units(
            entries in prop::array::uniform4(prop::array::uniform4(-1.0..1.0_f64)),
            rank in 0..=4_usize,
            units in prop::array::uniform4(-60..=60_i32),
        ) {
            let gain = SMatrix::<f64, 4, 4>::from_fn(|row, column| if column < rank { entries[row][column] } else { 0.0 });
            let units = SMatrix::<f64, 4, 4>::from_diagonal(&Vector4::from(units.map(|unit| 2.0_f64.powi(unit))));
            let matrix = gain * gain.transpose();
            let factor = super::semidefinite_cholesky(&matrix)?;
            prop_assert_eq!(super::semidefinite_cholesky(&(units * matrix * units))?, units * factor);
        }

        /// Both ways to factor a positive definite matrix give its one lower-triangular root, so a
        /// draw does not jump where they meet.
        #[test]
        fn pivoted_cholesky_matches_cholesky(entries in prop::array::uniform::<_, 16>(-1.0..1.0_f64)) {
            let gain = SMatrix::<f64, 4, 4>::from_column_slice(&entries);
            let matrix = gain * gain.transpose() + SMatrix::identity() * 0.1;
            let plain = Cholesky::new(matrix).unwrap().l();
            prop_assert!((super::pivoted_cholesky(&matrix)? - plain).amax() < 1e-13);
            prop_assert!((super::semidefinite_cholesky(&matrix)? - plain).amax() < 1e-13);
        }

        /// A correlation matrix is accepted exactly when it has no clearly negative eigenvalue, in any
        /// units.
        #[test]
        fn semidefinite_cholesky_rejects_every_indefinite_matrix(
            correlations in prop::array::uniform6(-1.2..1.2_f64),
            units in prop::array::uniform4(-6..=6_i32),
        ) {
            let [a, b, c, d, e, f] = correlations;
            let correlation = Matrix4::new(1.0, a, b, c, a, 1.0, d, e, b, d, 1.0, f, c, e, f, 1.0);
            let smallest = correlation.symmetric_eigenvalues().min();
            prop_assume!(smallest.abs() > 1e-4);
            let units = Matrix4::from_diagonal(&Vector4::from(units.map(|unit| 10.0_f64.powi(unit))));
            let matrix = units * correlation * units;
            prop_assert_eq!(super::semidefinite_cholesky(&matrix).is_ok(), smallest > 0.0);
            let matrix = matrix.map(nalgebra::convert::<f64, f32>);
            prop_assert_eq!(super::semidefinite_cholesky(&matrix).is_ok(), smallest > 0.0);
        }

        #[test]
        fn gaussian_likelihood_matches_density(
            x in prop::array::uniform2(-3.0..3.0_f64),
            z in prop::array::uniform2(-3.0..3.0_f64),
            factor in prop::array::uniform4(-1.0..1.0_f64),
        ) {
            let factor = Matrix2::from_column_slice(&factor);
            let measurement_noise = factor * factor.transpose() + Matrix2::identity() * 0.1;
            let sensor = LinearMeasurement::new(Matrix2::new(1.0, 0.5, 0.0, 2.0), measurement_noise)?;
            let (state, measurement) = (Vector2::from(x), Vector2::from(z));
            let residual = measurement - sensor.observation_matrix() * state;
            let expected = -0.5
                * ((residual.transpose() * measurement_noise.try_inverse().unwrap() * residual).x
                    + (measurement_noise * 2.0 * PI).determinant().ln());
            prop_assert!((sensor.log_likelihood(&state, &measurement)? - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn gaussian_likelihood_errors() {
        let indefinite = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(-1.0)).unwrap();
        assert_eq!(
            indefinite.log_likelihood(&Vector2::zeros(), &Vector1::new(0.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(
            Broken.log_likelihood(&Vector1::new(-1.0), &Vector1::new(0.0)),
            Err(FilterError::NonFinite)
        );
    }

    /// $R^{-1} r$ overflows here, but $r^\top R^{-1} r$ does not.
    #[test]
    fn gaussian_likelihood_is_finite_where_the_weighted_residual_overflows() {
        let double = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1e-315_f64)).unwrap();
        let log_likelihood = double.log_likelihood(&Vector1::new(0.0), &Vector1::new(1e-4)).unwrap();
        assert!((log_likelihood / -0.5e307 - 1.0).abs() < 1e-6, "{log_likelihood}");
        let single = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1e-42_f32)).unwrap();
        let log_likelihood = single.log_likelihood(&Vector1::new(0.0), &Vector1::new(0.01)).unwrap();
        assert!((log_likelihood / -0.5e38 - 1.0).abs() < 1e-2, "{log_likelihood}");
    }

    /// A finite residual whose squared distance is past the largest float has likelihood zero.
    #[test]
    fn gaussian_likelihood_of_an_impossibly_distant_measurement_is_zero() {
        let single = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1e-20_f32)).unwrap();
        assert_eq!(
            single.log_likelihood(&Vector1::new(0.0), &Vector1::new(1e10)),
            Ok(f32::NEG_INFINITY)
        );
        // L⁻¹ r overflows in its first row. The second row then computes ∞ − ∞, or 0 · ∞ when L is
        // diagonal: both are NaN.
        for correlated in [1e-151, 0.0] {
            let measurement_noise = Matrix2::new(1e-300, correlated, correlated, 1.0);
            let double = LinearMeasurement::new(Matrix2::identity(), measurement_noise).unwrap();
            for measurement in [
                Vector2::new(1e200, 1e200),
                Vector2::new(-1e200, 0.0),
                Vector2::new(1e10, 0.0),
            ] {
                assert_eq!(
                    double.log_likelihood(&Vector2::zeros(), &measurement),
                    Ok(f64::NEG_INFINITY),
                    "{measurement_noise} {measurement}"
                );
            }
        }
    }

    /// $-\infty$ is only for finite inputs: a NaN or $\pm\infty$ in $x$, $z$, $h(x)$ or $R$ is an error.
    #[test]
    fn gaussian_likelihood_of_non_finite_inputs_is_an_error() {
        /// $h(x) = 0$ with $R = x$.
        struct NoiseFromState;
        impl MeasurementModel<Vector1<f64>> for NoiseFromState {
            type Z = Vector1<f64>;
        }
        impl GaussianMeasurement<Vector1<f64>> for NoiseFromState {
            fn observe(&self, _state: &Vector1<f64>) -> Vector1<f64> {
                Vector1::new(0.0)
            }
            fn measurement_noise(&self, state: &Vector1<f64>) -> Matrix1<f64> {
                Matrix1::new(state.x)
            }
        }

        let sensor = LinearMeasurement::new(Matrix2::identity(), Matrix2::identity()).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (point, zero) = (Vector2::new(0.0, bad), Vector2::zeros());
            assert_eq!(sensor.log_likelihood(&point, &zero), Err(FilterError::NonFinite));
            assert_eq!(sensor.log_likelihood(&zero, &point), Err(FilterError::NonFinite));
            let state = Vector1::new(bad);
            assert_eq!(
                NoiseFromState.log_likelihood(&state, &Vector1::new(0.0)),
                Err(FilterError::NonFinite)
            );
        }
        // h(0) = ln 0 = −∞.
        assert_eq!(
            Broken.log_likelihood(&Vector1::new(0.0), &Vector1::new(0.0)),
            Err(FilterError::NonFinite)
        );
    }

    /// Both triangles of $R$ count, as in the Gaussian filters.
    #[test]
    fn gaussian_likelihood_symmetrizes_the_noise() {
        let log_likelihood = |measurement_noise| {
            LinearMeasurement::new(Matrix2::identity(), measurement_noise)?
                .log_likelihood(&Vector2::zeros(), &Vector2::new(1.0, -2.0))
        };
        let expected = log_likelihood(Matrix2::new(2.0, 0.25, 0.25, 1.0)).unwrap();
        assert_eq!(log_likelihood(Matrix2::new(2.0, 0.5, 0.0, 1.0)), Ok(expected));
        assert_eq!(log_likelihood(Matrix2::new(2.0, 0.0, 0.5, 1.0)), Ok(expected));
    }

    /// One particle too far away to represent gets weight zero; it does not fail the update.
    #[test]
    fn particle_filter_drops_an_impossibly_distant_particle() {
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1e-20_f32)).unwrap();
        let particles = [Particle::new(Vector1::new(1e10)), Particle::new(Vector1::new(0.0))];
        let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(1))
            .unwrap()
            .with_resample_threshold(0.0)
            .unwrap();
        filter.update(&sensor, &Vector1::new(0.0)).unwrap();
        assert_eq!(filter.belief()[0].log_weight, f32::NEG_INFINITY);
        assert_eq!(filter.belief()[1].log_weight, 0.0);
    }

    /// When every particle is that far away the filter reports it, and keeps its particles.
    #[test]
    fn particle_filter_with_only_impossibly_distant_particles_is_degenerate() {
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1e-20_f32)).unwrap();
        let particles = [Particle::new(Vector1::new(1e10)), Particle::new(Vector1::new(-2e10))];
        let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(1)).unwrap();
        let before = *filter.belief();
        assert_eq!(
            filter.update(&sensor, &Vector1::new(0.0)).unwrap_err(),
            FilterError::Degenerate
        );
        assert_eq!(*filter.belief(), before);
    }

    #[test]
    fn non_gaussian_models_implement_the_capabilities_directly() {
        /// Two cells; stays with probability 0.9.
        struct Sticky;
        impl ProcessModel<usize> for Sticky {
            type Input = ();
        }
        impl TransitionDensity<usize> for Sticky {
            type Scalar = f64;
            fn log_transition(&self, next: &usize, state: &usize, _input: &()) -> Result<f64, FilterError> {
                Ok(if next == state { 0.9_f64.ln() } else { 0.1_f64.ln() })
            }
        }
        impl MeasurementModel<usize> for Sticky {
            type Z = bool;
        }
        impl Likelihood<usize> for Sticky {
            type Scalar = f64;
            fn log_likelihood(&self, state: &usize, lit: &bool) -> Result<f64, FilterError> {
                Ok(if (*state == 1) == *lit {
                    0.8_f64.ln()
                } else {
                    0.2_f64.ln()
                })
            }
        }
        let total: f64 = (0..2)
            .map(|next| Sticky.log_transition(&next, &1, &()).unwrap().exp())
            .sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert_eq!(Sticky.log_likelihood(&1, &true), Ok(0.8_f64.ln()));
    }

    /// The least and greatest draws of `uniform` and `uniform_open_closed`.
    fn extreme_draws<T: RealField>() -> [T; 4] {
        [
            uniform(&mut StuckRng(0)),
            uniform(&mut StuckRng(u64::MAX)),
            uniform_open_closed(&mut StuckRng(0)),
            uniform_open_closed(&mut StuckRng(u64::MAX)),
        ]
    }

    #[test]
    fn uniform_draws_stay_in_their_half_open_intervals() {
        let two_to_the_minus_53 = f64::EPSILON / 2.0;
        assert_eq!(
            extreme_draws::<f64>(),
            [0.0, 1.0 - two_to_the_minus_53, two_to_the_minus_53, 1.0]
        );
        // 1 − 2⁻⁵³ rounds to 1 in `f32`, whose largest value below one is 1 − 2⁻²⁴.
        assert_eq!(
            extreme_draws::<f32>(),
            [0.0, 1.0 - f32::EPSILON / 2.0, scalar(two_to_the_minus_53), 1.0]
        );
        assert!(standard_normal::<f32, _>(&mut StuckRng(0)).is_finite());
        assert!(standard_normal::<f32, _>(&mut StuckRng(u64::MAX)).is_finite());
    }
}
