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
//!     fn f(&self, state: &Vector2<f64>, dt: &f64) -> Vector2<f64> {
//!         Vector2::new(state.x + state.y * dt, state.y)
//!     }
//!     fn q(&self, _state: &Vector2<f64>, dt: &f64) -> Matrix2<f64> {
//!         let g = Vector2::new(0.5 * dt * dt, *dt);
//!         g * g.transpose() * self.acceleration_variance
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
//!     fn h(&self, state: &Vector2<f64>) -> Vector1<f64> {
//!         Vector1::new(state.x)
//!     }
//!     fn r(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
//!         Matrix1::new(self.variance)
//!     }
//! }
//!
//! impl LinearizeMeasurement<Vector2<f64>> for PositionSensor {}
//!
//! let motion = ConstantVelocity { acceleration_variance: 0.1 };
//! let state = Vector2::new(0.0, 2.0);
//! let f = motion.jacobian_f(&state, &0.5)?;
//! assert!((f - Matrix2::new(1.0, 0.5, 0.0, 1.0)).norm() < 1e-9);
//!
//! let h = PositionSensor { variance: 1.0 }.jacobian_h(&state)?;
//! assert!((h - Matrix1x2::new(1.0, 0.0)).norm() < 1e-9);
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, OMatrix, RealField, U1};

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
/// let q: StateMatrix<Vector3<f64>> = Matrix3::identity();
/// assert_eq!(q.shape(), (3, 3));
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
/// let h: MeasurementMatrix<Vector3<f64>, Vector1<f64>> = Matrix1x3::new(1.0, 0.0, 0.0);
/// assert_eq!(h.shape(), (1, 3));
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
///     a: f64,
///     variance: f64,
/// }
///
/// impl ProcessModel<Vector1<f64>> for Decay {
///     type Input = ();
/// }
///
/// impl GaussianProcess<Vector1<f64>> for Decay {
///     fn f(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
///         state * self.a
///     }
///     fn q(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
///         Matrix1::new(self.variance)
///     }
/// }
///
/// let model = Decay { a: 0.5, variance: 0.1 };
/// assert_eq!(model.f(&Vector1::new(4.0), &()), Vector1::new(2.0));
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
    /// #     fn f(&self, state: &Vector1<f64>, dt: &f64) -> Vector1<f64> {
    /// #         state.add_scalar(*dt)
    /// #     }
    /// #     fn q(&self, _state: &Vector1<f64>, dt: &f64) -> Matrix1<f64> {
    /// #         Matrix1::new(*dt)
    /// #     }
    /// # }
    /// // x' = x + Δt
    /// assert_eq!(Drift.f(&Vector1::new(1.0), &0.5), Vector1::new(1.5));
    /// ```
    fn f(&self, state: &X, input: &Self::Input) -> X;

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
    /// #     fn f(&self, state: &Vector1<f64>, dt: &f64) -> Vector1<f64> {
    /// #         state.add_scalar(*dt)
    /// #     }
    /// #     fn q(&self, _state: &Vector1<f64>, dt: &f64) -> Matrix1<f64> {
    /// #         Matrix1::new(*dt)
    /// #     }
    /// # }
    /// // Q = Δt: variance grows linearly with time.
    /// assert_eq!(Drift.q(&Vector1::new(1.0), &0.5), Matrix1::new(0.5));
    /// ```
    fn q(&self, state: &X, input: &Self::Input) -> StateMatrix<X>;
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
///     fn h(&self, state: &Vector2<f64>) -> Vector1<f64> {
///         Vector1::new(state.norm())
///     }
///     fn r(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
///         Matrix1::new(self.variance)
///     }
/// }
///
/// assert_eq!(Range { variance: 1.0 }.h(&Vector2::new(3.0, 4.0)), Vector1::new(5.0));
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
    /// #     fn h(&self, state: &Vector2<f64>) -> Vector1<f64> {
    /// #         Vector1::new(state.x)
    /// #     }
    /// #     fn r(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
    /// #         Matrix1::new(0.25)
    /// #     }
    /// # }
    /// assert_eq!(Position.h(&Vector2::new(3.0, -1.0)), Vector1::new(3.0));
    /// ```
    fn h(&self, state: &X) -> Self::Z;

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
    /// #     fn h(&self, state: &Vector2<f64>) -> Vector1<f64> {
    /// #         Vector1::new(state.x)
    /// #     }
    /// #     fn r(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
    /// #         Matrix1::new(0.25)
    /// #     }
    /// # }
    /// assert_eq!(Position.r(&Vector2::zeros()), Matrix1::new(0.25));
    /// ```
    fn r(&self, state: &X) -> StateMatrix<Self::Z>;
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
/// [`jacobian_f`](LinearizeProcess::jacobian_f)); implement the method to supply an analytic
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
///     a: f64,
/// }
/// # impl ProcessModel<Vector1<f64>> for Decay {
/// #     type Input = ();
/// # }
/// # impl GaussianProcess<Vector1<f64>> for Decay {
/// #     fn f(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
/// #         state * self.a
/// #     }
/// #     fn q(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
/// #         Matrix1::new(0.1)
/// #     }
/// # }
///
/// impl LinearizeProcess<Vector1<f64>> for Decay {
///     /// F = a
///     fn jacobian_f(&self, _state: &Vector1<f64>, _input: &()) -> Result<Matrix1<f64>, FilterError> {
///         Ok(Matrix1::new(self.a))
///     }
/// }
///
/// assert_eq!(Decay { a: 0.5 }.jacobian_f(&Vector1::new(2.0), &())?, Matrix1::new(0.5));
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
    ///     fn f(&self, state: &Vector2<f64>, dt: &f64) -> Vector2<f64> {
    ///         Vector2::new(state.x + state.y * dt, state.y - state.x.sin() * dt)
    ///     }
    ///     fn q(&self, _state: &Vector2<f64>, dt: &f64) -> Matrix2<f64> {
    ///         Matrix2::identity() * *dt
    ///     }
    /// }
    /// impl LinearizeProcess<Vector2<f64>> for Pendulum {}
    ///
    /// let (state, dt) = (Vector2::new(0.3_f64, 1.0), 0.1);
    /// let analytic = Matrix2::new(1.0, dt, -state.x.cos() * dt, 1.0);
    /// assert!((Pendulum.jacobian_f(&state, &dt)? - analytic).norm() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn jacobian_f(&self, state: &X, input: &Self::Input) -> Result<StateMatrix<X>, FilterError> {
        central_difference(state, |x| self.f(x, input))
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
/// [`jacobian_h`](LinearizeMeasurement::jacobian_h)); implement the method to supply an analytic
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
///     fn h(&self, state: &Vector2<f64>) -> Vector1<f64> {
///         Vector1::new(state.norm())
///     }
///     fn r(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
///         Matrix1::new(1.0)
///     }
/// }
/// impl LinearizeMeasurement<Vector2<f64>> for Range {}
///
/// // H = xᵀ / ‖x‖
/// let h = Range.jacobian_h(&Vector2::new(3.0, 4.0))?;
/// assert!((h - Matrix1x2::new(0.6, 0.8)).norm() < 1e-9);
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
    /// The step and its limits are as for [`LinearizeProcess::jacobian_f`]. The default costs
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
    ///     fn h(&self, state: &Vector2<f64>) -> Vector1<f64> {
    ///         Vector1::new(state.x * state.y)
    ///     }
    ///     fn r(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
    ///         Matrix1::new(1.0)
    ///     }
    /// }
    /// impl LinearizeMeasurement<Vector2<f64>> for Product {}
    ///
    /// let h = Product.jacobian_h(&Vector2::new(2.0, 3.0))?;
    /// assert!((h - Matrix1x2::new(3.0, 2.0)).norm() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn jacobian_h(&self, state: &X) -> Result<MeasurementMatrix<X, Self::Z>, FilterError> {
        central_difference(state, |x| self.h(x))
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
fn central_difference<T, X, Y, G>(state: &X, g: G) -> Result<OMatrix<T, Y::Dim, X::Dim>, FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    Y: Manifold<Scalar = T>,
    G: Fn(&X) -> Y,
    DefaultAllocator: Allocator<X::Dim> + Allocator<Y::Dim> + Allocator<Y::Dim, X::Dim>,
{
    let epsilon = T::default_epsilon().cbrt();
    let two_epsilon = epsilon.clone() + epsilon.clone();
    let nominal = g(state);
    let zero_x: Tangent<X> = state.boxminus(state);
    let zero_y: Tangent<Y> = nominal.boxminus(&nominal);
    let (n, _) = zero_x.shape_generic();
    let (m, _) = zero_y.shape_generic();
    if !zero_y.iter().all(T::is_finite) {
        return Err(FilterError::NonFinite);
    }
    let mut jacobian = OMatrix::<T, Y::Dim, X::Dim>::zeros_generic(m, n);
    for (j, mut column) in jacobian.column_iter_mut().enumerate() {
        // ε e_j
        let step = Tangent::<X>::from_fn_generic(n, U1, |i, _| if i == j { epsilon.clone() } else { T::zero() });
        let forward = g(&state.boxplus(&step)).boxminus(&nominal);
        let backward = g(&state.boxplus(&(-step))).boxminus(&nominal);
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
        fn f(&self, x: &Vector2<f64>, dt: &f64) -> Vector2<f64> {
            Vector2::new(x.x + x.y.sin() * dt, x.x * x.y)
        }
        fn q(&self, _x: &Vector2<f64>, _dt: &f64) -> Matrix2<f64> {
            Matrix2::identity()
        }
    }

    impl LinearizeProcess<Vector2<f64>> for Nonlinear {}

    proptest! {
        #[test]
        fn euclidean_fd_matches_analytic(x0 in -3.0..3.0_f64, x1 in -3.0..3.0_f64, dt in 0.0..1.0_f64) {
            let x = Vector2::new(x0, x1);
            let analytic = Matrix2::new(1.0, x1.cos() * dt, x1, x0);
            let fd = Nonlinear.jacobian_f(&x, &dt)?;
            prop_assert!((fd - analytic).norm() < 1e-8, "{fd} vs {analytic}");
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
            let dt = 0.1;
            let rotation = So3::<f64, Right>::from_rotation_vector(&(omega * dt));
            let analytic_f = rotation.unit_quaternion().to_rotation_matrix().matrix().transpose();
            let fd_f = Gyro.jacobian_f(&attitude, &(omega, dt))?;
            prop_assert!((fd_f - analytic_f).norm() < 1e-8, "{fd_f} vs {analytic_f}");

            let g_body = attitude.unit_quaternion().inverse() * GRAVITY;
            let analytic_h = g_body.cross_matrix();
            let fd_h = Accelerometer.jacobian_h(&attitude)?;
            prop_assert!((fd_h - analytic_h).norm() < 1e-7, "{fd_h} vs {analytic_h}");
        }
    }

    const GRAVITY: Vector3<f64> = Vector3::new(0.0, 0.0, -9.81);

    /// Attitude propagated by a gyro rate: $f(R, \omega) = R \operatorname{Exp}(\omega \Delta t)$.
    struct Gyro;

    impl ProcessModel<So3<f64, Right>> for Gyro {
        type Input = (Vector3<f64>, f64);
    }

    impl GaussianProcess<So3<f64, Right>> for Gyro {
        fn f(&self, x: &So3<f64, Right>, (omega, dt): &(Vector3<f64>, f64)) -> So3<f64, Right> {
            x.boxplus(&(omega * *dt))
        }
        fn q(&self, _x: &So3<f64, Right>, _input: &(Vector3<f64>, f64)) -> Matrix3<f64> {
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
        fn h(&self, x: &So3<f64, Right>) -> Vector3<f64> {
            x.unit_quaternion().inverse() * GRAVITY
        }
        fn r(&self, _x: &So3<f64, Right>) -> Matrix3<f64> {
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
        fn f(&self, x: &Vector1<f64>, _input: &()) -> Vector1<f64> {
            Vector1::new((1.0 - x.x).sqrt())
        }
        fn q(&self, _x: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
            Matrix1::identity()
        }
    }

    impl LinearizeProcess<Vector1<f64>> for Broken {}

    impl MeasurementModel<Vector1<f64>> for Broken {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector1<f64>> for Broken {
        fn h(&self, x: &Vector1<f64>) -> Vector1<f64> {
            Vector1::new(x.x.ln())
        }
        fn r(&self, _x: &Vector1<f64>) -> Matrix1<f64> {
            Matrix1::identity()
        }
    }

    impl LinearizeMeasurement<Vector1<f64>> for Broken {}

    #[test]
    fn nan_model_is_an_error_not_a_nan_jacobian() {
        // NaN at the nominal point, and NaN only on one side of the stencil.
        assert_eq!(Broken.jacobian_f(&Vector1::new(2.0), &()), Err(FilterError::NonFinite));
        assert_eq!(Broken.jacobian_f(&Vector1::new(1.0), &()), Err(FilterError::NonFinite));
        assert_eq!(Broken.jacobian_h(&Vector1::new(0.0)), Err(FilterError::NonFinite));
        assert!(Broken.jacobian_f(&Vector1::new(0.0), &()).is_ok());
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
            fn h(&self, p: &Vector2<f64>) -> So2<f64> {
                So2::from_angle(p.y.atan2(p.x))
            }
            fn r(&self, _p: &Vector2<f64>) -> Matrix1<f64> {
                Matrix1::identity()
            }
        }
        impl LinearizeMeasurement<Vector2<f64>> for Bearing {}

        // On the negative x axis the bearing is ±π: a raw difference would jump by 2π.
        let p = Vector2::new(-2.0, 0.0);
        let h = Bearing.jacobian_h(&p).unwrap();
        let analytic = nalgebra::Matrix1x2::new(-p.y, p.x) / p.norm_squared();
        assert!((h - analytic).norm() < 1e-8, "{h} vs {analytic}");
        assert!((Bearing.h(&p).angle() - PI).abs() < 1e-12);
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
            fn f(&self, x: &DVector<f64>, _input: &()) -> DVector<f64> {
                x * 2.0
            }
            fn q(&self, x: &DVector<f64>, _input: &()) -> DMatrix<f64> {
                DMatrix::identity(x.len(), x.len())
            }
        }
        impl LinearizeProcess<DVector<f64>> for Scale {}

        let f = Scale.jacobian_f(&DVector::from_vec(vec![1.0, 2.0, 3.0]), &()).unwrap();
        assert!((f - DMatrix::identity(3, 3) * 2.0).norm() < 1e-9);
    }
}
