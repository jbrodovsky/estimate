//! Manifolds and Lie groups for `no_std` estimation, guidance and control.
//!
//! States that are not vector spaces: headings, rotations and, later, poses.
//!
//! A state lives on an $n$-dimensional manifold $\mathcal{M}$; all uncertainty lives in its tangent
//! space $\mathbb{R}^n$.
//! Two operators define the structure (Hertzberg et al., 2013):
//!
//! ```math
//! \begin{aligned}
//! \boxplus &: \mathcal{M} \times \mathbb{R}^n \to \mathcal{M},
//!   & x \boxplus (y \boxminus x) &= y \\
//! \boxminus &: \mathcal{M} \times \mathcal{M} \to \mathbb{R}^n,
//!   & (x \boxplus \delta) \boxminus x &= \delta
//! \end{aligned}
//! ```
//!
//! - [`Manifold`] — the trait, with associated `Scalar` and `Tangent` types
//! - [`TangentVector`] — what a tangent space must offer; implemented for every nalgebra
//!   `OVector<T, D>` (`SVector` always, `DVector` with `alloc`)
//! - [`weighted_mean`] — the weighted mean of points on $\mathcal{M}$, iterated in the tangent
//!   space (UKF sigma points, particles)
//! - [`axioms`] — checks of both axioms for any implementor, for property tests
//! - [`euclidean`] — $\mathbb{R}^n$, the trivial case, where $\boxplus$ and $\boxminus$ reduce to
//!   vector addition and subtraction
//! - [`so2`], [`so3`] — rotations; perturbation side (left/right) as a type parameter, and
//!   nalgebra's `UnitQuaternion` itself, perturbed on the right
//! - later: $SE(2)$, $SE(3)$, $SE_2(3)$, Lie group Jacobians
//!
//! # Examples
//!
//! A compass heading lives on the circle $S^1$, not on $\mathbb{R}$: turning 0.5 rad from 3.0 rad
//! wraps past $\pi$. Implementing [`Manifold`] is all a state type needs, and [`axioms::check`]
//! tests the implementation. (For real code, use [`so2::So2`], which is this type done properly.)
//!
//! ```
//! use core::f64::consts::PI;
//! use manifolds::{Manifold, axioms};
//! use manifolds::nalgebra::Vector1;
//!
//! /// A heading θ ∈ [−π, π).
//! #[derive(Clone, Debug)]
//! struct Heading(f64);
//!
//! /// wrap(a) = ((a + π) mod 2π) − π
//! fn wrap(angle: f64) -> f64 {
//!     (angle + PI).rem_euclid(2.0 * PI) - PI
//! }
//!
//! impl Manifold for Heading {
//!     type Scalar = f64;
//!     type Tangent = Vector1<f64>;
//!     fn tangent_dim(&self) -> usize {
//!         1
//!     }
//!     /// θ ⊞ δ = wrap(θ + δ)
//!     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
//!         Self(wrap(self.0 + delta.x))
//!     }
//!     /// φ ⊟ θ = wrap(φ − θ)
//!     fn boxminus(&self, base: &Self) -> Vector1<f64> {
//!         Vector1::new(wrap(self.0 - base.0))
//!     }
//! }
//!
//! let heading = Heading(3.0);
//! let turned = heading.boxplus(&Vector1::new(0.5));
//! assert!((turned.0 - (3.5 - 2.0 * PI)).abs() < 1e-12);
//! axioms::check(&heading, &turned, &Vector1::new(0.5), 1e-12)?;
//! # Ok::<(), axioms::AxiomViolation<f64>>(())
//! ```

#![cfg_attr(not(any(feature = "std", test)), no_std)]

use core::borrow::Borrow;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, Dim, OMatrix, OVector, RealField};

/// The `nalgebra` this crate is built against, so dependents can name the same version.
pub use nalgebra;

/// A tangent vector $\delta \in \mathbb{R}^n$ of the manifold `X`.
///
/// # Examples
///
/// ```
/// # use core::f64::consts::PI;
/// # use manifolds::Manifold;
/// # use manifolds::nalgebra::Vector1;
/// # #[derive(Clone, Debug)]
/// # struct Circle(f64);
/// # fn wrap(angle: f64) -> f64 {
/// #     (angle + PI).rem_euclid(2.0 * PI) - PI
/// # }
/// # impl Manifold for Circle {
/// #     type Scalar = f64;
/// #     type Tangent = Vector1<f64>;
/// #     fn tangent_dim(&self) -> usize {
/// #         1
/// #     }
/// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
/// #         Self(wrap(self.0 + delta.x))
/// #     }
/// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
/// #         Vector1::new(wrap(self.0 - base.0))
/// #     }
/// # }
/// use manifolds::Tangent;
///
/// let delta: Tangent<Circle> = Vector1::new(0.25);
/// assert_eq!(delta.nrows(), Circle(0.0).tangent_dim());
/// ```
pub type Tangent<X> = <X as Manifold>::Tangent;

/// The reset Jacobian type of the manifold `X`: an $n \times n$ matrix on its tangent space.
///
/// # Examples
///
/// ```
/// use manifolds::Jacobian;
/// use manifolds::nalgebra::{Matrix2, Vector2};
///
/// let identity: Jacobian<Vector2<f64>> = Matrix2::identity();
/// assert_eq!(identity[(1, 1)], 1.0);
/// ```
pub type Jacobian<X> = OMatrix<<X as Manifold>::Scalar, TangentDim<X>, TangentDim<X>>;

/// The nalgebra dimension type of the tangent space of `X`: `Const<N>`, or `Dyn` with `alloc`.
///
/// # Examples
///
/// ```
/// use manifolds::TangentDim;
/// use manifolds::nalgebra::{Dim, U2, Vector2};
///
/// assert_eq!(<TangentDim<Vector2<f64>> as Dim>::try_to_usize(), Some(2));
/// # let _: Option<U2> = None;
/// ```
pub type TangentDim<X> = <<X as Manifold>::Tangent as TangentVector<<X as Manifold>::Scalar>>::Dim;

/// A tangent space $\mathbb{R}^n$: the vector operations the manifold layer needs.
///
/// Implemented once, for every nalgebra `OVector<T, D>`, so a tangent is an `SVector<T, N>`
/// (stack-allocated, `no_std`) or, with the `alloc` feature, a `DVector<T>`. Because the bound
/// lives on the [`Manifold::Tangent`] associated type, code generic over a manifold gets these
/// operations without writing any `DefaultAllocator` bounds of its own.
///
/// # Examples
///
/// ```
/// use manifolds::TangentVector;
/// use manifolds::nalgebra::Vector2;
///
/// let mut step = Vector2::new(1.0, 0.0);
/// step.add_scaled(&Vector2::new(0.0, 2.0), 0.5);
/// assert_eq!(step, Vector2::new(1.0, 1.0));
/// assert_eq!(TangentVector::norm(&Vector2::new(3.0, 4.0)), 5.0);
/// ```
pub trait TangentVector<T: RealField>: Clone {
    /// The nalgebra dimension type: `Const<N>`, or `Dyn` with `alloc`.
    type Dim: Dim;

    /// The dimension $n$, fixed at compile time.
    ///
    /// # Returns
    ///
    /// `Some(N)` for `Const<N>`, `None` for a dimension known only at runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector3;
    ///
    /// assert_eq!(<Vector3<f32> as TangentVector<f32>>::fixed_dim(), Some(3));
    /// ```
    fn fixed_dim() -> Option<usize>;

    /// The dimension $n$ of this vector.
    ///
    /// # Returns
    ///
    /// The number of components.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector3;
    ///
    /// assert_eq!(TangentVector::dim(&Vector3::new(0.0, 1.0, 2.0)), 3);
    /// ```
    fn dim(&self) -> usize;

    /// The zero vector of the same dimension.
    ///
    /// # Returns
    ///
    /// $0 \in \mathbb{R}^n$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(Vector2::new(3.0, 4.0).zeros_like(), Vector2::zeros());
    /// ```
    #[must_use]
    fn zeros_like(&self) -> Self;

    /// $a \delta$.
    ///
    /// # Arguments
    ///
    /// * `factor` - The scalar $a$.
    ///
    /// # Returns
    ///
    /// The scaled vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(TangentVector::scale(&Vector2::new(1.0, 2.0), 2.0), Vector2::new(2.0, 4.0));
    /// ```
    #[must_use]
    fn scale(&self, factor: T) -> Self;

    /// $\delta \leftarrow \delta + a \epsilon$, in place.
    ///
    /// # Arguments
    ///
    /// * `other` - The vector $\epsilon$, of the same dimension.
    /// * `factor` - The scalar $a$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// let mut sum = Vector2::new(1.0, 1.0);
    /// sum.add_scaled(&Vector2::new(1.0, -1.0), 2.0);
    /// assert_eq!(sum, Vector2::new(3.0, -1.0));
    /// ```
    fn add_scaled(&mut self, other: &Self, factor: T);

    /// The inner product $\delta^\top \epsilon$.
    ///
    /// # Arguments
    ///
    /// * `other` - The vector $\epsilon$, of the same dimension.
    ///
    /// # Returns
    ///
    /// $\delta^\top \epsilon$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(TangentVector::dot(&Vector2::new(1.0, 2.0), &Vector2::new(3.0, 4.0)), 11.0);
    /// ```
    fn dot(&self, other: &Self) -> T;

    /// The Euclidean norm $\lVert\delta\rVert$.
    ///
    /// # Returns
    ///
    /// $\lVert\delta\rVert$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(TangentVector::norm(&Vector2::new(3.0, 4.0)), 5.0);
    /// ```
    fn norm(&self) -> T;

    /// The largest absolute component $\lVert\delta\rVert_\infty$.
    ///
    /// # Returns
    ///
    /// $\max_i \lvert\delta_i\rvert$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(TangentVector::amax(&Vector2::new(3.0, -4.0)), 4.0);
    /// ```
    fn amax(&self) -> T;

    /// The distance $\lVert\delta - \epsilon\rVert$.
    ///
    /// # Arguments
    ///
    /// * `other` - The vector $\epsilon$, of the same dimension.
    ///
    /// # Returns
    ///
    /// $\lVert\delta - \epsilon\rVert$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(TangentVector::distance(&Vector2::new(1.0, 1.0), &Vector2::new(4.0, 5.0)), 5.0);
    /// ```
    fn distance(&self, other: &Self) -> T;

    /// Whether every component is finite.
    ///
    /// # Returns
    ///
    /// `false` if any component is NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert!(TangentVector::is_finite(&Vector2::new(1.0, 2.0)));
    /// assert!(!TangentVector::is_finite(&Vector2::new(1.0, f64::NAN)));
    /// ```
    fn is_finite(&self) -> bool;

    /// The components, in order.
    ///
    /// # Returns
    ///
    /// A slice of length $n$.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::TangentVector;
    /// use manifolds::nalgebra::Vector2;
    ///
    /// assert_eq!(Vector2::new(1.0, 2.0).components(), &[1.0, 2.0]);
    /// ```
    fn components(&self) -> &[T];
}

impl<T, D> TangentVector<T> for OVector<T, D>
where
    T: RealField,
    D: Dim,
    DefaultAllocator: Allocator<D>,
{
    type Dim = D;
    fn fixed_dim() -> Option<usize> {
        D::try_to_usize()
    }
    fn dim(&self) -> usize {
        self.nrows()
    }
    fn zeros_like(&self) -> Self {
        let (rows, columns) = self.shape_generic();
        Self::zeros_generic(rows, columns)
    }
    fn scale(&self, factor: T) -> Self {
        self * factor
    }
    fn add_scaled(&mut self, other: &Self, factor: T) {
        self.axpy(factor, other, T::one());
    }
    fn dot(&self, other: &Self) -> T {
        self.dot(other)
    }
    fn norm(&self) -> T {
        self.norm()
    }
    fn amax(&self) -> T {
        self.amax()
    }
    fn distance(&self, other: &Self) -> T {
        self.metric_distance(other)
    }
    fn is_finite(&self) -> bool {
        self.iter().all(T::is_finite)
    }
    fn components(&self) -> &[T] {
        self.as_slice()
    }
}

/// An $n$-dimensional manifold $\mathcal{M}$ with the $\boxplus$ and $\boxminus$ operators.
///
/// ```math
/// \begin{aligned}
/// \boxplus &: \mathcal{M} \times \mathbb{R}^n \to \mathcal{M},
///   & x \boxplus (y \boxminus x) &= y \\
/// \boxminus &: \mathcal{M} \times \mathcal{M} \to \mathbb{R}^n,
///   & (x \boxplus \delta) \boxminus x &= \delta
/// \end{aligned}
/// ```
///
/// On $\mathbb{R}^n$, $\boxplus$ is `+` and $\boxminus$ is `-`. On a Lie group,
/// $x \boxplus \delta = x \cdot \operatorname{Exp}(\delta)$ and
/// $y \boxminus x = \operatorname{Log}(x^{-1} y)$ (right perturbation). The second axiom need only
/// hold for $\lVert\delta\rVert$ inside the injectivity radius ($\lVert\delta\rVert < \pi$ on
/// $SO(2)$ and $SO(3)$), where $\boxminus$ undoes $\boxplus$.
///
/// `Tangent` is an `SVector<T, N>` for a stack-allocated tangent space or a `DVector<T>` (with
/// `alloc`) for one sized at runtime; [`tangent_dim`](Manifold::tangent_dim) gives $n$ in both cases. Every tangent
/// vector passed to or returned from $\boxplus$ and $\boxminus$ has exactly $n$ rows.
///
/// # Testing an implementation
///
/// [`axioms::check`] verifies both axioms for one sample of $(x, y, \delta)$. Call it from a
/// property test with samples drawn from your manifold; the [`axioms`] module docs show one with
/// proptest.
///
/// # Examples
///
/// The circle $S^1$ as an angle $\theta \in [-\pi, \pi)$:
///
/// ```
/// use core::f64::consts::PI;
/// use manifolds::{Manifold, axioms};
/// use manifolds::nalgebra::Vector1;
///
/// #[derive(Clone, Debug)]
/// struct Circle(f64);
///
/// /// wrap(a) = ((a + π) mod 2π) − π
/// fn wrap(angle: f64) -> f64 {
///     (angle + PI).rem_euclid(2.0 * PI) - PI
/// }
///
/// impl Manifold for Circle {
///     type Scalar = f64;
///     type Tangent = Vector1<f64>;
///     fn tangent_dim(&self) -> usize {
///         1
///     }
///     /// θ ⊞ δ = wrap(θ + δ)
///     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
///         Self(wrap(self.0 + delta.x))
///     }
///     /// φ ⊟ θ = wrap(φ − θ)
///     fn boxminus(&self, base: &Self) -> Vector1<f64> {
///         Vector1::new(wrap(self.0 - base.0))
///     }
/// }
///
/// let (start, end) = (Circle(3.0), Circle(-3.0));
/// // The short way round: end ⊟ start crosses ±π instead of going back through 0.
/// assert!((end.boxminus(&start).x - (2.0 * PI - 6.0)).abs() < 1e-12);
/// axioms::check(&start, &end, &Vector1::new(0.5), 1e-12)?;
/// # Ok::<(), axioms::AxiomViolation<f64>>(())
/// ```
pub trait Manifold: Clone {
    /// Scalar type of the tangent space, e.g. `f32` or `f64`.
    type Scalar: RealField;

    /// The tangent space $\mathbb{R}^n$.
    ///
    /// An `SVector<Scalar, N>`, or a `DVector<Scalar>` with `alloc`.
    type Tangent: TangentVector<Self::Scalar>;

    /// The tangent dimension $n$ of this state.
    ///
    /// # Returns
    ///
    /// `N` for an `SVector<T, N>` tangent, or the runtime size for a `DVector<T>`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::Vector1;
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Tangent = Vector1<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         1
    /// #     }
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// assert_eq!(Circle(0.5).tangent_dim(), 1);
    /// ```
    fn tangent_dim(&self) -> usize;

    /// $x \boxplus \delta$: move from $x$ along the tangent vector $\delta$.
    ///
    /// ```math
    /// \boxplus : \mathcal{M} \times \mathbb{R}^n \to \mathcal{M}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `delta` - The tangent vector $\delta$, with [`tangent_dim`](Manifold::tangent_dim) rows.
    ///
    /// # Returns
    ///
    /// The state $x \boxplus \delta$, where $x$ is `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::Vector1;
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Tangent = Vector1<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         1
    /// #     }
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// let heading = Circle(3.0);
    /// let turned = heading.boxplus(&Vector1::new(0.5));
    /// // 3.5 rad is past π, so it wraps to 3.5 − 2π.
    /// assert!((turned.0 - (3.5 - 2.0 * PI)).abs() < 1e-12);
    /// ```
    #[must_use]
    fn boxplus(&self, delta: &Tangent<Self>) -> Self;

    /// $y \boxminus x$: the tangent vector $\delta$ at $x$ that reaches $y$.
    ///
    /// That is, $x \boxplus (y \boxminus x) = y$.
    ///
    /// ```math
    /// \boxminus : \mathcal{M} \times \mathcal{M} \to \mathbb{R}^n
    /// ```
    ///
    /// `self` is $y$ and `base` is $x$: `target.boxminus(&base)` reads $y \boxminus x$.
    ///
    /// # Arguments
    ///
    /// * `base` - The base point $x$, whose tangent space the result lives in.
    ///
    /// # Returns
    ///
    /// The tangent vector $y \boxminus x$, with [`tangent_dim`](Manifold::tangent_dim) rows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::Vector1;
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Tangent = Vector1<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         1
    /// #     }
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// let (start, end) = (Circle(3.0), Circle(-3.0));
    /// let delta = end.boxminus(&start);
    /// // The short way round, across ±π, rather than back through 0.
    /// assert!((delta.x - (2.0 * PI - 6.0)).abs() < 1e-12);
    /// ```
    #[must_use]
    fn boxminus(&self, base: &Self) -> Tangent<Self>;

    /// The covariance-reset Jacobian $G$ at a correction $c$, if it is known in closed form.
    ///
    /// After an update moves the mean from $x$ to $x \boxplus c$, the covariance must be
    /// re-expressed in the tangent space at the new mean:
    ///
    /// ```math
    /// G = \left. \frac{\partial}{\partial \delta}
    ///     \Big[ \big(x \boxplus (c + \delta)\big) \boxminus (x \boxplus c) \Big] \right|_{\delta = 0}
    /// ```
    ///
    /// Filters fall back to central differences through $\boxplus$ / $\boxminus$ when this returns
    /// `None`, the default. Override it when an exact $G$ is cheap, or when the state's
    /// coordinates are so large that a finite-difference step rounds away (on $\mathbb{R}^n$,
    /// $G = I$ exactly, and the provided impl says so).
    ///
    /// # Arguments
    ///
    /// * `correction` - The correction $c$, in the tangent space at `self`. Filters pass
    ///   $(x \boxplus c) \boxminus x$, the correction as $\boxminus$ reads it back.
    ///
    /// # Returns
    ///
    /// `Some(G)`, $n \times n$, or `None` to use finite differences.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::Manifold;
    /// use manifolds::nalgebra::{Matrix2, Vector2};
    ///
    /// let state = Vector2::new(1e12_f64, -3.0);
    /// assert_eq!(state.reset_jacobian(&Vector2::new(0.5, 0.5)), Some(Matrix2::identity()));
    /// ```
    #[must_use]
    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<Jacobian<Self>>
    where
        DefaultAllocator: Allocator<TangentDim<Self>, TangentDim<Self>>,
    {
        let _ = correction;
        None
    }
}

/// Settings for [`weighted_mean`]: when the iteration stops, and how long it may run.
///
/// The defaults are a tolerance of $\sqrt{\varepsilon}$ on the norm of the tangent step (about
/// $1.5 \times 10^{-8}$ in `f64`) and at most 20 iterations.
///
/// # Examples
///
/// ```
/// use manifolds::MeanOptions;
///
/// let options = MeanOptions { tolerance: 1e-12, ..MeanOptions::<f64>::default() };
/// assert_eq!(options.max_iterations, 20);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeanOptions<T> {
    /// Stop once the tangent step $\lVert \delta \rVert$ is at most this.
    pub tolerance: T,
    /// Give up with [`MeanError::NotConverged`] after this many steps.
    pub max_iterations: usize,
}

impl<T: RealField> Default for MeanOptions<T> {
    fn default() -> Self {
        Self {
            tolerance: T::default_epsilon().sqrt(),
            max_iterations: 20,
        }
    }
}

/// Why [`weighted_mean`] failed.
///
/// `estimate` converts each variant into its `FilterError` variant of the same name, so `?`
/// propagates it from inside a filter.
///
/// # Examples
///
/// ```
/// use manifolds::MeanError;
///
/// assert_eq!(MeanError::NotConverged.to_string(), "iteration did not converge");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MeanError {
    /// The tangent step was still above the tolerance after the last iteration.
    ///
    /// Usually because the points are spread too widely on a curved manifold.
    NotConverged,
    /// A tangent step was NaN or $\pm\infty$.
    NonFinite,
    /// A `Dyn` point does not have the tangent dimension of the starting point.
    DimensionMismatch {
        /// The tangent dimension of the starting point.
        expected: usize,
        /// The tangent dimension of the point.
        found: usize,
    },
}

impl core::fmt::Display for MeanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotConverged => write!(f, "iteration did not converge"),
            Self::NonFinite => write!(f, "non-finite value encountered"),
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
        }
    }
}

impl core::error::Error for MeanError {}

/// The weighted mean of points on a manifold, by iterating in the tangent space.
///
/// ```math
/// \delta = \textstyle\sum_i w_i \left( x_i \boxminus \bar x \right), \qquad
/// \bar x \leftarrow \bar x \boxplus \delta, \qquad
/// \text{until } \lVert \delta \rVert \le \text{tolerance}
/// ```
///
/// The weights should sum to one; they may be negative (unscented weights are). On
/// $\mathbb{R}^n$ the first step lands on $\sum_i w_i x_i$ and the second confirms it. On a
/// rotation group it converges when the points lie well inside the injectivity radius of the
/// starting point, which is why the start should be a point near the mean (the highest-weight
/// particle, or the central sigma point). The iteration count is bounded, so it never loops
/// forever.
///
/// # Arguments
///
/// * `start` - The starting point $\bar x_0$.
/// * `points` - The pairs $(x_i, w_i)$. It is cloned and walked once per iteration, so pass an
///   iterator over a slice, not one that recomputes expensive items.
/// * `options` - The tolerance and the maximum number of iterations.
///
/// # Returns
///
/// The mean $\bar x$.
///
/// # Errors
///
/// [`MeanError::NotConverged`] if the step is still larger than the tolerance after
/// `options.max_iterations` steps, [`MeanError::NonFinite`] if a step is NaN or $\pm\infty$, and
/// [`MeanError::DimensionMismatch`] if a `Dyn` point has a different dimension from `start`.
/// `estimate` converts each into its `FilterError` variant of the same name.
///
/// # Examples
///
/// The mean of two headings either side of $\pm\pi$ is $\pi$, not $0$:
///
/// ```
/// use core::f64::consts::PI;
/// use manifolds::so2::So2;
/// use manifolds::{MeanError, MeanOptions, weighted_mean};
///
/// let headings = [So2::from_radians(PI - 0.1), So2::from_radians(-PI + 0.1)];
/// let points = headings.iter().map(|heading| (heading, 0.5));
/// let mean = weighted_mean(&headings[0], &points, &MeanOptions::default())?;
/// assert!((mean.radians().abs() - PI).abs() < 1e-9);
/// # Ok::<(), MeanError>(())
/// ```
pub fn weighted_mean<T, X, P, I>(start: &X, points: &I, options: &MeanOptions<T>) -> Result<X, MeanError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    P: Borrow<X>,
    I: IntoIterator<Item = (P, T)> + Clone,
{
    let dim = start.tangent_dim();
    let mut mean = start.clone();
    for _ in 0..options.max_iterations {
        let mut step = mean.boxminus(&mean);
        for (point, weight) in points.clone() {
            let point = point.borrow();
            if point.tangent_dim() != dim {
                return Err(MeanError::DimensionMismatch {
                    expected: dim,
                    found: point.tangent_dim(),
                });
            }
            step.add_scaled(&point.boxminus(&mean), weight);
        }
        if !step.is_finite() {
            return Err(MeanError::NonFinite);
        }
        mean = mean.boxplus(&step);
        if step.norm() <= options.tolerance {
            return Ok(mean);
        }
    }
    Err(MeanError::NotConverged)
}

/// Checks of the $\boxplus$/$\boxminus$ axioms for any [`Manifold`], for property-based tests.
///
/// ```math
/// \begin{aligned}
/// (x \boxplus \delta) \boxminus x &= \delta,
///   & r_1 &= \lVert (x \boxplus \delta) \boxminus x - \delta \rVert \\
/// x \boxplus (y \boxminus x) &= y,
///   & r_2 &= \lVert (x \boxplus (y \boxminus x)) \boxminus y \rVert
/// \end{aligned}
/// ```
///
/// Equality on $\mathcal{M}$ is measured through $\boxminus$ itself, so the checks need nothing
/// from the state type beyond the trait. The two axioms together rule out a degenerate $\boxminus$:
/// one that always returns zero passes $r_2$ but fails $r_1$.
///
/// The checks are plain functions with no allocation, so they run under `no_std`. The sampling of
/// $(x, y, \delta)$ is the implementor's: draw $\delta$ inside the injectivity radius
/// ($\lVert\delta\rVert < \pi$ on rotations), where $\boxminus$ undoes $\boxplus$.
/// [`AxiomViolation`](axioms::AxiomViolation) implements `Error`, so `?` turns it into a proptest
/// failure.
///
/// # Examples
///
/// A property test of the circle $S^1$. In your own tests, put `#[test]` on the function inside
/// `proptest!`; here it is called directly so the doctest runs it:
///
/// ```
/// # use core::f64::consts::PI;
/// # use manifolds::Manifold;
/// # use manifolds::nalgebra::Vector1;
/// # #[derive(Clone, Debug)]
/// # struct Circle(f64);
/// # fn wrap(angle: f64) -> f64 {
/// #     (angle + PI).rem_euclid(2.0 * PI) - PI
/// # }
/// # impl Manifold for Circle {
/// #     type Scalar = f64;
/// #     type Tangent = Vector1<f64>;
/// #     fn tangent_dim(&self) -> usize {
/// #         1
/// #     }
/// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
/// #         Self(wrap(self.0 + delta.x))
/// #     }
/// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
/// #         Vector1::new(wrap(self.0 - base.0))
/// #     }
/// # }
/// use manifolds::axioms;
/// use proptest::prelude::*;
///
/// proptest! {
///     fn circle_satisfies_axioms(base in -PI..PI, target in -PI..PI, step in -3.0..3.0_f64) {
///         axioms::check(&Circle(base), &Circle(target), &Vector1::new(step), 1e-9)?;
///     }
/// }
///
/// circle_satisfies_axioms();
/// ```
pub mod axioms {

    use core::fmt;

    use super::{Manifold, Tangent, TangentVector};

    /// An axiom that failed for one sample, with the residual that broke it.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::axioms::AxiomViolation;
    ///
    /// let violation = AxiomViolation::BoxplusBoxminus { residual: 0.5, tolerance: 1e-9 };
    /// assert_eq!(violation.to_string(), "(x ⊞ δ) ⊟ x ≠ δ: residual 0.5 > tolerance 0.000000001");
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum AxiomViolation<T> {
        /// A tangent vector had the wrong number of rows.
        TangentDim {
            /// The state's [`Manifold::tangent_dim`].
            expected: usize,
            /// Rows of the tangent vector given to or returned by $\boxplus$ or $\boxminus$.
            found: usize,
        },
        /// $(x \boxplus \delta) \boxminus x \neq \delta$: residual $r_1$ exceeded the tolerance.
        BoxplusBoxminus {
            /// The residual $r_1 = \lVert (x \boxplus \delta) \boxminus x - \delta \rVert$.
            residual: T,
            /// The tolerance it exceeded.
            tolerance: T,
        },
        /// $x \boxplus (y \boxminus x) \neq y$: residual $r_2$ exceeded the tolerance.
        BoxminusBoxplus {
            /// The residual $r_2 = \lVert (x \boxplus (y \boxminus x)) \boxminus y \rVert$.
            residual: T,
            /// The tolerance it exceeded.
            tolerance: T,
        },
    }

    impl<T: fmt::Display> fmt::Display for AxiomViolation<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::TangentDim { expected, found } => {
                    write!(f, "tangent vector has {found} rows, expected tangent_dim = {expected}")
                }
                Self::BoxplusBoxminus { residual, tolerance } => {
                    write!(f, "(x ⊞ δ) ⊟ x ≠ δ: residual {residual} > tolerance {tolerance}")
                }
                Self::BoxminusBoxplus { residual, tolerance } => {
                    write!(f, "x ⊞ (y ⊟ x) ≠ y: residual {residual} > tolerance {tolerance}")
                }
            }
        }
    }

    impl<T: fmt::Debug + fmt::Display> core::error::Error for AxiomViolation<T> {}

    /// Checks that a tangent vector $\delta$ has $n$ = `x.tangent_dim()` rows.
    ///
    /// Only a runtime-sized manifold can get this wrong: an `SVector<T, N>` always has $N$ rows.
    ///
    /// # Arguments
    ///
    /// * `base` - The state whose tangent space $\delta$ should belong to.
    /// * `delta` - The tangent vector $\delta$ to check.
    ///
    /// # Returns
    ///
    /// `Ok(())` if $\delta$ has $n$ rows.
    ///
    /// # Errors
    ///
    /// [`AxiomViolation::TangentDim`] if it does not.
    ///
    /// # Examples
    ///
    /// ```
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::{DVector, Dyn};
    /// # #[derive(Clone, Debug)]
    /// # struct Position(DVector<f64>);
    /// # impl Manifold for Position {
    /// #     type Scalar = f64;
    /// #     type Tangent = DVector<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         self.0.len()
    /// #     }
    /// #     fn boxplus(&self, delta: &DVector<f64>) -> Self {
    /// #         Self(&self.0 + delta)
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> DVector<f64> {
    /// #         &self.0 - &base.0
    /// #     }
    /// # }
    /// use manifolds::axioms::{AxiomViolation, check_tangent_dim};
    ///
    /// let position = Position(DVector::zeros(3));
    /// assert_eq!(check_tangent_dim(&position, &DVector::zeros(3)), Ok(()));
    /// assert_eq!(
    ///     check_tangent_dim(&position, &DVector::zeros(2)),
    ///     Err(AxiomViolation::TangentDim { expected: 3, found: 2 }),
    /// );
    /// ```
    pub fn check_tangent_dim<X: Manifold>(base: &X, delta: &Tangent<X>) -> Result<(), AxiomViolation<X::Scalar>> {
        let dimension = base.tangent_dim();
        let rows = delta.dim();
        if rows == dimension {
            Ok(())
        } else {
            Err(AxiomViolation::TangentDim {
                expected: dimension,
                found: rows,
            })
        }
    }

    /// Checks the first axiom, $(x \boxplus \delta) \boxminus x = \delta$, for one sample.
    ///
    /// ```math
    /// r_1 = \lVert (x \boxplus \delta) \boxminus x - \delta \rVert \le \mathrm{tolerance}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `base` - The base point $x$.
    /// * `delta` - The step $\delta$, inside the injectivity radius.
    /// * `tolerance` - The largest accepted residual $r_1$.
    ///
    /// # Returns
    ///
    /// `Ok(())` if $r_1 \le$ `tolerance`.
    ///
    /// # Errors
    ///
    /// [`AxiomViolation::TangentDim`] if $\delta$ or $(x \boxplus \delta) \boxminus x$ has the
    /// wrong size, and [`AxiomViolation::BoxplusBoxminus`] if $r_1$ exceeds `tolerance` or is not a
    /// number.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::Vector1;
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Tangent = Vector1<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         1
    /// #     }
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// use manifolds::axioms::{AxiomViolation, check_boxplus_boxminus};
    ///
    /// check_boxplus_boxminus(&Circle(3.0), &Vector1::new(0.5), 1e-12)?;
    /// // ‖δ‖ = 4 > π is outside the injectivity radius: ⊟ takes the short way back.
    /// let beyond = check_boxplus_boxminus(&Circle(0.0), &Vector1::new(4.0), 1e-12);
    /// assert!(matches!(beyond, Err(AxiomViolation::BoxplusBoxminus { .. })));
    /// # Ok::<(), manifolds::axioms::AxiomViolation<f64>>(())
    /// ```
    pub fn check_boxplus_boxminus<X: Manifold>(
        base: &X,
        delta: &Tangent<X>,
        tolerance: X::Scalar,
    ) -> Result<(), AxiomViolation<X::Scalar>> {
        check_tangent_dim(base, delta)?;
        let moved = base.boxplus(delta);
        let recovered = moved.boxminus(base);
        check_tangent_dim(base, &recovered)?;
        let residual = recovered.distance(delta);
        if residual <= tolerance {
            Ok(())
        } else {
            Err(AxiomViolation::BoxplusBoxminus { residual, tolerance })
        }
    }

    /// Checks the second axiom, $x \boxplus (y \boxminus x) = y$, for one sample.
    ///
    /// ```math
    /// r_2 = \lVert (x \boxplus (y \boxminus x)) \boxminus y \rVert \le \mathrm{tolerance}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `base` - The base point $x$.
    /// * `target` - The target point $y$.
    /// * `tolerance` - The largest accepted residual $r_2$.
    ///
    /// # Returns
    ///
    /// `Ok(())` if $r_2 \le$ `tolerance`.
    ///
    /// # Errors
    ///
    /// [`AxiomViolation::TangentDim`] if a tangent vector has the wrong size, and
    /// [`AxiomViolation::BoxminusBoxplus`] if $r_2$ exceeds `tolerance` or is not a number.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::Vector1;
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Tangent = Vector1<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         1
    /// #     }
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// use manifolds::axioms::check_boxminus_boxplus;
    ///
    /// // Across ±π: y ⊟ x is the short way round, and x ⊞ (y ⊟ x) still lands on y.
    /// check_boxminus_boxplus(&Circle(3.0), &Circle(-3.0), 1e-12)?;
    /// # Ok::<(), manifolds::axioms::AxiomViolation<f64>>(())
    /// ```
    pub fn check_boxminus_boxplus<X: Manifold>(
        base: &X,
        target: &X,
        tolerance: X::Scalar,
    ) -> Result<(), AxiomViolation<X::Scalar>> {
        let delta = target.boxminus(base);
        check_tangent_dim(base, &delta)?;
        let reached = base.boxplus(&delta);
        let miss = reached.boxminus(target);
        check_tangent_dim(target, &miss)?;
        let residual = miss.norm();
        if residual <= tolerance {
            Ok(())
        } else {
            Err(AxiomViolation::BoxminusBoxplus { residual, tolerance })
        }
    }

    /// Checks both axioms for one sample $(x, y, \delta)$.
    ///
    /// ```math
    /// (x \boxplus \delta) \boxminus x = \delta, \qquad x \boxplus (y \boxminus x) = y
    /// ```
    ///
    /// For an `SVector<T, N>` tangent, also checks that `tangent_dim` reports $N$.
    ///
    /// # Arguments
    ///
    /// * `base` - The base point $x$.
    /// * `target` - The target point $y$.
    /// * `delta` - The step $\delta$, inside the injectivity radius.
    /// * `tolerance` - The largest accepted residual for either axiom.
    ///
    /// # Returns
    ///
    /// `Ok(())` if both axioms hold within `tolerance`.
    ///
    /// # Errors
    ///
    /// The first [`AxiomViolation`] found.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use manifolds::Manifold;
    /// # use manifolds::nalgebra::Vector1;
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Tangent = Vector1<f64>;
    /// #     fn tangent_dim(&self) -> usize {
    /// #         1
    /// #     }
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// use manifolds::axioms;
    ///
    /// axioms::check(&Circle(3.0), &Circle(-3.0), &Vector1::new(0.5), 1e-12)?;
    /// # Ok::<(), manifolds::axioms::AxiomViolation<f64>>(())
    /// ```
    pub fn check<X: Manifold>(
        base: &X,
        target: &X,
        delta: &Tangent<X>,
        tolerance: X::Scalar,
    ) -> Result<(), AxiomViolation<X::Scalar>> {
        if let Some(dimension) = X::Tangent::fixed_dim() {
            for state in [base, target] {
                let found = state.tangent_dim();
                if found != dimension {
                    return Err(AxiomViolation::TangentDim {
                        expected: dimension,
                        found,
                    });
                }
            }
        }
        check_boxplus_boxminus(base, delta, tolerance.clone())?;
        check_boxminus_boxplus(base, target, tolerance)
    }

    #[cfg(test)]
    mod tests {
        // Tests run with `std` even when the crate is built `no_std`.
        #[cfg(not(feature = "std"))]
        extern crate std;

        use core::f64::consts::PI;
        use std::string::ToString;

        use nalgebra::Vector1;
        use proptest::prelude::*;

        use super::*;

        /// The circle $S^1$ as an angle $\theta \in [-\pi, \pi)$.
        ///
        /// ```math
        /// \theta \boxplus \delta = \operatorname{wrap}(\theta + \delta), \qquad
        /// \varphi \boxminus \theta = \operatorname{wrap}(\varphi - \theta)
        /// ```
        #[derive(Clone, Debug)]
        struct Circle(f64);

        /// Wraps an angle into $[-\pi, \pi)$:
        /// $\operatorname{wrap}(a) = ((a + \pi) \bmod 2\pi) - \pi$.
        fn wrap(angle: f64) -> f64 {
            (angle + PI).rem_euclid(2.0 * PI) - PI
        }

        impl Manifold for Circle {
            type Scalar = f64;
            type Tangent = Vector1<f64>;
            fn tangent_dim(&self) -> usize {
                1
            }
            fn boxplus(&self, delta: &Vector1<f64>) -> Self {
                Self(wrap(self.0 + delta.x))
            }
            fn boxminus(&self, base: &Self) -> Vector1<f64> {
                Vector1::new(wrap(self.0 - base.0))
            }
        }

        /// A broken $\boxminus$ that always returns zero: $x \boxplus (y \boxminus x) = x$, so only
        /// $r_1$ catches it.
        #[derive(Clone, Debug)]
        struct ZeroMinus(f64);

        impl Manifold for ZeroMinus {
            type Scalar = f64;
            type Tangent = Vector1<f64>;
            fn tangent_dim(&self) -> usize {
                1
            }
            fn boxplus(&self, delta: &Vector1<f64>) -> Self {
                Self(self.0 + delta.x)
            }
            fn boxminus(&self, _base: &Self) -> Vector1<f64> {
                Vector1::zeros()
            }
        }

        /// A $\boxplus$ that overshoots: $x \boxplus \delta = x + 2\delta$ on the line, so
        /// $r_1 = \lVert\delta\rVert$.
        #[derive(Clone, Debug)]
        struct DoublePlus(f64);

        impl Manifold for DoublePlus {
            type Scalar = f64;
            type Tangent = Vector1<f64>;
            fn tangent_dim(&self) -> usize {
                1
            }
            fn boxplus(&self, delta: &Vector1<f64>) -> Self {
                Self(self.0 + 2.0 * delta.x)
            }
            fn boxminus(&self, base: &Self) -> Vector1<f64> {
                Vector1::new(self.0 - base.0)
            }
        }

        /// Reports the wrong tangent dimension for a `Const` manifold.
        #[derive(Clone, Debug)]
        struct WrongDim(f64);

        impl Manifold for WrongDim {
            type Scalar = f64;
            type Tangent = Vector1<f64>;
            fn tangent_dim(&self) -> usize {
                2
            }
            fn boxplus(&self, delta: &Vector1<f64>) -> Self {
                Self(self.0 + delta.x)
            }
            fn boxminus(&self, base: &Self) -> Vector1<f64> {
                Vector1::new(self.0 - base.0)
            }
        }

        proptest! {
            #[test]
            fn circle_satisfies_axioms(base in -PI..PI, target in -PI..PI, step in -3.0..3.0_f64) {
                check(&Circle(base), &Circle(target), &Vector1::new(step), 1e-9)?;
            }

            #[test]
            fn zero_minus_fails_first_axiom(base in -10.0..10.0_f64, step in 0.1..3.0_f64) {
                let outcome = check(&ZeroMinus(base), &ZeroMinus(base + 1.0), &Vector1::new(step), 1e-9);
                let is_r1 = matches!(outcome, Err(AxiomViolation::BoxplusBoxminus { .. }));
                prop_assert!(is_r1, "{:?}", outcome);
            }

            #[test]
            fn zero_minus_passes_second_axiom(base in -10.0..10.0_f64, target in -10.0..10.0_f64) {
                // y ⊟ x = 0, so x ⊞ (y ⊟ x) = x and (x ⊞ 0) ⊟ y = 0: r₂ alone is fooled.
                check_boxminus_boxplus(&ZeroMinus(base), &ZeroMinus(target), 1e-9)?;
            }

            #[test]
            fn double_plus_fails_first_axiom(base in -10.0..10.0_f64, step in 0.1..3.0_f64) {
                let outcome = check_boxplus_boxminus(&DoublePlus(base), &Vector1::new(step), 1e-9);
                let is_r1 = matches!(outcome, Err(AxiomViolation::BoxplusBoxminus { .. }));
                prop_assert!(is_r1, "{:?}", outcome);
            }
        }

        #[test]
        fn wrong_const_dim_is_reported() {
            let outcome = check(&WrongDim(0.0), &WrongDim(1.0), &Vector1::new(0.5), 1e-9);
            assert_eq!(outcome, Err(AxiomViolation::TangentDim { expected: 1, found: 2 }));
        }

        #[test]
        fn nan_residual_is_a_violation() {
            let outcome = check_boxplus_boxminus(&Circle(0.0), &Vector1::new(f64::NAN), 1e-9);
            assert!(
                matches!(outcome, Err(AxiomViolation::BoxplusBoxminus { .. })),
                "{outcome:?}"
            );
        }

        #[test]
        fn violation_messages_name_the_axiom() {
            let violation = AxiomViolation::BoxplusBoxminus {
                residual: 0.5,
                tolerance: 1e-9,
            };
            assert!(violation.to_string().starts_with("(x ⊞ δ) ⊟ x ≠ δ"));
            let violation = AxiomViolation::<f64>::BoxminusBoxplus {
                residual: 0.5,
                tolerance: 1e-9,
            };
            assert!(violation.to_string().starts_with("x ⊞ (y ⊟ x) ≠ y"));
        }

        #[cfg(feature = "alloc")]
        mod dynamic {
            use nalgebra::DVector;

            use super::*;

            /// $\mathbb{R}^n$ with $n$ chosen at runtime, as a `Dyn` manifold.
            #[derive(Clone, Debug)]
            struct Line(DVector<f64>);

            impl Manifold for Line {
                type Scalar = f64;
                type Tangent = DVector<f64>;
                fn tangent_dim(&self) -> usize {
                    self.0.len()
                }
                fn boxplus(&self, delta: &DVector<f64>) -> Self {
                    Self(&self.0 + delta)
                }
                fn boxminus(&self, base: &Self) -> DVector<f64> {
                    &self.0 - &base.0
                }
            }

            fn sample(dimension: usize) -> impl Strategy<Value = DVector<f64>> {
                proptest::collection::vec(-10.0..10.0_f64, dimension).prop_map(DVector::from_vec)
            }

            proptest! {
                #[test]
                fn dyn_line_satisfies_axioms(
                    (base, target, recovered) in (1_usize..8).prop_flat_map(|dimension| (sample(dimension), sample(dimension), sample(dimension)))
                ) {
                    check(&Line(base), &Line(target), &recovered, 1e-9)?;
                }
            }

            #[test]
            fn wrong_dyn_delta_is_reported_not_panicked() {
                let base = Line(DVector::zeros(3));
                let residual = check(&base, &base, &DVector::zeros(2), 1e-9);
                assert_eq!(residual, Err(AxiomViolation::TangentDim { expected: 3, found: 2 }));
            }
        }
    }
}

/// $\mathbb{R}^n$ as a manifold: $\boxplus$ is `+`, $\boxminus$ is `-`.
///
/// ```math
/// x \boxplus \delta = x + \delta, \qquad y \boxminus x = y - x
/// ```
///
/// One blanket impl on `nalgebra::OVector<T, D>` covers `SVector<T, N>` (stack-allocated,
/// `no_std`) and `DVector<T>` (heap-allocated, with the `alloc` feature), for any `T: RealField`
/// (`f32`, `f64`). A vector state needs no wrapper type: the state is its own tangent vector.
///
/// The axioms hold up to floating-point rounding, about one ULP of the operands: $1 + 10^{-17}$
/// rounds to $1$, so $(x \boxplus \delta) \boxminus x$ need not equal $\delta$ exactly.
///
/// # Dimensions
///
/// For `DVector`, a $\delta$ whose length differs from $x$'s makes nalgebra's `+` and `-` panic.
/// Matching lengths is the caller's job (the `Manifold` signature decision in `docs/design.md`);
/// [`axioms::check_tangent_dim`] reports a mismatch as an error in tests.
///
/// # Examples
///
/// ```
/// use manifolds::{Manifold, axioms};
/// use manifolds::nalgebra::Vector3;
///
/// let (start, end) = (Vector3::new(1.0, 2.0, 3.0), Vector3::new(4.0, 6.0, 3.0));
/// let delta = end.boxminus(&start);
/// assert_eq!(delta, Vector3::new(3.0, 4.0, 0.0));
/// assert_eq!(start.boxplus(&delta), end);
/// axioms::check(&start, &end, &delta, 1e-12)?;
///
/// # #[cfg(feature = "alloc")]
/// # {
/// // The same impl serves a state sized at runtime.
/// use manifolds::nalgebra::DVector;
/// let state = DVector::from_vec(vec![1.0, 2.0]);
/// assert_eq!(state.tangent_dim(), 2);
/// # }
/// # Ok::<(), axioms::AxiomViolation<f64>>(())
/// ```
pub mod euclidean {
    use super::{Allocator, DefaultAllocator, Dim, Manifold, OMatrix, OVector, RealField, Tangent};

    impl<T, D> Manifold for OVector<T, D>
    where
        T: RealField,
        D: Dim,
        DefaultAllocator: Allocator<D>,
    {
        type Scalar = T;
        type Tangent = Self;
        fn tangent_dim(&self) -> usize {
            self.nrows()
        }
        /// $x \boxplus \delta = x + \delta$.
        fn boxplus(&self, delta: &Tangent<Self>) -> Self {
            self + delta
        }
        /// $y \boxminus x = y - x$.
        fn boxminus(&self, base: &Self) -> Tangent<Self> {
            self - base
        }
        /// $G = I$: translation does not change the tangent space.
        fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<OMatrix<T, D, D>>
        where
            DefaultAllocator: Allocator<D, D>,
        {
            let (rows, _) = correction.shape_generic();
            Some(OMatrix::identity_generic(rows, rows))
        }
    }
    #[cfg(test)]
    mod tests {
        use nalgebra::{RealField, SVector, Scalar, Vector3};
        use proptest::prelude::*;
        use proptest::strategy::ValueTree;
        use proptest::test_runner::TestRunner;

        use super::super::{Manifold, axioms};

        /// Elements $\pm 10^e$ with $e \in [-30, 30)$, in scalar type `T`: magnitudes spread over
        /// 60 decades, well inside the `f32` range so sums never overflow.
        fn element<T: RealField>() -> impl Strategy<Value = T> {
            (any::<bool>(), -30.0..30.0_f64).prop_map(|(negative, exponent)| {
                let magnitude = 10.0_f64.powf(exponent);
                nalgebra::convert(if negative { -magnitude } else { magnitude })
            })
        }

        /// A vector in $\mathbb{R}^N$ whose $N$ elements are each drawn from `element`.
        fn svector_variable<S, const N: usize>(element: S) -> impl Strategy<Value = SVector<S::Value, N>>
        where
            S: Strategy,
            S::Value: Scalar,
        {
            prop::array::uniform::<S, N>(element).prop_map(SVector::from)
        }

        /// Axiom tolerance for one sample: a few ULPs of its largest operands.
        ///
        /// Each residual component is two roundings of relative error $\epsilon / 2$ on operands
        /// no larger than
        /// $m_i = \max(\lvert x_i \rvert, \lvert y_i \rvert, \lvert \delta_i \rvert)$:
        ///
        /// ```math
        /// \lvert r_i \rvert \le 2 \epsilon m_i
        /// \quad \Rightarrow \quad
        /// \lVert r \rVert \le 2 \epsilon \lVert m \rVert
        /// ```
        macro_rules! ulp_tolerance {
            ($scalar:ty, $state:expr, $other:expr, $delta:expr) => {{
                let scale = $state.abs().sup(&$other.abs()).sup(&$delta.abs());
                2.0 * <$scalar>::EPSILON * scale.norm()
            }};
        }

        /// One axiom proptest per `name: scalar, N;` row, on `SVector<scalar, N>`, at
        /// [`ulp_tolerance`].
        macro_rules! svector_axioms {
            ($($name:ident: $scalar:ty, $dimension:literal;)*) => {
                proptest! {
                    $(
                        #[test]
                        fn $name(
                            state in svector_variable::<_, $dimension>(element::<$scalar>()),
                            other in svector_variable::<_, $dimension>(element::<$scalar>()),
                            delta in svector_variable::<_, $dimension>(element::<$scalar>()),
                        ) {
                            let tolerance = ulp_tolerance!($scalar, state, other, delta);
                            axioms::check(&state, &other, &delta, tolerance)?;
                        }
                    )*
                }
            };
        }

        svector_axioms! {
            r1_f32: f32, 1;
            r2_f32: f32, 2;
            r3_f32: f32, 3;
            r4_f32: f32, 4;
            r6_f32: f32, 6;
            r9_f32: f32, 9;
            r15_f32: f32, 15;
            r1_f64: f64, 1;
            r2_f64: f64, 2;
            r3_f64: f64, 3;
            r4_f64: f64, 4;
            r6_f64: f64, 6;
            r9_f64: f64, 9;
            r15_f64: f64, 15;
        }

        /// $1 + 10^{-17}$ rounds to $1$, so $(x \boxplus \delta) \boxminus x = 0 \ne \delta$:
        /// the axioms are not exact, and the tolerance cannot be zero.
        #[test]
        fn not_exact() {
            let (state, delta) = (SVector::<f64, 1>::new(1.0), SVector::<f64, 1>::new(1e-17));
            assert!(axioms::check(&state, &state, &delta, 0.0).is_err());
        }

        /// A quarter of [`ulp_tolerance`] fails on some samples, so the residual really is about
        /// one ULP and the bound is doing work.
        ///
        /// One dimension, so the residual norm is a single component, and a fixed seed, so the
        /// count is reproducible.
        #[test]
        fn tolerance_is_not_vacuous() {
            let sample = (
                svector_variable::<_, 1>(element::<f64>()),
                svector_variable::<_, 1>(element::<f64>()),
                svector_variable::<_, 1>(element::<f64>()),
            );
            let mut runner = TestRunner::deterministic();
            let too_tight = (0..10_000)
                .filter_map(|_| sample.new_tree(&mut runner).ok())
                .map(|tree| tree.current())
                .filter(|(state, other, delta)| {
                    let tolerance: f64 = 0.25 * ulp_tolerance!(f64, state, other, delta);
                    axioms::check(state, other, delta, tolerance).is_err()
                })
                .count();
            std::println!("{too_tight} of 10000 samples exceed a quarter of the tolerance");
            assert!(too_tight > 0);
        }

        /// A hand-checked $\mathbb{R}^3$ step: $\boxplus$ and $\boxminus$ are `+` and `-`.
        #[test]
        fn boxplus_and_boxminus_are_vector_arithmetic() {
            let (start, end) = (Vector3::new(1.0, 2.0, 3.0), Vector3::new(4.0, 6.0, 3.0));
            assert_eq!(end.boxminus(&start), Vector3::new(3.0, 4.0, 0.0));
            assert_eq!(start.boxplus(&Vector3::new(3.0, 4.0, 0.0)), end);
            assert_eq!(start.tangent_dim(), 3);
        }

        #[cfg(feature = "alloc")]
        mod dynamic {
            use nalgebra::{DVector, Scalar};
            use proptest::prelude::*;

            use super::{axioms, element};

            /// Largest tangent dimension $n$ sampled; $n$ is drawn from $[1, n_{\max}]$.
            const MAX_DIM: usize = 16;

            /// A vector in $\mathbb{R}^n$ whose $n$ elements are each drawn from `element`.
            fn dvector_variable<S>(element: S, dimension: usize) -> impl Strategy<Value = DVector<S::Value>>
            where
                S: Strategy,
                S::Value: Scalar,
            {
                proptest::collection::vec(element, dimension).prop_map(DVector::from_vec)
            }

            /// One axiom proptest per `name: scalar;` row, on `DVector<scalar>` with $n$ drawn at
            /// runtime, so $x$, $y$ and $\delta$ share one $n$; at [`ulp_tolerance`].
            macro_rules! dvector_axioms {
                ($($name:ident: $scalar:ty;)*) => {
                    proptest! {
                        $(
                            #[test]
                            fn $name(
                                (state, other, delta) in (1..=MAX_DIM).prop_flat_map(|dimension| (
                                    dvector_variable(element::<$scalar>(), dimension),
                                    dvector_variable(element::<$scalar>(), dimension),
                                    dvector_variable(element::<$scalar>(), dimension),
                                ))
                            ) {
                                let tolerance = ulp_tolerance!($scalar, state, other, delta);
                                axioms::check(&state, &other, &delta, tolerance)?;
                            }
                        )*
                    }
                };
            }

            dvector_axioms! {
                rn_f32: f32;
                rn_f64: f64;
            }

            #[test]
            fn mismatched_delta_is_reported_not_panicked() {
                let state = DVector::<f64>::zeros(3);
                let outcome = axioms::check(&state, &state, &DVector::zeros(2), 1e-9);
                assert_eq!(
                    outcome,
                    Err(axioms::AxiomViolation::TangentDim { expected: 3, found: 2 })
                );
            }
        }
    }
}
/// $SO(2)$: planar rotations, stored as a unit complex number.
///
/// ```math
/// x \boxplus \delta = x \cdot \operatorname{Exp}(\delta), \qquad
/// y \boxminus x = \operatorname{Log}(x^{-1} \cdot y) \in (-\pi, \pi]
/// ```
///
/// $SO(2)$ is commutative, so left and right perturbations coincide and [`So2`](so2::So2) needs no
/// perturbation-side type parameter, unlike [`so3`].
///
/// $\boxminus$ always takes the short way round: a heading that turns from $3.0$ rad to $-3.0$ rad
/// has moved $2\pi - 6 \approx 0.28$ rad, not $-6$ rad. That wrap is what keeps a filter from
/// seeing a $359°$ innovation where the truth is $-1°$.
///
/// # Examples
///
/// ```
/// use core::f64::consts::PI;
/// use manifolds::so2::So2;
/// use manifolds::{Manifold, axioms};
/// use manifolds::nalgebra::Vector1;
///
/// let heading = So2::from_radians(3.0);
/// let turned = heading.boxplus(&Vector1::new(0.5));
/// // 3.5 rad is past π, so the angle wraps to 3.5 − 2π.
/// assert!((turned.radians() - (3.5 - 2.0 * PI)).abs() < 1e-12);
/// assert!((turned.boxminus(&heading).x - 0.5).abs() < 1e-12);
/// axioms::check(&heading, &turned, &Vector1::new(0.5), 1e-12)?;
/// # Ok::<(), axioms::AxiomViolation<f64>>(())
/// ```
pub mod so2 {
    use nalgebra::{RealField, UnitComplex, Vector1};

    use super::{Manifold, Tangent};

    /// A planar rotation $x \in SO(2)$: a heading, or the orientation part of a 2-D pose.
    ///
    /// Stored as a unit complex number $x = \cos\theta + i \sin\theta$
    /// ([`nalgebra::UnitComplex`]), not as a bare angle $\theta$. Composition is then a complex
    /// product, $\operatorname{Log}$ is a single `atan2`, and there is no wrap state to keep
    /// normalized: $\theta$ and $\theta + 2\pi$ are the same element. The representation is
    /// private, so it can change without breaking callers; [`radians`](So2::radians) and
    /// [`from_radians`](So2::from_radians) convert at the boundary.
    ///
    /// $\boxplus$ renormalizes the result, so the stored complex number stays on the unit circle
    /// however many steps a filter takes.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use manifolds::Manifold;
    /// use manifolds::so2::So2;
    ///
    /// let (start, end) = (So2::from_radians(3.0), So2::from_radians(-3.0));
    /// // The short way round, across ±π, rather than back through 0.
    /// assert!((end.boxminus(&start).x - (2.0 * PI - 6.0)).abs() < 1e-12);
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct So2<T: RealField> {
        /// The rotation $\cos\theta + i \sin\theta$.
        rotation: UnitComplex<T>,
    }

    impl<T: RealField> So2<T> {
        /// The identity rotation, $\theta = 0$.
        ///
        /// # Returns
        ///
        /// The element $1 + 0i$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so2::So2;
        ///
        /// assert_eq!(So2::<f64>::identity().radians(), 0.0);
        /// ```
        pub fn identity() -> Self {
            Self {
                rotation: UnitComplex::identity(),
            }
        }

        /// The rotation by an angle $\theta$ given in radians.
        ///
        /// ```math
        /// x = \operatorname{Exp}(\theta) = \cos\theta + i \sin\theta
        /// ```
        ///
        /// The unit is in the name so a call site that passes degrees reads as wrong; use
        /// [`from_degrees`](So2::from_degrees) for degrees.
        ///
        /// # Arguments
        ///
        /// * `radians` - The angle $\theta$ in radians. Any real value; $\theta$ and
        ///   $\theta + 2\pi$ give the same rotation.
        ///
        /// # Returns
        ///
        /// The rotation $\operatorname{Exp}(\theta)$.
        ///
        /// # Examples
        ///
        /// ```
        /// use core::f64::consts::PI;
        /// use manifolds::so2::So2;
        ///
        /// let heading = So2::from_radians(0.5 + 2.0 * PI);
        /// assert!((heading.radians() - 0.5).abs() < 1e-12);
        /// ```
        pub fn from_radians(radians: T) -> Self {
            Self {
                rotation: UnitComplex::new(radians),
            }
        }

        /// The rotation by an angle given in degrees.
        ///
        /// ```math
        /// x = \operatorname{Exp}\left(\frac{\pi}{180} \theta_\text{deg}\right)
        /// ```
        ///
        /// # Arguments
        ///
        /// * `degrees` - The angle in degrees. Any real value; $360°$ apart gives the same
        ///   rotation.
        ///
        /// # Returns
        ///
        /// The same rotation as [`from_radians`](So2::from_radians) with the angle converted.
        ///
        /// # Examples
        ///
        /// ```
        /// use core::f64::consts::FRAC_PI_2;
        /// use manifolds::so2::So2;
        ///
        /// let heading = So2::from_degrees(90.0);
        /// assert!((heading.radians() - FRAC_PI_2).abs() < 1e-12);
        /// ```
        pub fn from_degrees(degrees: T) -> Self {
            Self::from_radians(degrees * T::pi() / nalgebra::convert::<f64, T>(180.0))
        }

        /// Wraps an existing unit complex number.
        ///
        /// # Arguments
        ///
        /// * `rotation` - The rotation $\cos\theta + i \sin\theta$.
        ///
        /// # Returns
        ///
        /// The same rotation as an element of $SO(2)$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so2::So2;
        /// use manifolds::nalgebra::UnitComplex;
        ///
        /// let heading = So2::from_unit_complex(UnitComplex::new(0.5_f64));
        /// assert!((heading.radians() - 0.5).abs() < 1e-12);
        /// ```
        pub const fn from_unit_complex(rotation: UnitComplex<T>) -> Self {
            Self { rotation }
        }

        /// The angle $\theta \in (-\pi, \pi]$ of this rotation, in radians.
        ///
        /// ```math
        /// \theta = \operatorname{Log}(x) = \operatorname{atan2}(\sin\theta, \cos\theta)
        /// ```
        ///
        /// # Returns
        ///
        /// $\theta$ in radians, in $(-\pi, \pi]$. A half turn is always $+\pi$, never $-\pi$.
        ///
        /// # Examples
        ///
        /// ```
        /// use core::f64::consts::PI;
        /// use manifolds::so2::So2;
        ///
        /// assert!((So2::from_radians(3.5).radians() - (3.5 - 2.0 * PI)).abs() < 1e-12);
        /// assert_eq!(So2::from_radians(-PI).radians(), PI);
        /// ```
        pub fn radians(&self) -> T {
            log(&self.rotation)
        }

        /// The angle of this rotation, in degrees.
        ///
        /// ```math
        /// \theta_\text{deg} = \frac{180}{\pi} \operatorname{Log}(x)
        /// ```
        ///
        /// # Returns
        ///
        /// The angle in degrees, in $(-180°, 180°]$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so2::So2;
        ///
        /// assert!((So2::from_degrees(270.0_f64).degrees() + 90.0).abs() < 1e-9);
        /// ```
        pub fn degrees(&self) -> T {
            self.radians() * nalgebra::convert::<f64, T>(180.0) / T::pi()
        }

        /// The rotation as a unit complex number.
        ///
        /// # Returns
        ///
        /// A reference to the stored $\cos\theta + i \sin\theta$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so2::So2;
        ///
        /// let quarter = So2::from_radians(core::f64::consts::FRAC_PI_2);
        /// assert!((quarter.unit_complex().sin_angle() - 1.0).abs() < 1e-12);
        /// ```
        pub const fn unit_complex(&self) -> &UnitComplex<T> {
            &self.rotation
        }
    }

    /// $\operatorname{Log}: SO(2) \to (-\pi, \pi]$, the angle of a unit complex number.
    ///
    /// `atan2` returns $-\pi$ for $(-1, -0)$, a half turn reached from below. That is the same
    /// rotation as $+\pi$, so it is mapped to $+\pi$ to keep the range half-open.
    fn log<T: RealField>(rotation: &UnitComplex<T>) -> T {
        let angle = rotation.angle();
        if angle <= -T::pi() { T::pi() } else { angle }
    }

    impl<T: RealField> Manifold for So2<T> {
        type Scalar = T;
        type Tangent = Vector1<T>;
        fn tangent_dim(&self) -> usize {
            1
        }
        /// $x \boxplus \delta = x \cdot \operatorname{Exp}(\delta)$, renormalized.
        fn boxplus(&self, delta: &Tangent<Self>) -> Self {
            let mut rotation = self.rotation.clone() * UnitComplex::new(delta.x.clone());
            rotation.renormalize();
            Self { rotation }
        }
        /// $y \boxminus x = \operatorname{Log}(x^{-1} \cdot y) \in (-\pi, \pi]$.
        fn boxminus(&self, base: &Self) -> Tangent<Self> {
            Vector1::new(log(&(base.rotation.inverse() * self.rotation.clone())))
        }
    }

    #[cfg(test)]
    mod tests {
        use core::f64::consts::PI;

        use nalgebra::{Complex, UnitComplex, Vector1};
        use proptest::prelude::*;

        use super::super::{Manifold, axioms};
        use super::So2;

        /// Largest $\lvert\delta\rvert$ sampled: inside the injectivity radius $\pi$, with room
        /// for rounding.
        const MAX_STEP: f64 = PI - 1e-6;

        proptest! {
            #[test]
            fn axioms_f64(state in -PI..=PI, target in -PI..=PI, delta in -MAX_STEP..MAX_STEP) {
                axioms::check(&So2::from_radians(state), &So2::from_radians(target), &Vector1::new(delta), 1e-12)?;
            }

            #[test]
            fn axioms_f32(state in -PI..=PI, target in -PI..=PI, delta in -MAX_STEP..MAX_STEP) {
                let (state, target, delta): (f32, f32, f32) = (nalgebra::convert(state), nalgebra::convert(target), nalgebra::convert(delta));
                axioms::check(&So2::from_radians(state), &So2::from_radians(target), &Vector1::new(delta), 1e-5)?;
            }

            #[test]
            fn boxminus_is_in_half_open_range(state in -10.0..10.0_f64, target in -10.0..10.0_f64) {
                let delta = So2::from_radians(target).boxminus(&So2::from_radians(state)).x;
                prop_assert!(-PI < delta && delta <= PI, "{delta} outside (-π, π]");
            }

            /// Repeated small steps keep the stored complex number on the unit circle.
            #[test]
            fn boxplus_stays_normalized(steps in prop::collection::vec(-MAX_STEP..MAX_STEP, 1..2000)) {
                let mut state = So2::from_radians(0.3);
                for delta in steps {
                    state = state.boxplus(&Vector1::new(delta));
                }
                prop_assert!((state.unit_complex().norm() - 1.0).abs() < 4.0 * f64::EPSILON);
            }
        }

        /// The acceptance case: $3.0 \boxplus 0.5 = 3.5 - 2\pi$, and $\boxminus$ gives $0.5$ back.
        #[test]
        fn turning_past_pi_wraps() {
            let heading = So2::from_radians(3.0);
            let turned = heading.boxplus(&Vector1::new(0.5));
            assert!((turned.radians() - (3.5 - 2.0 * PI)).abs() < 1e-12);
            assert!((turned.boxminus(&heading).x - 0.5).abs() < 1e-12);
        }

        /// Exactly at $\pm\pi$: both signs of zero in the imaginary part give $+\pi$.
        #[test]
        fn half_turn_is_plus_pi() {
            let identity = So2::<f64>::identity();
            for imaginary in [0.0, -0.0] {
                let half = So2::from_unit_complex(UnitComplex::new_unchecked(Complex::new(-1.0, imaginary)));
                assert_eq!(half.radians(), PI);
                assert_eq!(half.boxminus(&identity).x, PI);
            }
        }

        /// Just either side of $\pm\pi$: the result stays in $(-\pi, \pi]$ and on the short side.
        #[test]
        fn near_pi_stays_in_range() {
            let state = So2::<f64>::identity();
            for (angle, expected) in [
                (PI - 1e-9, PI - 1e-9),
                (PI + 1e-9, -PI + 1e-9),
                (-PI + 1e-9, -PI + 1e-9),
                (-PI - 1e-9, PI - 1e-9),
            ] {
                let delta = So2::from_radians(angle).boxminus(&state).x;
                assert!(-PI < delta && delta <= PI, "{angle}: {delta} outside (-π, π]");
                assert!((delta - expected).abs() < 1e-12, "{angle}: {delta} != {expected}");
            }
        }

        /// Axioms at targeted points near the wrap, with steps near the injectivity radius.
        #[test]
        fn axioms_near_pi() {
            for state in [PI, -PI, PI - 1e-9, -PI + 1e-9] {
                for delta in [MAX_STEP, -MAX_STEP, 1e-12, -1e-12] {
                    let (state, delta) = (So2::from_radians(state), Vector1::new(delta));
                    axioms::check(&state, &state.boxplus(&delta), &delta, 1e-12).unwrap();
                }
            }
        }
    }
}
/// $SO(3)$: 3-D rotations, stored as a unit quaternion.
///
/// ```math
/// \begin{aligned}
/// \text{right (local):}\quad & x \boxplus \delta = x \cdot \operatorname{Exp}(\delta),
///   & y \boxminus x &= \operatorname{Log}(x^{-1} y) \\
/// \text{left (global):}\quad & x \boxplus \delta = \operatorname{Exp}(\delta) \cdot x,
///   & y \boxminus x &= \operatorname{Log}(y\, x^{-1})
/// \end{aligned}
/// ```
///
/// The perturbation side is a type parameter, [`Right`](so3::Right) or [`Left`](so3::Left), not a
/// runtime flag: it changes what the tangent vector (and so the covariance) means, so a filter must
/// not be able to mix the two. With `Right` the error $\delta$ is in the body frame; with `Left` it
/// is in the world frame. The two are related by the rotation itself:
///
/// ```math
/// \delta_{\text{left}} = R(x)\, \delta_{\text{right}}
/// ```
///
/// $\operatorname{Exp}$ and $\operatorname{Log}$ are written here rather than taken from nalgebra,
/// so their accuracy at $\theta \to 0$ and $\theta \to \pi$ is tested in this crate.
///
/// Built in-house: `sophus_lie` is not usable `no_std` (it forces `std` on its dependencies) and
/// pins an older nalgebra.
///
/// # Examples
///
/// ```
/// use core::f64::consts::FRAC_PI_2;
/// use manifolds::so3::{Left, Right, So3};
/// use manifolds::{Manifold, axioms};
/// use manifolds::nalgebra::Vector3;
///
/// // Yaw 90°, then a small roll about the body x axis (right) or the world x axis (left).
/// let yaw = Vector3::new(0.0, 0.0, FRAC_PI_2);
/// let roll = Vector3::new(0.1, 0.0, 0.0);
/// let body: So3<f64, Right> = So3::from_rotation_vector(&yaw);
/// let world: So3<f64, Left> = So3::from_rotation_vector(&yaw);
/// let (body_rolled, world_rolled) = (body.boxplus(&roll), world.boxplus(&roll));
/// // Body x after a 90° yaw is world y: the two sides give different rotations.
/// assert!((body_rolled.unit_quaternion().angle_to(world_rolled.unit_quaternion())) > 0.1);
/// axioms::check(&body, &body_rolled, &roll, 1e-12)?;
/// # Ok::<(), axioms::AxiomViolation<f64>>(())
/// ```
pub mod so3 {
    use core::marker::PhantomData;

    use nalgebra::{Quaternion, RealField, Unit, UnitQuaternion, Vector3};

    use super::{Manifold, Tangent};

    /// Composition rules for one perturbation side. Sealed: [`Right`] and [`Left`] are the only
    /// sides.
    mod sealed {
        use nalgebra::{RealField, UnitQuaternion};

        /// How $\boxplus$ and $\boxminus$ compose the perturbation with the state.
        pub trait Side {
            /// The state moved by the perturbation $e = \operatorname{Exp}(\delta)$.
            fn compose<T: RealField>(state: &UnitQuaternion<T>, perturbation: &UnitQuaternion<T>) -> UnitQuaternion<T>;
            /// The perturbation $e$ that takes $x$ to $y$.
            fn difference<T: RealField>(target: &UnitQuaternion<T>, state: &UnitQuaternion<T>) -> UnitQuaternion<T>;
        }
    }

    /// The side a perturbation is applied on: [`Right`] (body frame) or [`Left`] (world frame).
    ///
    /// Sealed, so the two sides cannot be extended.
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::so3::{Perturbation, Right, So3};
    ///
    /// fn identity<P: Perturbation>() -> So3<f64, P> {
    ///     So3::identity()
    /// }
    /// assert_eq!(identity::<Right>().rotation_vector().norm(), 0.0);
    /// ```
    pub trait Perturbation: sealed::Side + Copy + core::fmt::Debug + PartialEq {}

    /// Right (local, body-frame) perturbation.
    ///
    /// ```math
    /// x \boxplus \delta = x \cdot \operatorname{Exp}(\delta), \qquad
    /// y \boxminus x = \operatorname{Log}(x^{-1} y)
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::Manifold;
    /// use manifolds::so3::{Right, So3};
    /// use manifolds::nalgebra::Vector3;
    ///
    /// let attitude: So3<f64, Right> = So3::from_rotation_vector(&Vector3::new(0.0, 0.0, 1.0));
    /// let delta = Vector3::new(0.1, 0.0, 0.0);
    /// assert!((attitude.boxplus(&delta).boxminus(&attitude) - delta).norm() < 1e-12);
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Right;

    /// Left (global, world-frame) perturbation.
    ///
    /// ```math
    /// x \boxplus \delta = \operatorname{Exp}(\delta) \cdot x, \qquad
    /// y \boxminus x = \operatorname{Log}(y\, x^{-1})
    /// ```
    ///
    /// # Examples
    ///
    /// ```
    /// use manifolds::Manifold;
    /// use manifolds::so3::{Left, So3};
    /// use manifolds::nalgebra::Vector3;
    ///
    /// let attitude: So3<f64, Left> = So3::from_rotation_vector(&Vector3::new(0.0, 0.0, 1.0));
    /// let delta = Vector3::new(0.1, 0.0, 0.0);
    /// assert!((attitude.boxplus(&delta).boxminus(&attitude) - delta).norm() < 1e-12);
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Left;

    impl sealed::Side for Right {
        /// $x \cdot e$.
        fn compose<T: RealField>(state: &UnitQuaternion<T>, perturbation: &UnitQuaternion<T>) -> UnitQuaternion<T> {
            state * perturbation
        }
        /// $x^{-1} y$.
        fn difference<T: RealField>(target: &UnitQuaternion<T>, state: &UnitQuaternion<T>) -> UnitQuaternion<T> {
            state.inverse() * target
        }
    }
    impl Perturbation for Right {}

    impl sealed::Side for Left {
        /// $e \cdot x$.
        fn compose<T: RealField>(state: &UnitQuaternion<T>, perturbation: &UnitQuaternion<T>) -> UnitQuaternion<T> {
            perturbation * state
        }
        /// $y\, x^{-1}$.
        fn difference<T: RealField>(target: &UnitQuaternion<T>, state: &UnitQuaternion<T>) -> UnitQuaternion<T> {
            target * state.inverse()
        }
    }
    impl Perturbation for Left {}

    /// A 3-D rotation $x \in SO(3)$ with perturbation side `P`: an attitude.
    ///
    /// Stored as a unit quaternion $q = (w, v)$ ([`nalgebra::UnitQuaternion`]), not as Euler angles
    /// (gimbal lock) and not as four free numbers (a singular $4 \times 4$ covariance). The
    /// uncertainty lives in the 3-D tangent space instead, which is the error-state formulation.
    /// The representation is private; [`from_rotation_vector`](So3::from_rotation_vector) and
    /// [`rotation_vector`](So3::rotation_vector) convert at the boundary.
    ///
    /// $\boxplus$ renormalizes the quaternion, so it stays a unit quaternion however many steps a
    /// filter takes. $\boxminus$ always returns the shortest rotation,
    /// $\lVert y \boxminus x \rVert \le \pi$, whichever of $q$ and $-q$ (the same rotation) is
    /// stored.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::FRAC_PI_2;
    /// use manifolds::Manifold;
    /// use manifolds::so3::{Right, So3};
    /// use manifolds::nalgebra::Vector3;
    ///
    /// let level: So3<f64, Right> = So3::identity();
    /// let pitched = level.boxplus(&Vector3::new(0.0, FRAC_PI_2, 0.0));
    /// assert!((pitched.boxminus(&level) - Vector3::new(0.0, FRAC_PI_2, 0.0)).norm() < 1e-12);
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct So3<T: RealField, P: Perturbation> {
        /// The rotation $q = (w, v)$, $\lVert q \rVert = 1$.
        rotation: UnitQuaternion<T>,
        /// The perturbation side; zero-sized.
        side: PhantomData<P>,
    }

    impl<T: RealField, P: Perturbation> So3<T, P> {
        /// The identity rotation.
        ///
        /// # Returns
        ///
        /// The element $q = (1, 0, 0, 0)$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so3::{Right, So3};
        ///
        /// assert_eq!(So3::<f64, Right>::identity().rotation_vector().norm(), 0.0);
        /// ```
        pub fn identity() -> Self {
            Self::from_unit_quaternion(UnitQuaternion::identity())
        }

        /// Wraps an existing unit quaternion.
        ///
        /// # Arguments
        ///
        /// * `rotation` - The rotation $q$. Either sign may be given; $q$ and $-q$ are the same
        ///   rotation and behave identically.
        ///
        /// # Returns
        ///
        /// The same rotation as an element of $SO(3)$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so3::{Left, So3};
        /// use manifolds::nalgebra::{UnitQuaternion, Vector3};
        ///
        /// let quaternion = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, 0.5_f64));
        /// let attitude: So3<f64, Left> = So3::from_unit_quaternion(quaternion);
        /// assert!((attitude.rotation_vector().z - 0.5).abs() < 1e-12);
        /// ```
        pub const fn from_unit_quaternion(rotation: UnitQuaternion<T>) -> Self {
            Self {
                rotation,
                side: PhantomData,
            }
        }

        /// The rotation by a rotation vector $\phi$ (axis times angle, angle in radians).
        ///
        /// ```math
        /// x = \operatorname{Exp}(\phi)
        ///   = \left( \cos\tfrac{\theta}{2},\ \tfrac{\sin(\theta/2)}{\theta}\, \phi \right),
        /// \qquad \theta = \lVert\phi\rVert
        /// ```
        ///
        /// For an axis and a separate angle, [`from_axis_radians`](So3::from_axis_radians) and
        /// [`from_axis_degrees`](So3::from_axis_degrees) put the unit in the call.
        ///
        /// # Arguments
        ///
        /// * `rotation_vector` - The rotation vector $\phi$; its length is the angle in radians.
        ///   Any length; below a small threshold a Taylor series replaces
        ///   $\sin(\theta/2)/\theta$, so $\phi = 0$ is exact.
        ///
        /// # Returns
        ///
        /// The rotation $\operatorname{Exp}(\phi)$.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so3::{Right, So3};
        /// use manifolds::nalgebra::Vector3;
        ///
        /// let rotation_vector = Vector3::new(0.1, -0.2, 0.3);
        /// let attitude: So3<f64, Right> = So3::from_rotation_vector(&rotation_vector);
        /// assert!((attitude.rotation_vector() - rotation_vector).norm() < 1e-15);
        /// ```
        pub fn from_rotation_vector(rotation_vector: &Vector3<T>) -> Self {
            Self::from_unit_quaternion(exp(rotation_vector))
        }

        /// The rotation about an axis by an angle given in radians.
        ///
        /// ```math
        /// x = \operatorname{Exp}(\theta\, \hat{n})
        /// ```
        ///
        /// # Arguments
        ///
        /// * `axis` - The unit axis $\hat{n}$.
        /// * `radians` - The angle $\theta$ in radians, right-handed about `axis`.
        ///
        /// # Returns
        ///
        /// The rotation by `radians` about `axis`.
        ///
        /// # Examples
        ///
        /// ```
        /// use manifolds::so3::{Right, So3};
        /// use manifolds::nalgebra::Vector3;
        ///
        /// let attitude: So3<f64, Right> = So3::from_axis_radians(&Vector3::z_axis(), 0.5);
        /// assert!((attitude.rotation_vector() - Vector3::new(0.0, 0.0, 0.5)).norm() < 1e-15);
        /// ```
        pub fn from_axis_radians(axis: &Unit<Vector3<T>>, radians: T) -> Self {
            Self::from_rotation_vector(&axis.scale(radians))
        }

        /// The rotation about an axis by an angle given in degrees.
        ///
        /// ```math
        /// x = \operatorname{Exp}\left(\frac{\pi}{180} \theta_\text{deg}\, \hat{n}\right)
        /// ```
        ///
        /// # Arguments
        ///
        /// * `axis` - The unit axis $\hat{n}$.
        /// * `degrees` - The angle in degrees, right-handed about `axis`.
        ///
        /// # Returns
        ///
        /// The same rotation as [`from_axis_radians`](So3::from_axis_radians) with the angle
        /// converted.
        ///
        /// # Examples
        ///
        /// ```
        /// use core::f64::consts::FRAC_PI_2;
        /// use manifolds::so3::{Right, So3};
        /// use manifolds::nalgebra::Vector3;
        ///
        /// let attitude: So3<f64, Right> = So3::from_axis_degrees(&Vector3::z_axis(), 90.0);
        /// assert!((attitude.rotation_vector().z - FRAC_PI_2).abs() < 1e-12);
        /// ```
        pub fn from_axis_degrees(axis: &Unit<Vector3<T>>, degrees: T) -> Self {
            Self::from_axis_radians(axis, degrees * T::pi() / nalgebra::convert::<f64, T>(180.0))
        }

        /// The rotation vector $\phi$ (axis times angle) of this rotation.
        ///
        /// The shortest one: $\lVert\phi\rVert \le \pi$.
        ///
        /// ```math
        /// \phi = \operatorname{Log}(x) = \frac{2 \operatorname{atan2}(\lVert v \rVert, w)}{\lVert v \rVert}\, v,
        /// \qquad w \ge 0
        /// ```
        ///
        /// # Returns
        ///
        /// $\phi$ in radians: the shortest rotation, so its angle is at most $\pi$.
        ///
        /// # Examples
        ///
        /// ```
        /// use core::f64::consts::PI;
        /// use manifolds::so3::{Right, So3};
        /// use manifolds::nalgebra::Vector3;
        ///
        /// // A 3π/2 turn about z is a π/2 turn the other way.
        /// let attitude: So3<f64, Right> = So3::from_rotation_vector(&Vector3::new(0.0, 0.0, 1.5 * PI));
        /// assert!((attitude.rotation_vector() - Vector3::new(0.0, 0.0, -0.5 * PI)).norm() < 1e-12);
        /// ```
        pub fn rotation_vector(&self) -> Vector3<T> {
            log(&self.rotation)
        }

        /// The rotation as a unit quaternion.
        ///
        /// # Returns
        ///
        /// A reference to the stored $q$. Its sign is not normalized: $q$ and $-q$ are the same
        /// rotation.
        ///
        /// # Examples
        ///
        /// ```
        /// use core::f64::consts::FRAC_PI_2;
        /// use manifolds::so3::{Right, So3};
        /// use manifolds::nalgebra::Vector3;
        ///
        /// let attitude: So3<f64, Right> = So3::from_rotation_vector(&Vector3::new(0.0, 0.0, FRAC_PI_2));
        /// let rotated = attitude.unit_quaternion() * Vector3::x();
        /// assert!((rotated - Vector3::y()).norm() < 1e-12);
        /// ```
        pub const fn unit_quaternion(&self) -> &UnitQuaternion<T> {
            &self.rotation
        }
    }

    /// $\sqrt[4]{\varepsilon}$: below this angle, the Taylor branches of $\operatorname{Exp}$ and
    /// $\operatorname{Log}$ are used. Their first dropped term is $O(\theta^4)$, below
    /// $\varepsilon$ there.
    fn small_angle<T: RealField>() -> T {
        T::default_epsilon().sqrt().sqrt()
    }

    /// $\operatorname{Exp}: \mathbb{R}^3 \to SO(3)$.
    ///
    /// ```math
    /// \operatorname{Exp}(\phi) = \left( \cos\tfrac{\theta}{2},\ k(\theta)\, \phi \right),
    /// \qquad
    /// k(\theta) = \frac{\sin(\theta/2)}{\theta} \approx \frac{1}{2} - \frac{\theta^2}{48}
    /// \quad (\theta < \sqrt[4]{\varepsilon})
    /// ```
    fn exp<T: RealField>(rotation_vector: &Vector3<T>) -> UnitQuaternion<T> {
        let angle = overflow_safe_norm(rotation_vector);
        let half: T = nalgebra::convert(0.5);
        let half_angle = angle.clone() * half.clone();
        let scale = if angle < small_angle() {
            half - angle.clone() * angle / nalgebra::convert(48.0)
        } else {
            half_angle.clone().sin() / angle
        };
        let vector_part = rotation_vector * scale;
        UnitQuaternion::new_unchecked(Quaternion::new(
            half_angle.cos(),
            vector_part.x.clone(),
            vector_part.y.clone(),
            vector_part.z.clone(),
        ))
    }

    /// $\lVert v \rVert$ with the largest component factored out, so the squares cannot overflow
    /// (or underflow) for any finite $v$.
    fn overflow_safe_norm<T: RealField>(vector: &Vector3<T>) -> T {
        let scale = vector.amax();
        if scale == T::zero() || !scale.is_finite() {
            return vector.norm();
        }
        (vector / scale.clone()).norm() * scale
    }

    /// Whether the first non-zero component of `axis` is negative: the tie-break that makes
    /// $\operatorname{Log}$ independent of the quaternion's sign at an exact half turn ($w = 0$).
    fn leading_component_negative<T: RealField>(axis: &Vector3<T>) -> bool {
        axis.iter()
            .find(|component| **component != T::zero())
            .is_some_and(|component| *component < T::zero())
    }

    /// $\operatorname{Log}: SO(3) \to \mathbb{R}^3$, the shortest rotation vector.
    ///
    /// Flips $q \to -q$ so that $w \ge 0$ (double cover), which gives $\theta \le \pi$. At an exact
    /// half turn ($w = 0$), it flips so the first non-zero axis component is positive, so $q$ and
    /// $-q$ give the same vector. Uses
    /// `atan2` rather than `acos(w)`, which loses precision near $w = 1$.
    ///
    /// ```math
    /// \operatorname{Log}(q) = g\, v, \qquad
    /// g = \frac{2 \operatorname{atan2}(\lVert v \rVert, w)}{\lVert v \rVert}
    /// \approx \frac{2}{w} \left( 1 - \frac{\lVert v \rVert^2}{3 w^2} \right)
    /// \quad (\lVert v \rVert < \sqrt[4]{\varepsilon})
    /// ```
    fn log<T: RealField>(rotation: &UnitQuaternion<T>) -> Vector3<T> {
        let quaternion = rotation.quaternion();
        let (scalar_part, vector_part) = if quaternion.w < T::zero()
            || (quaternion.w == T::zero() && leading_component_negative(&quaternion.imag()))
        {
            (-quaternion.w.clone(), -quaternion.imag())
        } else {
            (quaternion.w.clone(), quaternion.imag())
        };
        let vector_norm = vector_part.norm();
        let two: T = nalgebra::convert(2.0);
        let scale = if vector_norm < small_angle() {
            let three: T = nalgebra::convert(3.0);
            two / scalar_part.clone()
                * (T::one() - vector_norm.clone() * vector_norm / (three * scalar_part.clone() * scalar_part))
        } else {
            two * vector_norm.clone().atan2(scalar_part) / vector_norm
        };
        vector_part * scale
    }

    impl<T: RealField, P: Perturbation> Manifold for So3<T, P> {
        type Scalar = T;
        type Tangent = Vector3<T>;
        fn tangent_dim(&self) -> usize {
            3
        }
        /// $x \boxplus \delta = x \cdot \operatorname{Exp}(\delta)$ (right) or
        /// $\operatorname{Exp}(\delta) \cdot x$ (left), renormalized.
        fn boxplus(&self, delta: &Tangent<Self>) -> Self {
            let mut rotation = P::compose(&self.rotation, &exp(delta));
            rotation.renormalize();
            Self::from_unit_quaternion(rotation)
        }
        /// $y \boxminus x = \operatorname{Log}(x^{-1} y)$ (right) or
        /// $\operatorname{Log}(y\, x^{-1})$ (left).
        fn boxminus(&self, base: &Self) -> Tangent<Self> {
            log(&P::difference(&self.rotation, &base.rotation))
        }
    }

    /// nalgebra's `UnitQuaternion` as a manifold, perturbed on the right: the operators of
    /// [`So3<T, Right>`](So3) on the bare quaternion, so a body-frame rotation vector is the
    /// tangent and plain-data types can hold a `UnitQuaternion` directly.
    impl<T: RealField> Manifold for UnitQuaternion<T> {
        type Scalar = T;
        type Tangent = Vector3<T>;
        fn tangent_dim(&self) -> usize {
            3
        }
        /// $q \boxplus \delta = q \otimes \operatorname{Exp}(\delta)$, renormalized.
        fn boxplus(&self, delta: &Tangent<Self>) -> Self {
            let mut rotation = self * exp(delta);
            rotation.renormalize();
            rotation
        }
        /// $p \boxminus q = \operatorname{Log}(q^{-1} \otimes p)$.
        fn boxminus(&self, base: &Self) -> Tangent<Self> {
            log(&(base.inverse() * self))
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn f32_round_trips_to_a_few_ulps_at_every_angle() {
            use super::super::Manifold as _;
            let base = So3::<f32, Right>::from_rotation_vector(&Vector3::new(0.4, -1.2, 2.0));
            for scale in [1e-6_f32, 1e-3, 0.5, 2.0, 3.1] {
                let delta = Vector3::new(0.6_f32, -0.48, 0.64) * scale;
                let back = base.boxplus(&delta).boxminus(&base);
                assert!((back - delta).norm() < 2e-6, "scale {scale}: {}", (back - delta).norm());
            }
        }

        #[test]
        fn unit_quaternion_matches_right_so3() {
            use super::super::Manifold as _;
            let base = UnitQuaternion::from_scaled_axis(Vector3::new(0.3, 0.2, -0.9));
            let wrapped = So3::<f64, Right>::from_unit_quaternion(base);
            let delta = Vector3::new(0.1, -0.7, 0.25);
            let moved = base.boxplus(&delta);
            assert!(moved.angle_to(wrapped.boxplus(&delta).unit_quaternion()) < 1e-15);
            assert!((moved.boxminus(&base) - delta).norm() < 1e-14);
            super::super::axioms::check(&base, &moved, &delta, 1e-12).unwrap();
        }

        use core::f64::consts::PI;

        use nalgebra::{Quaternion, UnitQuaternion, Vector3};
        use proptest::prelude::*;

        use super::super::{Manifold, axioms};
        use super::{Left, Perturbation, Right, So3, exp, log};

        /// Largest rotation angle sampled for $\delta$: inside the injectivity radius $\pi$.
        const MAX_ANGLE: f64 = PI - 1e-6;

        /// A rotation vector with angle in $[0, \theta_{\max})$ and a uniformly random axis.
        fn rotation_vector(max_angle: f64) -> impl Strategy<Value = Vector3<f64>> {
            (-1.0..1.0_f64, 0.0..(2.0 * PI), 0.0..max_angle).prop_map(|(z, azimuth, angle)| {
                let radius = (1.0 - z * z).sqrt();
                Vector3::new(radius * azimuth.cos(), radius * azimuth.sin(), z) * angle
            })
        }

        /// A random rotation, built with nalgebra's own exponential so it is independent of ours.
        fn rotation<P: Perturbation>() -> impl Strategy<Value = So3<f64, P>> {
            rotation_vector(PI).prop_map(|rotation_vector| {
                So3::from_unit_quaternion(UnitQuaternion::from_scaled_axis(rotation_vector))
            })
        }

        proptest! {
            #[test]
            fn axioms_right(state in rotation::<Right>(), target in rotation::<Right>(), delta in rotation_vector(MAX_ANGLE)) {
                axioms::check(&state, &target, &delta, 1e-9)?;
            }

            #[test]
            fn axioms_left(state in rotation::<Left>(), target in rotation::<Left>(), delta in rotation_vector(MAX_ANGLE)) {
                axioms::check(&state, &target, &delta, 1e-9)?;
            }

            #[test]
            fn axioms_f32(state in rotation_vector(PI), target in rotation_vector(PI), delta in rotation_vector(3.1)) {
                let to_f32 = |vector_part: Vector3<f64>| vector_part.map(|c| -> f32 { nalgebra::convert(c) });
                let state = So3::<f32, Right>::from_rotation_vector(&to_f32(state));
                let target = So3::<f32, Right>::from_rotation_vector(&to_f32(target));
                axioms::check(&state, &target, &to_f32(delta), 1e-3)?;
            }

            /// $\lVert y \boxminus x \rVert \le \pi$ for any pair, either side.
            #[test]
            fn boxminus_is_shortest(state in rotation::<Right>(), target in rotation::<Right>()) {
                prop_assert!(target.boxminus(&state).norm() <= PI);
                let (left_state, left_target) = (So3::<f64, Left>::from_unit_quaternion(state.rotation), So3::<f64, Left>::from_unit_quaternion(target.rotation));
                prop_assert!(left_target.boxminus(&left_state).norm() <= PI);
            }

            /// The two sides are related by the adjoint: $\delta_{\text{left}} = R(x)\, \delta_{\text{right}}$.
            #[test]
            fn sides_related_by_adjoint(state in rotation::<Right>(), delta in rotation_vector(MAX_ANGLE)) {
                let left_state = So3::<f64, Left>::from_unit_quaternion(state.rotation);
                let left_delta = state.rotation * delta;
                // Same rotation reached both ways…
                prop_assert!(state.boxplus(&delta).rotation.angle_to(&left_state.boxplus(&left_delta).rotation) < 1e-12);
                // …and ⊟ recovers each side's own tangent vector.
                prop_assert!((left_state.boxplus(&left_delta).boxminus(&left_state) - left_delta).norm() < 1e-9);
            }

            /// Many steps keep the quaternion on the unit sphere.
            #[test]
            fn boxplus_stays_normalized(steps in prop::collection::vec(rotation_vector(1.0), 1..2000)) {
                let mut state = So3::<f64, Right>::identity();
                for delta in steps {
                    state = state.boxplus(&delta);
                }
                prop_assert!((state.rotation.norm() - 1.0).abs() < 4.0 * f64::EPSILON);
            }
        }

        /// $\operatorname{Log}(\operatorname{Exp}(\phi)) = \phi$ to near machine precision, from the
        /// Taylor branch up to just below $\pi$.
        #[test]
        fn exp_log_round_trip() {
            let axis = Vector3::new(1.0, -2.0, 0.5).normalize();
            for angle in [
                0.0,
                1e-300,
                1e-12,
                1e-8,
                1e-5,
                1e-4,
                2e-4,
                1e-2,
                0.5,
                1.0,
                2.0,
                3.0,
                PI - 1e-6,
            ] {
                let rotation_vector = axis * angle;
                let err = (log(&exp(&rotation_vector)) - rotation_vector).norm();
                assert!(
                    err <= 4.0 * f64::EPSILON * angle.max(1e-300),
                    "angle {angle}: error {err}"
                );
            }
        }

        /// Our $\operatorname{Exp}$ agrees with nalgebra's away from the edge cases.
        #[test]
        fn exp_matches_nalgebra() {
            let rotation_vector = Vector3::new(0.3, -1.1, 0.7);
            assert!(exp(&rotation_vector).angle_to(&UnitQuaternion::from_scaled_axis(rotation_vector)) < 1e-15);
        }

        /// Double cover: $q$ and $-q$ give the same $\boxminus$, and a turn just short of $\pi$ is
        /// not reported as the long way round.
        #[test]
        fn double_cover_near_pi() {
            let delta = Vector3::new(0.0, 0.6, 0.8) * (PI - 1e-9);
            let state = So3::<f64, Right>::from_rotation_vector(&Vector3::new(0.2, 0.1, -0.4));
            let target = state.boxplus(&delta);
            let quaternion = target.rotation.quaternion();
            let negated_target = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(
                Quaternion::from(-quaternion.coords),
            ));
            assert!((target.boxminus(&state) - delta).norm() < 1e-9);
            assert!((negated_target.boxminus(&state) - delta).norm() < 1e-9);
            assert!(target.boxminus(&state).norm() <= PI);
        }

        /// Exactly a half turn: $\lVert y \boxminus x \rVert = \pi$, with either sign of $q$.
        #[test]
        fn exact_half_turn() {
            let identity = So3::<f64, Right>::identity();
            for scalar_part in [0.0, -0.0] {
                let half = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(Quaternion::new(
                    scalar_part,
                    0.0,
                    0.0,
                    1.0,
                )));
                assert!((half.boxminus(&identity).norm() - PI).abs() < 1e-15);
            }
        }

        /// At a half turn, $q$ and $-q$ (every component negated) give the same rotation vector.
        #[test]
        fn half_turn_is_sign_invariant() {
            for axis in [
                Vector3::new(0.0, 0.0, 1.0),
                Vector3::new(0.0, -0.6, 0.8),
                Vector3::new(-1.0, 0.0, 0.0),
            ] {
                let positive = Quaternion::new(0.0, axis.x, axis.y, axis.z);
                let rotation = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(positive));
                let negated = So3::<f64, Right>::from_unit_quaternion(UnitQuaternion::new_unchecked(-positive));
                assert_eq!(rotation.rotation_vector(), negated.rotation_vector());
                assert!((rotation.rotation_vector().norm() - PI).abs() < 1e-15);
            }
        }

        /// A finite rotation vector of any length gives a finite rotation: the norm cannot overflow.
        #[test]
        fn huge_rotation_vector_stays_finite() {
            let rotation = So3::<f64, Right>::from_rotation_vector(&Vector3::new(1e200, 0.0, 0.0));
            assert!(
                rotation
                    .unit_quaternion()
                    .coords
                    .iter()
                    .all(|component| component.is_finite())
            );
            let stepped = So3::<f64, Left>::identity().boxplus(&Vector3::new(0.0, -1e300, 1e300));
            assert!(
                stepped
                    .unit_quaternion()
                    .coords
                    .iter()
                    .all(|component| component.is_finite())
            );
        }

        /// Left and right differ in general: $\operatorname{Exp}(\delta) \cdot x \ne x \cdot \operatorname{Exp}(\delta)$.
        #[test]
        fn sides_differ() {
            let rotation_vector = Vector3::new(0.0, 0.0, 1.0);
            let delta = Vector3::new(0.3, 0.0, 0.0);
            let right = So3::<f64, Right>::from_rotation_vector(&rotation_vector).boxplus(&delta);
            let left = So3::<f64, Left>::from_rotation_vector(&rotation_vector).boxplus(&delta);
            assert!(right.rotation.angle_to(&left.rotation) > 0.1);
        }

        /// Axioms at targeted small and near-$\pi$ steps, both sides.
        #[test]
        fn axioms_targeted() {
            let axis = Vector3::new(0.3, -0.4, 0.5).normalize();
            let state = Vector3::new(1.0, 2.0, -0.5);
            for angle in [0.0, 1e-12, 1e-8, 1e-4, MAX_ANGLE] {
                let delta = axis * angle;
                let right_state = So3::<f64, Right>::from_rotation_vector(&state);
                let left_state = So3::<f64, Left>::from_rotation_vector(&state);
                axioms::check(&right_state, &right_state.boxplus(&delta), &delta, 1e-12).unwrap();
                axioms::check(&left_state, &left_state.boxplus(&delta), &delta, 1e-12).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod mean_tests {
    use core::f64::consts::PI;

    use nalgebra::{Vector2, Vector3};

    use super::so3::{Right, So3};
    use super::{Manifold, MeanError, MeanOptions, weighted_mean};

    #[test]
    fn euclidean_mean_is_the_weighted_sum() {
        let points = [Vector2::new(1.0, 2.0), Vector2::new(3.0, -1.0), Vector2::new(0.0, 0.0)];
        let weights = [0.5, 0.25, 0.25];
        let mean = weighted_mean(&points[2], &points.iter().zip(weights), &MeanOptions::default()).unwrap();
        assert!((mean - Vector2::new(1.25, 0.75)).norm() < 1e-12);
        // Negative weights (unscented) are fine.
        let mean = weighted_mean(
            &points[0],
            &points.iter().zip([2.0, -0.5, -0.5]),
            &MeanOptions::default(),
        )
        .unwrap();
        assert!((mean - Vector2::new(0.5, 4.5)).norm() < 1e-12);
    }

    #[test]
    fn so3_mean_across_pi_is_finite_and_normalized() {
        let axis = Vector3::new(0.0, 0.0, 1.0);
        // Rotations about z by π ± 0.2: their mean is the rotation by π.
        let points = [
            So3::<f64, Right>::from_rotation_vector(&(axis * (PI - 0.2))),
            So3::<f64, Right>::from_rotation_vector(&(axis * (-PI + 0.2))),
        ];
        let mean = weighted_mean(
            &points[0],
            &points.iter().map(|point| (point, 0.5)),
            &MeanOptions::default(),
        )
        .unwrap();
        let quaternion = mean.unit_quaternion();
        assert!(quaternion.coords.iter().all(|value| value.is_finite()));
        assert!((quaternion.coords.norm() - 1.0).abs() < 1e-12);
        let expected = So3::<f64, Right>::from_rotation_vector(&(axis * PI));
        assert!(mean.boxminus(&expected).norm() < 1e-9);
    }

    #[test]
    fn non_convergence_is_an_error() {
        let points = [
            So3::<f64, Right>::from_rotation_vector(&Vector3::new(2.5, 0.0, 0.0)),
            So3::<f64, Right>::from_rotation_vector(&Vector3::new(0.0, 2.5, 0.0)),
            So3::<f64, Right>::from_rotation_vector(&Vector3::new(0.0, 0.0, 2.5)),
        ];
        let options = MeanOptions {
            tolerance: 1e-12,
            max_iterations: 1,
        };
        let start = So3::<f64, Right>::from_rotation_vector(&Vector3::zeros());
        let result = weighted_mean(&start, &points.iter().map(|point| (point, 1.0 / 3.0)), &options);
        assert_eq!(result.unwrap_err(), MeanError::NotConverged);
        assert_eq!(
            weighted_mean(
                &Vector2::new(f64::NAN, 0.0),
                &[(Vector2::zeros(), 1.0)],
                &MeanOptions::default()
            ),
            Err(MeanError::NonFinite)
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn dyn_dimension_mismatch_is_reported() {
        use nalgebra::DVector;
        let start = DVector::<f64>::zeros(2);
        let points = [(DVector::zeros(3), 1.0)];
        assert_eq!(
            weighted_mean(
                &start,
                &points.iter().map(|(point, weight)| (point, *weight)),
                &MeanOptions::default()
            ),
            Err(MeanError::DimensionMismatch { expected: 2, found: 3 })
        );
    }
}
