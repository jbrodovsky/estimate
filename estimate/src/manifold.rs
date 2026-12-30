//! The manifold layer: states that are not vector spaces.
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
//! - [`Manifold`] — the trait, with associated `Scalar` and tangent `Dim` (decision: associated
//!   types, see `docs/design.md`)
//! - [`weighted_mean`] — the weighted mean of points on $\mathcal{M}$, iterated in the tangent
//!   space (UKF sigma points, particles)
//! - [`axioms`] — checks of both axioms for any implementor, for property tests
//! - [`euclidean`] — $\mathbb{R}^n$, the trivial case, where $\boxplus$ and $\boxminus$ reduce to
//!   vector addition and subtraction
//! - [`so2`], [`so3`] — rotations; perturbation side (left/right) as a type parameter
//! - later: $SE(2)$, $SE(3)$, $SE_2(3)$, while products are in [`blocks`](crate::blocks)
//!
//! # Examples
//!
//! A compass heading lives on the circle $S^1$, not on $\mathbb{R}$: turning 0.5 rad from 3.0 rad
//! wraps past $\pi$. Implementing [`Manifold`] is all a state type needs, and [`axioms::check`]
//! tests the implementation. (For real code, use [`so2::So2`], which is this type done properly.)
//!
//! ```
//! use core::f64::consts::PI;
//! use estimate::manifold::{Manifold, axioms};
//! use estimate::nalgebra::{U1, Vector1};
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
//!     type Dim = U1;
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

use core::borrow::Borrow;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, OMatrix, OVector, RealField};

/// A tangent vector $\delta \in \mathbb{R}^n$ of the manifold `X`.
///
/// # Examples
///
/// ```
/// # use core::f64::consts::PI;
/// # use estimate::manifold::Manifold;
/// # use estimate::nalgebra::{U1, Vector1};
/// # #[derive(Clone, Debug)]
/// # struct Circle(f64);
/// # fn wrap(angle: f64) -> f64 {
/// #     (angle + PI).rem_euclid(2.0 * PI) - PI
/// # }
/// # impl Manifold for Circle {
/// #     type Scalar = f64;
/// #     type Dim = U1;
/// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
/// #         Self(wrap(self.0 + delta.x))
/// #     }
/// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
/// #         Vector1::new(wrap(self.0 - base.0))
/// #     }
/// # }
/// use estimate::manifold::Tangent;
///
/// let delta: Tangent<Circle> = Vector1::new(0.25);
/// assert_eq!(Circle(0.0).boxplus(&delta).0, 0.25);
/// ```
pub type Tangent<X> = OVector<<X as Manifold>::Scalar, <X as Manifold>::Dim>;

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
/// The dimension is part of the type: `Dim` is `Const<N>`, `X::Dim::DIM` is $n$, and a tangent
/// vector with any other number of rows does not compile. Everything lives on the stack.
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
/// use estimate::manifold::{Manifold, axioms};
/// use estimate::nalgebra::{U1, Vector1};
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
///     type Dim = U1;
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
///
/// A dimension that is only known at run time is not supported, so nalgebra's `Dyn` is rejected:
///
/// ```compile_fail,E0277
/// use estimate::manifold::Manifold;
/// use estimate::nalgebra::{Dyn, OVector};
///
/// #[derive(Clone)]
/// struct Track(OVector<f64, Dyn>);
///
/// impl Manifold for Track {
///     type Scalar = f64;
///     type Dim = Dyn;
///     fn boxplus(&self, delta: &OVector<f64, Dyn>) -> Self {
///         Self(&self.0 + delta)
///     }
///     fn boxminus(&self, base: &Self) -> OVector<f64, Dyn> {
///         &self.0 - &base.0
///     }
/// }
/// ```
pub trait Manifold: Clone
where
    DefaultAllocator: Allocator<Self::Dim>,
{
    /// Scalar type of the tangent space, e.g. `f32` or `f64`.
    type Scalar: RealField;

    /// The tangent dimension $n$, as `Const<N>` (`U1`, `U2`, … for short).
    type Dim: DimName;

    /// $x \boxplus \delta$: move from $x$ along the tangent vector $\delta$.
    ///
    /// ```math
    /// \boxplus : \mathcal{M} \times \mathbb{R}^n \to \mathcal{M}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `delta` - The tangent vector $\delta$, with $n$ rows.
    ///
    /// # Returns
    ///
    /// The state $x \boxplus \delta$, where $x$ is `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use estimate::manifold::Manifold;
    /// # use estimate::nalgebra::{U1, Vector1};
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Dim = U1;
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
    /// The tangent vector $y \boxminus x$, with $n$ rows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use estimate::manifold::Manifold;
    /// # use estimate::nalgebra::{U1, Vector1};
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Dim = U1;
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
    /// use estimate::manifold::Manifold;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let state = Vector2::new(1e12_f64, -3.0);
    /// assert_eq!(state.reset_jacobian(&Vector2::new(0.5, 0.5)), Some(Matrix2::identity()));
    /// ```
    #[must_use]
    fn reset_jacobian(&self, correction: &Tangent<Self>) -> Option<OMatrix<Self::Scalar, Self::Dim, Self::Dim>>
    where
        DefaultAllocator: Allocator<Self::Dim, Self::Dim>,
    {
        let _ = correction;
        None
    }
}

/// Settings for [`weighted_mean`]: when the iteration stops, and how long it may run.
///
/// The defaults are a tolerance of $\sqrt{\varepsilon}$ on the norm of the tangent step (about
/// $1.5 \times 10^{-8}$ in `f64` and $3.5 \times 10^{-4}$ in `f32`) and at most 20 iterations.
///
/// The tolerance is absolute, in the units of the tangent space, and covers only what is left of the
/// step once its rounding error is taken out. So it needs no adjusting to the size of the state: where
/// one rounding of a coordinate is larger than the tolerance, the mean is as good as the scalar allows.
///
/// # Examples
///
/// ```
/// use estimate::manifold::{MeanError, MeanOptions};
///
/// let options = MeanOptions::new(1e-12_f64, 50)?;
/// assert_eq!(options.max_iterations(), 50);
/// assert_eq!(MeanOptions::<f64>::default().max_iterations(), 20);
/// # Ok::<(), MeanError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeanOptions<T> {
    /// Stop once the tangent step $\lVert \delta \rVert$, less its rounding error, is at most this.
    tolerance: T,
    /// Give up with [`MeanError::NotConverged`] after this many steps.
    max_iterations: usize,
}

impl<T: RealField> MeanOptions<T> {
    /// Settings other than the defaults.
    ///
    /// # Arguments
    ///
    /// * `tolerance` - Stop once the norm of the tangent step, less its rounding error, is at most this.
    /// * `max_iterations` - Give up with [`MeanError::NotConverged`] after this many steps, at least 1.
    ///   On $\mathbb{R}^n$ the second step confirms the mean, so 1 is enough only when the start is the mean.
    ///
    /// # Returns
    ///
    /// The settings.
    ///
    /// # Errors
    ///
    /// [`MeanError::InvalidArgument`] if the tolerance is negative or not finite, or if no iteration is
    /// allowed: no mean could ever be found.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::{MeanError, MeanOptions};
    ///
    /// assert!(MeanOptions::new(1e-12_f64, 50).is_ok());
    /// assert_eq!(MeanOptions::new(f64::NAN, 50), Err(MeanError::InvalidArgument));
    /// ```
    pub fn new(tolerance: T, max_iterations: usize) -> Result<Self, MeanError> {
        if tolerance.is_finite() && tolerance >= T::zero() && max_iterations > 0 {
            Ok(Self {
                tolerance,
                max_iterations,
            })
        } else {
            Err(MeanError::InvalidArgument)
        }
    }

    /// The tolerance on the norm of the tangent step.
    ///
    /// # Returns
    ///
    /// The tolerance, in the units of the tangent space.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::MeanOptions;
    ///
    /// assert_eq!(MeanOptions::<f64>::default().tolerance(), f64::EPSILON.sqrt());
    /// ```
    pub fn tolerance(&self) -> T {
        self.tolerance.clone()
    }

    /// The largest number of iterations.
    ///
    /// # Returns
    ///
    /// The number, at least 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::MeanOptions;
    ///
    /// assert_eq!(MeanOptions::<f64>::default().max_iterations(), 20);
    /// ```
    pub const fn max_iterations(&self) -> usize {
        self.max_iterations
    }
}

impl<T: RealField> Default for MeanOptions<T> {
    fn default() -> Self {
        Self {
            tolerance: T::default_epsilon().sqrt(),
            max_iterations: 20,
        }
    }
}

/// Why [`weighted_mean`] or [`MeanOptions::new`] failed.
///
/// The manifold layer's own error, so that this module depends on nothing in the crate but
/// itself and `nalgebra`. Each variant converts into the [`FilterError`](crate::FilterError)
/// variant of the same name, so `?` propagates it from inside a filter.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::manifold::MeanError;
///
/// assert_eq!(MeanError::NotConverged.to_string(), "iteration did not converge");
/// assert_eq!(FilterError::from(MeanError::NonFinite), FilterError::NonFinite);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MeanError {
    /// The tangent step was still above the tolerance after the last iteration.
    ///
    /// Usually because the points are spread too widely on a curved manifold. Rounding error alone does
    /// not count, however large the state.
    NotConverged,
    /// A tangent step, or the mean itself, was NaN or $\pm\infty$.
    NonFinite,
    /// The [`MeanOptions`] asked for would never let a mean converge.
    InvalidArgument,
}

impl core::fmt::Display for MeanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotConverged => write!(f, "iteration did not converge"),
            Self::NonFinite => write!(f, "non-finite value encountered"),
            Self::InvalidArgument => write!(f, "argument is outside its valid range"),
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
/// The weights are not checked. With no points, or with every weight zero, nothing moves the start,
/// so it comes back as the mean; a caller whose weights can vanish must check them first, as the
/// filters do ([`FilterError::Degenerate`](crate::FilterError::Degenerate)).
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
/// [`MeanError::NotConverged`] if the step is still larger than the tolerance, and than its rounding
/// error, after `options.max_iterations` steps, and [`MeanError::NonFinite`] if a step or the mean is NaN or
/// $\pm\infty$. Each converts into the [`FilterError`](crate::FilterError) variant of the same
/// name, so `?` works inside a filter.
///
/// # Rounding
///
/// A mean with large coordinates cannot be stored to within the tolerance: in `f32`, the numbers next
/// to $10^4$ are $10^{-3}$ apart. The step then never gets shorter than what the last $\boxplus$
/// rounded away,
///
/// ```math
/// \rho = \delta_{k-1} - \left( \bar x_k \boxminus \bar x_{k-1} \right)
/// ```
///
/// so the iteration also stops once $\lVert \delta_k - \rho \rVert \le \text{tolerance}$. A component
/// of $\delta_k - \rho$ within the rounding error of the sum counts as zero, that is, within
///
/// ```math
/// 4 \varepsilon \textstyle\sum_i \lvert w_i \left( x_i \boxminus \bar x \right) \rvert
/// ```
///
/// The sum is compensated (Kahan, 1965), so its error does not grow with the number of points.
///
/// A component of the step that is longer than the farthest point's is never taken for rounding. With
/// weights of both signs, a step on a rotation group can settle on whole turns, which $\boxplus$ drops
/// as it drops a rounding error, and such a point is not a mean.
///
/// # Examples
///
/// The mean of two headings either side of $\pm\pi$ is $\pi$, not $0$:
///
/// ```
/// use core::f64::consts::PI;
/// use estimate::manifold::so2::So2;
/// use estimate::manifold::{MeanError, MeanOptions, weighted_mean};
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
    DefaultAllocator: Allocator<X::Dim>,
{
    let mut mean = start.clone();
    // ρ = δₖ₋₁ − (x̄ₖ ⊟ x̄ₖ₋₁)
    let mut rounded_away = mean.boxminus(&mean);
    for _ in 0..options.max_iterations {
        let sum = OffsetSum::around(&mean, points);
        if !sum.step.iter().all(T::is_finite) {
            return Err(MeanError::NonFinite);
        }
        let next = mean.boxplus(&sum.step);
        if sum.step.norm() <= options.tolerance || sum.beyond_rounding(&rounded_away).norm() <= options.tolerance {
            // x ⊟ x is NaN if anything in x is NaN or ±∞, on any manifold.
            let is_finite = next.boxminus(&next).iter().all(T::is_finite);
            return if is_finite { Ok(next) } else { Err(MeanError::NonFinite) };
        }
        rounded_away = sum.step - next.boxminus(&mean);
        mean = next;
    }
    Err(MeanError::NotConverged)
}

/// The weighted offsets of points from a base point $\bar x$, summed, with what it takes to judge the
/// rounding of that sum.
struct OffsetSum<T: RealField, D: DimName>
where
    DefaultAllocator: Allocator<D>,
{
    /// $\delta = \sum_i w_i (x_i \boxminus \bar x)$.
    step: OVector<T, D>,
    /// $\sum_i \lvert w_i (x_i \boxminus \bar x) \rvert$, by component.
    magnitude: OVector<T, D>,
    /// $\max_i \lvert x_i \boxminus \bar x \rvert$, by component.
    farthest: OVector<T, D>,
}

impl<T: RealField, D: DimName> OffsetSum<T, D>
where
    DefaultAllocator: Allocator<D>,
{
    /// Sums the offsets from `base`, carrying the low digits $c$ that each addition loses (Kahan, 1965).
    ///
    /// ```math
    /// t = w_i (x_i \boxminus \bar x) - c, \qquad
    /// \delta' = \delta + t, \qquad
    /// c \leftarrow (\delta' - \delta) - t, \qquad
    /// \delta \leftarrow \delta'
    /// ```
    ///
    /// The error is within $2 \varepsilon \sum_i \lvert w_i (x_i \boxminus \bar x) \rvert$ for any number of
    /// points. In a plain sum it grows with that number, and quickly when many points are copies of one,
    /// as after resampling, because each addition then rounds the same way.
    fn around<X, P, I>(base: &X, points: &I) -> Self
    where
        X: Manifold<Scalar = T, Dim = D>,
        P: Borrow<X>,
        I: IntoIterator<Item = (P, T)> + Clone,
    {
        // x̄ ⊟ x̄ is zero, or NaN if anything in x̄ is NaN or ±∞.
        let mut step = base.boxminus(base);
        let mut lost = OVector::<T, D>::zeros();
        let mut magnitude = OVector::<T, D>::zeros();
        let mut farthest = OVector::<T, D>::zeros();
        for (point, weight) in points.clone() {
            let offset = point.borrow().boxminus(base);
            farthest.zip_apply(&offset, |largest, offset| *largest = largest.clone().max(offset.abs()));
            let term = offset * weight;
            magnitude += term.abs();
            let term = term - &lost;
            let sum = &step + &term;
            lost = (&sum - &step) - term;
            step = sum;
        }
        Self {
            step,
            magnitude,
            farthest,
        }
    }

    /// The part of the step that rounding does not explain, given what the last $\boxplus$ rounded away.
    ///
    /// ```math
    /// r_j = \begin{cases}
    ///   \delta_j & \text{if } \lvert \delta_j \rvert > \max_i \lvert x_i \boxminus \bar x \rvert_j \\
    ///   0 & \text{if } \lvert \delta_j - \rho_j \rvert
    ///     \le 4 \varepsilon \sum_i \lvert w_i (x_i \boxminus \bar x) \rvert_j \\
    ///   \delta_j - \rho_j & \text{otherwise}
    /// \end{cases}
    /// ```
    ///
    /// By component, because components differ in scale: a far position must not excuse a heading that
    /// is still turning. The factor 4 is for two sums, this one and the one behind $\rho$.
    fn beyond_rounding(&self, rounded_away: &OVector<T, D>) -> OVector<T, D> {
        let sum_rounding = T::default_epsilon() * nalgebra::convert(4.0);
        (&self.step - rounded_away)
            .zip_map(&self.magnitude, |rest, magnitude| {
                if rest.clone().abs() <= magnitude * sum_rounding.clone() {
                    T::zero()
                } else {
                    rest
                }
            })
            .zip_zip_map(&self.step, &self.farthest, |rest, step, farthest| {
                if step.clone().abs() <= farthest { rest } else { step }
            })
    }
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
/// # use estimate::manifold::Manifold;
/// # use estimate::nalgebra::{U1, Vector1};
/// # #[derive(Clone, Debug)]
/// # struct Circle(f64);
/// # fn wrap(angle: f64) -> f64 {
/// #     (angle + PI).rem_euclid(2.0 * PI) - PI
/// # }
/// # impl Manifold for Circle {
/// #     type Scalar = f64;
/// #     type Dim = U1;
/// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
/// #         Self(wrap(self.0 + delta.x))
/// #     }
/// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
/// #         Vector1::new(wrap(self.0 - base.0))
/// #     }
/// # }
/// use estimate::manifold::axioms;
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

    use nalgebra::DefaultAllocator;
    use nalgebra::allocator::Allocator;

    use super::{Manifold, Tangent};

    /// An axiom that failed for one sample, with the residual that broke it.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::manifold::axioms::AxiomViolation;
    ///
    /// let violation = AxiomViolation::BoxplusBoxminus { residual: 0.5, tolerance: 1e-9 };
    /// assert_eq!(violation.to_string(), "(x ⊞ δ) ⊟ x ≠ δ: residual 0.5 > tolerance 0.000000001");
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum AxiomViolation<T> {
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
    /// [`AxiomViolation::BoxplusBoxminus`] if $r_1$ exceeds `tolerance` or is not a number.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use estimate::manifold::Manifold;
    /// # use estimate::nalgebra::{U1, Vector1};
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Dim = U1;
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// use estimate::manifold::axioms::{AxiomViolation, check_boxplus_boxminus};
    ///
    /// check_boxplus_boxminus(&Circle(3.0), &Vector1::new(0.5), 1e-12)?;
    /// // ‖δ‖ = 4 > π is outside the injectivity radius: ⊟ takes the short way back.
    /// let beyond = check_boxplus_boxminus(&Circle(0.0), &Vector1::new(4.0), 1e-12);
    /// assert!(matches!(beyond, Err(AxiomViolation::BoxplusBoxminus { .. })));
    /// # Ok::<(), estimate::manifold::axioms::AxiomViolation<f64>>(())
    /// ```
    pub fn check_boxplus_boxminus<X: Manifold>(
        base: &X,
        delta: &Tangent<X>,
        tolerance: X::Scalar,
    ) -> Result<(), AxiomViolation<X::Scalar>>
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        let moved = base.boxplus(delta);
        let recovered = moved.boxminus(base);
        let residual = recovered.metric_distance(delta);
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
    /// [`AxiomViolation::BoxminusBoxplus`] if $r_2$ exceeds `tolerance` or is not a number.
    ///
    /// # Examples
    ///
    /// ```
    /// # use core::f64::consts::PI;
    /// # use estimate::manifold::Manifold;
    /// # use estimate::nalgebra::{U1, Vector1};
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Dim = U1;
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// use estimate::manifold::axioms::check_boxminus_boxplus;
    ///
    /// // Across ±π: y ⊟ x is the short way round, and x ⊞ (y ⊟ x) still lands on y.
    /// check_boxminus_boxplus(&Circle(3.0), &Circle(-3.0), 1e-12)?;
    /// # Ok::<(), estimate::manifold::axioms::AxiomViolation<f64>>(())
    /// ```
    pub fn check_boxminus_boxplus<X: Manifold>(
        base: &X,
        target: &X,
        tolerance: X::Scalar,
    ) -> Result<(), AxiomViolation<X::Scalar>>
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        let delta = target.boxminus(base);
        let reached = base.boxplus(&delta);
        let miss = reached.boxminus(target);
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
    /// # use estimate::manifold::Manifold;
    /// # use estimate::nalgebra::{U1, Vector1};
    /// # #[derive(Clone, Debug)]
    /// # struct Circle(f64);
    /// # fn wrap(angle: f64) -> f64 {
    /// #     (angle + PI).rem_euclid(2.0 * PI) - PI
    /// # }
    /// # impl Manifold for Circle {
    /// #     type Scalar = f64;
    /// #     type Dim = U1;
    /// #     fn boxplus(&self, delta: &Vector1<f64>) -> Self {
    /// #         Self(wrap(self.0 + delta.x))
    /// #     }
    /// #     fn boxminus(&self, base: &Self) -> Vector1<f64> {
    /// #         Vector1::new(wrap(self.0 - base.0))
    /// #     }
    /// # }
    /// use estimate::manifold::axioms;
    ///
    /// axioms::check(&Circle(3.0), &Circle(-3.0), &Vector1::new(0.5), 1e-12)?;
    /// # Ok::<(), estimate::manifold::axioms::AxiomViolation<f64>>(())
    /// ```
    pub fn check<X: Manifold>(
        base: &X,
        target: &X,
        delta: &Tangent<X>,
        tolerance: X::Scalar,
    ) -> Result<(), AxiomViolation<X::Scalar>>
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        check_boxplus_boxminus(base, delta, tolerance.clone())?;
        check_boxminus_boxplus(base, target, tolerance)
    }

    #[cfg(test)]
    mod tests {
        use core::f64::consts::PI;
        use std::string::ToString;

        use nalgebra::{U1, Vector1};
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
            type Dim = U1;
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
            type Dim = U1;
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
            type Dim = U1;
            fn boxplus(&self, delta: &Vector1<f64>) -> Self {
                Self(self.0 + 2.0 * delta.x)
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
    }
}

/// $\mathbb{R}^n$ as a manifold: $\boxplus$ is `+`, $\boxminus$ is `-`.
///
/// ```math
/// x \boxplus \delta = x + \delta, \qquad y \boxminus x = y - x
/// ```
///
/// One blanket impl on `nalgebra::OVector<T, D>` covers every `SVector<T, N>`, for any
/// `T: RealField` (`f32`, `f64`). A vector state needs no wrapper type: the state is its own tangent vector.
///
/// The axioms hold up to floating-point rounding, about one ULP of the operands: $1 + 10^{-17}$
/// rounds to $1$, so $(x \boxplus \delta) \boxminus x$ need not equal $\delta$ exactly.
///
/// # Examples
///
/// ```
/// use estimate::manifold::{Manifold, axioms};
/// use estimate::nalgebra::Vector3;
///
/// let (start, end) = (Vector3::new(1.0, 2.0, 3.0), Vector3::new(4.0, 6.0, 3.0));
/// let delta = end.boxminus(&start);
/// assert_eq!(delta, Vector3::new(3.0, 4.0, 0.0));
/// assert_eq!(start.boxplus(&delta), end);
/// axioms::check(&start, &end, &delta, 1e-12)?;
/// # Ok::<(), axioms::AxiomViolation<f64>>(())
/// ```
pub mod euclidean {
    use super::{Allocator, DefaultAllocator, DimName, Manifold, OMatrix, OVector, RealField, Tangent};

    impl<T, D> Manifold for OVector<T, D>
    where
        T: RealField,
        D: DimName,
        DefaultAllocator: Allocator<D>,
    {
        type Scalar = T;
        type Dim = D;
        /// $x \boxplus \delta = x + \delta$.
        fn boxplus(&self, delta: &Tangent<Self>) -> Self {
            self + delta
        }
        /// $y \boxminus x = y - x$.
        fn boxminus(&self, base: &Self) -> Tangent<Self> {
            self - base
        }
        /// $G = I$: translation does not change the tangent space.
        fn reset_jacobian(&self, _correction: &Tangent<Self>) -> Option<OMatrix<T, D, D>>
        where
            DefaultAllocator: Allocator<D, D>,
        {
            Some(OMatrix::<T, D, D>::identity())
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
/// use estimate::manifold::so2::So2;
/// use estimate::manifold::{Manifold, axioms};
/// use estimate::nalgebra::Vector1;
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
    use nalgebra::{RealField, U1, UnitComplex, Vector1};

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
    /// use estimate::manifold::Manifold;
    /// use estimate::manifold::so2::So2;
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
        /// use estimate::manifold::so2::So2;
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
        /// use estimate::manifold::so2::So2;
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
        /// use estimate::manifold::so2::So2;
        ///
        /// let heading = So2::from_degrees(90.0);
        /// assert!((heading.radians() - FRAC_PI_2).abs() < 1e-12);
        /// ```
        pub fn from_degrees(degrees: T) -> Self {
            // π/180 < 1, so this order cannot overflow; it also rounds less than (degrees · π) / 180.
            Self::from_radians(degrees * (T::pi() / nalgebra::convert::<f64, T>(180.0)))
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
        /// use estimate::manifold::so2::So2;
        /// use estimate::nalgebra::UnitComplex;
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
        /// use estimate::manifold::so2::So2;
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
        /// use estimate::manifold::so2::So2;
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
        /// use estimate::manifold::so2::So2;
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
        type Dim = U1;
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

        /// Every finite angle in degrees gives a finite rotation: the conversion cannot overflow.
        #[test]
        fn huge_degrees_stay_finite() {
            for degrees in [1e308, f64::MAX, -f64::MAX] {
                let norm = So2::from_degrees(degrees).unit_complex().norm();
                assert!((norm - 1.0).abs() < 4.0 * f64::EPSILON, "{degrees}°: norm {norm}");
            }
            for degrees in [2e38, f32::MAX, -f32::MAX] {
                let norm = So2::from_degrees(degrees).unit_complex().norm();
                assert!((norm - 1.0).abs() < 4.0 * f32::EPSILON, "{degrees}°: norm {norm}");
            }
        }

        /// Fractions of a turn convert to exactly the radians that `core` names for them.
        #[test]
        fn common_degrees_are_exact() {
            use core::f32::consts as f32_angles;
            use core::f64::consts as f64_angles;
            for (degrees, radians) in [
                (45.0, f64_angles::FRAC_PI_4),
                (90.0, f64_angles::FRAC_PI_2),
                (180.0, f64_angles::PI),
                (360.0, f64_angles::TAU),
            ] {
                assert_eq!(So2::from_degrees(degrees), So2::from_radians(radians));
                assert_eq!(So2::from_degrees(-degrees), So2::from_radians(-radians));
            }
            for (degrees, radians) in [
                (45.0, f32_angles::FRAC_PI_4),
                (90.0, f32_angles::FRAC_PI_2),
                (180.0, f32_angles::PI),
                (360.0, f32_angles::TAU),
            ] {
                assert_eq!(So2::from_degrees(degrees), So2::from_radians(radians));
                assert_eq!(So2::from_degrees(-degrees), So2::from_radians(-radians));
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
/// use estimate::manifold::so3::{Left, Right, So3};
/// use estimate::manifold::{Manifold, axioms};
/// use estimate::nalgebra::Vector3;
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

    use nalgebra::{Quaternion, RealField, U3, Unit, UnitQuaternion, Vector3};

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
    /// use estimate::manifold::so3::{Perturbation, Right, So3};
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
    /// use estimate::manifold::Manifold;
    /// use estimate::manifold::so3::{Right, So3};
    /// use estimate::nalgebra::Vector3;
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
    /// use estimate::manifold::Manifold;
    /// use estimate::manifold::so3::{Left, So3};
    /// use estimate::nalgebra::Vector3;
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
    /// use estimate::manifold::Manifold;
    /// use estimate::manifold::so3::{Right, So3};
    /// use estimate::nalgebra::Vector3;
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
        /// use estimate::manifold::so3::{Right, So3};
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
        /// use estimate::manifold::so3::{Left, So3};
        /// use estimate::nalgebra::{UnitQuaternion, Vector3};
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
        ///   Any finite vector gives a unit quaternion; below a small threshold a Taylor series
        ///   replaces $\sin(\theta/2)/\theta$, so $\phi = 0$ is exact.
        ///
        /// # Returns
        ///
        /// The rotation $\operatorname{Exp}(\phi)$.
        ///
        /// # Examples
        ///
        /// ```
        /// use estimate::manifold::so3::{Right, So3};
        /// use estimate::nalgebra::Vector3;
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
        /// use estimate::manifold::so3::{Right, So3};
        /// use estimate::nalgebra::Vector3;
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
        /// use estimate::manifold::so3::{Right, So3};
        /// use estimate::nalgebra::Vector3;
        ///
        /// let attitude: So3<f64, Right> = So3::from_axis_degrees(&Vector3::z_axis(), 90.0);
        /// assert!((attitude.rotation_vector().z - FRAC_PI_2).abs() < 1e-12);
        /// ```
        pub fn from_axis_degrees(axis: &Unit<Vector3<T>>, degrees: T) -> Self {
            // π/180 < 1, so this order cannot overflow; it also rounds less than (degrees · π) / 180.
            Self::from_axis_radians(axis, degrees * (T::pi() / nalgebra::convert::<f64, T>(180.0)))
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
        /// use estimate::manifold::so3::{Right, So3};
        /// use estimate::nalgebra::Vector3;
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
        /// use estimate::manifold::so3::{Right, So3};
        /// use estimate::nalgebra::Vector3;
        ///
        /// let attitude: So3<f64, Right> = So3::from_rotation_vector(&Vector3::new(0.0, 0.0, FRAC_PI_2));
        /// let rotated = attitude.unit_quaternion() * Vector3::x();
        /// assert!((rotated - Vector3::y()).norm() < 1e-12);
        /// ```
        pub const fn unit_quaternion(&self) -> &UnitQuaternion<T> {
            &self.rotation
        }
    }

    /// $\sqrt[4]{\varepsilon}$: below this half angle, the Taylor branches of $\operatorname{Exp}$ and
    /// $\operatorname{Log}$ are used. Their first dropped term is $O(h^4)$, below $\varepsilon$
    /// there.
    fn small_angle<T: RealField>() -> T {
        T::default_epsilon().sqrt().sqrt()
    }

    /// $\operatorname{Exp}: \mathbb{R}^3 \to SO(3)$.
    ///
    /// ```math
    /// \operatorname{Exp}(\phi) = \left( \cos h,\ \frac{\sin h}{h}\, \frac{\phi}{2} \right),
    /// \qquad
    /// h = \left\lVert \frac{\phi}{2} \right\rVert,
    /// \qquad
    /// \frac{\sin h}{h} \approx 1 - \frac{h^2}{6} \quad (h < \sqrt[4]{\varepsilon})
    /// ```
    ///
    /// Working with $\phi / 2$ keeps every finite $\phi$ finite: $\lVert\phi\rVert$ can be up to
    /// $\sqrt{3}$ times the largest scalar, but $h$ only $\sqrt{3}/2$ times. For a $\phi$ that long,
    /// neighbouring scalars are many turns apart, so the axis is right but the angle is arbitrary.
    fn exp<T: RealField>(rotation_vector: &Vector3<T>) -> UnitQuaternion<T> {
        let half_vector = rotation_vector * nalgebra::convert::<f64, T>(0.5);
        let half_angle = overflow_safe_norm(&half_vector);
        let vector_part = if half_angle < small_angle() {
            half_vector * (T::one() - half_angle.clone() * half_angle.clone() / nalgebra::convert(6.0))
        } else {
            // The unit axis first: sin(h) / h is subnormal for the largest h.
            half_vector / half_angle.clone() * half_angle.clone().sin()
        };
        UnitQuaternion::new_unchecked(Quaternion::new(
            half_angle.cos(),
            vector_part.x.clone(),
            vector_part.y.clone(),
            vector_part.z.clone(),
        ))
    }

    /// $\lVert v \rVert$ with the largest component factored out, so the squares cannot overflow
    /// (or underflow) for any finite $v$.
    ///
    /// The norm itself is $\infty$ if it is above the largest scalar, which takes a component of
    /// more than $1/\sqrt{3}$ of that.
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
        type Dim = U3;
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

    #[cfg(test)]
    mod tests {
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

        /// The largest finite rotation vectors, whose norm $\sqrt{3} \lvert\phi_i\rvert$ is above the
        /// largest scalar, still give a unit quaternion about the right axis.
        #[test]
        fn norm_above_the_largest_scalar_stays_normalized() {
            for component in [1.5e308, f64::MAX, -f64::MAX] {
                let rotation = So3::<f64, Right>::identity().boxplus(&Vector3::repeat(component));
                let quaternion = rotation.unit_quaternion().quaternion();
                assert!((quaternion.norm() - 1.0).abs() < 4.0 * f64::EPSILON, "{quaternion}");
                assert!(quaternion.imag().cross(&Vector3::repeat(1.0)).norm() < 4.0 * f64::EPSILON);
            }
            for component in [2e38, f32::MAX, -f32::MAX] {
                let rotation = So3::<f32, Left>::identity().boxplus(&Vector3::repeat(component));
                let quaternion = rotation.unit_quaternion().quaternion();
                assert!((quaternion.norm() - 1.0).abs() < 4.0 * f32::EPSILON, "{quaternion}");
                assert!(quaternion.imag().cross(&Vector3::repeat(1.0)).norm() < 4.0 * f32::EPSILON);
            }
        }

        /// Every finite angle in degrees gives a unit quaternion: the conversion cannot overflow.
        #[test]
        fn huge_degrees_stay_finite() {
            for degrees in [1e308, f64::MAX, -f64::MAX] {
                let rotation = So3::<f64, Right>::from_axis_degrees(&Vector3::x_axis(), degrees);
                assert!((rotation.unit_quaternion().norm() - 1.0).abs() < 4.0 * f64::EPSILON);
            }
            for degrees in [2e38, f32::MAX, -f32::MAX] {
                let rotation = So3::<f32, Right>::from_axis_degrees(&Vector3::x_axis(), degrees);
                assert!((rotation.unit_quaternion().norm() - 1.0).abs() < 4.0 * f32::EPSILON);
            }
        }

        /// Fractions of a turn convert to exactly the radians that `core` names for them.
        #[test]
        fn common_degrees_are_exact() {
            for (degrees, radians) in [(90.0, 0.5 * PI), (180.0, PI), (360.0, 2.0 * PI)] {
                assert_eq!(
                    So3::<f64, Right>::from_axis_degrees(&Vector3::z_axis(), degrees),
                    So3::<f64, Right>::from_axis_radians(&Vector3::z_axis(), radians)
                );
            }
        }

        /// $\operatorname{Exp}$ over every binade of the scalar, one module per
        /// `name: scalar, lowest..end;` row, which gives the exponents of the smallest subnormal and
        /// of the first power of two that is not finite.
        macro_rules! exp_over_every_binade {
            ($($name:ident: $scalar:ident, $lowest:literal..$end:literal;)*) => {
                $(
                    mod $name {
                        use super::*;

                        /// A vector $2^e u$, with $e$ uniform in `exponents` and $u$ in the box $(-2, 2)^3$.
                        fn vector(exponents: core::ops::Range<i16>) -> impl Strategy<Value = Vector3<$scalar>> {
                            (exponents, prop::array::uniform3(-1.99..1.99_f64)).prop_map(|(exponent, direction)| {
                                let scale = $scalar::from(exponent).exp2();
                                Vector3::from(direction).map(|c| nalgebra::convert::<f64, $scalar>(c) * scale)
                            })
                        }

                        proptest! {
                            /// $\lVert q \rVert = 1$, and the vector part lies along the rotation vector.
                            /// Half the samples are in the top two binades, where the norm can overflow.
                            #[test]
                            fn is_a_rotation_about_the_axis(
                                rotation_vector in prop_oneof![vector($lowest..$end), vector(($end - 2)..$end)],
                            ) {
                                let quaternion = exp(&rotation_vector).into_inner();
                                prop_assert!((quaternion.norm() - 1.0).abs() < 4.0 * $scalar::EPSILON, "{}", quaternion);
                                let direction = rotation_vector / rotation_vector.amax().max($scalar::MIN_POSITIVE);
                                prop_assert!(quaternion.imag().cross(&direction).norm() < 4.0 * $scalar::EPSILON);
                            }

                            /// $\operatorname{Log}(\operatorname{Exp}(\phi)) = \phi$ to a few ULPs of $\phi$,
                            /// down to the subnormal vectors, whose ULP is the smallest scalar.
                            #[test]
                            fn log_undoes_exp(rotation_vector in vector($lowest..0)) {
                                let error = (log(&exp(&rotation_vector)) - rotation_vector).amax();
                                let tolerance = 8.0 * $scalar::EPSILON * rotation_vector.amax() + 2.0 * $scalar::from_bits(1);
                                prop_assert!(error <= tolerance, "{} > {}", error, tolerance);
                            }
                        }
                    }
                )*
            };
        }

        exp_over_every_binade! {
            exp_f32: f32, -149..128;
            exp_f64: f64, -1074..1024;
        }

        proptest! {
            /// The `f32` $\operatorname{Exp}$ against one worked in `f64`, where no `f32` vector overflows
            /// or underflows: a few ULPs, plus the rounding of the angle itself.
            #[test]
            fn exp_f32_matches_f64(exponent in -149.0..10.0_f32, direction in prop::array::uniform3(-1.0..1.0_f32)) {
                let rotation_vector = Vector3::from(direction) * exponent.exp2();
                let exact_vector = rotation_vector.map(f64::from);
                let half_angle = 0.5 * exact_vector.norm();
                let sine_ratio = if half_angle == 0.0 { 1.0 } else { half_angle.sin() / half_angle };
                let exact = Quaternion::from_parts(half_angle.cos(), exact_vector * (0.5 * sine_ratio));
                let error = exp(&rotation_vector).coords.map(f64::from) - exact.coords;
                let epsilon = f64::from(f32::EPSILON);
                prop_assert!(error.norm() <= 2.0 * epsilon * (1.0 + half_angle));
                // The vector part is accurate relative to its own, possibly tiny, size.
                let imaginary_error = error.xyz().norm();
                let smallest_scalar = f64::from(f32::from_bits(1));
                prop_assert!(imaginary_error <= 2.0 * epsilon * half_angle * (1.0 + half_angle) + 2.0 * smallest_scalar);
            }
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
    use std::vec::Vec;

    use nalgebra::allocator::Allocator;
    use nalgebra::{DefaultAllocator, RealField, U1, Vector1, Vector2, Vector3};
    use rand_pcg::Pcg64Mcg;

    use super::so2::So2;
    use super::so3::{Left, Right, So3};
    use super::{Manifold, MeanError, MeanOptions, weighted_mean};
    use crate::model::standard_normal;
    use crate::test_models::{Pose, perturb, scalar};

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

    /// With no weight on any point, nothing moves the start.
    #[test]
    fn without_weight_the_start_is_returned() {
        let start = Vector2::new(42.0, -1.0);
        let none: [(Vector2<f64>, f64); 0] = [];
        assert_eq!(weighted_mean(&start, &none, &MeanOptions::default()), Ok(start));
        let weightless = [(Vector2::new(1.0, 2.0), 0.0), (Vector2::new(3.0, 4.0), 0.0)];
        assert_eq!(weighted_mean(&start, &weightless, &MeanOptions::default()), Ok(start));
    }

    /// A positive scale: $x \boxplus \delta = x e^\delta$, $y \boxminus x = \ln(y / x)$.
    #[derive(Clone, Debug, PartialEq)]
    struct Scale(f64);

    impl Manifold for Scale {
        type Scalar = f64;
        type Dim = U1;
        fn boxplus(&self, delta: &Vector1<f64>) -> Self {
            Self(self.0 * delta.x.exp())
        }
        fn boxminus(&self, base: &Self) -> Vector1<f64> {
            Vector1::new((self.0 / base.0).ln())
        }
    }

    /// A last step within the tolerance can still carry the mean past the largest scalar.
    #[test]
    fn a_mean_that_overflows_on_the_last_step_is_an_error() {
        let start = Scale(f64::MAX * (1.0 - 5e-9));
        let points = [(Scale(f64::MAX), 2.0), (start.clone(), -1.0)];
        assert_eq!(
            weighted_mean(&start, &points, &MeanOptions::default()),
            Err(MeanError::NonFinite)
        );
    }

    #[test]
    fn options_that_never_converge_are_refused() {
        use std::string::ToString;

        assert_eq!(MeanOptions::new(0.0_f64, 1).unwrap().tolerance(), 0.0);
        for (tolerance, max_iterations) in [(f64::NAN, 20), (f64::INFINITY, 20), (-1e-9, 20), (1e-9, 0)] {
            assert_eq!(
                MeanOptions::new(tolerance, max_iterations),
                Err(MeanError::InvalidArgument)
            );
        }
        assert_eq!(
            crate::FilterError::from(MeanError::InvalidArgument),
            crate::FilterError::InvalidArgument
        );
        assert_eq!(
            MeanError::InvalidArgument.to_string(),
            crate::FilterError::InvalidArgument.to_string()
        );
    }

    #[test]
    fn non_convergence_is_an_error() {
        let points = [
            So3::<f64, Right>::from_rotation_vector(&Vector3::new(2.5, 0.0, 0.0)),
            So3::<f64, Right>::from_rotation_vector(&Vector3::new(0.0, 2.5, 0.0)),
            So3::<f64, Right>::from_rotation_vector(&Vector3::new(0.0, 0.0, 2.5)),
        ];
        let options = MeanOptions::new(1e-12, 1).unwrap();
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

    /// The mean with equal weights and the default options, from the first point.
    fn default_mean<T: RealField, X: Manifold<Scalar = T>>(points: &[X]) -> Result<X, MeanError>
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        let weight = T::one() / T::from_usize(points.len()).unwrap();
        let weighted = points.iter().map(|point| (point, weight.clone()));
        weighted_mean(points.first().unwrap(), &weighted, &MeanOptions::default())
    }

    /// Points with the deviation `spread` in each coordinate around `(centre, -centre)`.
    fn scattered<T: RealField>(centre: f64, spread: f64, count: usize, rng: &mut Pcg64Mcg) -> Vec<Vector2<T>> {
        (0..count)
            .map(|_| {
                let offset = Vector2::from_fn(|_, _| standard_normal::<f64, _>(rng) * spread);
                (Vector2::new(centre, -centre) + offset).map(scalar::<T>)
            })
            .collect()
    }

    /// The default options find the mean of these points to the rounding of the largest one.
    fn check_vector_mean<T: RealField>(points: &[Vector2<T>]) {
        let mean = default_mean(points).unwrap_or_else(|error| panic!("{error} from {:?}", points.first()));
        // Offsets from a point are exact where the points are close, and a compensated sum keeps them so.
        let origin = points.first().unwrap();
        let weight = T::one() / T::from_usize(points.len()).unwrap();
        let (mut offset, mut lost) = (Vector2::<T>::zeros(), Vector2::<T>::zeros());
        for point in points {
            let term = (point - origin) * weight.clone() - &lost;
            let sum = &offset + &term;
            lost = (&sum - &offset) - term;
            offset = sum;
        }
        let largest = points
            .iter()
            .fold(T::zero(), |largest, point| largest.max(point.amax()));
        let error = (&mean - (origin + offset)).amax();
        assert!(
            error <= largest.clone() * T::default_epsilon() * scalar(4.0),
            "off by {error} at {largest}"
        );
    }

    /// One rounding of a large coordinate is more than $\sqrt{\varepsilon}$, and so is the rounding
    /// of the sum over widely spread points.
    #[test]
    fn default_options_converge_on_vectors_of_any_size() {
        let mut rng = Pcg64Mcg::new(1);
        for exponent in -3..=37 {
            let size = 10.0_f64.powi(exponent);
            for (centre, spread) in [(size, 1.0), (size, 1e-3 * size), (size, size), (0.0, size)] {
                for count in [2, 3, 20] {
                    for _ in 0..10 {
                        check_vector_mean(&scattered::<f32>(centre, spread, count, &mut rng));
                    }
                }
            }
        }
        for exponent in (-3..=307).step_by(5) {
            let size = 10.0_f64.powi(exponent);
            for (centre, spread) in [(size, 1.0), (size, 1e-9 * size), (size, size), (0.0, size)] {
                for count in [2, 3, 20] {
                    for _ in 0..10 {
                        check_vector_mean(&scattered::<f64>(centre, spread, count, &mut rng));
                    }
                }
            }
        }
    }

    /// As resampling leaves them: many copies of one point. Each addition of the same term rounds the
    /// same way, so the error of a plain sum grows with their number.
    #[test]
    fn many_copies_of_a_point_do_not_stop_the_mean() {
        let mut rng = Pcg64Mcg::new(2);
        for spread in [1e3, 1e6] {
            for _ in 0..5 {
                let mut points = scattered::<f32>(0.0, spread, 4000, &mut rng);
                let copy = *points.first().unwrap();
                points.iter_mut().take(2000).for_each(|point| *point = copy);
                check_vector_mean(&points);
            }
        }
    }

    /// The default options find a point that the weighted offsets cancel around.
    fn check_rotation_mean<T: RealField, X: Manifold<Scalar = T>>(centre: &X)
    where
        DefaultAllocator: Allocator<X::Dim>,
    {
        let mut rng = Pcg64Mcg::new(3);
        for deviation in [1e-3, 0.1, 0.5] {
            for count in [2, 3, 20, 200] {
                let points: Vec<X> = (0..count)
                    .map(|_| perturb(centre, &scalar(deviation * deviation), &mut rng))
                    .collect();
                let mean = default_mean(&points).unwrap();
                let weight = T::one() / T::from_usize(count).unwrap();
                let mut residual = mean.boxminus(&mean);
                for point in &points {
                    residual += point.boxminus(&mean) * weight.clone();
                }
                assert!(residual.norm() <= T::default_epsilon().sqrt(), "{residual}");
            }
        }
    }

    #[test]
    fn default_options_converge_on_rotations_in_either_scalar() {
        fn check<T: RealField>() {
            for angle in [0.0, -2.0, PI, 1e4, 1e30] {
                check_rotation_mean(&So2::<T>::from_radians(scalar(angle)));
                let rotation_vector = Vector3::new(angle, -0.5 * angle, 0.1).map(scalar::<T>);
                check_rotation_mean(&So3::<T, Right>::from_rotation_vector(&rotation_vector));
                check_rotation_mean(&So3::<T, Left>::from_rotation_vector(&rotation_vector));
            }
        }
        check::<f32>();
        check::<f64>();
    }

    /// The rounding of a far position is much larger than the tolerance, but it does not excuse a
    /// heading that is still turning.
    #[test]
    fn a_far_position_does_not_stop_the_heading_early() {
        let mut rng = Pcg64Mcg::new(4);
        for size in [1e4, 1e6, 1e8] {
            for spread in [1.0, 1e3] {
                for _ in 0..50 {
                    let positions = scattered::<f32>(size, spread, 5, &mut rng);
                    let poses: Vec<Pose<f32>> = positions
                        .iter()
                        .map(|position| Pose {
                            heading: So2::from_radians(standard_normal::<f32, _>(&mut rng)),
                            position: *position,
                        })
                        .collect();
                    let headings: Vec<So2<f32>> = poses.iter().map(|pose| pose.heading).collect();
                    let expected = default_mean(&headings).unwrap();
                    let turn = default_mean(&poses).unwrap().heading.boxminus(&expected).x;
                    assert!(turn.abs() < 1e-6, "{turn}");
                }
            }
        }
    }

    /// A step of whole turns comes back to where it began, like a step lost to rounding, but the point
    /// is no mean: the weighted offsets add up to $2 \pi$ there, not to zero.
    #[test]
    fn a_step_of_whole_turns_is_not_convergence() {
        fn check<T: RealField>() {
            let start = So2::<T>::identity();
            let points = [
                (start.clone(), scalar::<T>(1.0 - PI)),
                (So2::from_radians(scalar(2.0)), scalar(PI)),
            ];
            let result = weighted_mean(&start, &points, &MeanOptions::default());
            assert_eq!(result.unwrap_err(), MeanError::NotConverged);
        }
        check::<f32>();
        check::<f64>();
    }

    /// Weights that sum to two throw the mean from one side of the point to the other for ever, by a
    /// step that never shrinks.
    #[test]
    fn an_oscillation_is_not_convergence_at_any_size() {
        for size in [0.0_f32, 1.0, 1e4, 1e6, 1e8, 1e30] {
            let point = Vector2::new(size, -size);
            let start = point + Vector2::new(1.0, 2.0) * size.max(1.0) * 1e-3;
            assert_ne!(start, point);
            let result = weighted_mean(&start, &[(point, 2.0)], &MeanOptions::default());
            assert_eq!(result.unwrap_err(), MeanError::NotConverged, "at {size}");
        }
    }
}
