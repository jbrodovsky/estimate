//! The manifold layer: states that are not vector spaces, from [`manifolds`].
//!
//! A state lives on an $n$-dimensional manifold $\mathcal{M}$; all uncertainty lives in its tangent
//! space $\mathbb{R}^n$. The operators $\boxplus$ and $\boxminus$, `So2`, `So3`, the weighted
//! manifold mean and the axiom checks are defined in the `no_std` crate [`manifolds`], which
//! `orientate` shares, and re-exported here.
//!
//! - A state type implements [`manifolds::Manifold`] (re-exported as `estimate::manifolds`).
//! - Filters bound their state by [`Manifold`], defined here and implemented automatically for
//!   every [`manifolds::Manifold`] whose tangent is an nalgebra vector. It adds the tangent
//!   dimension `Dim` that filters need to size covariance matrices.
//!
//! # Examples
//!
//! A compass heading lives on the circle $S^1$, not on $\mathbb{R}$: turning 0.5 rad from 3.0 rad
//! wraps past $\pi$. (For real code, use [`so2::So2`], which is this type done properly.)
//!
//! ```
//! use core::f64::consts::PI;
//! use estimate::manifolds::{self, axioms};
//! use estimate::manifold::Manifold;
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
//! impl manifolds::Manifold for Heading {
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
//! /// Any filter state: the tangent dimension comes for free.
//! fn dimension<X: Manifold>(_: &X) -> Option<usize>
//! where
//!     estimate::nalgebra::DefaultAllocator: estimate::nalgebra::allocator::Allocator<X::Dim>,
//! {
//!     use estimate::nalgebra::Dim;
//!     X::Dim::try_to_usize()
//! }
//!
//! let heading = Heading(3.0);
//! let turned = manifolds::Manifold::boxplus(&heading, &Vector1::new(0.5));
//! assert!((turned.0 - (3.5 - 2.0 * PI)).abs() < 1e-12);
//! assert_eq!(dimension(&heading), Some(1));
//! axioms::check(&heading, &turned, &Vector1::new(0.5), 1e-12)?;
//! # let _: Option<U1> = None;
//! # Ok::<(), axioms::AxiomViolation<f64>>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, Dim, OVector};

pub use manifolds::{Jacobian, MeanError, MeanOptions, TangentVector, axioms, euclidean, so2, so3, weighted_mean};

/// A filter state: a [`manifolds::Manifold`] whose tangent is an nalgebra vector.
///
/// It adds the tangent dimension `Dim`.
///
/// Never implemented by hand: the blanket impl covers every [`manifolds::Manifold`] with
/// `Tangent = OVector<Scalar, D>`, which is every tangent [`TangentVector`] is implemented for.
/// Filters bound their state by it so they can name `X::Dim` when they size $P$, $K$ and $Q$.
///
/// # Examples
///
/// ```
/// use estimate::manifold::Manifold;
/// use estimate::manifold::so3::{Right, So3};
/// use estimate::nalgebra::{Dim, U3};
///
/// fn tangent_rows<X: Manifold>() -> Option<usize>
/// where
///     estimate::nalgebra::DefaultAllocator: estimate::nalgebra::allocator::Allocator<X::Dim>,
/// {
///     X::Dim::try_to_usize()
/// }
/// assert_eq!(tangent_rows::<So3<f64, Right>>(), Some(3));
/// # let _: Option<U3> = None;
/// ```
pub trait Manifold:
    manifolds::Manifold<Tangent = OVector<<Self as manifolds::Manifold>::Scalar, <Self as Manifold>::Dim>>
where
    DefaultAllocator: Allocator<<Self as Manifold>::Dim>,
{
    /// The tangent dimension $n$: `Const<N>`, or `Dyn` with `alloc`.
    type Dim: Dim;
}

impl<X, D> Manifold for X
where
    X: manifolds::Manifold<Tangent = OVector<<X as manifolds::Manifold>::Scalar, D>>,
    D: Dim,
    DefaultAllocator: Allocator<D>,
{
    type Dim = D;
}

/// A tangent vector $\delta \in \mathbb{R}^n$ of the filter state `X`.
///
/// # Examples
///
/// ```
/// use estimate::manifold::Tangent;
/// use estimate::manifold::so2::So2;
/// use estimate::nalgebra::Vector1;
///
/// let delta: Tangent<So2<f64>> = Vector1::new(0.25);
/// assert_eq!(delta.nrows(), 1);
/// ```
pub type Tangent<X> = OVector<<X as manifolds::Manifold>::Scalar, <X as Manifold>::Dim>;
