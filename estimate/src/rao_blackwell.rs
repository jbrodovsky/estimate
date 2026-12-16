//! The Rao-Blackwellized particle filter (RBPF): particles plus one Gaussian filter each.
//!
//! It is composed from a particle filter and a Gaussian filter per particle.
//! The state splits as $x = (x^n, x^l)$: a hard part $x^n$, sampled by particles, and a part $x^l$
//! that is linear-Gaussian once $x^n$ is known, tracked exactly by one Kalman filter per particle.
//! This is the mixed linear/nonlinear model of the marginalized particle filter (Schön, Gustafsson
//! and Nordlund, 2005), with independent process noises:
//!
//! ```math
//! \begin{aligned}
//! x^n_{k+1} &= b(x^n_k, u_k) \oplus \left( A^n(x^n_k)\, x^l_k + w^n_k \right),
//!   & w^n_k &\sim \mathcal{N}(0, Q^n) \\
//! x^l_{k+1} &= f^l(x^n_k, x^n_{k+1}) + A^l(x^n_k, x^n_{k+1})\, x^l_k + w^l_k,
//!   & w^l_k &\sim \mathcal{N}(0, Q^l) \\
//! z_k &= h(x^n_k) \boxplus \left( C(x^n_k)\, x^l_k + e_k \right), & e_k &\sim \mathcal{N}(0, R)
//! \end{aligned}
//! ```
//!
//! $b$ may itself be random (a mode that jumps). For each particle $i$, with its Gaussian filter
//! $\mathcal{N}(\hat x^{l,i}, P^{l,i})$:
//!
//! - **Predict.** Draw $b^i$, then the coupled increment
//!   $\delta^i \sim \mathcal{N}(A^n \hat x^{l,i}, A^n P^{l,i} A^{n\top} + Q^n)$, and set
//!   $x^{n,i} \leftarrow b^i \oplus \delta^i$. The increment is a linear measurement of $x^l$
//!   ($\delta = A^n x^l + w^n$), so the particle's filter is updated with it, then predicted with
//!   $A^l$, $f^l$, $Q^l$.
//! - **Update.** Each particle's filter is updated with $z \boxminus h(x^{n,i}) = C x^l + e$; its
//!   own [`UpdateReport`] log-likelihood $\log \mathcal{N}(z; h \boxplus C \hat x^{l,i},
//!   C P^{l,i} C^\top + R)$ is added to $\log w^i$. Then the weights are normalized and resampled
//!   as in the [particle filter](crate::particle), which copies each particle's filter.
//!
//! Nothing is reimplemented: the per-particle filter's own `predict` and `update` (with
//! [`LinearProcess`] and [`LinearMeasurement`] models built per particle) do the Gaussian work,
//! and [`resample`] does the resampling. The per-particle filter is a type parameter `F`; a
//! Kalman filter is the intended one, and any filter with a [`Gaussian`] belief over
//! $\mathbb{R}^{n_l}$ that predicts and updates with linear models fits.
//!
//! Two uses, one implementation:
//!
//! - **Continuous** $x^n$ (terrain navigation, map matching): `N` is a [`Manifold`], $b$ is the
//!   deterministic $f^n(x^n)$ and $\oplus$ is $\boxplus$.
//! - **Discrete modes** (jump Markov linear systems): `N` is a mode index such as `usize`, $b$
//!   draws the next mode, and the coupling has dimension zero ([`U0`](type@nalgebra::U0)).
//!
//! Memory is $N$ particles of $(x^n, \hat x^l, P^l)$: $N (n_n + n_l + n_l^2)$ numbers, in a
//! fixed-size array or a `Vec`.
//!
//! # Examples
//!
//! A random walk whose drift is one of two modes, sampled; the position is linear given the mode:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::model::{MeasurementModel, ProcessModel};
//! use estimate::nalgebra::{Matrix1, U0, U1, Vector1};
//! use estimate::particle::Particle;
//! use estimate::rao_blackwell::{
//!     Conditional, ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep,
//!     NonlinearStep, RaoBlackwellizedParticleFilter,
//! };
//! use estimate::rand_core::Rng;
//! use rand_pcg::Pcg64Mcg;
//!
//! /// Mode 0 drifts by −1 per step, mode 1 by +1; the mode switches with probability 0.1.
//! struct Drift;
//! impl ProcessModel<(usize, Vector1<f64>)> for Drift {
//!     type Input = ();
//! }
//! impl ConditionallyLinearProcess<usize, f64, U1> for Drift {
//!     type Coupling = U0;
//!     fn nonlinear_step<R: Rng + ?Sized>(&self, mode: &usize, _: &(), rng: &mut R) -> Result<NonlinearStep<usize, f64, U0, U1>, FilterError> {
//!         let switch = rng.next_u32() < u32::MAX / 10;
//!         Ok(NonlinearStep::uncoupled(if switch { 1 - mode } else { *mode }))
//!     }
//!     fn couple(&self, base: &usize, _increment: &estimate::nalgebra::OVector<f64, U0>) -> usize {
//!         *base
//!     }
//!     fn linear_step(&self, _previous: &usize, next: &usize, _: &()) -> Result<LinearStep<f64, U1>, FilterError> {
//!         let drift = if *next == 0 { -1.0 } else { 1.0 };
//!         Ok(LinearStep { transition: Matrix1::new(1.0), offset: Vector1::new(drift), noise: Matrix1::new(0.01) })
//!     }
//! }
//!
//! /// The position, measured directly.
//! struct Position;
//! impl MeasurementModel<(usize, Vector1<f64>)> for Position {
//!     type Z = Vector1<f64>;
//! }
//! impl ConditionallyLinearMeasurement<usize, f64, U1> for Position {
//!     fn linear_observation(&self, _mode: &usize) -> Result<LinearObservation<Vector1<f64>, f64, U1>, FilterError> {
//!         Ok(LinearObservation { offset: Vector1::new(0.0), matrix: Matrix1::new(1.0), noise: Matrix1::new(0.25) })
//!     }
//! }
//!
//! let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
//! let particles: [_; 100] =
//!     core::array::from_fn(|index| Particle { state: Conditional { nonlinear: index % 2, linear: start.clone() }, log_weight: 0.0_f64 });
//! let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(3))?;
//! for position in [1.0, 2.1, 2.9, 4.1, 5.0] {
//!     filter.predict(&Drift, &())?;
//!     filter.update(&Position, &Vector1::new(position))?;
//! }
//! // Climbing: mode 1 carries most of the weight.
//! let climbing = filter.probability(|mode| *mode == 1);
//! assert!(climbing > 0.9, "{climbing}");
//! # Ok::<(), FilterError>(())
//! ```

use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, Dim, OMatrix, OVector, RealField, U1};
use rand_core::Rng;

use crate::FilterError;
use crate::covariance::Covariance;
use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use crate::gaussian::Gaussian;
use crate::manifold::{Manifold, MeanOptions, weighted_mean};
use crate::model::{
    LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, semidefinite_cholesky, standard_normal,
};
use crate::particle::{
    Particle, ParticleReport, Resampling, count_as_scalar, effective_sample_size, highest_weight,
    is_nan_or_positive_infinity, normalize, resample,
};
use manifolds::Manifold as _;

/// One particle's state: the sampled part $x^n$ and the filter over the linear part $x^l$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::gaussian::Kf;
/// use estimate::nalgebra::{Matrix1, Vector1};
/// use estimate::rao_blackwell::Conditional;
///
/// let state = Conditional { nonlinear: 2_usize, linear: Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)? };
/// assert_eq!(state.nonlinear, 2);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conditional<N, F> {
    /// The sampled part $x^n$.
    pub nonlinear: N,
    /// The filter over $x^l$ given this particle's $x^n$ history.
    pub linear: F,
}

/// One draw of the nonlinear part's step: $b$, and the coupling to $x^l$.
///
/// $x^n_{k+1} = b \oplus (A^n x^l_k + w^n)$, $w^n \sim \mathcal{N}(0, Q^n)$. For a nonlinear part that
/// does not depend on $x^l$, use [`uncoupled`](Self::uncoupled).
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::{Matrix1, U1};
/// use estimate::rao_blackwell::NonlinearStep;
///
/// // Position driven by velocity: x⁺ = x + Δt v + w.
/// let step: NonlinearStep<f64, f64, U1, U1> = NonlinearStep { base: 3.0, coupling: Matrix1::new(0.1), noise: Matrix1::new(1e-4) };
/// assert_eq!(step.base, 3.0);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NonlinearStep<N, T: RealField, C: Dim, L: Dim>
where
    DefaultAllocator: Allocator<C, L> + Allocator<C, C>,
{
    /// $b$: the next nonlinear state, before the coupled increment.
    pub base: N,
    /// $A^n$, $n_c \times n_l$.
    pub coupling: OMatrix<T, C, L>,
    /// $Q^n$, $n_c \times n_c$, symmetric positive semi-definite.
    pub noise: OMatrix<T, C, C>,
}

impl<N, T: RealField, L: nalgebra::DimName> NonlinearStep<N, T, nalgebra::U0, L>
where
    DefaultAllocator: Allocator<nalgebra::U0, L> + Allocator<nalgebra::U0, nalgebra::U0>,
{
    /// A step that does not depend on $x^l$: $x^n_{k+1} = b$.
    ///
    /// # Arguments
    ///
    /// * `base` - The next nonlinear state $b$ (for example a sampled mode).
    ///
    /// # Returns
    ///
    /// The step, with a zero-dimensional coupling.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::U2;
    /// use estimate::rao_blackwell::NonlinearStep;
    ///
    /// let step = NonlinearStep::<usize, f64, _, U2>::uncoupled(1);
    /// assert_eq!(step.base, 1);
    /// ```
    pub fn uncoupled(base: N) -> Self {
        Self {
            base,
            coupling: OMatrix::<T, nalgebra::U0, L>::zeros_generic(nalgebra::U0, L::name()),
            noise: OMatrix::<T, nalgebra::U0, nalgebra::U0>::zeros(),
        }
    }
}

/// The linear part's step given the nonlinear part's: $x^l_{k+1} = A^l x^l_k + f^l + w^l$.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::{Matrix1, Vector1};
/// use estimate::rao_blackwell::LinearStep;
///
/// let step = LinearStep { transition: Matrix1::new(1.0), offset: Vector1::new(0.5), noise: Matrix1::new(0.01) };
/// assert_eq!(step.offset.x, 0.5);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearStep<T: RealField, L: Dim>
where
    DefaultAllocator: Allocator<L> + Allocator<L, L>,
{
    /// $A^l$, $n_l \times n_l$.
    pub transition: OMatrix<T, L, L>,
    /// $f^l$.
    pub offset: OVector<T, L>,
    /// $Q^l$, symmetric positive semi-definite.
    pub noise: OMatrix<T, L, L>,
}

/// A measurement's linear dependence on $x^l$ given $x^n$: $z = h \boxplus (C x^l + e)$.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::{Matrix1, Matrix1x2, U2, Vector1};
/// use estimate::rao_blackwell::LinearObservation;
///
/// // z = x⁰ + e: h = 0 and C picks the first component.
/// let observation: LinearObservation<Vector1<f64>, f64, U2> =
///     LinearObservation { offset: Vector1::new(0.0), matrix: Matrix1x2::new(1.0, 0.0), noise: Matrix1::new(0.25) };
/// assert_eq!(observation.noise.x, 0.25);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearObservation<Z: Manifold, T: RealField, L: Dim>
where
    DefaultAllocator: Allocator<Z::Dim> + Allocator<Z::Dim, L> + Allocator<Z::Dim, Z::Dim>,
{
    /// $h(x^n)$, the measurement when $x^l = 0$.
    pub offset: Z,
    /// $C(x^n)$, $m \times n_l$.
    pub matrix: OMatrix<T, Z::Dim, L>,
    /// $R(x^n)$, symmetric positive semi-definite.
    pub noise: OMatrix<T, Z::Dim, Z::Dim>,
}

/// A process that is linear-Gaussian in $x^l$ once $x^n$ is known.
///
/// It describes the full state $(x^n, x^l)$, so it is a [`ProcessModel`] of the pair. See the
/// [module docs](self) for the model. [`nonlinear_step`](Self::nonlinear_step) draws $b$ and
/// gives the coupling; [`couple`](Self::couple) applies the coupled increment ($\boxplus$ on a
/// manifold, nothing for a mode); [`linear_step`](Self::linear_step) gives the linear dynamics,
/// which may depend on both the old and the new $x^n$.
///
/// # Examples
///
/// Position (sampled) driven by velocity (linear):
///
/// ```
/// use estimate::FilterError;
/// use estimate::manifolds::Manifold;
/// use estimate::model::ProcessModel;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
/// use estimate::rand_core::Rng;
/// use estimate::rao_blackwell::{ConditionallyLinearProcess, LinearStep, NonlinearStep};
///
/// struct Moving;
/// impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Moving {
///     type Input = ();
/// }
/// impl ConditionallyLinearProcess<Vector1<f64>, f64, U1> for Moving {
///     type Coupling = U1;
///     fn nonlinear_step<R: Rng + ?Sized>(&self, position: &Vector1<f64>, _: &(), _rng: &mut R) -> Result<NonlinearStep<Vector1<f64>, f64, U1, U1>, FilterError> {
///         // x⁺ = x ⊞ (v + w), w ~ N(0, 0.01)
///         Ok(NonlinearStep { base: *position, coupling: Matrix1::new(1.0), noise: Matrix1::new(0.01) })
///     }
///     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
///         base.boxplus(increment)
///     }
///     fn linear_step(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &()) -> Result<LinearStep<f64, U1>, FilterError> {
///         Ok(LinearStep { transition: Matrix1::new(1.0), offset: Vector1::new(0.0), noise: Matrix1::new(0.001) })
///     }
/// }
/// let step = Moving.nonlinear_step(&Vector1::new(2.0), &(), &mut rand_pcg::Pcg64Mcg::new(0))?;
/// assert_eq!(Moving.couple(&step.base, &Vector1::new(0.5)), Vector1::new(2.5));
/// # Ok::<(), FilterError>(())
/// ```
pub trait ConditionallyLinearProcess<N, T: RealField, L: Dim>: ProcessModel<(N, OVector<T, L>)>
where
    DefaultAllocator: Allocator<L>
        + Allocator<L, L>
        + Allocator<Self::Coupling>
        + Allocator<Self::Coupling, L>
        + Allocator<Self::Coupling, Self::Coupling>,
{
    /// The dimension $n_c$ of the increment coupled to $x^l$.
    ///
    /// It is the tangent dimension of $x^n$, or [`U0`](type@nalgebra::U0) when $x^n$ does not
    /// depend on $x^l$.
    type Coupling: Dim;

    /// Draws $b$ and gives the coupling $A^n$ and noise $Q^n$.
    ///
    /// # Arguments
    ///
    /// * `nonlinear` - The current $x^n_k$.
    /// * `input` - The step's input.
    /// * `rng` - Randomness for a random $b$ (a mode jump); unused for a deterministic one.
    ///
    /// # Returns
    ///
    /// The [`NonlinearStep`].
    ///
    /// # Errors
    ///
    /// Any [`FilterError`] the model detects.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::manifolds::Manifold;
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{ConditionallyLinearProcess, LinearStep, NonlinearStep};
    /// # struct Moving;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Moving {
    /// #     type Input = ();
    /// # }
    /// # impl ConditionallyLinearProcess<Vector1<f64>, f64, U1> for Moving {
    /// #     type Coupling = U1;
    /// #     fn nonlinear_step<R: Rng + ?Sized>(&self, position: &Vector1<f64>, _: &(), _rng: &mut R) -> Result<NonlinearStep<Vector1<f64>, f64, U1, U1>, FilterError> {
    /// #         Ok(NonlinearStep { base: *position, coupling: Matrix1::new(1.0), noise: Matrix1::new(0.01) })
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base.boxplus(increment)
    /// #     }
    /// #     fn linear_step(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &()) -> Result<LinearStep<f64, U1>, FilterError> {
    /// #         Ok(LinearStep { transition: Matrix1::new(1.0), offset: Vector1::new(0.0), noise: Matrix1::new(0.001) })
    /// #     }
    /// # }
    /// let step = Moving.nonlinear_step(&Vector1::new(2.0), &(), &mut rand_pcg::Pcg64Mcg::new(0))?;
    /// assert_eq!(step.coupling, Matrix1::new(1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn nonlinear_step<R: Rng + ?Sized>(
        &self,
        nonlinear: &N,
        input: &Self::Input,
        rng: &mut R,
    ) -> Result<NonlinearStep<N, T, Self::Coupling, L>, FilterError>;

    /// Applies the coupled increment: $b \oplus \delta$.
    ///
    /// # Arguments
    ///
    /// * `base` - $b$.
    /// * `increment` - $\delta = A^n x^l + w^n$.
    ///
    /// # Returns
    ///
    /// $x^n_{k+1}$: usually `base.boxplus(increment)`, or `base` for a zero-dimensional coupling.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::manifolds::Manifold;
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{ConditionallyLinearProcess, LinearStep, NonlinearStep};
    /// # struct Moving;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Moving {
    /// #     type Input = ();
    /// # }
    /// # impl ConditionallyLinearProcess<Vector1<f64>, f64, U1> for Moving {
    /// #     type Coupling = U1;
    /// #     fn nonlinear_step<R: Rng + ?Sized>(&self, position: &Vector1<f64>, _: &(), _rng: &mut R) -> Result<NonlinearStep<Vector1<f64>, f64, U1, U1>, FilterError> {
    /// #         Ok(NonlinearStep { base: *position, coupling: Matrix1::new(1.0), noise: Matrix1::new(0.01) })
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base.boxplus(increment)
    /// #     }
    /// #     fn linear_step(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &()) -> Result<LinearStep<f64, U1>, FilterError> {
    /// #         Ok(LinearStep { transition: Matrix1::new(1.0), offset: Vector1::new(0.0), noise: Matrix1::new(0.001) })
    /// #     }
    /// # }
    /// assert_eq!(Moving.couple(&Vector1::new(2.0), &Vector1::new(0.5)), Vector1::new(2.5));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn couple(&self, base: &N, increment: &OVector<T, Self::Coupling>) -> N;

    /// The linear part's dynamics for this step.
    ///
    /// # Arguments
    ///
    /// * `previous` - $x^n_k$.
    /// * `next` - $x^n_{k+1}$, just drawn.
    /// * `input` - The step's input.
    ///
    /// # Returns
    ///
    /// The [`LinearStep`] $(A^l, f^l, Q^l)$.
    ///
    /// # Errors
    ///
    /// Any [`FilterError`] the model detects.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::manifolds::Manifold;
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{ConditionallyLinearProcess, LinearStep, NonlinearStep};
    /// # struct Moving;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Moving {
    /// #     type Input = ();
    /// # }
    /// # impl ConditionallyLinearProcess<Vector1<f64>, f64, U1> for Moving {
    /// #     type Coupling = U1;
    /// #     fn nonlinear_step<R: Rng + ?Sized>(&self, position: &Vector1<f64>, _: &(), _rng: &mut R) -> Result<NonlinearStep<Vector1<f64>, f64, U1, U1>, FilterError> {
    /// #         Ok(NonlinearStep { base: *position, coupling: Matrix1::new(1.0), noise: Matrix1::new(0.01) })
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base.boxplus(increment)
    /// #     }
    /// #     fn linear_step(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &()) -> Result<LinearStep<f64, U1>, FilterError> {
    /// #         Ok(LinearStep { transition: Matrix1::new(1.0), offset: Vector1::new(0.0), noise: Matrix1::new(0.001) })
    /// #     }
    /// # }
    /// let step = Moving.linear_step(&Vector1::new(2.0), &Vector1::new(2.5), &())?;
    /// assert_eq!(step.transition, Matrix1::new(1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn linear_step(&self, previous: &N, next: &N, input: &Self::Input) -> Result<LinearStep<T, L>, FilterError>;
}

/// A measurement that is linear-Gaussian in $x^l$ once $x^n$ is known.
///
/// $z = h(x^n) \boxplus (C(x^n) x^l + e)$, $e \sim \mathcal{N}(0, R(x^n))$. It is a
/// [`MeasurementModel`] of the pair $(x^n, x^l)$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::MeasurementModel;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
/// use estimate::rao_blackwell::{ConditionallyLinearMeasurement, LinearObservation};
///
/// /// The position (the nonlinear part), measured; it says nothing directly about x^l.
/// struct Position;
/// impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Position {
///     type Z = Vector1<f64>;
/// }
/// impl ConditionallyLinearMeasurement<Vector1<f64>, f64, U1> for Position {
///     fn linear_observation(&self, position: &Vector1<f64>) -> Result<LinearObservation<Vector1<f64>, f64, U1>, FilterError> {
///         Ok(LinearObservation { offset: *position, matrix: Matrix1::new(0.0), noise: Matrix1::new(0.25) })
///     }
/// }
/// assert_eq!(Position.linear_observation(&Vector1::new(3.0))?.offset, Vector1::new(3.0));
/// # Ok::<(), FilterError>(())
/// ```
pub trait ConditionallyLinearMeasurement<N, T: RealField, L: Dim>: MeasurementModel<(N, OVector<T, L>)>
where
    Self::Z: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<L>
        + Allocator<<Self::Z as Manifold>::Dim>
        + Allocator<<Self::Z as Manifold>::Dim, L>
        + Allocator<<Self::Z as Manifold>::Dim, <Self::Z as Manifold>::Dim>,
{
    /// $h$, $C$ and $R$ at a nonlinear state.
    ///
    /// # Arguments
    ///
    /// * `nonlinear` - $x^n$.
    ///
    /// # Returns
    ///
    /// The [`LinearObservation`].
    ///
    /// # Errors
    ///
    /// Any [`FilterError`] the model detects.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::MeasurementModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rao_blackwell::{ConditionallyLinearMeasurement, LinearObservation};
    /// # struct Position;
    /// # impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Position {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// # impl ConditionallyLinearMeasurement<Vector1<f64>, f64, U1> for Position {
    /// #     fn linear_observation(&self, position: &Vector1<f64>) -> Result<LinearObservation<Vector1<f64>, f64, U1>, FilterError> {
    /// #         Ok(LinearObservation { offset: *position, matrix: Matrix1::new(0.0), noise: Matrix1::new(0.25) })
    /// #     }
    /// # }
    /// let observation = Position.linear_observation(&Vector1::new(3.0))?;
    /// assert_eq!(observation.noise, Matrix1::new(0.25));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn linear_observation(&self, nonlinear: &N) -> Result<LinearObservation<Self::Z, T, L>, FilterError>;
}

/// The Rao-Blackwellized particle filter: particles over $x^n$, a Gaussian filter over $x^l$ each.
///
/// See the [module docs](self) for a full predict and update cycle. Particles are [`Particle`]s of [`Conditional`] states, in any
/// storage `S: AsRef<[Particle]> + AsMut<[Particle]> + Clone`; the filter owns its random number
/// generator, normalizes log weights and resamples like [`ParticleFilter`](crate::particle::ParticleFilter)
/// (systematic, when $N_{\text{eff}} < 0.5 N$ by default).
///
/// On `Err` the particles and their filters are unchanged, but the random number generator may
/// have advanced.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::gaussian::Kf;
/// use estimate::nalgebra::{Matrix1, Vector1};
/// use estimate::particle::Particle;
/// use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
/// use rand_pcg::Pcg64Mcg;
///
/// // Two modes, each with a Kalman filter over a scalar.
/// let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let particles = [0_usize, 1].map(|mode| Particle { state: Conditional { nonlinear: mode, linear: linear.clone() }, log_weight: 0.0_f64 });
/// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
/// assert!((filter.probability(|mode| *mode == 1) - 0.5).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RaoBlackwellizedParticleFilter<T, N, F, S, R> {
    particles: S,
    rng: R,
    resampling: Resampling,
    resample_threshold: T,
    marker: PhantomData<fn() -> (N, F)>,
}

impl<T, N, F, S, R> RaoBlackwellizedParticleFilter<T, N, F, S, R>
where
    T: RealField,
    N: Clone,
    F: Clone,
    S: AsRef<[Particle<Conditional<N, F>, T>]> + AsMut<[Particle<Conditional<N, F>, T>]> + Clone,
    R: Rng,
{
    /// A Rao-Blackwellized particle filter from initial particles and a random number generator.
    ///
    /// # Arguments
    ///
    /// * `particles` - At least one particle; the log weights need not be normalized.
    /// * `rng` - The random number generator, owned by the filter.
    ///
    /// # Returns
    ///
    /// The filter, with normalized weights.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] with no particles or no usable weight, and
    /// [`FilterError::NonFinite`] for a NaN or $+\infty$ log weight.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Kf;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    /// use estimate::particle::Particle;
    /// use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// use rand_pcg::Pcg64Mcg;
    ///
    /// let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let particles = [0_usize, 1].map(|mode| Particle { state: Conditional { nonlinear: mode, linear: linear.clone() }, log_weight: 0.0_f64 });
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert!((filter.effective_sample_size() - 2.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mut particles: S, rng: R) -> Result<Self, FilterError> {
        normalize(particles.as_mut())?;
        Ok(Self {
            particles,
            rng,
            resampling: Resampling::default(),
            resample_threshold: nalgebra::convert(0.5),
            marker: PhantomData,
        })
    }

    /// The same filter with another resampling scheme.
    ///
    /// # Arguments
    ///
    /// * `resampling` - The scheme.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// use estimate::particle::{Particle, Resampling};
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// # let particles = [Particle { state: Conditional { nonlinear: 0_usize, linear }, log_weight: 0.0_f64 }];
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?.with_resampling(Resampling::Residual);
    /// assert_eq!(filter.resampling(), Resampling::Residual);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub const fn with_resampling(mut self, resampling: Resampling) -> Self {
        self.resampling = resampling;
        self
    }

    /// The same filter with another resampling threshold.
    ///
    /// # Arguments
    ///
    /// * `threshold` - Resample when $N_{\text{eff}} < \text{threshold} \cdot N$; 0 never, 1
    ///   always.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// # let particles = [Particle { state: Conditional { nonlinear: 0_usize, linear }, log_weight: 0.0_f64 }];
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?.with_resample_threshold(1.0);
    /// assert_eq!(filter.resample_threshold(), 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_resample_threshold(mut self, threshold: T) -> Self {
        self.resample_threshold = threshold;
        self
    }

    /// The particles: each a sampled $x^n$, its filter over $x^l$, and its normalized log weight.
    ///
    /// # Returns
    ///
    /// The particles.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// # let particles = [0_usize, 1].map(|mode| Particle { state: Conditional { nonlinear: mode, linear: linear.clone() }, log_weight: 0.0_f64 });
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.particles()[1].state.nonlinear, 1);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn particles(&self) -> &[Particle<Conditional<N, F>, T>] {
        self.particles.as_ref()
    }

    /// The resampling scheme.
    ///
    /// # Returns
    ///
    /// The scheme; systematic by default.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::{Particle, Resampling};
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// # let particles = [Particle { state: Conditional { nonlinear: 0_usize, linear }, log_weight: 0.0_f64 }];
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.resampling(), Resampling::Systematic);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn resampling(&self) -> Resampling {
        self.resampling
    }

    /// The resampling threshold.
    ///
    /// # Returns
    ///
    /// The fraction of $N$ below which $N_{\text{eff}}$ triggers resampling; 0.5 by default.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// # let particles = [Particle { state: Conditional { nonlinear: 0_usize, linear }, log_weight: 0.0_f64 }];
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.resample_threshold(), 0.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn resample_threshold(&self) -> T {
        self.resample_threshold.clone()
    }

    /// The effective sample size of the current weights.
    ///
    /// ```math
    /// N_{\text{eff}} = 1 \big/ \textstyle\sum_i (w^i)^2
    /// ```
    ///
    /// # Returns
    ///
    /// $N_{\text{eff}} \in [1, N]$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let particles = [(0_usize, 0.0), (1, f64::NEG_INFINITY)]
    ///     .map(|(mode, log_weight)| Particle { state: Conditional { nonlinear: mode, linear: linear.clone() }, log_weight });
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert!((filter.effective_sample_size() - 1.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn effective_sample_size(&self) -> T {
        effective_sample_size(self.particles.as_ref())
    }

    /// The posterior probability of a set of nonlinear states: $\sum_{i : x^{n,i} \in A} w^i$.
    ///
    /// For discrete modes this is the mode probability.
    ///
    /// # Arguments
    ///
    /// * `predicate` - Whether $x^n$ is in the set $A$.
    ///
    /// # Returns
    ///
    /// The probability, in $[0, 1]$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let particles = [0_usize, 1, 1, 1].map(|mode| Particle { state: Conditional { nonlinear: mode, linear: linear.clone() }, log_weight: 0.0_f64 });
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert!((filter.probability(|mode| *mode == 1) - 0.75).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn probability(&self, predicate: impl Fn(&N) -> bool) -> T {
        self.particles
            .as_ref()
            .iter()
            .filter(|particle| predicate(&particle.state.nonlinear))
            .fold(T::zero(), |sum, particle| sum + particle.log_weight.clone().exp())
    }

    /// The particle with the highest weight.
    ///
    /// # Returns
    ///
    /// The particle.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no particles (not possible after
    /// [`new`](Self::new)).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let particles = [(0_usize, -1.0), (1, 0.0)]
    ///     .map(|(mode, log_weight)| Particle { state: Conditional { nonlinear: mode, linear: linear.clone() }, log_weight });
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.highest_weight()?.state.nonlinear, 1);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn highest_weight(&self) -> Result<&Particle<Conditional<N, F>, T>, FilterError> {
        highest_weight(self.particles.as_ref())
    }

    /// The mixture mean and covariance of $x^l$, moment-matched.
    ///
    /// ```math
    /// \hat x^l = \sum_i w^i \hat x^{l,i}, \qquad
    /// P^l = \sum_i w^i \left( P^{l,i} + (\hat x^{l,i} - \hat x^l)(\hat x^{l,i} - \hat x^l)^\top \right)
    /// ```
    ///
    /// # Returns
    ///
    /// $(\hat x^l, P^l)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no particles, and
    /// [`FilterError::DimensionMismatch`] if `Dyn` filters disagree in dimension.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Kf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, RaoBlackwellizedParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// // Two equally weighted Gaussians N(−1, 1) and N(1, 1): mean 0, variance 2.
    /// let left = Kf::new(Vector1::new(-1.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let right = Kf::new(Vector1::new(1.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let particles = [left, right].map(|linear| Particle {
    ///     state: Conditional { nonlinear: 0_usize, linear },
    ///     log_weight: 0.0_f64,
    /// });
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// let (mean, covariance) = filter.linear_mixture()?;
    /// assert!(mean.x.abs() < 1e-12 && (covariance.x - 2.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn linear_mixture<L, C>(&self) -> Result<Moments<T, L>, FilterError>
    where
        L: Dim,
        C: Covariance<T, L>,
        F: Filter<Belief = Gaussian<OVector<T, L>, C>>,
        DefaultAllocator: Allocator<L> + Allocator<L, L>,
    {
        let particles = self.particles.as_ref();
        let first = particles.first().ok_or(FilterError::Degenerate)?;
        let (rows, _) = first.state.linear.belief().mean().shape_generic();
        let dim = rows.value();
        let mut mean = OVector::<T, L>::zeros_generic(rows, U1);
        for particle in particles {
            let component = particle.state.linear.belief().mean();
            check_dim(component.nrows(), dim)?;
            mean += component * particle.log_weight.clone().exp();
        }
        let mut covariance = OMatrix::<T, L, L>::zeros_generic(rows, rows);
        for particle in particles {
            let weight = particle.log_weight.clone().exp();
            let belief = particle.state.linear.belief();
            let deviation = belief.mean() - &mean;
            let component = belief.covariance().dense();
            check_dim(component.nrows(), dim)?;
            covariance += component * weight.clone();
            covariance.ger(weight, &deviation, &deviation, T::one());
        }
        Ok((mean, covariance))
    }
}

impl<T, N, F, S, R> Filter for RaoBlackwellizedParticleFilter<T, N, F, S, R>
where
    T: RealField,
    F: Filter,
    S: AsRef<[Particle<Conditional<N, F>, T>]>,
{
    type State = (N, F::State);
    type Belief = S;

    fn belief(&self) -> &S {
        &self.particles
    }
}

impl<T, N, F, L, C, S, R> Estimate for RaoBlackwellizedParticleFilter<T, N, F, S, R>
where
    T: RealField,
    N: Manifold<Scalar = T>,
    L: Dim,
    C: Covariance<T, L>,
    F: Filter<State = OVector<T, L>, Belief = Gaussian<OVector<T, L>, C>> + Clone,
    S: AsRef<[Particle<Conditional<N, F>, T>]> + AsMut<[Particle<Conditional<N, F>, T>]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<N::Dim> + Allocator<L> + Allocator<L, L>,
{
    /// The weighted manifold mean of $x^n$ (from the highest-weight particle) and the mixture
    /// mean of $x^l$.
    fn estimate(&self) -> Result<(N, OVector<T, L>), FilterError> {
        let start = &self.highest_weight()?.state.nonlinear;
        let points = self
            .particles
            .as_ref()
            .iter()
            .map(|particle| (&particle.state.nonlinear, particle.log_weight.clone().exp()));
        let nonlinear = weighted_mean(start, &points, &MeanOptions::default())?;
        let (linear, _) = self.linear_mixture()?;
        Ok((nonlinear, linear))
    }
}

impl<T, N, F, L, C, S, R, P> Predict<P> for RaoBlackwellizedParticleFilter<T, N, F, S, R>
where
    T: RealField,
    N: Clone,
    L: Dim,
    C: Covariance<T, L>,
    F: Filter<State = OVector<T, L>, Belief = Gaussian<OVector<T, L>, C>>
        + Predict<LinearProcess<T, L, L>>
        + Update<LinearMeasurement<T, P::Coupling, L>>
        + Clone,
    S: AsRef<[Particle<Conditional<N, F>, T>]> + AsMut<[Particle<Conditional<N, F>, T>]> + Clone,
    R: Rng,
    P: ConditionallyLinearProcess<N, T, L>,
    DefaultAllocator: Allocator<L>
        + Allocator<L, L>
        + Allocator<P::Coupling>
        + Allocator<P::Coupling, L>
        + Allocator<L, P::Coupling>
        + Allocator<P::Coupling, P::Coupling>,
{
    /// bᵢ, δᵢ ~ N(Aⁿ x̂ᵢ, Aⁿ Pᵢ Aⁿᵀ + Qⁿ), xⁿᵢ = bᵢ ⊕ δᵢ; filterᵢ updated with δᵢ, then predicted.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let mut moved = self.particles.clone();
        for particle in moved.as_mut() {
            let state = &mut particle.state;
            let step = model.nonlinear_step(&state.nonlinear, input, &mut self.rng)?;
            let coupling_dim = step.noise.nrows();
            let next = if coupling_dim == 0 {
                step.base
            } else {
                let belief = state.linear.belief();
                let (rows, columns) = step.coupling.shape();
                if columns != belief.mean().nrows() || rows != coupling_dim {
                    return Err(FilterError::DimensionMismatch {
                        expected: coupling_dim,
                        found: rows,
                    });
                }
                // δ ~ N(Aⁿ x̂, Aⁿ P Aⁿᵀ + Qⁿ)
                let projected = &step.coupling * belief.covariance().dense();
                let spread = &projected * step.coupling.transpose() + &step.noise;
                let root = semidefinite_cholesky(&spread, coupling_dim)?;
                let (coupling_rows, _) = step.noise.shape_generic();
                let draw = OVector::<T, P::Coupling>::from_fn_generic(coupling_rows, U1, |_, _| {
                    standard_normal(&mut self.rng)
                });
                let increment = &step.coupling * belief.mean() + root * draw;
                // The increment measures xˡ: δ = Aⁿ xˡ + wⁿ.
                let coupling = LinearMeasurement::new(step.coupling, step.noise)?;
                let _ = state.linear.update(&coupling, &increment)?;
                model.couple(&step.base, &increment)
            };
            let linear = model.linear_step(&state.nonlinear, &next, input)?;
            let (rows, _) = linear.offset.shape_generic();
            let dynamics = LinearProcess::new(
                linear.transition,
                OMatrix::<T, L, L>::identity_generic(rows, rows),
                linear.noise,
            )?;
            state.linear.predict(&dynamics, &linear.offset)?;
            state.nonlinear = next;
        }
        self.particles = moved;
        Ok(())
    }
}

impl<T, N, F, L, C, S, R, H> Update<H> for RaoBlackwellizedParticleFilter<T, N, F, S, R>
where
    T: RealField,
    N: Clone,
    L: Dim,
    C: Covariance<T, L>,
    H: ConditionallyLinearMeasurement<N, T, L>,
    H::Z: Manifold<Scalar = T>,
    F: Filter<State = OVector<T, L>, Belief = Gaussian<OVector<T, L>, C>>
        + Update<LinearMeasurement<T, <H::Z as Manifold>::Dim, L>>
        + Clone,
    <F as Update<LinearMeasurement<T, <H::Z as Manifold>::Dim, L>>>::Report: UpdateReport<Scalar = T>,
    S: AsRef<[Particle<Conditional<N, F>, T>]> + AsMut<[Particle<Conditional<N, F>, T>]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<L>
        + Allocator<L, L>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, L>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
{
    type Report = ParticleReport<T>;

    /// filterᵢ updated with z ⊟ h(xⁿᵢ); log wᵢ += its log p(z); normalize; resample if needed.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<ParticleReport<T>, FilterError> {
        let mut weighted = self.particles.clone();
        for particle in weighted.as_mut() {
            let observation = model.linear_observation(&particle.state.nonlinear)?;
            let measurement_dim = observation.offset.tangent_dim();
            // A `Dyn` measurement of the wrong length would make ⊟ panic, so check first.
            if measurement.tangent_dim() != measurement_dim {
                return Err(FilterError::DimensionMismatch {
                    expected: measurement_dim,
                    found: measurement.tangent_dim(),
                });
            }
            let residual = measurement.boxminus(&observation.offset);
            let sensor = LinearMeasurement::new(observation.matrix, observation.noise)?;
            let report = particle.state.linear.update(&sensor, &residual)?;
            let log_likelihood = report.log_marginal_likelihood();
            if is_nan_or_positive_infinity(&log_likelihood) {
                return Err(FilterError::NonFinite);
            }
            particle.log_weight += log_likelihood;
        }
        // The prior weights are normalized, so the normalizer is Σᵢ wᵢ p(z | xⁿᵢ, z₁:ₖ₋₁).
        let log_likelihood = normalize(weighted.as_mut())?;
        let effective_sample_size = effective_sample_size(weighted.as_ref());
        let count = count_as_scalar::<T>(weighted.as_ref().len())?;
        let resampled = effective_sample_size < self.resample_threshold.clone() * count;
        if resampled {
            weighted = resample(&weighted, self.resampling, &mut self.rng)?;
        }
        self.particles = weighted;
        Ok(ParticleReport {
            log_likelihood,
            effective_sample_size,
            resampled,
        })
    }
}

/// A mean and covariance.
type Moments<T, L> = (OVector<T, L>, OMatrix<T, L, L>);

/// A `Dyn` dimension check.
const fn check_dim(found: usize, expected: usize) -> Result<(), FilterError> {
    if found == expected {
        Ok(())
    } else {
        Err(FilterError::DimensionMismatch { expected, found })
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, U0, U1, U2, Vector1, Vector2};
    use rand_core::Rng;
    use rand_pcg::Pcg64Mcg;

    use super::{
        Conditional, ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep,
        NonlinearStep, RaoBlackwellizedParticleFilter,
    };
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
    use crate::gaussian::Kf;

    use crate::model::{LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, standard_normal};
    use crate::particle::{Particle, ParticleFilter};
    use manifolds::Manifold as _;

    // ---- One fixed mode: the RBPF is the KF ----

    /// Constant velocity in x^l, with an acceleration input; one mode that never changes.
    struct OneMode;

    impl ProcessModel<(usize, Vector2<f64>)> for OneMode {
        type Input = f64;
    }

    impl ConditionallyLinearProcess<usize, f64, U2> for OneMode {
        type Coupling = U0;
        fn nonlinear_step<R: Rng + ?Sized>(
            &self,
            mode: &usize,
            _acceleration: &f64,
            _rng: &mut R,
        ) -> Result<NonlinearStep<usize, f64, U0, U2>, FilterError> {
            Ok(NonlinearStep::uncoupled(*mode))
        }
        fn couple(&self, base: &usize, _increment: &nalgebra::OVector<f64, U0>) -> usize {
            *base
        }
        fn linear_step(
            &self,
            _previous: &usize,
            _next: &usize,
            acceleration: &f64,
        ) -> Result<LinearStep<f64, U2>, FilterError> {
            Ok(LinearStep {
                transition: Matrix2::new(1.0, 1.0, 0.0, 1.0),
                offset: Vector2::new(0.5, 1.0) * *acceleration,
                noise: Matrix2::new(1.0 / 3.0, 0.5, 0.5, 1.0) * 0.1,
            })
        }
    }

    struct ModePosition;

    impl MeasurementModel<(usize, Vector2<f64>)> for ModePosition {
        type Z = Vector1<f64>;
    }

    impl ConditionallyLinearMeasurement<usize, f64, U2> for ModePosition {
        fn linear_observation(&self, _mode: &usize) -> Result<LinearObservation<Vector1<f64>, f64, U2>, FilterError> {
            Ok(LinearObservation {
                offset: Vector1::new(0.0),
                matrix: Matrix1x2::new(1.0, 0.0),
                noise: Matrix1::new(0.5),
            })
        }
    }

    #[test]
    fn one_fixed_mode_is_the_kalman_filter() {
        let (mean, covariance) = (Vector2::new(0.0, 1.0), Matrix2::new(2.0, 0.3, 0.3, 1.0));
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let particles: [_; 8] = core::array::from_fn(|_| Particle {
            state: Conditional {
                nonlinear: 0_usize,
                linear: kalman.clone(),
            },
            log_weight: 0.0,
        });
        let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0)).unwrap();
        let motion = LinearProcess::new(
            Matrix2::new(1.0, 1.0, 0.0, 1.0),
            Matrix2x1::new(0.5, 1.0),
            Matrix2::new(1.0 / 3.0, 0.5, 0.5, 1.0) * 0.1,
        )
        .unwrap();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5)).unwrap();
        for (acceleration, position) in [(0.1, 1.2), (0.0, 2.3), (-0.2, 3.1), (0.3, 4.4)] {
            filter.predict(&OneMode, &acceleration).unwrap();
            kalman.predict(&motion, &Vector1::new(acceleration)).unwrap();
            let report = filter.update(&ModePosition, &Vector1::new(position)).unwrap();
            let expected = kalman.update(&sensor, &Vector1::new(position)).unwrap();
            let (mixture_mean, mixture_covariance) = filter.linear_mixture().unwrap();
            assert!((mixture_mean - kalman.belief().mean()).norm() < 1e-12);
            assert!((mixture_covariance - kalman.belief().covariance().dense()).norm() < 1e-12);
            assert!((report.log_marginal_likelihood() - expected.log_marginal_likelihood()).abs() < 1e-12);
            assert!((report.effective_sample_size() - 8.0).abs() < 1e-9);
            assert!(!report.resampled());
        }
        assert!((filter.probability(|mode| *mode == 0) - 1.0).abs() < 1e-12);
    }

    // ---- Position sampled, velocity marginalized ----

    const POSITION_NOISE: f64 = 0.01;
    const VELOCITY_NOISE: f64 = 0.01;
    const MEASUREMENT_NOISE: f64 = 0.25;

    /// x⁺ = x ⊞ (v + wⁿ), v⁺ = v + wˡ; the position is sampled, the velocity marginalized.
    struct Moving;

    impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Moving {
        type Input = ();
    }

    impl ConditionallyLinearProcess<Vector1<f64>, f64, U1> for Moving {
        type Coupling = U1;
        fn nonlinear_step<R: Rng + ?Sized>(
            &self,
            position: &Vector1<f64>,
            _input: &(),
            _rng: &mut R,
        ) -> Result<NonlinearStep<Vector1<f64>, f64, U1, U1>, FilterError> {
            Ok(NonlinearStep {
                base: *position,
                coupling: Matrix1::new(1.0),
                noise: Matrix1::new(POSITION_NOISE),
            })
        }
        fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
            base.boxplus(increment)
        }
        fn linear_step(
            &self,
            _previous: &Vector1<f64>,
            _next: &Vector1<f64>,
            _input: &(),
        ) -> Result<LinearStep<f64, U1>, FilterError> {
            Ok(LinearStep {
                transition: Matrix1::new(1.0),
                offset: Vector1::new(0.0),
                noise: Matrix1::new(VELOCITY_NOISE),
            })
        }
    }

    /// The position, measured; C = 0.
    struct Position;

    impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Position {
        type Z = Vector1<f64>;
    }

    impl ConditionallyLinearMeasurement<Vector1<f64>, f64, U1> for Position {
        fn linear_observation(
            &self,
            position: &Vector1<f64>,
        ) -> Result<LinearObservation<Vector1<f64>, f64, U1>, FilterError> {
            Ok(LinearObservation {
                offset: *position,
                matrix: Matrix1::new(0.0),
                noise: Matrix1::new(MEASUREMENT_NOISE),
            })
        }
    }

    /// A fixed trajectory's measurements.
    fn measurements() -> std::vec::Vec<f64> {
        let mut rng = Pcg64Mcg::new(42);
        let (mut position, mut velocity) = (0.0, 1.0);
        (0..15)
            .map(|_| {
                position += velocity + POSITION_NOISE.sqrt() * standard_normal::<f64, _>(&mut rng);
                velocity += VELOCITY_NOISE.sqrt() * standard_normal::<f64, _>(&mut rng);
                position + MEASUREMENT_NOISE.sqrt() * standard_normal::<f64, _>(&mut rng)
            })
            .collect()
    }

    /// Sample variance of each component over runs.
    fn spread(estimates: &[Vector2<f64>]) -> Vector2<f64> {
        let count = f64::from(u32::try_from(estimates.len()).unwrap());
        let mean = estimates.iter().sum::<Vector2<f64>>() / count;
        estimates
            .iter()
            .map(|estimate| (estimate - mean).component_mul(&(estimate - mean)))
            .sum::<Vector2<f64>>()
            / (count - 1.0)
    }

    /// At equal N, over seeded runs, the RBPF's estimate varies less than the bootstrap PF's over
    /// the full state, and both agree with the KF.
    #[test]
    fn rao_blackwellization_reduces_variance() {
        const PARTICLES: usize = 100;
        let measurements = measurements();
        let (mean, covariance) = (Vector2::new(0.0, 1.0), Matrix2::new(0.5, 0.0, 0.0, 0.5));
        // The KF on the full linear model, for reference.
        let motion = LinearProcess::new(
            Matrix2::new(1.0, 1.0, 0.0, 1.0),
            Matrix2x1::zeros(),
            Matrix2::new(POSITION_NOISE, 0.0, 0.0, VELOCITY_NOISE),
        )
        .unwrap();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(MEASUREMENT_NOISE)).unwrap();
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        for &position in &measurements {
            kalman.predict(&motion, &Vector1::new(0.0)).unwrap();
            kalman.update(&sensor, &Vector1::new(position)).unwrap();
        }
        let (mut marginalized, mut bootstrap) = (std::vec::Vec::new(), std::vec::Vec::new());
        for seed in 0..40_u128 {
            let mut rng = Pcg64Mcg::new(seed.wrapping_add(1000));
            let root = covariance.cholesky().unwrap().l();
            let draws: std::vec::Vec<Vector2<f64>> = (0..PARTICLES)
                .map(|_| mean + root * Vector2::from_fn(|_, _| standard_normal::<f64, _>(&mut rng)))
                .collect();
            // RBPF: sampled positions, each with an exact N(1, 0.5) over the velocity.
            let particles: std::vec::Vec<_> = draws
                .iter()
                .map(|draw| Particle {
                    state: Conditional {
                        nonlinear: Vector1::new(draw.x),
                        linear: Kf::new(Vector1::new(mean.y), Dense::new(Matrix1::new(covariance.m22)).unwrap())
                            .unwrap(),
                    },
                    log_weight: 0.0,
                })
                .collect();
            let mut rbpf = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(seed)).unwrap();
            let particles: std::vec::Vec<_> = draws.iter().map(|draw| Particle::new(*draw)).collect();
            let mut pf = ParticleFilter::new(particles, Pcg64Mcg::new(seed)).unwrap();
            for &position in &measurements {
                rbpf.predict(&Moving, &()).unwrap();
                rbpf.update(&Position, &Vector1::new(position)).unwrap();
                pf.predict(&motion, &Vector1::new(0.0)).unwrap();
                pf.update(&sensor, &Vector1::new(position)).unwrap();
            }
            let (position, velocity) = rbpf.estimate().unwrap();
            marginalized.push(Vector2::new(position.x, velocity.x));
            bootstrap.push(pf.estimate().unwrap());
        }
        let (marginalized_spread, bootstrap_spread) = (spread(&marginalized), spread(&bootstrap));
        std::println!("variance over runs: RBPF {marginalized_spread:?}, bootstrap PF {bootstrap_spread:?}");
        assert!(marginalized_spread.x < bootstrap_spread.x && marginalized_spread.y < bootstrap_spread.y);
        let average = marginalized.iter().sum::<Vector2<f64>>() / 40.0;
        assert!(
            (average - kalman.belief().mean()).norm() < 0.1,
            "{average} vs {}",
            kalman.belief().mean()
        );
    }

    // ---- Failures ----

    /// A measurement whose noise is NaN for mode 1.
    struct Broken;

    impl MeasurementModel<(usize, Vector2<f64>)> for Broken {
        type Z = Vector1<f64>;
    }

    impl ConditionallyLinearMeasurement<usize, f64, U2> for Broken {
        fn linear_observation(&self, mode: &usize) -> Result<LinearObservation<Vector1<f64>, f64, U2>, FilterError> {
            Ok(LinearObservation {
                offset: Vector1::new(0.0),
                matrix: Matrix1x2::new(1.0, 0.0),
                noise: Matrix1::new(if *mode == 1 { f64::NAN } else { 0.5 }),
            })
        }
    }

    /// A process that fails for mode 1.
    struct Failing;

    impl ProcessModel<(usize, Vector2<f64>)> for Failing {
        type Input = f64;
    }

    impl ConditionallyLinearProcess<usize, f64, U2> for Failing {
        type Coupling = U0;
        fn nonlinear_step<R: Rng + ?Sized>(
            &self,
            mode: &usize,
            _input: &f64,
            _rng: &mut R,
        ) -> Result<NonlinearStep<usize, f64, U0, U2>, FilterError> {
            if *mode == 1 {
                Err(FilterError::Degenerate)
            } else {
                Ok(NonlinearStep::uncoupled(*mode))
            }
        }
        fn couple(&self, base: &usize, _increment: &nalgebra::OVector<f64, U0>) -> usize {
            *base
        }
        fn linear_step(&self, previous: &usize, next: &usize, input: &f64) -> Result<LinearStep<f64, U2>, FilterError> {
            OneMode.linear_step(previous, next, input)
        }
    }

    type ModeParticle = Particle<Conditional<usize, Kf<Vector2<f64>>>, f64>;

    #[test]
    fn failures_leave_the_particles_unchanged() {
        let kalman = Kf::new(Vector2::new(0.0, 1.0), Dense::new(Matrix2::identity()).unwrap()).unwrap();
        let particles = [0_usize, 1].map(|mode| Particle {
            state: Conditional {
                nonlinear: mode,
                linear: kalman.clone(),
            },
            log_weight: 0.0,
        });
        let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0)).unwrap();
        let before = filter.particles().to_vec();
        assert_eq!(
            filter.update(&Broken, &Vector1::new(1.0)).err(),
            Some(FilterError::NonFinite)
        );
        assert_eq!(filter.particles(), before.as_slice());
        assert_eq!(filter.predict(&Failing, &0.0), Err(FilterError::Degenerate));
        assert_eq!(filter.particles(), before.as_slice());
        let empty: [ModeParticle; 0] = [];
        assert_eq!(
            RaoBlackwellizedParticleFilter::new(empty, Pcg64Mcg::new(0)).err(),
            Some(FilterError::Degenerate)
        );
        assert_eq!(filter.belief().len(), 2);
    }
}
