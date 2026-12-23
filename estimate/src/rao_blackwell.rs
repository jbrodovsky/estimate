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
//!   $A^l$, $f^l$, $Q^l$. The increment's covariance may be singular: a component with neither
//!   coupling nor noise is zero, and one without noise tells $A^n x^l$ exactly.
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
use nalgebra::{Cholesky, DefaultAllocator, DimName, OMatrix, OVector, RealField};
use rand_core::Rng;

use crate::FilterError;
use crate::covariance::Covariance;
use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use crate::gaussian::Gaussian;
use crate::manifold::{Manifold, MeanOptions, weighted_mean};
use crate::model::{
    GaussianMeasurement, LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, semidefinite_cholesky,
    standard_normal,
};
use crate::particle::{
    Particle, ParticleReport, Resampling, count_as_scalar, effective_sample_size, highest_weight,
    is_nan_or_positive_infinity, normalize, resample, resampling_is_due,
};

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
pub struct NonlinearStep<N, T: RealField, C: DimName, L: DimName>
where
    DefaultAllocator: Allocator<C, L> + Allocator<C, C>,
{
    /// $b$: the next nonlinear state, before the coupled increment.
    pub base: N,
    /// $A^n$, $n_c \times n_l$.
    pub coupling: OMatrix<T, C, L>,
    /// $Q^n$, $n_c \times n_c$, symmetric positive semi-definite.
    ///
    /// An indefinite $Q^n$ is a [`FilterError::NotPositiveDefinite`] from the filter's predict, and
    /// a singular one, zero included, is fine.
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
            coupling: OMatrix::<T, nalgebra::U0, L>::zeros(),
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
pub struct LinearStep<T: RealField, L: DimName>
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
pub struct LinearObservation<Z: Manifold, T: RealField, L: DimName>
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
/// use estimate::manifold::Manifold;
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
pub trait ConditionallyLinearProcess<N, T: RealField, L: DimName>: ProcessModel<(N, OVector<T, L>)>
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
    type Coupling: DimName;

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
    /// # use estimate::manifold::Manifold;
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
    /// # use estimate::manifold::Manifold;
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
    /// # use estimate::manifold::Manifold;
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
pub trait ConditionallyLinearMeasurement<N, T: RealField, L: DimName>: MeasurementModel<(N, OVector<T, L>)>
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
/// A particle so far from the measurement that the squared distance overflows has likelihood zero: it
/// loses its weight, keeps its predicted filter over $x^l$, and does not fail the update. The update
/// is [`FilterError::Degenerate`] if every particle is that far away.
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
    /// `0` or less never resamples; `1` or more resamples after every update, even when the weights
    /// are equal. NaN is not a threshold: every update then fails with
    /// [`FilterError::InvalidArgument`].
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
    /// The sums are over the particles with $w^i > 0$, so one that was ruled out has no influence,
    /// however far away it is.
    ///
    /// # Returns
    ///
    /// $(\hat x^l, P^l)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no particles, and [`FilterError::NonFinite`] if the
    /// mean or the covariance overflows.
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
        L: DimName,
        C: Covariance<T, L>,
        F: Filter<Belief = Gaussian<OVector<T, L>, C>>,
        DefaultAllocator: Allocator<L> + Allocator<L, L>,
    {
        let mean = self.linear_mean()?;
        let mut covariance = OMatrix::<T, L, L>::zeros();
        for (state, weight) in self.weighted_states() {
            let belief = state.linear.belief();
            let deviation = belief.mean() - &mean;
            let component = belief.covariance().dense();
            covariance += component * weight.clone();
            covariance.ger(weight, &deviation, &deviation, T::one());
        }
        if covariance.iter().all(T::is_finite) {
            Ok((mean, covariance))
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The mixture mean of $x^l$, $\hat x^l = \sum_i w^i \hat x^{l,i}$.
    fn linear_mean<L, C>(&self) -> Result<OVector<T, L>, FilterError>
    where
        L: DimName,
        F: Filter<Belief = Gaussian<OVector<T, L>, C>>,
        DefaultAllocator: Allocator<L>,
    {
        if self.particles.as_ref().is_empty() {
            return Err(FilterError::Degenerate);
        }
        let mut mean = OVector::<T, L>::zeros();
        for (state, weight) in self.weighted_states() {
            mean += state.linear.belief().mean() * weight;
        }
        if mean.iter().all(T::is_finite) {
            Ok(mean)
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The particles' states and weights $w^i$, without the particles whose weight is zero.
    ///
    /// A zero weight does not remove a term that overflows from a sum: $0 \cdot \infty$ is a NaN.
    fn weighted_states(&self) -> impl Iterator<Item = (&Conditional<N, F>, T)> + Clone {
        self.particles
            .as_ref()
            .iter()
            .map(|particle| (&particle.state, particle.log_weight.clone().exp()))
            .filter(|(_, weight)| *weight > T::zero())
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
    L: DimName,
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
        let points = self.weighted_states().map(|(state, weight)| (&state.nonlinear, weight));
        let nonlinear = weighted_mean(start, &points, &MeanOptions::default())?;
        Ok((nonlinear, self.linear_mean()?))
    }
}

impl<T, N, F, L, C, S, R, P> Predict<P> for RaoBlackwellizedParticleFilter<T, N, F, S, R>
where
    T: RealField,
    N: Clone,
    L: DimName,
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
            let next = if P::Coupling::DIM == 0 {
                step.base
            } else {
                let increment = draw_increment(&mut state.linear, &step.coupling, &step.noise, &mut self.rng)?;
                model.couple(&step.base, &increment)
            };
            let linear = model.linear_step(&state.nonlinear, &next, input)?;
            let dynamics = LinearProcess::new(linear.transition, OMatrix::<T, L, L>::identity(), linear.noise)?;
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
    L: DimName,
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
            let residual = measurement.boxminus(&observation.offset);
            let sensor = LinearMeasurement::new(observation.matrix, observation.noise)?;
            let log_likelihood = match particle.state.linear.update(&sensor, &residual) {
                Ok(report) => report.log_marginal_likelihood(),
                // Likelihood zero: the filter keeps its prediction, and the particle loses its weight.
                Err(FilterError::NonFinite)
                    if is_impossibly_distant(particle.state.linear.belief(), &sensor, &residual) =>
                {
                    nalgebra::convert(f64::NEG_INFINITY)
                }
                Err(error) => return Err(error),
            };
            if is_nan_or_positive_infinity(&log_likelihood) {
                return Err(FilterError::NonFinite);
            }
            particle.log_weight += log_likelihood;
        }
        // The prior weights are normalized, so the normalizer is Σᵢ wᵢ p(z | xⁿᵢ, z₁:ₖ₋₁).
        let log_likelihood = normalize(weighted.as_mut())?;
        let effective_sample_size = effective_sample_size(weighted.as_ref());
        let count = count_as_scalar::<T>(weighted.as_ref().len())?;
        let resampled = resampling_is_due(&effective_sample_size, &self.resample_threshold, &count)?;
        if resampled {
            weighted = resample(&weighted, self.resampling, &mut self.rng)?;
        }
        self.particles = weighted;
        Ok(ParticleReport {
            log_likelihood,
            effective_fraction: effective_sample_size.clone() / count,
            effective_sample_size,
            resampled,
        })
    }
}

/// Draws the coupled increment $\delta$ and conditions the particle's filter over $x^l$ on it.
///
/// ```math
/// \delta \sim \mathcal{N}(A^n \hat x^l, S), \qquad S = A^n P^l A^{n\top} + Q^n = L L^\top
/// ```
///
/// $S$ is singular when a component of $\delta$ follows from the ones before it: it is their copy, or
/// it has neither coupling nor noise. Such a component has $L_{jj} = 0$ and says nothing about
/// $x^l$ that the others do not. So with $D$ diagonal, one for each of the others and zero for it,
/// conditioning on $\delta$ is conditioning on $D \delta$, and the filter is updated with
///
/// ```math
/// D \delta = D A^n x^l + v, \qquad v \sim \mathcal{N}(0,\; D Q^n D + (I - D)).
/// ```
///
/// The components left out become zeros measured with unit noise and no coupling, which have no gain,
/// and the innovation covariance $D S D + (I - D)$ is positive definite. The posterior is that of the
/// pseudo-inverse of $S$. For a regular $S$, $D = I$.
///
/// # Errors
///
/// [`FilterError::NotPositiveDefinite`] if $Q^n$ is indefinite, [`FilterError::NonFinite`] for a NaN
/// or infinite value, and any error of the filter's update.
fn draw_increment<T, K, L, C, F, R>(
    linear: &mut F,
    coupling: &OMatrix<T, K, L>,
    noise: &OMatrix<T, K, K>,
    rng: &mut R,
) -> Result<OVector<T, K>, FilterError>
where
    T: RealField,
    K: DimName,
    L: DimName,
    C: Covariance<T, L>,
    F: Filter<State = OVector<T, L>, Belief = Gaussian<OVector<T, L>, C>> + Update<LinearMeasurement<T, K, L>>,
    R: Rng + ?Sized,
    DefaultAllocator:
        Allocator<K> + Allocator<L> + Allocator<K, K> + Allocator<K, L> + Allocator<L, K> + Allocator<L, L>,
{
    // S can be positive definite with an indefinite Qⁿ, which would leave Pˡ indefinite.
    semidefinite_cholesky(noise)?;
    let belief = linear.belief();
    let root = spread_root(&belief.covariance().dense(), coupling, noise)?;
    let draw = OVector::<T, K>::from_fn(|_, _| standard_normal(rng));
    let increment = coupling * belief.mean() + &root * draw;
    if !increment.iter().all(T::is_finite) {
        return Err(FilterError::NonFinite);
    }
    // D
    let informative = OMatrix::<T, K, K>::from_diagonal(
        &root
            .diagonal()
            .map(|pivot| if pivot > T::zero() { T::one() } else { T::zero() }),
    );
    let left_out = OMatrix::<T, K, K>::identity() - &informative;
    let measurement = LinearMeasurement::new(&informative * coupling, &informative * noise * &informative + left_out)?;
    let _ = linear.update(&measurement, &(informative * &increment))?;
    Ok(increment)
}

/// The lower-triangular root $L$ of the increment's covariance $S = A^n P^l A^{n\top} + Q^n$, with a
/// zero column for each component that follows from the ones before it.
///
/// Component $i$ adds $t_i^\top \delta$, what is left of $\delta_i$ after its best prediction from the
/// ones before it. Its variance is the pivot $L_{ii}^2 = t_i^\top S t_i$, and it is null if it is within
/// the rounding error of that sum:
///
/// ```math
/// \begin{aligned}
/// \tilde S_{ij} &= S_{ij} / (m_i m_j), &
///   m_i^2 &= \left( |A^n| \, |P^l| \, |A^n|^\top + |Q^n| \right)_{ii} \\
/// t_i &= e_i - \tilde L^{-\top} \tilde L^{-1} \tilde S e_i, &
///   t_i^\top \tilde S \, t_i &\le c \, \varepsilon \, \lVert t_i \rVert_1^2 \;\Rightarrow\; \tilde L_{ii} = 0
/// \end{aligned}
/// ```
///
/// where $\tilde L$ is the root of the components before $i$, and $L_{ij} = m_i \tilde L_{ij}$. Dividing by
/// $m$ makes the test the same in any units. It is not $\sqrt{S_{ii}}$, because the terms of $S$ can
/// cancel: once earlier increments without noise have made $A^n x^l$ known, all that is left of $S$ is
/// rounding error. $S$ is semi-definite because $P^l$ and $Q^n$ are, so a negative pivot is rounding
/// error too. More such increments shrink $P^l$ until it underflows, so a component whose $m_i^2$ is
/// too small for the full precision of `T` counts as zero.
fn spread_root<T, K, L>(
    covariance: &OMatrix<T, L, L>,
    coupling: &OMatrix<T, K, L>,
    noise: &OMatrix<T, K, K>,
) -> Result<OMatrix<T, K, K>, FilterError>
where
    T: RealField,
    K: DimName,
    L: DimName,
    DefaultAllocator: Allocator<K> + Allocator<K, K> + Allocator<K, L> + Allocator<L, K> + Allocator<L, L>,
{
    let spread = coupling * covariance * coupling.transpose() + noise;
    let magnitude = coupling.abs() * covariance.abs() * coupling.abs().transpose() + noise.abs();
    // 1 / (ε max T): about the smallest number with full precision, over ε.
    let negligible = T::max_value().map_or_else(T::zero, |largest| (T::default_epsilon() * largest).recip());
    // m, with zero for a component that is negligible.
    let scale = magnitude
        .diagonal()
        .map(|terms| if terms > negligible { terms.sqrt() } else { T::zero() });
    let to_scaled = OMatrix::<T, K, K>::from_diagonal(
        &scale.map(|entry| if entry > T::zero() { entry.recip() } else { T::zero() }),
    );
    let scaled = &to_scaled * spread * &to_scaled;
    if !scaled.iter().all(T::is_finite) {
        return Err(FilterError::NonFinite);
    }
    // c ε, with c = 4 (n_c + n_l): a few ulps for each term of the sum.
    let terms = count_as_scalar::<T>(K::DIM.saturating_add(L::DIM))?;
    let tolerance = T::default_epsilon() * nalgebra::convert::<f64, T>(4.0) * terms;

    let mut root = OMatrix::<T, K, K>::zeros();
    let mut inverse_root = OMatrix::<T, K, K>::zeros();
    for (component, covariances) in scaled.column_iter().enumerate() {
        let unit = OVector::<T, K>::from_fn(|row, _| if row == component { T::one() } else { T::zero() });
        // L̃⁻¹ S̃ eᵢ: row i of the root, left of the diagonal.
        let predicted = &inverse_root * covariances;
        root.ger(T::one(), &unit, &predicted, T::one());
        // tᵢ = eᵢ − L̃⁻ᵀ (L̃⁻¹ S̃ eᵢ)
        let remainder = &unit - inverse_root.tr_mul(&predicted);
        let pivot = remainder.dot(&(&scaled * &remainder));
        let size = remainder.iter().fold(T::zero(), |sum, entry| sum + entry.clone().abs());
        if pivot > tolerance.clone() * size.clone() * size {
            let deviation = pivot.sqrt();
            root.ger(deviation.clone(), &unit, &unit, T::one());
            inverse_root.ger(deviation.recip(), &unit, &remainder, T::one());
        }
    }
    Ok(OMatrix::<T, K, K>::from_diagonal(&scale) * root)
}

/// Whether a finite measurement is so far from a particle's prediction that its likelihood is zero.
///
/// The innovation $y$ of the residual $r = z \boxminus h(x^n)$ and its covariance $S$ are finite, but the
/// squared distance is past the largest `T`, so that $\exp(-\tfrac{1}{2} y^\top S^{-1} y) = 0$:
///
/// ```math
/// y = r - C \hat x^l, \qquad S = C P^l C^\top + R = L L^\top, \qquad
/// y^\top S^{-1} y = \lVert L^{-1} y \rVert^2
/// ```
///
/// The solve can overflow in one row and compute $\infty - \infty$ in the next, so a NaN distance is an
/// overflow too. A NaN or infinite input is not: it makes $y$ or $S$ non-finite.
fn is_impossibly_distant<T, M, L, C>(
    belief: &Gaussian<OVector<T, L>, C>,
    sensor: &LinearMeasurement<T, M, L>,
    residual: &OVector<T, M>,
) -> bool
where
    T: RealField,
    M: DimName,
    L: DimName,
    C: Covariance<T, L>,
    DefaultAllocator: Allocator<L> + Allocator<M> + Allocator<L, L> + Allocator<M, L> + Allocator<M, M>,
{
    let matrix = sensor.observation_matrix();
    let innovation = residual - matrix * belief.mean();
    // S = Σₖ (C P)ₖ Cₖᵀ + R, over the columns k.
    let mut innovation_covariance = sensor.measurement_noise(belief.mean());
    let projected = matrix * belief.covariance().dense();
    for (projected_column, column) in projected.column_iter().zip(matrix.column_iter()) {
        innovation_covariance.ger(T::one(), &projected_column, &column, T::one());
    }
    if !innovation.iter().chain(innovation_covariance.iter()).all(T::is_finite) {
        return false;
    }
    let Some(cholesky) = Cholesky::new(innovation_covariance) else {
        return false;
    };
    let mut whitened = innovation;
    cholesky.l_dirty().solve_lower_triangular_mut(&mut whitened) && !whitened.norm_squared().is_finite()
}

/// A mean and covariance.
type Moments<T, L> = (OVector<T, L>, OMatrix<T, L, L>);

#[cfg(test)]
mod tests {
    use nalgebra::{
        Const, Matrix1, Matrix1x2, Matrix2, Matrix2x1, Matrix3, Matrix3x2, RealField, SMatrix, SVector, U0, U1, U2,
        Vector1, Vector2, Vector3,
    };
    use proptest::prelude::*;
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
    use crate::manifold::Manifold;
    use crate::model::{LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, standard_normal};
    use crate::particle::{Particle, ParticleFilter};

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

    // ---- Singular and indefinite coupled increments ----

    /// x⁺ = x + δ, δ = Aⁿ xˡ + wⁿ, with a constant xˡ. From x = 0 the new x is the increment δ.
    struct Driven<T: RealField, const K: usize, const L: usize> {
        coupling: SMatrix<T, K, L>,
        noise: SMatrix<T, K, K>,
    }

    impl<T: RealField, const K: usize, const L: usize> ProcessModel<(SVector<T, K>, SVector<T, L>)> for Driven<T, K, L> {
        type Input = ();
    }

    impl<T: RealField, const K: usize, const L: usize> ConditionallyLinearProcess<SVector<T, K>, T, Const<L>>
        for Driven<T, K, L>
    {
        type Coupling = Const<K>;
        fn nonlinear_step<R: Rng + ?Sized>(
            &self,
            state: &SVector<T, K>,
            _input: &(),
            _rng: &mut R,
        ) -> Result<NonlinearStep<SVector<T, K>, T, Const<K>, Const<L>>, FilterError> {
            Ok(NonlinearStep {
                base: state.clone(),
                coupling: self.coupling.clone(),
                noise: self.noise.clone(),
            })
        }
        fn couple(&self, base: &SVector<T, K>, increment: &SVector<T, K>) -> SVector<T, K> {
            base + increment
        }
        fn linear_step(
            &self,
            _previous: &SVector<T, K>,
            _next: &SVector<T, K>,
            _input: &(),
        ) -> Result<LinearStep<T, Const<L>>, FilterError> {
            Ok(LinearStep {
                transition: SMatrix::identity(),
                offset: SVector::zeros(),
                noise: SMatrix::zeros(),
            })
        }
    }

    type Driver<const L: usize> = Kf<SVector<f64, L>>;

    /// The increment that one particle with this filter draws, and its filter after the predict.
    fn drive<const K: usize, const L: usize>(
        process: &Driven<f64, K, L>,
        linear: &Driver<L>,
        seed: u128,
    ) -> Result<(SVector<f64, K>, Driver<L>), FilterError> {
        let particle = Particle {
            state: Conditional {
                nonlinear: SVector::<f64, K>::zeros(),
                linear: linear.clone(),
            },
            log_weight: 0.0,
        };
        let mut filter = RaoBlackwellizedParticleFilter::new([particle], Pcg64Mcg::new(seed)).unwrap();
        filter.predict(process, &())?;
        let state = &filter.particles()[0].state;
        Ok((state.nonlinear, state.linear.clone()))
    }

    fn two_drivers() -> Driver<2> {
        Kf::new(
            Vector2::new(1.0, -2.0),
            Dense::new(Matrix2::new(2.0, 0.3, 0.3, 1.0)).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn zero_coupling_without_noise_is_a_zero_increment() {
        let linear = Kf::new(Vector1::new(3.0), Dense::new(Matrix1::new(2.0)).unwrap()).unwrap();
        let still = Driven {
            coupling: Matrix1::new(0.0),
            noise: Matrix1::new(0.0),
        };
        assert_eq!(drive(&still, &linear, 0), Ok((Vector1::new(0.0), linear)));
        let still = Driven {
            coupling: Matrix2::zeros(),
            noise: Matrix2::zeros(),
        };
        assert_eq!(drive(&still, &two_drivers(), 0), Ok((Vector2::zeros(), two_drivers())));
    }

    /// Where one component of the increment follows from the other, the filter is conditioned on
    /// the informative one alone, as a KF is by that one row.
    #[test]
    fn singular_spread_conditions_on_the_informative_component() {
        // (Aⁿ, Qⁿ, the informative component i, and the other as a multiple of it).
        let cases = [
            // One coupled mode and one uncoupled, in both orders.
            (
                Matrix2::new(1.0, 0.5, 0.0, 0.0),
                Matrix2::new(0.25, 0.0, 0.0, 0.0),
                0,
                0.0,
            ),
            (
                Matrix2::new(0.0, 0.0, 1.0, 0.5),
                Matrix2::new(0.0, 0.0, 0.0, 0.25),
                1,
                0.0,
            ),
            // The same without noise: Aⁿ xˡ is known exactly afterwards.
            (Matrix2::new(1.0, 0.5, 0.0, 0.0), Matrix2::zeros(), 0, 0.0),
            // δ₂ = 2 δ₁, noise included, and without noise.
            (
                Matrix2::new(1.0, 0.5, 2.0, 1.0),
                Matrix2::new(1.0, 2.0, 2.0, 4.0) * 0.25,
                0,
                2.0,
            ),
            (Matrix2::new(1.0, 0.5, 2.0, 1.0), Matrix2::zeros(), 0, 2.0),
        ];
        for (coupling, noise, informative, multiple) in cases {
            for seed in 0..20 {
                let (increment, linear) = drive(&Driven { coupling, noise }, &two_drivers(), seed).unwrap();
                let observed = increment[informative];
                assert!((increment[1 - informative] - multiple * observed).abs() < 1e-12);
                assert!((observed - (coupling * two_drivers().belief().mean())[informative]).abs() > 1e-6);
                let row = Matrix1x2::from(coupling.row(informative));
                let sensor = LinearMeasurement::new(row, Matrix1::new(noise[(informative, informative)])).unwrap();
                let mut expected = two_drivers();
                expected.update(&sensor, &Vector1::new(observed)).unwrap();
                let (belief, expected) = (linear.belief(), expected.belief());
                assert!((belief.mean() - expected.mean()).norm() < 1e-12);
                assert!((belief.covariance().dense() - expected.covariance().dense()).norm() < 1e-12);
            }
        }
    }

    /// By hand: δ = (xˡ₁, 0) exactly, so xˡ₁ becomes the increment with no variance, and
    /// xˡ₂ | xˡ₁ ~ N(−2 + 0.3/2 (δ₁ − 1), 1 − 0.3²/2).
    #[test]
    fn exact_increment_leaves_the_conditional_of_the_rest() {
        let process = Driven {
            coupling: Matrix2::new(1.0, 0.0, 0.0, 0.0),
            noise: Matrix2::zeros(),
        };
        let (increment, linear) = drive(&process, &two_drivers(), 7).unwrap();
        let mean = Vector2::new(increment.x, -2.0 + 0.15 * (increment.x - 1.0));
        assert!((linear.belief().mean() - mean).norm() < 1e-12);
        let covariance = linear.belief().covariance().dense();
        assert!((covariance - Matrix2::new(0.0, 0.0, 0.0, 0.955)).norm() < 1e-12);
    }

    #[test]
    fn regular_spread_is_the_kalman_update_by_the_whole_increment() {
        let (coupling, noise) = (Matrix2::new(1.0, 0.5, -0.2, 0.8), Matrix2::new(0.3, 0.1, 0.1, 0.2));
        let (increment, linear) = drive(&Driven { coupling, noise }, &two_drivers(), 3).unwrap();
        let mut expected = two_drivers();
        expected
            .update(&LinearMeasurement::new(coupling, noise).unwrap(), &increment)
            .unwrap();
        assert_eq!(linear, expected);
    }

    /// Conditioning on a drawn increment and averaging over the draws gives the prior back.
    #[test]
    fn averaging_over_the_increment_recovers_the_prior() {
        let process = Driven {
            coupling: Matrix2::new(1.0, 0.5, 2.0, 1.0),
            noise: Matrix2::zeros(),
        };
        let particles: std::vec::Vec<_> = (0..20_000)
            .map(|_| Particle {
                state: Conditional {
                    nonlinear: Vector2::zeros(),
                    linear: two_drivers(),
                },
                log_weight: 0.0,
            })
            .collect();
        let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(11)).unwrap();
        filter.predict(&process, &()).unwrap();
        let (mean, covariance) = filter.linear_mixture().unwrap();
        let prior = two_drivers();
        assert!((mean - prior.belief().mean()).norm() < 0.03, "{mean}");
        assert!(
            (covariance - prior.belief().covariance().dense()).norm() < 0.05,
            "{covariance}"
        );
    }

    /// Two constants driving a noise-free increment are known after two steps in different
    /// directions. All later spreads are zero but for rounding, of either sign.
    #[test]
    fn noise_free_increments_can_repeat() {
        for seed in 0..50 {
            let mut rng = Pcg64Mcg::new(seed);
            let mut linear = two_drivers();
            let mut linear_single = Kf::new(
                Vector2::new(1.0_f32, -2.0),
                Dense::new(Matrix2::new(2.0_f32, 0.3, 0.3, 1.0)).unwrap(),
            )
            .unwrap();
            for step in 0..20 {
                let coupling = Matrix1x2::from_fn(|_, _| standard_normal::<f64, _>(&mut rng));
                let process = Driven {
                    coupling,
                    noise: Matrix1::new(0.0),
                };
                let known = (coupling * linear.belief().mean()).x;
                let (increment, next) = drive(&process, &linear, seed).unwrap();
                assert!(
                    step < 2 || (increment.x - known).abs() < 1e-5,
                    "{step}: {} {known}",
                    increment.x
                );
                linear = next;

                let particle = Particle {
                    state: Conditional {
                        nonlinear: Vector1::new(0.0_f32),
                        linear: linear_single.clone(),
                    },
                    log_weight: 0.0_f32,
                };
                let mut filter = RaoBlackwellizedParticleFilter::new([particle], Pcg64Mcg::new(seed)).unwrap();
                let process = Driven {
                    coupling: coupling.cast::<f32>(),
                    noise: Matrix1::new(0.0_f32),
                };
                filter.predict(&process, &()).unwrap();
                linear_single = filter.particles()[0].state.linear.clone();
            }
        }
    }

    /// Every noise-free increment shrinks what is left of a known xˡ further, until it underflows.
    #[test]
    fn known_drivers_stay_known() {
        let process = Driven {
            coupling: Matrix2::new(1.0, 0.5, -0.3, 0.8),
            noise: Matrix2::zeros(),
        };
        let mut linear = two_drivers();
        for step in 0..200 {
            let (increment, next) = drive(&process, &linear, step).unwrap();
            let known = process.coupling * linear.belief().mean();
            assert!(step == 0 || (increment - known).norm() < 1e-12, "{step}: {increment}");
            linear = next;
        }
    }

    /// Three increments of two drivers have a singular spread, and nearly dependent rows amplify the
    /// rounding error in its null pivot. Neither that nor repeating it may fail a predict.
    #[test]
    fn more_increments_than_drivers_never_fail() {
        for seed in 0..2000 {
            let mut rng = Pcg64Mcg::new(seed);
            let mut linear = two_drivers();
            for _ in 0..4 {
                let coupling = Matrix3x2::from_fn(|_, _| standard_normal::<f64, _>(&mut rng));
                let mut noise_root = Vector3::from_fn(|_, _| standard_normal::<f64, _>(&mut rng));
                if seed % 2 == 0 {
                    noise_root.fill(0.0);
                }
                let noise = noise_root * noise_root.transpose();
                let (increment, next) = drive(&Driven { coupling, noise }, &linear, seed).unwrap();
                if seed % 2 == 0 {
                    // Without noise, the posterior mean explains the whole increment.
                    let explained = coupling * next.belief().mean();
                    assert!((increment - explained).norm() < 1e-5, "{seed}: {increment}");
                }
                linear = next;
            }
        }
    }

    /// Components in very different units, in single precision: both are random and informative.
    #[test]
    fn the_increment_does_not_depend_on_its_units() {
        let linear = Kf::new(
            Vector2::new(0.0_f32, 0.0),
            Dense::new(Matrix2::new(1.0_f32, 0.0, 0.0, 1.0)).unwrap(),
        )
        .unwrap();
        let particle = Particle {
            state: Conditional {
                nonlinear: Vector2::<f32>::zeros(),
                linear,
            },
            log_weight: 0.0_f32,
        };
        let units = Matrix2::new(1e3_f32, 0.0, 0.0, 1e-4);
        let process = Driven {
            coupling: units,
            noise: units * units,
        };
        let mut filter = RaoBlackwellizedParticleFilter::new([particle], Pcg64Mcg::new(2)).unwrap();
        filter.predict(&process, &()).unwrap();
        let state = &filter.particles()[0].state;
        assert!(state.nonlinear.x != 0.0 && state.nonlinear.y != 0.0);
        // S = 2 U², so the posterior mean is U⁻¹ δ / 2 and the posterior covariance I / 2.
        let mean = Vector2::new(state.nonlinear.x / 1e3, state.nonlinear.y / 1e-4) / 2.0;
        assert!((state.linear.belief().mean() - mean).norm() < 1e-6);
        assert!((state.linear.belief().covariance().dense() - Matrix2::identity() / 2.0).norm() < 1e-6);
    }

    proptest! {
        /// The filter is conditioned as by the pseudo-inverse of the spread, whatever its rank:
        /// x̂ + P Aᵀ S⁺ (δ − A x̂) and P − P Aᵀ S⁺ A P. Integer entries keep the zero eigenvalues
        /// of S apart from the others.
        #[test]
        fn conditioning_matches_the_pseudo_inverse(
            coupling in prop::array::uniform6(-2..=2_i32),
            noise_root in prop::array::uniform6(-1..=1_i32),
            covariance_root in prop::array::uniform4(-2..=2_i32),
            seed in 0..1000_u128,
        ) {
            let coupling = Matrix3x2::from_row_slice(&coupling.map(f64::from));
            let noise_root = Matrix3x2::from_row_slice(&noise_root.map(f64::from));
            let noise: Matrix3<f64> = noise_root * noise_root.transpose();
            let covariance_root = Matrix2::from_row_slice(&covariance_root.map(f64::from));
            let covariance = covariance_root * covariance_root.transpose() + Matrix2::identity();
            let mean = Vector2::new(1.0, -2.0);
            let prior = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
            let (increment, linear) = drive(&Driven { coupling, noise }, &prior, seed).unwrap();

            let spread = coupling * covariance * coupling.transpose() + noise;
            let inverse = spread.pseudo_inverse(1e-9).unwrap();
            let innovation = increment - coupling * mean;
            let gain = covariance * coupling.transpose() * inverse;
            prop_assert!((spread * inverse * innovation - innovation).norm() < 1e-6, "{innovation} outside the range");
            prop_assert!((linear.belief().mean() - (mean + gain * innovation)).norm() < 1e-7);
            let expected = covariance - gain * coupling * covariance;
            prop_assert!((linear.belief().covariance().dense() - expected).norm() < 1e-7);
        }
    }

    /// δ = xˡ + wⁿ, with the indefinite Qⁿ = −0.5 to the right of the origin.
    struct IndefiniteOnTheRight;

    impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for IndefiniteOnTheRight {
        type Input = ();
    }

    impl ConditionallyLinearProcess<Vector1<f64>, f64, U1> for IndefiniteOnTheRight {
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
                noise: Matrix1::new(if position.x > 0.0 { -0.5 } else { 0.5 }),
            })
        }
        fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
            Moving.couple(base, increment)
        }
        fn linear_step(
            &self,
            previous: &Vector1<f64>,
            next: &Vector1<f64>,
            input: &(),
        ) -> Result<LinearStep<f64, U1>, FilterError> {
            Moving.linear_step(previous, next, input)
        }
    }

    /// Qⁿ is indefinite although the spread Aⁿ P Aⁿᵀ + Qⁿ is positive definite.
    #[test]
    fn indefinite_increment_noise_is_an_error() {
        let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0)).unwrap()).unwrap();
        // The first particle moves, the second fails: neither is committed.
        let particles = [-1.0, 1.0].map(|position| Particle {
            state: Conditional {
                nonlinear: Vector1::new(position),
                linear: linear.clone(),
            },
            log_weight: 0.0,
        });
        let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(1)).unwrap();
        let before = filter.particles().to_vec();
        assert_eq!(
            filter.predict(&IndefiniteOnTheRight, &()),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter.particles(), before.as_slice());

        let process = Driven {
            coupling: Matrix2::identity() * 3.0,
            noise: Matrix2::new(1.0, 2.0, 2.0, 1.0),
        };
        assert_eq!(
            drive(&process, &two_drivers(), 0).err(),
            Some(FilterError::NotPositiveDefinite)
        );
    }

    /// An increment that overflows is an error even where the filter learns nothing from it.
    #[test]
    fn non_finite_increments_are_errors() {
        let certain = Kf::new(Vector1::new(1e200), Dense::new(Matrix1::new(0.0)).unwrap()).unwrap();
        for coupling in [1e200, f64::NAN, f64::INFINITY] {
            let process = Driven {
                coupling: Matrix1::new(coupling),
                noise: Matrix1::new(0.0),
            };
            assert_eq!(drive(&process, &certain, 0).err(), Some(FilterError::NonFinite));
        }
    }

    // ---- Summaries of the linear part ----

    type PlacedParticle = Particle<Conditional<Vector1<f64>, Driver<1>>, f64>;
    type Placed<const N: usize> =
        RaoBlackwellizedParticleFilter<f64, Vector1<f64>, Driver<1>, [PlacedParticle; N], Pcg64Mcg>;

    /// Particles `(position, log weight)`, each with xˡ ~ N(position, 1).
    fn placed<const N: usize>(particles: [(f64, f64); N]) -> Placed<N> {
        let particles = particles.map(|(position, log_weight)| Particle {
            state: Conditional {
                nonlinear: Vector1::new(position),
                linear: Kf::new(Vector1::new(position), Dense::new(Matrix1::new(1.0)).unwrap()).unwrap(),
            },
            log_weight,
        });
        RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(1)).unwrap()
    }

    /// The distance between the particles overflows, and 0 · ∞ is a NaN.
    #[test]
    fn zero_weight_particles_do_not_contribute() {
        // e⁻⁸⁰⁰ underflows, so that weight is zero too.
        for log_weight in [f64::NEG_INFINITY, -800.0] {
            let filter = placed([(-1e308, 0.0), (1e308, log_weight)]);
            let expected = (Vector1::new(-1e308), Matrix1::new(1.0));
            assert_eq!(filter.linear_mixture(), Ok(expected));
            let expected = (Vector1::new(-1e308), Vector1::new(-1e308));
            assert_eq!(filter.estimate(), Ok(expected));
        }
    }

    /// One rounding of a coordinate of 10¹² is more than the mean's default tolerance.
    #[test]
    fn large_states_have_an_estimate() {
        let filter = placed([(1e12, 0.0), (1e12 + 1.0, 0.3), (1e12 + 2.0, -0.4)]);
        let weights = [1.0, 0.3_f64.exp(), (-0.4_f64).exp()];
        let offset = (weights[1] + 2.0 * weights[2]) / weights.iter().sum::<f64>();
        let (nonlinear, linear) = filter.estimate().unwrap();
        assert!((nonlinear.x - 1e12 - offset).abs() < 2e-4);
        assert!((linear.x - 1e12 - offset).abs() < 1e-3);
    }

    #[test]
    fn mixture_moments_are_finite_or_an_error() {
        // The mean is zero; the covariance 10⁴⁰⁰ overflows.
        let filter = placed([(-1e200, 0.0), (1e200, 0.0)]);
        assert_eq!(filter.linear_mixture(), Err(FilterError::NonFinite));
        // The estimate needs only the means.
        assert_eq!(filter.estimate(), Ok((Vector1::new(0.0), Vector1::new(0.0))));
    }

    // ---- Impossibly distant particles ----

    /// z = xⁿ + C xˡ + e.
    struct Sum<const M: usize> {
        matrix: SMatrix<f64, M, 1>,
        noise: SMatrix<f64, M, M>,
    }

    impl<const M: usize> MeasurementModel<(SVector<f64, M>, Vector1<f64>)> for Sum<M> {
        type Z = SVector<f64, M>;
    }

    impl<const M: usize> ConditionallyLinearMeasurement<SVector<f64, M>, f64, U1> for Sum<M> {
        fn linear_observation(
            &self,
            position: &SVector<f64, M>,
        ) -> Result<LinearObservation<SVector<f64, M>, f64, U1>, FilterError> {
            Ok(LinearObservation {
                offset: *position,
                matrix: self.matrix,
                noise: self.noise,
            })
        }
    }

    /// A finite innovation whose square overflows has likelihood zero. That particle keeps its
    /// predicted filter, and the others carry on.
    #[test]
    fn an_impossibly_distant_particle_gets_weight_zero() {
        for matrix in [0.0, 1.0] {
            let sensor = Sum {
                matrix: Matrix1::new(matrix),
                noise: Matrix1::new(0.25),
            };
            let mut filter = placed([(0.5, 0.0), (1e200, 0.0)]).with_resample_threshold(0.0);
            let mut alone = placed([(0.5, 0.0)]).with_resample_threshold(0.0);
            let distant = filter.particles()[1].state.clone();
            filter.update(&sensor, &Vector1::new(0.0)).unwrap();
            alone.update(&sensor, &Vector1::new(0.0)).unwrap();
            assert_eq!(filter.particles()[0].state, alone.particles()[0].state);
            assert!(filter.particles()[0].log_weight.abs() < 1e-12);
            assert_eq!(filter.particles()[1].state, distant);
            assert_eq!(filter.particles()[1].log_weight, f64::NEG_INFINITY);
            assert!((filter.linear_mixture().unwrap().0 - alone.linear_mixture().unwrap().0).norm() < 1e-12);
            // It stays ruled out, whatever comes next.
            filter.update(&sensor, &Vector1::new(1e200)).unwrap_err();
            filter.update(&sensor, &Vector1::new(0.1)).unwrap();
            assert_eq!(filter.particles()[1].log_weight, f64::NEG_INFINITY);
        }
    }

    /// The first component overflows when it is whitened, and the second then computes ∞ − ∞ or 0 · ∞.
    #[test]
    fn a_distant_particle_is_recognized_in_several_dimensions() {
        for correlated in [1e-151, 0.0] {
            let sensor = Sum {
                matrix: Vector2::zeros(),
                noise: Matrix2::new(1e-300, correlated, correlated, 1.0),
            };
            let linear = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0)).unwrap()).unwrap();
            let particles = [Vector2::zeros(), Vector2::new(1e200, -1e200)].map(|nonlinear| Particle {
                state: Conditional {
                    nonlinear,
                    linear: linear.clone(),
                },
                log_weight: 0.0,
            });
            let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(1))
                .unwrap()
                .with_resample_threshold(0.0);
            filter.update(&sensor, &Vector2::zeros()).unwrap();
            assert_eq!(filter.particles()[1].log_weight, f64::NEG_INFINITY);
        }
    }

    #[test]
    fn only_impossibly_distant_particles_are_degenerate() {
        let sensor = Sum {
            matrix: Matrix1::new(1.0),
            noise: Matrix1::new(0.25),
        };
        let mut filter = placed([(-1e200, 0.0), (1e200, 0.0)]);
        let before = filter.particles().to_vec();
        assert_eq!(
            filter.update(&sensor, &Vector1::new(0.0)).err(),
            Some(FilterError::Degenerate)
        );
        assert_eq!(filter.particles(), before.as_slice());
    }

    /// Only an overflow counts as distant: a NaN or an infinity in z, h or R, and an indefinite R,
    /// are errors.
    #[test]
    fn non_finite_measurements_are_errors() {
        let sensor = |noise| Sum {
            matrix: Matrix1::new(1.0),
            noise: Matrix1::new(noise),
        };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut filter = placed([(0.0, 0.0), (1.0, 0.0)]);
            let before = filter.particles().to_vec();
            let update = filter.update(&sensor(0.25), &Vector1::new(bad));
            assert_eq!(update.err(), Some(FilterError::NonFinite));
            let update = filter.update(&sensor(bad), &Vector1::new(0.0));
            assert_eq!(update.err(), Some(FilterError::NonFinite));
            assert_eq!(filter.particles(), before.as_slice());

            let mut particles = before;
            particles[1].state.nonlinear.x = bad;
            let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(1)).unwrap();
            let update = filter.update(&sensor(0.25), &Vector1::new(0.0));
            assert_eq!(update.err(), Some(FilterError::NonFinite));
        }
        // The distant particle does not hide the indefinite R.
        let mut filter = placed([(0.0, 0.0), (1e200, 0.0)]);
        let update = filter.update(&sensor(-3.0), &Vector1::new(0.0));
        assert_eq!(update.err(), Some(FilterError::NotPositiveDefinite));
    }

    // ---- The resampling threshold ----

    #[test]
    fn resampling_follows_the_threshold() {
        // C = 0 and the same position: the weights stay equal, and N_eff = N but for rounding.
        for threshold in [1.0, 2.0, f64::INFINITY] {
            let mut filter = placed([(0.0, 0.0); 7]).with_resample_threshold(threshold);
            assert!(filter.update(&Position, &Vector1::new(0.5)).unwrap().resampled());
        }
        for threshold in [0.0, -1.0, f64::NEG_INFINITY] {
            let mut filter = placed([(0.0, 0.0), (50.0, 0.0)]).with_resample_threshold(threshold);
            let report = filter.update(&Position, &Vector1::new(0.0)).unwrap();
            assert!(!report.resampled() && report.effective_sample_size() < 1.1);
        }
        let mut filter = placed([(0.0, 0.0), (1.0, 0.0)]).with_resample_threshold(f64::NAN);
        let before = filter.particles().to_vec();
        assert_eq!(
            filter.update(&Position, &Vector1::new(0.0)).err(),
            Some(FilterError::InvalidArgument)
        );
        assert_eq!(filter.particles(), before.as_slice());
    }
}
