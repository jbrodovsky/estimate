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
//! and [`resample`](crate::particle::resample) does the resampling. The per-particle filter is a type parameter `F`; a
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
//! Where $A^n$, $Q^n$, $A^l$, $Q^l$, $C$ and $R$ do not depend on $x^n$, every particle's $P^l$ is the
//! same. A [`SharedCovarianceParticleFilter`] then computes it once and gives the same estimate in
//! less time, from a [`SharedLinearProcess`] and a [`SharedLinearMeasurement`]. Navigation with a map
//! is such a case.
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
    GaussianMeasurement, LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, check_finite,
    semidefinite_cholesky, standard_normal,
};
use crate::particle::{
    Particle, ParticleReport, Resampling, checked_resample_threshold, count_as_scalar, effective_sample_size,
    highest_weight, is_nan_or_positive_infinity, normalize, settle_weights,
};

/// One particle's state: the sampled part $x^n$ and what it knows of the linear part $x^l$.
///
/// `F` is the particle's own filter over $x^l$ in a [`RaoBlackwellizedParticleFilter`], and only the
/// mean $\hat x^l$ in a [`SharedCovarianceParticleFilter`], which holds the covariance once.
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
    /// The filter over $x^l$, or its mean, given this particle's $x^n$ history.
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

/// The matrices of one step, the same for every particle.
///
/// See [`SharedLinearProcess`].
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::Matrix1;
/// use estimate::rao_blackwell::SharedStep;
///
/// // Position driven by velocity: x⁺ = x + Δt v + wⁿ, v⁺ = v + wˡ.
/// let step = SharedStep {
///     coupling: Matrix1::new(0.1),
///     nonlinear_noise: Matrix1::new(1e-4),
///     transition: Matrix1::new(1.0),
///     linear_noise: Matrix1::new(0.01),
/// };
/// assert_eq!(step.coupling.x, 0.1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedStep<T: RealField, K: DimName, L: DimName>
where
    DefaultAllocator: Allocator<K, L> + Allocator<K, K> + Allocator<L, L>,
{
    /// $A^n$, $n_c \times n_l$.
    pub coupling: OMatrix<T, K, L>,
    /// $Q^n$, $n_c \times n_c$, symmetric positive semi-definite. It may be singular or zero.
    pub nonlinear_noise: OMatrix<T, K, K>,
    /// $A^l$, $n_l \times n_l$.
    pub transition: OMatrix<T, L, L>,
    /// $Q^l$, $n_l \times n_l$, symmetric positive semi-definite.
    pub linear_noise: OMatrix<T, L, L>,
}

impl<T: RealField, L: DimName> SharedStep<T, nalgebra::U0, L>
where
    DefaultAllocator: Allocator<nalgebra::U0, L> + Allocator<nalgebra::U0, nalgebra::U0> + Allocator<L, L>,
{
    /// A step whose nonlinear part does not depend on $x^l$: $x^n_{k+1} = b$.
    ///
    /// # Arguments
    ///
    /// * `transition` - $A^l$.
    /// * `linear_noise` - $Q^l$, symmetric positive semi-definite.
    ///
    /// # Returns
    ///
    /// The step, with a zero-dimensional coupling.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::Matrix1;
    /// use estimate::rao_blackwell::SharedStep;
    ///
    /// let step = SharedStep::uncoupled(Matrix1::new(0.9), Matrix1::new(0.01));
    /// assert_eq!(step.transition.x, 0.9);
    /// assert!(step.coupling.is_empty());
    /// ```
    pub fn uncoupled(transition: OMatrix<T, L, L>, linear_noise: OMatrix<T, L, L>) -> Self {
        Self {
            coupling: OMatrix::<T, nalgebra::U0, L>::zeros(),
            nonlinear_noise: OMatrix::<T, nalgebra::U0, nalgebra::U0>::zeros(),
            transition,
            linear_noise,
        }
    }
}

/// The matrices of one measurement, the same for every particle.
///
/// See [`SharedLinearMeasurement`].
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::{Matrix1, Matrix1x2};
/// use estimate::rao_blackwell::SharedObservation;
///
/// // The second component of x^l is the sensor's bias.
/// let observation = SharedObservation { matrix: Matrix1x2::new(0.0, 1.0), noise: Matrix1::new(0.25) };
/// assert_eq!(observation.matrix.y, 1.0);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedObservation<T: RealField, M: DimName, L: DimName>
where
    DefaultAllocator: Allocator<M, L> + Allocator<M, M>,
{
    /// $C$, $m \times n_l$.
    pub matrix: OMatrix<T, M, L>,
    /// $R$, symmetric positive semi-definite.
    pub noise: OMatrix<T, M, M>,
}

/// A process that is linear-Gaussian in $x^l$ with the same matrices for every $x^n$.
///
/// It is the model of a [`ConditionallyLinearProcess`] whose $A^n$, $Q^n$, $A^l$ and $Q^l$ depend
/// on the input alone:
///
/// ```math
/// \begin{aligned}
/// x^n_{k+1} &= b(x^n_k, u_k) \oplus \left( A^n(u_k)\, x^l_k + w^n_k \right),
///   & w^n_k &\sim \mathcal{N}(0, Q^n(u_k)) \\
/// x^l_{k+1} &= f^l(x^n_k, x^n_{k+1}, u_k) + A^l(u_k)\, x^l_k + w^l_k,
///   & w^l_k &\sim \mathcal{N}(0, Q^l(u_k))
/// \end{aligned}
/// ```
///
/// [`shared_step`](Self::shared_step) gives the matrices and is not told the particle, so a matrix
/// that depends on $x^n$ cannot be written here. Such a model is a [`ConditionallyLinearProcess`].
/// $b$ and $f^l$ may depend on the particle in any way.
///
/// # Examples
///
/// A glider's position is sampled, and the wind that carries it is linear:
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::ProcessModel;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
/// use estimate::rand_core::Rng;
/// use estimate::rao_blackwell::{SharedLinearProcess, SharedStep};
///
/// /// x⁺ = x + airspeed + wind + wⁿ, wind⁺ = wind + wˡ.
/// struct Glider;
/// impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Glider {
///     type Input = f64;
/// }
/// impl SharedLinearProcess<Vector1<f64>, f64, U1> for Glider {
///     type Coupling = U1;
///     fn shared_step(&self, _: &f64) -> Result<SharedStep<f64, U1, U1>, FilterError> {
///         Ok(SharedStep {
///             coupling: Matrix1::new(1.0),
///             nonlinear_noise: Matrix1::new(0.01),
///             transition: Matrix1::new(1.0),
///             linear_noise: Matrix1::new(0.001),
///         })
///     }
///     fn nonlinear_base<R: Rng + ?Sized>(&self, position: &Vector1<f64>, airspeed: &f64, _: &mut R) -> Result<Vector1<f64>, FilterError> {
///         Ok(position.add_scalar(*airspeed))
///     }
///     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
///         base + increment
///     }
///     fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &f64) -> Result<Vector1<f64>, FilterError> {
///         Ok(Vector1::zeros())
///     }
/// }
///
/// assert_eq!(Glider.shared_step(&1.0)?.transition, Matrix1::new(1.0));
/// # Ok::<(), FilterError>(())
/// ```
pub trait SharedLinearProcess<N, T: RealField, L: DimName>: ProcessModel<(N, OVector<T, L>)>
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

    /// The step's matrices $A^n$, $Q^n$, $A^l$ and $Q^l$, for every particle.
    ///
    /// The filter calls it once per predict.
    ///
    /// # Arguments
    ///
    /// * `input` - The step's input.
    ///
    /// # Returns
    ///
    /// The [`SharedStep`].
    ///
    /// # Errors
    ///
    /// Any [`FilterError`] the model detects.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{SharedLinearProcess, SharedStep};
    /// # struct Glider;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Glider {
    /// #     type Input = f64;
    /// # }
    /// # impl SharedLinearProcess<Vector1<f64>, f64, U1> for Glider {
    /// #     type Coupling = U1;
    /// #     fn shared_step(&self, _: &f64) -> Result<SharedStep<f64, U1, U1>, FilterError> {
    /// #         Ok(SharedStep {
    /// #             coupling: Matrix1::new(1.0),
    /// #             nonlinear_noise: Matrix1::new(0.01),
    /// #             transition: Matrix1::new(1.0),
    /// #             linear_noise: Matrix1::new(0.001),
    /// #         })
    /// #     }
    /// #     fn nonlinear_base<R: Rng + ?Sized>(&self, position: &Vector1<f64>, airspeed: &f64, _: &mut R) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(position.add_scalar(*airspeed))
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base + increment
    /// #     }
    /// #     fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &f64) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(Vector1::zeros())
    /// #     }
    /// # }
    /// assert_eq!(Glider.shared_step(&1.0)?.coupling, Matrix1::new(1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn shared_step(&self, input: &Self::Input) -> Result<SharedStep<T, Self::Coupling, L>, FilterError>;

    /// Draws $b$, the next nonlinear state before the coupled increment.
    ///
    /// # Arguments
    ///
    /// * `nonlinear` - The current $x^n_k$.
    /// * `input` - The step's input.
    /// * `rng` - Randomness for a random $b$ (a mode jump); unused for a deterministic one.
    ///
    /// # Returns
    ///
    /// $b(x^n_k, u_k)$.
    ///
    /// # Errors
    ///
    /// Any [`FilterError`] the model detects.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{SharedLinearProcess, SharedStep};
    /// # struct Glider;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Glider {
    /// #     type Input = f64;
    /// # }
    /// # impl SharedLinearProcess<Vector1<f64>, f64, U1> for Glider {
    /// #     type Coupling = U1;
    /// #     fn shared_step(&self, _: &f64) -> Result<SharedStep<f64, U1, U1>, FilterError> {
    /// #         Ok(SharedStep {
    /// #             coupling: Matrix1::new(1.0),
    /// #             nonlinear_noise: Matrix1::new(0.01),
    /// #             transition: Matrix1::new(1.0),
    /// #             linear_noise: Matrix1::new(0.001),
    /// #         })
    /// #     }
    /// #     fn nonlinear_base<R: Rng + ?Sized>(&self, position: &Vector1<f64>, airspeed: &f64, _: &mut R) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(position.add_scalar(*airspeed))
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base + increment
    /// #     }
    /// #     fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &f64) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(Vector1::zeros())
    /// #     }
    /// # }
    /// let base = Glider.nonlinear_base(&Vector1::new(2.0), &1.0, &mut rand_pcg::Pcg64Mcg::new(0))?;
    /// assert_eq!(base, Vector1::new(3.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn nonlinear_base<R: Rng + ?Sized>(
        &self,
        nonlinear: &N,
        input: &Self::Input,
        rng: &mut R,
    ) -> Result<N, FilterError>;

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
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{SharedLinearProcess, SharedStep};
    /// # struct Glider;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Glider {
    /// #     type Input = f64;
    /// # }
    /// # impl SharedLinearProcess<Vector1<f64>, f64, U1> for Glider {
    /// #     type Coupling = U1;
    /// #     fn shared_step(&self, _: &f64) -> Result<SharedStep<f64, U1, U1>, FilterError> {
    /// #         Ok(SharedStep {
    /// #             coupling: Matrix1::new(1.0),
    /// #             nonlinear_noise: Matrix1::new(0.01),
    /// #             transition: Matrix1::new(1.0),
    /// #             linear_noise: Matrix1::new(0.001),
    /// #         })
    /// #     }
    /// #     fn nonlinear_base<R: Rng + ?Sized>(&self, position: &Vector1<f64>, airspeed: &f64, _: &mut R) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(position.add_scalar(*airspeed))
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base + increment
    /// #     }
    /// #     fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &f64) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(Vector1::zeros())
    /// #     }
    /// # }
    /// assert_eq!(Glider.couple(&Vector1::new(2.0), &Vector1::new(0.5)), Vector1::new(2.5));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn couple(&self, base: &N, increment: &OVector<T, Self::Coupling>) -> N;

    /// The linear part's offset $f^l$ for this step.
    ///
    /// # Arguments
    ///
    /// * `previous` - $x^n_k$.
    /// * `next` - $x^n_{k+1}$, just drawn.
    /// * `input` - The step's input.
    ///
    /// # Returns
    ///
    /// $f^l(x^n_k, x^n_{k+1}, u_k)$.
    ///
    /// # Errors
    ///
    /// Any [`FilterError`] the model detects.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::model::ProcessModel;
    /// # use estimate::nalgebra::{Matrix1, U1, Vector1};
    /// # use estimate::rand_core::Rng;
    /// # use estimate::rao_blackwell::{SharedLinearProcess, SharedStep};
    /// # struct Glider;
    /// # impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Glider {
    /// #     type Input = f64;
    /// # }
    /// # impl SharedLinearProcess<Vector1<f64>, f64, U1> for Glider {
    /// #     type Coupling = U1;
    /// #     fn shared_step(&self, _: &f64) -> Result<SharedStep<f64, U1, U1>, FilterError> {
    /// #         Ok(SharedStep {
    /// #             coupling: Matrix1::new(1.0),
    /// #             nonlinear_noise: Matrix1::new(0.01),
    /// #             transition: Matrix1::new(1.0),
    /// #             linear_noise: Matrix1::new(0.001),
    /// #         })
    /// #     }
    /// #     fn nonlinear_base<R: Rng + ?Sized>(&self, position: &Vector1<f64>, airspeed: &f64, _: &mut R) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(position.add_scalar(*airspeed))
    /// #     }
    /// #     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
    /// #         base + increment
    /// #     }
    /// #     fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &f64) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(Vector1::zeros())
    /// #     }
    /// # }
    /// let offset = Glider.linear_offset(&Vector1::new(2.0), &Vector1::new(3.5), &1.0)?;
    /// assert_eq!(offset, Vector1::new(0.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn linear_offset(&self, previous: &N, next: &N, input: &Self::Input) -> Result<OVector<T, L>, FilterError>;
}

/// A measurement that is linear-Gaussian in $x^l$ with the same matrices for every $x^n$.
///
/// $z = h(x^n) \boxplus (C x^l + e)$, $e \sim \mathcal{N}(0, R)$: a
/// [`ConditionallyLinearMeasurement`] whose $C$ and $R$ do not depend on the particle.
/// [`shared_observation`](Self::shared_observation) is not told the particle, so one that does
/// cannot be written here. $h$ may be any function of $x^n$, such as a map.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::MeasurementModel;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
/// use estimate::rao_blackwell::{SharedLinearMeasurement, SharedObservation};
///
/// /// The height of the ground below, read off a map: z = 1.5 x + sin(x) + e.
/// struct Terrain;
/// impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Terrain {
///     type Z = Vector1<f64>;
/// }
/// impl SharedLinearMeasurement<Vector1<f64>, f64, U1> for Terrain {
///     fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U1>, FilterError> {
///         Ok(SharedObservation { matrix: Matrix1::new(0.0), noise: Matrix1::new(0.01) })
///     }
///     fn observation_offset(&self, position: &Vector1<f64>) -> Result<Vector1<f64>, FilterError> {
///         Ok(position.map(|east| 1.5 * east + east.sin()))
///     }
/// }
///
/// assert_eq!(Terrain.observation_offset(&Vector1::new(0.0))?, Vector1::new(0.0));
/// # Ok::<(), FilterError>(())
/// ```
pub trait SharedLinearMeasurement<N, T: RealField, L: DimName>: MeasurementModel<(N, OVector<T, L>)>
where
    Self::Z: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<L>
        + Allocator<<Self::Z as Manifold>::Dim>
        + Allocator<<Self::Z as Manifold>::Dim, L>
        + Allocator<<Self::Z as Manifold>::Dim, <Self::Z as Manifold>::Dim>,
{
    /// The measurement's matrices $C$ and $R$, for every particle.
    ///
    /// The filter calls it once per update.
    ///
    /// # Returns
    ///
    /// The [`SharedObservation`].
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
    /// # use estimate::rao_blackwell::{SharedLinearMeasurement, SharedObservation};
    /// # struct Terrain;
    /// # impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Terrain {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// # impl SharedLinearMeasurement<Vector1<f64>, f64, U1> for Terrain {
    /// #     fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U1>, FilterError> {
    /// #         Ok(SharedObservation { matrix: Matrix1::new(0.0), noise: Matrix1::new(0.01) })
    /// #     }
    /// #     fn observation_offset(&self, position: &Vector1<f64>) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(position.map(|east| 1.5 * east + east.sin()))
    /// #     }
    /// # }
    /// assert_eq!(Terrain.shared_observation()?.noise, Matrix1::new(0.01));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn shared_observation(&self) -> Result<SharedObservation<T, <Self::Z as Manifold>::Dim, L>, FilterError>;

    /// $h$ at a nonlinear state: the measurement when $x^l = 0$.
    ///
    /// # Arguments
    ///
    /// * `nonlinear` - $x^n$.
    ///
    /// # Returns
    ///
    /// $h(x^n)$.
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
    /// # use estimate::rao_blackwell::{SharedLinearMeasurement, SharedObservation};
    /// # struct Terrain;
    /// # impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Terrain {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// # impl SharedLinearMeasurement<Vector1<f64>, f64, U1> for Terrain {
    /// #     fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U1>, FilterError> {
    /// #         Ok(SharedObservation { matrix: Matrix1::new(0.0), noise: Matrix1::new(0.01) })
    /// #     }
    /// #     fn observation_offset(&self, position: &Vector1<f64>) -> Result<Vector1<f64>, FilterError> {
    /// #         Ok(position.map(|east| 1.5 * east + east.sin()))
    /// #     }
    /// # }
    /// assert_eq!(Terrain.observation_offset(&Vector1::new(1.0))?, Vector1::new(1.5 + 1.0_f64.sin()));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn observation_offset(&self, nonlinear: &N) -> Result<Self::Z, FilterError>;
}

/// A model with shared matrices, for the filter with a covariance per particle.
///
/// It makes a [`SharedLinearProcess`] a [`ConditionallyLinearProcess`], and a
/// [`SharedLinearMeasurement`] a [`ConditionallyLinearMeasurement`], by giving every particle the
/// same matrices. A [`RaoBlackwellizedParticleFilter`] can then run the model, to compare it with a
/// [`SharedCovarianceParticleFilter`] or to mix it with models that have matrices of their own.
///
/// # Examples
///
/// ```
/// # use estimate::FilterError;
/// # use estimate::model::MeasurementModel;
/// # use estimate::nalgebra::{Matrix1, U1, Vector1};
/// # use estimate::rao_blackwell::{SharedLinearMeasurement, SharedObservation};
/// # struct Terrain;
/// # impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Terrain {
/// #     type Z = Vector1<f64>;
/// # }
/// # impl SharedLinearMeasurement<Vector1<f64>, f64, U1> for Terrain {
/// #     fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U1>, FilterError> {
/// #         Ok(SharedObservation { matrix: Matrix1::new(0.0), noise: Matrix1::new(0.01) })
/// #     }
/// #     fn observation_offset(&self, position: &Vector1<f64>) -> Result<Vector1<f64>, FilterError> {
/// #         Ok(position.map(|east| 1.5 * east + east.sin()))
/// #     }
/// # }
/// use estimate::rao_blackwell::{ConditionallyLinearMeasurement, PerParticle};
///
/// let observation = PerParticle(&Terrain).linear_observation(&Vector1::new(0.0))?;
/// assert_eq!(observation.noise, Matrix1::new(0.01));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerParticle<'model, M>(
    /// The model with shared matrices.
    pub &'model M,
);

impl<X, P: ProcessModel<X>> ProcessModel<X> for PerParticle<'_, P> {
    type Input = P::Input;
}

impl<N, T, L, P> ConditionallyLinearProcess<N, T, L> for PerParticle<'_, P>
where
    T: RealField,
    L: DimName,
    P: SharedLinearProcess<N, T, L>,
    DefaultAllocator: Allocator<L>
        + Allocator<L, L>
        + Allocator<P::Coupling>
        + Allocator<P::Coupling, L>
        + Allocator<P::Coupling, P::Coupling>,
{
    type Coupling = P::Coupling;

    fn nonlinear_step<R: Rng + ?Sized>(
        &self,
        nonlinear: &N,
        input: &Self::Input,
        rng: &mut R,
    ) -> Result<NonlinearStep<N, T, P::Coupling, L>, FilterError> {
        let shared = self.0.shared_step(input)?;
        Ok(NonlinearStep {
            base: self.0.nonlinear_base(nonlinear, input, rng)?,
            coupling: shared.coupling,
            noise: shared.nonlinear_noise,
        })
    }

    fn couple(&self, base: &N, increment: &OVector<T, P::Coupling>) -> N {
        self.0.couple(base, increment)
    }

    fn linear_step(&self, previous: &N, next: &N, input: &Self::Input) -> Result<LinearStep<T, L>, FilterError> {
        let shared = self.0.shared_step(input)?;
        Ok(LinearStep {
            transition: shared.transition,
            offset: self.0.linear_offset(previous, next, input)?,
            noise: shared.linear_noise,
        })
    }
}

impl<X, H: MeasurementModel<X>> MeasurementModel<X> for PerParticle<'_, H> {
    type Z = H::Z;
}

impl<N, T, L, H> ConditionallyLinearMeasurement<N, T, L> for PerParticle<'_, H>
where
    T: RealField,
    L: DimName,
    H: SharedLinearMeasurement<N, T, L>,
    H::Z: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<L>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, L>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
{
    fn linear_observation(&self, nonlinear: &N) -> Result<LinearObservation<H::Z, T, L>, FilterError> {
        let shared = self.0.shared_observation()?;
        Ok(LinearObservation {
            offset: self.0.observation_offset(nonlinear)?,
            matrix: shared.matrix,
            noise: shared.noise,
        })
    }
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
    /// are equal.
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
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] for NaN.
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
    /// let filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(0))?.with_resample_threshold(1.0)?;
    /// assert_eq!(filter.resample_threshold(), 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_resample_threshold(mut self, threshold: T) -> Result<Self, FilterError> {
        self.resample_threshold = checked_resample_threshold(threshold)?;
        Ok(self)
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
        weighted_linear_mean(
            self.weighted_states()
                .map(|(state, weight)| (state.linear.belief().mean(), weight)),
        )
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
        let (settled, report) = settle_weights(weighted, self.resampling, &self.resample_threshold, &mut self.rng)?;
        self.particles = settled;
        Ok(report)
    }
}

/// A particle of a [`SharedCovarianceParticleFilter`]: $x^n$, the mean $\hat x^l$ and a log weight.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::{U1, Vector1};
/// use estimate::particle::Particle;
/// use estimate::rao_blackwell::{Conditional, MeanParticle};
///
/// let particle: MeanParticle<f64, usize, U1> =
///     Particle { state: Conditional { nonlinear: 2, linear: Vector1::new(0.5) }, log_weight: 0.0 };
/// assert_eq!(particle.state.linear.x, 0.5);
/// ```
pub type MeanParticle<T, N, L> = Particle<Conditional<N, OVector<T, L>>, T>;

/// The belief of a [`SharedCovarianceParticleFilter`]: weighted particles and one covariance.
///
/// ```math
/// p(x^n, x^l) = \sum_i w^i \, \delta(x^n - x^{n,i}) \, \mathcal{N}(x^l;\, \hat x^{l,i}, P^l)
/// ```
///
/// # Examples
///
/// ```
/// # use estimate::FilterError;
/// # use estimate::covariance::Dense;
/// # use estimate::nalgebra::{Matrix1, Vector1};
/// # use estimate::particle::Particle;
/// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
/// # use rand_pcg::Pcg64Mcg;
/// # let particles = [0.0, 1.0].map(|position| Particle {
/// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
/// #     log_weight: 0.0_f64,
/// # });
/// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
/// use estimate::filter::Filter;
///
/// let belief = filter.belief();
/// assert_eq!(belief.particles.len(), 2);
/// assert_eq!(belief.covariance, Dense::new(Matrix1::new(4.0))?);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedBelief<S, C> {
    /// The particles: each a sampled $x^n$, its mean $\hat x^l$, and its normalized log weight.
    pub particles: S,
    /// $P^l$, the covariance of $x^l$ given any one particle.
    pub covariance: C,
}

/// The Rao-Blackwellized particle filter whose particles share one covariance.
///
/// Where $A^n$, $Q^n$, $A^l$, $Q^l$, $C$ and $R$ are the same for every particle, so is $P^l$: the
/// Kalman recursion for the covariance never looks at the mean or the measurement. This filter
/// computes $P^l$ and the gains once per step, and only a mean per particle. It gives the estimate of
/// a [`RaoBlackwellizedParticleFilter`] of [`Kf`](crate::gaussian::Kf)s, within rounding, and draws
/// the same random numbers.
///
/// - **Predict.** With $S^n = A^n P^l A^{n\top} + Q^n$, for each particle
///
/// ```math
/// \begin{aligned}
/// \delta^i &\sim \mathcal{N}(A^n \hat x^{l,i}, S^n), &
///   x^{n,i} &\leftarrow b^i \oplus \delta^i, &
///   \hat x^{l,i} &\leftarrow A^l \left( \hat x^{l,i} + K^n (\delta^i - A^n \hat x^{l,i}) \right) + f^{l,i}
/// \end{aligned}
/// ```
///
/// and once, with $K^n = P^l A^{n\top} (S^n)^{-1}$,
///
/// ```math
/// P^l \leftarrow A^l \left( P^l - K^n S^n K^{n\top} \right) A^{l\top} + Q^l.
/// ```
///
/// - **Update.** With $S = C P^l C^\top + R$ and $K = P^l C^\top S^{-1}$, for each particle
///
/// ```math
/// \begin{aligned}
/// y^i &= z \boxminus h(x^{n,i}) - C \hat x^{l,i}, &
///   \log w^i &\leftarrow \log w^i + \log \mathcal{N}(y^i; 0, S), &
///   \hat x^{l,i} &\leftarrow \hat x^{l,i} + K y^i
/// \end{aligned}
/// ```
///
/// and once, $P^l \leftarrow P^l - K S K^\top$.
///
/// $S^n$ may be singular, as in the filter with a covariance per particle. `C` is any
/// [`Covariance`]. Particles start with the same $P^l$ and may start with different means. Memory
/// is $N (n_n + n_l) + n_l^2$ numbers.
///
/// A particle so far from the measurement that the squared distance overflows has likelihood zero: it
/// loses its weight, keeps its predicted mean, and does not fail the update. The update is
/// [`FilterError::Degenerate`] if every particle is that far away.
///
/// On `Err` the particles and the covariance are unchanged, but the random number generator may have
/// advanced.
///
/// # Models
///
/// The models are a [`SharedLinearProcess`] and a [`SharedLinearMeasurement`], which cannot express a
/// matrix that depends on the particle. A model that can, a [`ConditionallyLinearMeasurement`] for
/// example, does not compile with this filter:
///
/// ```compile_fail,E0277
/// use estimate::covariance::Dense;
/// use estimate::filter::Update;
/// use estimate::model::MeasurementModel;
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
/// use estimate::particle::Particle;
/// use estimate::rao_blackwell::{
///     Conditional, ConditionallyLinearMeasurement, LinearObservation, SharedCovarianceParticleFilter,
/// };
/// # use estimate::FilterError;
/// # use rand_pcg::Pcg64Mcg;
///
/// struct Scaled;
/// impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Scaled {
///     type Z = Vector1<f64>;
/// }
/// impl ConditionallyLinearMeasurement<Vector1<f64>, f64, U1> for Scaled {
///     fn linear_observation(&self, position: &Vector1<f64>) -> Result<LinearObservation<Vector1<f64>, f64, U1>, FilterError> {
///         // C depends on the particle.
///         Ok(LinearObservation { offset: Vector1::new(0.0), matrix: *position, noise: Matrix1::new(1.0) })
///     }
/// }
/// # let particles = [Particle { state: Conditional { nonlinear: Vector1::new(0.0), linear: Vector1::new(0.0) }, log_weight: 0.0_f64 }];
/// let mut filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(1.0))?, Pcg64Mcg::new(0))?;
/// filter.update(&Scaled, &Vector1::new(0.0))?;
/// # Ok::<(), FilterError>(())
/// ```
///
/// # Examples
///
/// A glider finds itself on a terrain map, and learns the wind from how it moves over it:
///
/// ```
/// use estimate::covariance::Dense;
/// use estimate::filter::{Estimate, Predict, Update};
/// use estimate::model::{MeasurementModel, ProcessModel};
/// use estimate::nalgebra::{Matrix1, U1, Vector1};
/// use estimate::particle::Particle;
/// use estimate::rand_core::Rng;
/// use estimate::rao_blackwell::{
///     Conditional, SharedCovarianceParticleFilter, SharedLinearMeasurement, SharedLinearProcess, SharedObservation,
///     SharedStep,
/// };
/// use estimate::FilterError;
/// use rand_pcg::Pcg64Mcg;
///
/// /// The position is sampled, and the wind is linear: x⁺ = x + airspeed + wind + wⁿ.
/// struct Glider;
/// impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Glider {
///     type Input = f64;
/// }
/// impl SharedLinearProcess<Vector1<f64>, f64, U1> for Glider {
///     type Coupling = U1;
///     fn shared_step(&self, _: &f64) -> Result<SharedStep<f64, U1, U1>, FilterError> {
///         Ok(SharedStep {
///             coupling: Matrix1::new(1.0),
///             nonlinear_noise: Matrix1::new(0.01),
///             transition: Matrix1::new(1.0),
///             linear_noise: Matrix1::new(0.001),
///         })
///     }
///     fn nonlinear_base<R: Rng + ?Sized>(&self, position: &Vector1<f64>, airspeed: &f64, _: &mut R) -> Result<Vector1<f64>, FilterError> {
///         Ok(position.add_scalar(*airspeed))
///     }
///     fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
///         base + increment
///     }
///     fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, _: &f64) -> Result<Vector1<f64>, FilterError> {
///         Ok(Vector1::zeros())
///     }
/// }
///
/// /// The height of the ground below, read off a map: z = 1.5 x + sin(x) + e.
/// struct Terrain;
/// impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Terrain {
///     type Z = Vector1<f64>;
/// }
/// impl SharedLinearMeasurement<Vector1<f64>, f64, U1> for Terrain {
///     fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U1>, FilterError> {
///         Ok(SharedObservation { matrix: Matrix1::new(0.0), noise: Matrix1::new(0.01) })
///     }
///     fn observation_offset(&self, position: &Vector1<f64>) -> Result<Vector1<f64>, FilterError> {
///         Ok(position.map(|east| 1.5 * east + east.sin()))
///     }
/// }
///
/// let particles: [_; 500] = core::array::from_fn(|index| Particle {
///     // Anywhere from −1 to 1, in still air.
///     state: Conditional { nonlinear: Vector1::new(index as f64 / 250.0 - 1.0), linear: Vector1::new(0.0) },
///     log_weight: 0.0_f64,
/// });
/// let mut filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(0.1))?, Pcg64Mcg::new(1))?;
/// // From x = 0, with an airspeed of 0.2 and a wind of 0.3.
/// for step in 1..=10 {
///     filter.predict(&Glider, &0.2)?;
///     let height = Terrain.observation_offset(&Vector1::new(0.5 * f64::from(step)))?;
///     filter.update(&Terrain, &height)?;
/// }
/// let (position, wind) = filter.estimate()?;
/// assert!((position.x - 5.0).abs() < 0.2, "{position}");
/// assert!((wind.x - 0.3).abs() < 0.1, "{wind}");
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedCovarianceParticleFilter<T, N, L, C, S, R> {
    belief: SharedBelief<S, C>,
    rng: R,
    resampling: Resampling,
    resample_threshold: T,
    marker: PhantomData<fn() -> (N, L)>,
}

impl<T, N, L, C, S, R> SharedCovarianceParticleFilter<T, N, L, C, S, R>
where
    T: RealField,
    N: Clone,
    L: DimName,
    C: Covariance<T, L>,
    S: AsRef<[MeanParticle<T, N, L>]> + AsMut<[MeanParticle<T, N, L>]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<L> + Allocator<L, L>,
{
    /// A filter from initial particles, their covariance and a random number generator.
    ///
    /// # Arguments
    ///
    /// * `particles` - At least one particle; the log weights need not be normalized.
    /// * `covariance` - $P^l$, the covariance of $x^l$ given any one particle.
    /// * `rng` - The random number generator, owned by the filter.
    ///
    /// # Returns
    ///
    /// The filter, with normalized weights.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] with no particles or no usable weight, and
    /// [`FilterError::NonFinite`] for a NaN or infinite mean, or a NaN or $+\infty$ log weight.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert!((filter.effective_sample_size() - 2.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mut particles: S, covariance: C, rng: R) -> Result<Self, FilterError> {
        for particle in particles.as_ref() {
            check_finite(particle.state.linear.iter())?;
        }
        normalize(particles.as_mut())?;
        Ok(Self {
            belief: SharedBelief { particles, covariance },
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
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// use estimate::particle::Resampling;
    /// let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?
    ///     .with_resampling(Resampling::Residual);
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
    /// are equal.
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
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] for NaN.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?
    ///     .with_resample_threshold(1.0)?;
    /// assert_eq!(filter.resample_threshold(), 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn with_resample_threshold(mut self, threshold: T) -> Result<Self, FilterError> {
        self.resample_threshold = checked_resample_threshold(threshold)?;
        Ok(self)
    }

    /// The particles: each a sampled $x^n$, its mean $\hat x^l$, and its normalized log weight.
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
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.particles()[1].state.linear, Vector1::new(-1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn particles(&self) -> &[MeanParticle<T, N, L>] {
        self.belief.particles.as_ref()
    }

    /// The shared covariance $P^l$: that of $x^l$ given any one particle.
    ///
    /// The covariance of $x^l$ over all particles also has the spread of their means, and is in
    /// [`linear_mixture`](Self::linear_mixture).
    ///
    /// # Returns
    ///
    /// The covariance.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.covariance(), &Dense::new(Matrix1::new(4.0))?);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn covariance(&self) -> &C {
        &self.belief.covariance
    }

    /// The resampling scheme.
    ///
    /// # Returns
    ///
    /// The scheme.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// use estimate::particle::Resampling;
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.resampling(), Resampling::Systematic);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn resampling(&self) -> Resampling {
        self.resampling
    }

    /// The resampling threshold, as a fraction of $N$.
    ///
    /// # Returns
    ///
    /// The threshold.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.resample_threshold(), 0.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn resample_threshold(&self) -> T {
        self.resample_threshold.clone()
    }

    /// The effective sample size $N_{\text{eff}} = 1 / \sum_i (w^i)^2$ of the current weights.
    ///
    /// # Returns
    ///
    /// $N_{\text{eff}}$, between 1 and $N$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert!((filter.effective_sample_size() - 2.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn effective_sample_size(&self) -> T {
        effective_sample_size(self.particles())
    }

    /// The probability of a set of nonlinear states: the total weight of the particles in it.
    ///
    /// # Arguments
    ///
    /// * `predicate` - Whether a nonlinear state is in the set.
    ///
    /// # Returns
    ///
    /// $\sum_i w^i [x^{n,i} \in \text{set}]$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert!((filter.probability(|position| position.x > 0.5) - 0.5).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn probability(&self, predicate: impl Fn(&N) -> bool) -> T {
        self.particles()
            .iter()
            .filter(|particle| predicate(&particle.state.nonlinear))
            .fold(T::zero(), |sum, particle| sum + particle.log_weight.clone().exp())
    }

    /// The particle with the largest weight.
    ///
    /// # Returns
    ///
    /// The particle.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no particles (not possible after [`new`](Self::new)).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// assert!((filter.highest_weight()?.log_weight.exp() - 0.5).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn highest_weight(&self) -> Result<&MeanParticle<T, N, L>, FilterError> {
        highest_weight(self.particles())
    }

    /// The mean and covariance of $x^l$ over all particles.
    ///
    /// ```math
    /// \hat x^l = \sum_i w^i \hat x^{l,i}, \qquad
    /// \operatorname{Cov}(x^l) = P^l + \sum_i w^i (\hat x^{l,i} - \hat x^l)(\hat x^{l,i} - \hat x^l)^\top
    /// ```
    ///
    /// Particles with weight zero do not contribute.
    ///
    /// # Returns
    ///
    /// $(\hat x^l, \operatorname{Cov}(x^l))$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a moment overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # use estimate::particle::Particle;
    /// # use estimate::rao_blackwell::{Conditional, SharedCovarianceParticleFilter};
    /// # use rand_pcg::Pcg64Mcg;
    /// # let particles = [0.0, 1.0].map(|position| Particle {
    /// #     state: Conditional { nonlinear: Vector1::new(position), linear: Vector1::new(-position) },
    /// #     log_weight: 0.0_f64,
    /// # });
    /// # let filter = SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(4.0))?, Pcg64Mcg::new(0))?;
    /// let (mean, covariance) = filter.linear_mixture()?;
    /// assert!((mean.x + 0.5).abs() < 1e-12);
    /// // 4, and the variance 1/4 of the means 0 and −1.
    /// assert!((covariance.x - 4.25).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn linear_mixture(&self) -> Result<Moments<T, L>, FilterError> {
        let mean = weighted_linear_mean(self.weighted_states().map(|(state, weight)| (&state.linear, weight)))?;
        let mut covariance = self.belief.covariance.dense();
        for (state, weight) in self.weighted_states() {
            let deviation = &state.linear - &mean;
            covariance.ger(weight, &deviation, &deviation, T::one());
        }
        check_finite(covariance.iter())?;
        Ok((mean, covariance))
    }

    /// The particles' states and weights $w^i$, without the particles whose weight is zero.
    fn weighted_states(&self) -> impl Iterator<Item = (&Conditional<N, OVector<T, L>>, T)> + Clone {
        self.particles()
            .iter()
            .map(|particle| (&particle.state, particle.log_weight.clone().exp()))
            .filter(|(_, weight)| *weight > T::zero())
    }
}

impl<T, N, L, C, S, R> Filter for SharedCovarianceParticleFilter<T, N, L, C, S, R>
where
    T: RealField,
    L: DimName,
    S: AsRef<[MeanParticle<T, N, L>]>,
    DefaultAllocator: Allocator<L>,
{
    type State = (N, OVector<T, L>);
    type Belief = SharedBelief<S, C>;

    fn belief(&self) -> &SharedBelief<S, C> {
        &self.belief
    }
}

impl<T, N, L, C, S, R> Estimate for SharedCovarianceParticleFilter<T, N, L, C, S, R>
where
    T: RealField,
    N: Manifold<Scalar = T>,
    L: DimName,
    C: Covariance<T, L>,
    S: AsRef<[MeanParticle<T, N, L>]> + AsMut<[MeanParticle<T, N, L>]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<N::Dim> + Allocator<L> + Allocator<L, L>,
{
    /// The weighted mean of $x^n$ on its manifold, and $\sum_i w^i \hat x^{l,i}$.
    fn estimate(&self) -> Result<(N, OVector<T, L>), FilterError> {
        let start = &self.highest_weight()?.state.nonlinear;
        let points = self.weighted_states().map(|(state, weight)| (&state.nonlinear, weight));
        let nonlinear = weighted_mean(start, &points, &MeanOptions::default())?;
        let linear = weighted_linear_mean(self.weighted_states().map(|(state, weight)| (&state.linear, weight)))?;
        Ok((nonlinear, linear))
    }
}

impl<T, N, L, C, S, R, P> Predict<P> for SharedCovarianceParticleFilter<T, N, L, C, S, R>
where
    T: RealField,
    N: Clone,
    L: DimName,
    C: Covariance<T, L>,
    S: AsRef<[MeanParticle<T, N, L>]> + AsMut<[MeanParticle<T, N, L>]> + Clone,
    R: Rng,
    P: SharedLinearProcess<N, T, L>,
    DefaultAllocator: Allocator<L>
        + Allocator<L, L>
        + Allocator<P::Coupling>
        + Allocator<P::Coupling, L>
        + Allocator<L, P::Coupling>
        + Allocator<P::Coupling, P::Coupling>,
{
    /// Once: Kⁿ and Pˡ. Per particle: δⁱ ~ N(Aⁿ x̂ˡⁱ, Sⁿ), xⁿⁱ ← bⁱ ⊕ δⁱ, x̂ˡⁱ ← Aˡ (x̂ˡⁱ | δⁱ) + fˡⁱ.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let step = model.shared_step(input)?;
        check_finite(step.transition.iter().chain(step.linear_noise.iter()))?;
        let mut covariance = self.belief.covariance.clone();
        let increments = if P::Coupling::DIM == 0 {
            None
        } else {
            Some(SharedIncrement::new(
                &mut covariance,
                step.coupling,
                &step.nonlinear_noise,
            )?)
        };
        covariance.propagate(&step.transition, &step.linear_noise)?;
        let mut moved = self.belief.particles.clone();
        for particle in moved.as_mut() {
            let state = &mut particle.state;
            let base = model.nonlinear_base(&state.nonlinear, input, &mut self.rng)?;
            let next = match &increments {
                None => base,
                Some(increments) => model.couple(&base, &increments.draw(&mut state.linear, &mut self.rng)?),
            };
            let offset = model.linear_offset(&state.nonlinear, &next, input)?;
            state.linear = &step.transition * &state.linear + offset;
            check_finite(state.linear.iter())?;
            state.nonlinear = next;
        }
        self.belief = SharedBelief {
            particles: moved,
            covariance,
        };
        Ok(())
    }
}

impl<T, N, L, C, S, R, H> Update<H> for SharedCovarianceParticleFilter<T, N, L, C, S, R>
where
    T: RealField,
    N: Clone,
    L: DimName,
    C: Covariance<T, L>,
    S: AsRef<[MeanParticle<T, N, L>]> + AsMut<[MeanParticle<T, N, L>]> + Clone,
    R: Rng,
    H: SharedLinearMeasurement<N, T, L>,
    H::Z: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<L>
        + Allocator<L, L>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, L>
        + Allocator<L, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
{
    type Report = ParticleReport<T>;

    /// Once: K, S and Pˡ. Per particle: yⁱ = z ⊟ h(xⁿⁱ) − C x̂ˡⁱ, log wⁱ += log N(yⁱ; 0, S),
    /// x̂ˡⁱ += K yⁱ. Then normalize, and resample if needed.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<ParticleReport<T>, FilterError> {
        let SharedObservation { matrix, noise } = model.shared_observation()?;
        check_finite(matrix.iter().chain(noise.iter()))?;
        let mut covariance = self.belief.covariance.clone();
        let gain = covariance.gain(&matrix, &noise)?;
        let applied_gain = covariance.applied_gain(&gain);
        covariance.update(&gain, &matrix, &noise)?;
        let mut weighted = self.belief.particles.clone();
        for particle in weighted.as_mut() {
            let mean = &mut particle.state.linear;
            let offset = model.observation_offset(&particle.state.nonlinear)?;
            let innovation = measurement.boxminus(&offset) - &matrix * &*mean;
            check_finite(innovation.iter())?;
            particle.log_weight += match gain.log_likelihood(&innovation) {
                Ok(log_likelihood) => {
                    *mean += &applied_gain * &innovation;
                    check_finite(mean.iter())?;
                    log_likelihood
                }
                // y and S are finite, so yᵀ S⁻¹ y overflowed: likelihood zero.
                Err(FilterError::NonFinite) => nalgebra::convert(f64::NEG_INFINITY),
                Err(error) => return Err(error),
            };
        }
        let (settled, report) = settle_weights(weighted, self.resampling, &self.resample_threshold, &mut self.rng)?;
        self.belief = SharedBelief {
            particles: settled,
            covariance,
        };
        Ok(report)
    }
}

/// What the coupled increments $\delta^i$ of one step have in common.
///
/// [`draw_increment`] explains the root $L$, the informative components $D$ and why the filter is
/// updated with $D \delta$. All of that depends on $P^l$, $A^n$ and $Q^n$ only.
struct SharedIncrement<T: RealField, K: DimName, L: DimName>
where
    DefaultAllocator: Allocator<K, L> + Allocator<L, K> + Allocator<K, K>,
{
    /// $A^n$.
    coupling: OMatrix<T, K, L>,
    /// $L$, with $L L^\top = S^n = A^n P^l A^{n\top} + Q^n$.
    root: OMatrix<T, K, K>,
    /// $K^n D L$, which takes the standard normal draw to the correction of $\hat x^l$.
    correction: OMatrix<T, L, K>,
}

impl<T: RealField, K: DimName, L: DimName> SharedIncrement<T, K, L>
where
    DefaultAllocator:
        Allocator<K> + Allocator<L> + Allocator<K, K> + Allocator<K, L> + Allocator<L, K> + Allocator<L, L>,
{
    /// $L$ and $K^n$ from $P^l$, which is then conditioned on the increment.
    ///
    /// # Errors
    ///
    /// As for [`draw_increment`].
    fn new<C: Covariance<T, L>>(
        covariance: &mut C,
        coupling: OMatrix<T, K, L>,
        noise: &OMatrix<T, K, K>,
    ) -> Result<Self, FilterError> {
        semidefinite_cholesky(noise)?;
        let root = spread_root(&covariance.dense(), &coupling, noise)?;
        let (informative, measurement) = informative_measurement(&root, &coupling, noise)?;
        let measurement_noise = measurement.measurement_noise(&OVector::<T, L>::zeros());
        let gain = covariance.gain(measurement.observation_matrix(), &measurement_noise)?;
        covariance.update(&gain, measurement.observation_matrix(), &measurement_noise)?;
        // D δ − D Aⁿ x̂ˡ = D L ξ
        let correction = covariance.applied_gain(&gain) * informative * &root;
        check_finite(correction.iter())?;
        Ok(Self {
            coupling,
            root,
            correction,
        })
    }

    /// Draws $\delta = A^n \hat x^l + L \xi$, $\xi \sim \mathcal{N}(0, I)$, and conditions
    /// $\hat x^l$ on it: $\hat x^l \leftarrow \hat x^l + K^n D L \xi$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the increment overflows.
    fn draw<R: Rng + ?Sized>(&self, mean: &mut OVector<T, L>, rng: &mut R) -> Result<OVector<T, K>, FilterError> {
        let draw = OVector::<T, K>::from_fn(|_, _| standard_normal(rng));
        let increment = &self.coupling * &*mean + &self.root * &draw;
        check_finite(increment.iter())?;
        *mean += &self.correction * draw;
        Ok(increment)
    }
}

/// $\sum_i w^i \hat x^{l,i}$, or [`FilterError::NonFinite`] if it overflows.
fn weighted_linear_mean<'a, T, L>(
    means: impl Iterator<Item = (&'a OVector<T, L>, T)>,
) -> Result<OVector<T, L>, FilterError>
where
    T: RealField,
    L: DimName,
    DefaultAllocator: Allocator<L>,
    OVector<T, L>: 'a,
{
    let mut mean = OVector::<T, L>::zeros();
    for (component, weight) in means {
        mean += component * weight;
    }
    check_finite(mean.iter())?;
    Ok(mean)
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
    let (informative, measurement) = informative_measurement(&root, coupling, noise)?;
    let _ = linear.update(&measurement, &(informative * &increment))?;
    Ok(increment)
}

/// $D$ and a measurement of $x^l$.
type Informative<T, K, L> = (OMatrix<T, K, K>, LinearMeasurement<T, K, L>);

/// $D$, and the measurement $D \delta = D A^n x^l + v$ of the increment's informative components.
///
/// See [`draw_increment`]; `root` is the [`spread_root`] of the increment's covariance.
fn informative_measurement<T, K, L>(
    root: &OMatrix<T, K, K>,
    coupling: &OMatrix<T, K, L>,
    noise: &OMatrix<T, K, K>,
) -> Result<Informative<T, K, L>, FilterError>
where
    T: RealField,
    K: DimName,
    L: DimName,
    DefaultAllocator: Allocator<K> + Allocator<K, K> + Allocator<K, L>,
{
    let informative = OMatrix::<T, K, K>::from_diagonal(
        &root
            .diagonal()
            .map(|pivot| if pivot > T::zero() { T::one() } else { T::zero() }),
    );
    let left_out = OMatrix::<T, K, K>::identity() - &informative;
    let measurement = LinearMeasurement::new(&informative * coupling, &informative * noise * &informative + left_out)?;
    Ok((informative, measurement))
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
        Const, Matrix1, Matrix1x2, Matrix2, Matrix2x1, Matrix2x3, Matrix3, Matrix3x2, Matrix5, RealField, SMatrix,
        SVector, U0, U1, U2, U3, U5, Vector1, Vector2, Vector3, Vector5,
    };
    use proptest::prelude::*;
    use rand_core::Rng;
    use rand_pcg::Pcg64Mcg;

    use super::{
        Conditional, ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep,
        MeanParticle, NonlinearStep, PerParticle, RaoBlackwellizedParticleFilter, SharedCovarianceParticleFilter,
        SharedLinearMeasurement, SharedLinearProcess, SharedObservation, SharedStep,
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
            let mut filter = placed([(0.5, 0.0), (1e200, 0.0)]).with_resample_threshold(0.0).unwrap();
            let mut alone = placed([(0.5, 0.0)]).with_resample_threshold(0.0).unwrap();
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
                .with_resample_threshold(0.0)
                .unwrap();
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
            let mut filter = placed([(0.0, 0.0); 7]).with_resample_threshold(threshold).unwrap();
            assert!(filter.update(&Position, &Vector1::new(0.5)).unwrap().resampled());
        }
        for threshold in [0.0, -1.0, f64::NEG_INFINITY] {
            let mut filter = placed([(0.0, 0.0), (50.0, 0.0)])
                .with_resample_threshold(threshold)
                .unwrap();
            let report = filter.update(&Position, &Vector1::new(0.0)).unwrap();
            assert!(!report.resampled() && report.effective_sample_size() < 1.1);
        }
        assert_eq!(
            placed([(0.0, 0.0), (1.0, 0.0)]).with_resample_threshold(f64::NAN).err(),
            Some(FilterError::InvalidArgument)
        );
    }

    // ---- One covariance for all particles ----

    /// A mode jump, a coupled position and nonlinear offsets: every term of the shared model.
    struct Shared {
        step: SharedStep<f64, U2, U3>,
        observation: SharedObservation<f64, U2, U3>,
    }

    type Place = (bool, Vector2<f64>);

    impl ProcessModel<(Place, Vector3<f64>)> for Shared {
        type Input = f64;
    }

    impl SharedLinearProcess<Place, f64, U3> for Shared {
        type Coupling = U2;
        fn shared_step(&self, _input: &f64) -> Result<SharedStep<f64, U2, U3>, FilterError> {
            Ok(self.step.clone())
        }
        fn nonlinear_base<R: Rng + ?Sized>(
            &self,
            (mode, position): &Place,
            input: &f64,
            rng: &mut R,
        ) -> Result<Place, FilterError> {
            let jumps = rng.next_u32() < u32::MAX / 5;
            Ok((*mode != jumps, position.add_scalar(*input)))
        }
        fn couple(&self, (mode, position): &Place, increment: &Vector2<f64>) -> Place {
            (*mode, position + increment)
        }
        fn linear_offset(&self, previous: &Place, next: &Place, input: &f64) -> Result<Vector3<f64>, FilterError> {
            let drift = if next.0 { 0.1 } else { -0.1 };
            Ok(Vector3::new(drift, previous.1.x.sin() * 0.1, next.1.y.cos() * *input))
        }
    }

    impl MeasurementModel<(Place, Vector3<f64>)> for Shared {
        type Z = Vector2<f64>;
    }

    impl SharedLinearMeasurement<Place, f64, U3> for Shared {
        fn shared_observation(&self) -> Result<SharedObservation<f64, U2, U3>, FilterError> {
            Ok(self.observation.clone())
        }
        fn observation_offset(&self, (_, position): &Place) -> Result<Vector2<f64>, FilterError> {
            Ok(Vector2::new(position.x.sin(), position.x * position.y * 0.1))
        }
    }

    proptest! {
        /// Particle by particle, the filter is the one with a covariance per particle: same draws,
        /// means, weights, resampling and covariance, for a spread Sⁿ of any rank.
        #[test]
        fn sharing_the_covariance_changes_nothing(
            coupling in prop::array::uniform6(-1.0..1.0_f64),
            noise_root in prop::array::uniform4(-0.5..0.5_f64),
            noise_rank in 0..=2_usize,
            transition in prop::array::uniform9(-0.6..0.6_f64),
            matrix in prop::array::uniform6(-1.0..1.0_f64),
            seed in 0..1000_u128,
        ) {
            let mut noise_root = Matrix2::from_row_slice(&noise_root);
            for column in noise_rank..2 {
                noise_root.column_mut(column).fill(0.0);
            }
            let model = Shared {
                step: SharedStep {
                    coupling: Matrix2x3::from_row_slice(&coupling),
                    nonlinear_noise: noise_root * noise_root.transpose(),
                    transition: Matrix3::from_row_slice(&transition),
                    linear_noise: Matrix3::identity() * 0.05,
                },
                observation: SharedObservation {
                    matrix: Matrix2x3::from_row_slice(&matrix),
                    noise: Matrix2::new(0.3, 0.1, 0.1, 0.4),
                },
            };
            let covariance = Dense::new(Matrix3::new(1.0, 0.2, 0.0, 0.2, 0.5, 0.1, 0.0, 0.1, 0.8)).unwrap();
            let mut rng = Pcg64Mcg::new(seed);
            let starts: [(Place, Vector3<f64>); 50] = core::array::from_fn(|index| {
                let mut normal = || standard_normal::<f64, _>(&mut rng);
                ((index % 2 == 0, Vector2::new(normal(), normal())), Vector3::new(normal(), normal(), normal()))
            });
            let mut shared = SharedCovarianceParticleFilter::new(
                starts.map(|(nonlinear, linear)| Particle { state: Conditional { nonlinear, linear }, log_weight: 0.0 }),
                covariance.clone(),
                Pcg64Mcg::new(seed),
            )
            .unwrap();
            let mut separate = RaoBlackwellizedParticleFilter::new(
                starts.map(|(nonlinear, mean)| {
                    let linear = Kf::new(mean, covariance.clone()).unwrap();
                    Particle { state: Conditional { nonlinear, linear }, log_weight: 0.0 }
                }),
                Pcg64Mcg::new(seed),
            )
            .unwrap();
            for step in 0..8 {
                let measurement = Vector2::new(0.3, -0.2) * f64::from(step);
                shared.predict(&model, &0.1).unwrap();
                separate.predict(&PerParticle(&model), &0.1).unwrap();
                let report = shared.update(&model, &measurement).unwrap();
                let expected = separate.update(&PerParticle(&model), &measurement).unwrap();
                prop_assert_eq!(report.resampled(), expected.resampled());
                let difference = report.log_marginal_likelihood() - expected.log_marginal_likelihood();
                prop_assert!(difference.abs() < 1e-8, "{difference}");
                for (one, other) in shared.particles().iter().zip(separate.particles()) {
                    prop_assert_eq!(one.state.nonlinear.0, other.state.nonlinear.0);
                    prop_assert!((one.state.nonlinear.1 - other.state.nonlinear.1).norm() < 1e-8);
                    let belief = other.state.linear.belief();
                    prop_assert!((one.state.linear - belief.mean()).norm() < 1e-8);
                    prop_assert!((shared.covariance().dense() - belief.covariance().dense()).norm() < 1e-8);
                    prop_assert!((one.log_weight - other.log_weight).abs() < 1e-7);
                }
                let (mean, covariance) = shared.linear_mixture().unwrap();
                let (expected_mean, expected_covariance) = separate.linear_mixture().unwrap();
                prop_assert!((mean - expected_mean).norm() < 1e-8);
                prop_assert!((covariance - expected_covariance).norm() < 1e-7);
            }
        }
    }

    /// `OneMode` and `ModePosition` with shared matrices.
    struct SharedMode;

    impl ProcessModel<(usize, Vector2<f64>)> for SharedMode {
        type Input = f64;
    }

    impl SharedLinearProcess<usize, f64, U2> for SharedMode {
        type Coupling = U0;
        fn shared_step(&self, input: &f64) -> Result<SharedStep<f64, U0, U2>, FilterError> {
            let step = OneMode.linear_step(&0, &0, input)?;
            Ok(SharedStep::uncoupled(step.transition, step.noise))
        }
        fn nonlinear_base<R: Rng + ?Sized>(&self, mode: &usize, _: &f64, _: &mut R) -> Result<usize, FilterError> {
            // Mode 1 always fails.
            if *mode == 1 {
                Err(FilterError::Degenerate)
            } else {
                Ok(*mode)
            }
        }
        fn couple(&self, base: &usize, _increment: &nalgebra::OVector<f64, U0>) -> usize {
            *base
        }
        fn linear_offset(&self, previous: &usize, next: &usize, input: &f64) -> Result<Vector2<f64>, FilterError> {
            Ok(OneMode.linear_step(previous, next, input)?.offset)
        }
    }

    impl MeasurementModel<(usize, Vector2<f64>)> for SharedMode {
        type Z = Vector1<f64>;
    }

    impl SharedLinearMeasurement<usize, f64, U2> for SharedMode {
        fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U2>, FilterError> {
            let observation = ModePosition.linear_observation(&0)?;
            Ok(SharedObservation {
                matrix: observation.matrix,
                noise: observation.noise,
            })
        }
        fn observation_offset(&self, _mode: &usize) -> Result<Vector1<f64>, FilterError> {
            Ok(Vector1::zeros())
        }
    }

    #[test]
    fn shared_covariance_with_one_fixed_mode_is_the_kalman_filter() {
        let mut kalman = Kf::new(
            Vector2::new(0.0, 1.0),
            Dense::new(Matrix2::new(2.0, 0.3, 0.3, 1.0)).unwrap(),
        )
        .unwrap();
        let particle = Particle {
            state: Conditional {
                nonlinear: 0_usize,
                linear: *kalman.belief().mean(),
            },
            log_weight: 0.0,
        };
        let covariance = kalman.belief().covariance().clone();
        let mut filter =
            SharedCovarianceParticleFilter::new([(); 8].map(|()| particle.clone()), covariance, Pcg64Mcg::new(0))
                .unwrap();
        let step = OneMode.linear_step(&0, &0, &1.0).unwrap();
        let motion = LinearProcess::new(step.transition, step.offset, step.noise).unwrap();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5)).unwrap();
        for (acceleration, position) in [(0.1, 1.2), (0.0, 2.3), (-0.2, 3.1), (0.3, 4.4)] {
            filter.predict(&SharedMode, &acceleration).unwrap();
            kalman.predict(&motion, &Vector1::new(acceleration)).unwrap();
            let report = filter.update(&SharedMode, &Vector1::new(position)).unwrap();
            let expected = kalman.update(&sensor, &Vector1::new(position)).unwrap();
            let (mean, covariance) = filter.linear_mixture().unwrap();
            assert!((mean - kalman.belief().mean()).norm() < 1e-12);
            assert!((covariance - kalman.belief().covariance().dense()).norm() < 1e-12);
            assert!((report.log_marginal_likelihood() - expected.log_marginal_likelihood()).abs() < 1e-12);
            assert!(!report.resampled());
        }
        assert!((filter.probability(|mode| *mode == 0) - 1.0).abs() < 1e-12);
    }

    /// x⁺ = x + v + wⁿ, v⁺ = v + wˡ, z = x + C v + e, with any noises.
    #[derive(Clone, Copy)]
    struct Drifting {
        position_noise: f64,
        velocity_noise: f64,
        matrix: f64,
        measurement_noise: f64,
    }

    const DRIFTING: Drifting = Drifting {
        position_noise: POSITION_NOISE,
        velocity_noise: VELOCITY_NOISE,
        matrix: 0.0,
        measurement_noise: MEASUREMENT_NOISE,
    };

    impl ProcessModel<(Vector1<f64>, Vector1<f64>)> for Drifting {
        type Input = ();
    }

    impl SharedLinearProcess<Vector1<f64>, f64, U1> for Drifting {
        type Coupling = U1;
        fn shared_step(&self, _input: &()) -> Result<SharedStep<f64, U1, U1>, FilterError> {
            Ok(SharedStep {
                coupling: Matrix1::new(1.0),
                nonlinear_noise: Matrix1::new(self.position_noise),
                transition: Matrix1::new(1.0),
                linear_noise: Matrix1::new(self.velocity_noise),
            })
        }
        fn nonlinear_base<R: Rng + ?Sized>(
            &self,
            position: &Vector1<f64>,
            _input: &(),
            _rng: &mut R,
        ) -> Result<Vector1<f64>, FilterError> {
            Ok(*position)
        }
        fn couple(&self, base: &Vector1<f64>, increment: &Vector1<f64>) -> Vector1<f64> {
            base + increment
        }
        fn linear_offset(&self, _: &Vector1<f64>, _: &Vector1<f64>, (): &()) -> Result<Vector1<f64>, FilterError> {
            Ok(Vector1::zeros())
        }
    }

    impl MeasurementModel<(Vector1<f64>, Vector1<f64>)> for Drifting {
        type Z = Vector1<f64>;
    }

    impl SharedLinearMeasurement<Vector1<f64>, f64, U1> for Drifting {
        fn shared_observation(&self) -> Result<SharedObservation<f64, U1, U1>, FilterError> {
            Ok(SharedObservation {
                matrix: Matrix1::new(self.matrix),
                noise: Matrix1::new(self.measurement_noise),
            })
        }
        fn observation_offset(&self, position: &Vector1<f64>) -> Result<Vector1<f64>, FilterError> {
            Ok(*position)
        }
    }

    type Drifters<const N: usize> = SharedCovarianceParticleFilter<
        f64,
        Vector1<f64>,
        U1,
        Dense<f64, U1>,
        [MeanParticle<f64, Vector1<f64>, U1>; N],
        Pcg64Mcg,
    >;

    /// Particles `(position, log weight)`, each with xˡ ~ N(position, 1).
    fn drifters<const N: usize>(particles: [(f64, f64); N]) -> Drifters<N> {
        let particles = particles.map(|(position, log_weight)| Particle {
            state: Conditional {
                nonlinear: Vector1::new(position),
                linear: Vector1::new(position),
            },
            log_weight,
        });
        SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(1.0)).unwrap(), Pcg64Mcg::new(1))
            .unwrap()
    }

    /// Over trajectories drawn from the model, the velocity's normalized squared error averages to
    /// its dimension: the shared covariance and the spread of the means say how large the errors are.
    #[test]
    fn shared_covariance_is_consistent() {
        const PARTICLES: usize = 400;
        let (runs, steps) = (200_u32, 15_u32);
        let mut total = 0.0;
        for seed in 0..runs {
            let mut rng = Pcg64Mcg::new(u128::from(seed));
            let mut normal = |variance: f64| variance.sqrt() * standard_normal::<f64, _>(&mut rng);
            let (mut position, mut velocity) = (normal(0.5), 1.0 + normal(0.5));
            let particles: [_; PARTICLES] = core::array::from_fn(|_| Particle {
                state: Conditional {
                    nonlinear: Vector1::new(normal(0.5)),
                    linear: Vector1::new(1.0),
                },
                log_weight: 0.0,
            });
            let covariance = Dense::new(Matrix1::new(0.5)).unwrap();
            let mut filter =
                SharedCovarianceParticleFilter::new(particles, covariance, Pcg64Mcg::new(u128::from(seed) << 32))
                    .unwrap();
            for _ in 0..steps {
                position += velocity + normal(POSITION_NOISE);
                velocity += normal(VELOCITY_NOISE);
                filter.predict(&DRIFTING, &()).unwrap();
                filter
                    .update(&DRIFTING, &Vector1::new(position + normal(MEASUREMENT_NOISE)))
                    .unwrap();
            }
            let (mean, covariance) = filter.linear_mixture().unwrap();
            total += (velocity - mean.x).powi(2) / covariance.x;
        }
        // The mean of 200 values of χ²₁ is 1 ± 0.1, so this is ± 2.6 standard deviations.
        let average = total / f64::from(runs);
        assert!((average - 1.0).abs() < 0.26, "{average}");
    }

    /// A linear model of xⁿ ∈ ℝ² and xˡ ∈ ℝ³ in which every term couples the two: xⁿ⁺ = xⁿ + Aⁿ xˡ + wⁿ,
    /// xˡ⁺ = B xⁿ + Aˡ xˡ + wˡ, z = D xⁿ + C xˡ + e.
    struct FullyLinear {
        step: SharedStep<f64, U2, U3>,
        offset_matrix: Matrix3x2<f64>,
        observation: SharedObservation<f64, U2, U3>,
        nonlinear_observation: Matrix2<f64>,
    }

    impl ProcessModel<(Vector2<f64>, Vector3<f64>)> for FullyLinear {
        type Input = ();
    }

    impl SharedLinearProcess<Vector2<f64>, f64, U3> for FullyLinear {
        type Coupling = U2;
        fn shared_step(&self, _input: &()) -> Result<SharedStep<f64, U2, U3>, FilterError> {
            Ok(self.step.clone())
        }
        fn nonlinear_base<R: Rng + ?Sized>(
            &self,
            nonlinear: &Vector2<f64>,
            _input: &(),
            _rng: &mut R,
        ) -> Result<Vector2<f64>, FilterError> {
            Ok(*nonlinear)
        }
        fn couple(&self, base: &Vector2<f64>, increment: &Vector2<f64>) -> Vector2<f64> {
            base + increment
        }
        fn linear_offset(
            &self,
            previous: &Vector2<f64>,
            _next: &Vector2<f64>,
            _input: &(),
        ) -> Result<Vector3<f64>, FilterError> {
            Ok(self.offset_matrix * previous)
        }
    }

    impl MeasurementModel<(Vector2<f64>, Vector3<f64>)> for FullyLinear {
        type Z = Vector2<f64>;
    }

    impl SharedLinearMeasurement<Vector2<f64>, f64, U3> for FullyLinear {
        fn shared_observation(&self) -> Result<SharedObservation<f64, U2, U3>, FilterError> {
            Ok(self.observation.clone())
        }
        fn observation_offset(&self, nonlinear: &Vector2<f64>) -> Result<Vector2<f64>, FilterError> {
            Ok(self.nonlinear_observation * nonlinear)
        }
    }

    impl FullyLinear {
        fn new() -> Self {
            Self {
                step: SharedStep {
                    coupling: Matrix2x3::new(1.0, 0.3, 0.0, -0.2, 0.8, 0.5),
                    nonlinear_noise: Matrix2::new(0.2, 0.05, 0.05, 0.1),
                    transition: Matrix3::new(0.9, 0.1, 0.0, 0.0, 0.95, 0.2, -0.1, 0.0, 0.9),
                    linear_noise: Matrix3::identity() * 0.05,
                },
                offset_matrix: Matrix3x2::new(0.1, 0.0, -0.1, 0.1, 0.0, 0.05),
                observation: SharedObservation {
                    matrix: Matrix2x3::new(0.5, 0.0, 0.3, 0.0, -0.4, 1.0),
                    noise: Matrix2::new(0.5, 0.1, 0.1, 0.4),
                },
                nonlinear_observation: Matrix2::new(1.0, 0.2, 0.0, 1.0),
            }
        }

        /// The same model on the joint state (xⁿ, xˡ) ∈ ℝ⁵, for a Kalman filter.
        fn joint(&self) -> (LinearProcess<f64, U5, U1>, LinearMeasurement<f64, U2, U5>) {
            let mut transition = Matrix5::identity();
            transition.fixed_view_mut::<2, 3>(0, 2).copy_from(&self.step.coupling);
            transition.fixed_view_mut::<3, 2>(2, 0).copy_from(&self.offset_matrix);
            transition.fixed_view_mut::<3, 3>(2, 2).copy_from(&self.step.transition);
            let noise = block_diagonal(&self.step.nonlinear_noise, &self.step.linear_noise);
            let mut matrix = SMatrix::<f64, 2, 5>::zeros();
            matrix
                .fixed_view_mut::<2, 2>(0, 0)
                .copy_from(&self.nonlinear_observation);
            matrix.fixed_view_mut::<2, 3>(0, 2).copy_from(&self.observation.matrix);
            (
                LinearProcess::new(transition, Vector5::zeros(), noise).unwrap(),
                LinearMeasurement::new(matrix, self.observation.noise).unwrap(),
            )
        }
    }

    fn block_diagonal(nonlinear: &Matrix2<f64>, linear: &Matrix3<f64>) -> Matrix5<f64> {
        let mut joint = Matrix5::zeros();
        joint.fixed_view_mut::<2, 2>(0, 0).copy_from(nonlinear);
        joint.fixed_view_mut::<3, 3>(2, 2).copy_from(linear);
        joint
    }

    /// On a linear model the exact posterior of (xⁿ, xˡ) is a Kalman filter's over the joint state, which
    /// samples nothing and has no coupled increment. The particles' joint mean and covariance, cross
    /// terms included, and the evidence are the same up to sampling error.
    #[test]
    fn shared_covariance_matches_the_exact_joint_kalman_filter() {
        const PARTICLES: usize = 50_000;
        let model = FullyLinear::new();
        let (motion, sensor) = model.joint();
        let linear_mean = Vector3::new(0.5, -0.3, 0.2);
        let linear_covariance = Matrix3::new(1.0, 0.2, 0.0, 0.2, 0.5, 0.1, 0.0, 0.1, 0.8);
        let mut kalman = Kf::new(
            Vector5::new(0.0, 0.0, linear_mean.x, linear_mean.y, linear_mean.z),
            Dense::new(block_diagonal(&Matrix2::identity(), &linear_covariance)).unwrap(),
        )
        .unwrap();
        let mut rng = Pcg64Mcg::new(9);
        let particles: std::vec::Vec<_> = (0..PARTICLES)
            .map(|_| Particle {
                state: Conditional {
                    nonlinear: Vector2::from_fn(|_, _| standard_normal::<f64, _>(&mut rng)),
                    linear: linear_mean,
                },
                log_weight: 0.0,
            })
            .collect();
        let mut filter =
            SharedCovarianceParticleFilter::new(particles, Dense::new(linear_covariance).unwrap(), Pcg64Mcg::new(5))
                .unwrap();
        let (mut evidence, mut exact_evidence, mut resampled) = (0.0, 0.0, false);
        for measurement in [(0.8, -0.5), (1.6, 0.1), (1.0, 0.9), (2.2, 0.2), (1.9, 1.0)] {
            let measurement = Vector2::new(measurement.0, measurement.1);
            filter.predict(&model, &()).unwrap();
            kalman.predict(&motion, &Vector1::zeros()).unwrap();
            let report = filter.update(&model, &measurement).unwrap();
            evidence += report.log_marginal_likelihood();
            resampled |= report.resampled();
            exact_evidence += kalman.update(&sensor, &measurement).unwrap().log_marginal_likelihood();
        }
        assert!(resampled);

        let joint = |state: &Conditional<Vector2<f64>, Vector3<f64>>| {
            let (nonlinear, linear) = (state.nonlinear, state.linear);
            Vector5::new(nonlinear.x, nonlinear.y, linear.x, linear.y, linear.z)
        };
        let weighted = || {
            let particles = filter.particles().iter();
            particles.map(|particle| (joint(&particle.state), particle.log_weight.exp()))
        };
        let mean: Vector5<f64> = weighted().map(|(state, weight)| state * weight).sum();
        // Pˡ is the covariance of xˡ given a particle. The spread of the particles adds the rest.
        let within = block_diagonal(&Matrix2::zeros(), &filter.covariance().dense());
        let spread: Matrix5<f64> = weighted()
            .map(|(state, weight)| (state - mean) * (state - mean).transpose() * weight)
            .sum();
        let (exact, exact_covariance) = (kalman.belief().mean(), kalman.belief().covariance().dense());
        assert!((mean - exact).norm() < 0.03, "{mean} vs {exact}");
        let covariance = within + spread;
        assert!(
            (covariance - exact_covariance).norm() < 0.03,
            "{covariance} vs {exact_covariance}"
        );
        assert!(
            (evidence - exact_evidence).abs() < 0.03,
            "{evidence} vs {exact_evidence}"
        );
    }

    #[test]
    fn shared_covariance_failures_leave_the_belief_unchanged() {
        let mut filter = drifters([(0.0, 0.0), (1.0, 0.0)]);
        let before = filter.belief().clone();
        let bad = |change: fn(&mut Drifting)| {
            let mut model = DRIFTING;
            change(&mut model);
            model
        };
        // An indefinite Qⁿ is refused although Sⁿ = 1 − 0.5 is positive.
        let indefinite = bad(|model| model.position_noise = -0.5);
        assert_eq!(filter.predict(&indefinite, &()), Err(FilterError::NotPositiveDefinite));
        for model in [
            bad(|model| model.position_noise = f64::NAN),
            bad(|model| model.velocity_noise = f64::NAN),
        ] {
            assert_eq!(filter.predict(&model, &()), Err(FilterError::NonFinite));
        }
        // Bad matrices are refused before any particle draws a random number.
        assert_eq!(filter.rng, Pcg64Mcg::new(1));
        for model in [
            bad(|model| model.matrix = f64::NAN),
            bad(|model| model.measurement_noise = f64::INFINITY),
        ] {
            assert_eq!(
                filter.update(&model, &Vector1::new(0.0)).err(),
                Some(FilterError::NonFinite)
            );
        }
        for measurement in [f64::NAN, f64::INFINITY] {
            let update = filter.update(&DRIFTING, &Vector1::new(measurement));
            assert_eq!(update.err(), Some(FilterError::NonFinite));
        }
        let indefinite = bad(|model| model.measurement_noise = -3.0);
        assert_eq!(
            filter.update(&indefinite, &Vector1::new(0.0)).err(),
            Some(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter.belief(), &before);
        assert_eq!(
            filter.with_resample_threshold(f64::NAN).err(),
            Some(FilterError::InvalidArgument)
        );

        // The model fails for the second particle only, after the first has moved.
        let particles = [0_usize, 1].map(|mode| Particle {
            state: Conditional {
                nonlinear: mode,
                linear: Vector2::zeros(),
            },
            log_weight: 0.0,
        });
        let covariance = Dense::new(Matrix2::identity()).unwrap();
        let mut filter = SharedCovarianceParticleFilter::new(particles, covariance, Pcg64Mcg::new(0)).unwrap();
        let before = filter.belief().clone();
        assert_eq!(filter.predict(&SharedMode, &0.0), Err(FilterError::Degenerate));
        assert_eq!(filter.belief(), &before);
    }

    #[test]
    fn shared_covariance_needs_usable_particles() {
        let new = |means: std::vec::Vec<f64>| {
            let particles: std::vec::Vec<MeanParticle<f64, usize, U1>> = means
                .into_iter()
                .map(|mean| Particle {
                    state: Conditional {
                        nonlinear: 0,
                        linear: Vector1::new(mean),
                    },
                    log_weight: 0.0,
                })
                .collect();
            SharedCovarianceParticleFilter::new(particles, Dense::new(Matrix1::new(1.0)).unwrap(), Pcg64Mcg::new(0))
                .err()
        };
        assert_eq!(new(std::vec![]), Some(FilterError::Degenerate));
        assert_eq!(new(std::vec![0.0, f64::NAN]), Some(FilterError::NonFinite));
        assert_eq!(new(std::vec![0.0]), None);
    }

    #[test]
    fn shared_covariance_rules_out_impossibly_distant_particles() {
        for matrix in [0.0, 1.0] {
            let model = Drifting { matrix, ..DRIFTING };
            let mut filter = drifters([(0.5, 0.0), (1e200, 0.0)])
                .with_resample_threshold(0.0)
                .unwrap();
            let mut alone = drifters([(0.5, 0.0)]).with_resample_threshold(0.0).unwrap();
            let distant = filter.particles()[1].state.clone();
            filter.update(&model, &Vector1::new(0.0)).unwrap();
            alone.update(&model, &Vector1::new(0.0)).unwrap();
            assert_eq!(filter.particles()[0].state, alone.particles()[0].state);
            assert_eq!(filter.particles()[1].state, distant);
            assert_eq!(filter.particles()[1].log_weight, f64::NEG_INFINITY);
            assert_eq!(filter.linear_mixture(), alone.linear_mixture());
            assert_eq!(filter.estimate(), alone.estimate());
        }
        let mut filter = drifters([(-1e200, 0.0), (1e200, 0.0)]);
        let before = filter.belief().clone();
        assert_eq!(
            filter.update(&DRIFTING, &Vector1::new(0.0)).err(),
            Some(FilterError::Degenerate)
        );
        assert_eq!(filter.belief(), &before);
    }
}
