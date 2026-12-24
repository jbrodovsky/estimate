//! Sampling filters: the bootstrap / SIR particle filter.
//!
//! A particle filter represents the belief by weighted samples $\lbrace (x^i, w^i) \rbrace$, so it
//! can carry any posterior, including one with several modes. It needs only two capabilities
//! from the models: a sampler for the process ([`SampleProcess`]) and a likelihood for the
//! measurement ([`Likelihood`]).
//!
//! ```math
//! \begin{aligned}
//! \text{predict:}\quad & x_k^i \sim p(\cdot \mid x_{k-1}^i, u_k) \\
//! \text{update:}\quad & \log w_k^i = \log w_{k-1}^i + \log p(z_k \mid x_k^i) - \log p(z_k \mid z_{1:k-1}) \\
//! \text{evidence:}\quad & \log p(z_k \mid z_{1:k-1})
//!   = \log \textstyle\sum_i w_{k-1}^i \, p(z_k \mid x_k^i) \\
//! \text{resample when:}\quad & N_{\text{eff}} = 1 \big/ \textstyle\sum_i (w^i)^2
//!   < \text{threshold} \cdot N
//! \end{aligned}
//! ```
//!
//! - **Log weights.** Weights are kept as $\log w^i$, normalized after every update with
//!   log-sum-exp, so long runs never underflow.
//! - **Storage** is a separate axis from the state dimension: any `S` that is
//!   `AsRef<[Particle]> + AsMut<[Particle]> + Clone`. A fixed-size array
//!   ([`ParticleArray`]) needs no allocator; a caller's own `Vec<Particle<X, T>>` works too.
//! - **Randomness.** The filter owns its random number generator `R: rand_core::Rng`, because
//!   [`Predict`] and resampling need randomness and the traits take none. Seed it for
//!   reproducible runs.
//! - **Resampling** schemes are in [`Resampling`]; systematic is the default.
//!
//! # Examples
//!
//! A random walk observed directly, with 200 particles in a fixed-size array:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::filter::{Estimate, Predict, Update, UpdateReport};
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::particle::{Particle, ParticleArray, ParticleFilter};
//! use nalgebra::{Matrix1, Vector1};
//! use rand_pcg::Pcg64Mcg;
//!
//! // x' = x + w, w ~ N(0, 0.1); z = x + v, v ~ N(0, 0.5).
//! let motion = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.1))?;
//! let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?;
//!
//! // Start spread uniformly over [-2, 2).
//! let particles: ParticleArray<Vector1<f64>, 200> =
//!     core::array::from_fn(|index| Particle::new(Vector1::new(-2.0 + 0.02 * index as f64)));
//! let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(1))?;
//!
//! let mut log_evidence = 0.0;
//! for measurement in [0.9, 1.1, 1.0, 0.95] {
//!     filter.predict(&motion, &Vector1::new(0.0))?;
//!     log_evidence += filter.update(&sensor, &Vector1::new(measurement))?.log_marginal_likelihood();
//! }
//! assert!((filter.estimate()?.x - 1.0).abs() < 0.3);
//! assert!(log_evidence < 0.0);
//! # Ok::<(), FilterError>(())
//! ```

use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, RealField};
use rand_core::Rng;

use crate::FilterError;
use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use crate::manifold::{Manifold, MeanOptions, weighted_mean};
use crate::model::{Likelihood, SampleProcess, uniform, uniform_open_closed};

/// One weighted sample $(x^i, \log w^i)$.
///
/// The filter keeps the log weights normalized, $\sum_i w^i = 1$. A particle built with
/// [`Particle::new`] has $\log w = 0$; [`ParticleFilter::new`] normalizes whatever it is given.
///
/// # Examples
///
/// ```
/// use estimate::particle::Particle;
/// use nalgebra::Vector2;
///
/// let particle = Particle { state: Vector2::new(1.0, 2.0), log_weight: -0.5_f64 };
/// assert_eq!(particle.state.x, 1.0);
/// assert_eq!(Particle::new(Vector2::new(0.0_f64, 0.0)).log_weight, 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Particle<X, T> {
    /// The sample $x^i$.
    pub state: X,
    /// Its log weight $\log w^i$.
    pub log_weight: T,
}

impl<X: Manifold> Particle<X, X::Scalar>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// A particle with log weight zero (weight one, before normalization).
    ///
    /// # Arguments
    ///
    /// * `state` - The sample $x^i$.
    ///
    /// # Returns
    ///
    /// The particle $(x^i, \log w^i = 0)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::particle::Particle;
    ///
    /// use nalgebra::Vector1;
    ///
    /// let particle = Particle::new(Vector1::new(3.0));
    /// assert_eq!((particle.state.x, particle.log_weight), (3.0, 0.0));
    /// ```
    pub fn new(state: X) -> Self {
        Self {
            state,
            log_weight: nalgebra::zero(),
        }
    }
}

/// Fixed-capacity particle storage: an array of `N` particles, with no allocator.
///
/// # Examples
///
/// ```
/// use estimate::particle::{Particle, ParticleArray};
/// use nalgebra::Vector1;
///
/// let particles: ParticleArray<Vector1<f64>, 4> = [Particle::new(Vector1::new(0.0)); 4];
/// assert_eq!(particles.len(), 4);
/// ```
pub type ParticleArray<X, const N: usize> = [Particle<X, <X as Manifold>::Scalar>; N];

/// How the particle filter draws a new, equally weighted set from a weighted one.
///
/// Every scheme selects particle $i$ $N w^i$ times in expectation and resets the weights to
/// $1/N$. They differ in the variance of the copy counts:
///
/// | Scheme        | Draws                                          | Cost          | Copies of $i$                           |
/// |---------------|------------------------------------------------|---------------|-----------------------------------------|
/// | `Systematic`  | one $u \sim \mathcal{U}[0, 1)$, points $(j + u)/N$ | $O(N)$    | $\lfloor N w^i \rfloor$ or $\lceil N w^i \rceil$ |
/// | `Stratified`  | one $u_j$ per stratum, points $(j + u_j)/N$    | $O(N)$        | within 1 of $N w^i$ per stratum          |
/// | `Multinomial` | $N$ independent uniforms                        | $O(N)$        | binomial, the highest variance          |
/// | `Residual`    | $\lfloor N w^i \rfloor$ copies, then systematic on the rest | $O(N)$ | at least $\lfloor N w^i \rfloor$    |
///
/// Multinomial is $O(N)$ here because the sorted uniforms are generated directly, from the top
/// down, as products of $u^{1/k}$.
///
/// # Examples
///
/// ```
/// use estimate::particle::Resampling;
///
/// assert_eq!(Resampling::default(), Resampling::Systematic);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Resampling {
    /// One uniform offset shared by $N$ evenly spaced points.
    ///
    /// The default: the lowest variance for its cost.
    #[default]
    Systematic,
    /// One uniform draw in each of the $N$ strata $[j/N, (j+1)/N)$.
    Stratified,
    /// $N$ independent draws from the weights.
    Multinomial,
    /// The integer part of $N w^i$ deterministically, then the remainders.
    ///
    /// The remaining slots are filled by systematic resampling on $N w^i - \lfloor N w^i \rfloor$.
    Residual,
}

/// What a particle filter update reports.
///
/// ```math
/// \log p(z_k \mid z_{1:k-1}) = \log \textstyle\sum_i w_{k-1}^i \, p(z_k \mid x_k^i),
/// \qquad N_{\text{eff}} = 1 \big/ \textstyle\sum_i (w_k^i)^2
/// ```
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Update, UpdateReport};
/// use estimate::model::LinearMeasurement;
/// use estimate::particle::{Particle, ParticleFilter};
/// use nalgebra::{Matrix1, Vector1};
/// use rand_pcg::Pcg64Mcg;
///
/// let particles = [Particle::new(Vector1::new(-1.0)), Particle::new(Vector1::new(1.0))];
/// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// let report = filter.update(&sensor, &Vector1::new(1.0))?;
/// assert!(report.effective_sample_size() < 2.0);
/// assert!(report.log_marginal_likelihood() < 0.0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParticleReport<T> {
    pub(crate) log_likelihood: T,
    pub(crate) effective_sample_size: T,
    pub(crate) effective_fraction: T,
    pub(crate) resampled: bool,
}

impl<T: RealField> ParticleReport<T> {
    /// The effective sample size after weighting, before any resampling.
    ///
    /// ```math
    /// N_{\text{eff}} = 1 \big/ \textstyle\sum_i (w^i)^2
    /// ```
    ///
    /// # Returns
    ///
    /// $N_{\text{eff}} \in [1, N]$: $N$ for equal weights, $1$ when one particle has all of it.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::Update;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::{Matrix1, Vector1};
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [Particle::new(Vector1::new(0.0)), Particle::new(Vector1::new(0.0))];
    /// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// // Identical particles get identical weights.
    /// let report = filter.update(&sensor, &Vector1::new(3.0))?;
    /// assert!((report.effective_sample_size() - 2.0_f64).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn effective_sample_size(&self) -> T {
        self.effective_sample_size.clone()
    }

    /// The effective sample size as a fraction of the number of particles.
    ///
    /// ```math
    /// N_{\text{eff}} / N
    /// ```
    ///
    /// One low value is ordinary: resampling is there to repair it. Low values at every update mean
    /// that a few particles carry the whole estimate. Read it here and not from the filter, whose
    /// weights are equal again after resampling.
    ///
    /// # Returns
    ///
    /// $N_{\text{eff}} / N \in [1/N, 1]$, after weighting and before any resampling.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::Update;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::{Matrix1, Vector1};
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [-9.0, -8.0, 8.0, 9.0].map(|position| Particle::new(Vector1::new(position)));
    /// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// // The measurement rules out two of the four particles.
    /// let report = filter.update(&sensor, &Vector1::new(8.5))?;
    /// assert!((report.effective_fraction() - 0.5_f64).abs() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn effective_fraction(&self) -> T {
        self.effective_fraction.clone()
    }

    /// Whether this update resampled the particles.
    ///
    /// # Returns
    ///
    /// `true` if $N_{\text{eff}}$ fell below the threshold and the particles were resampled.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::Update;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::{Matrix1, Vector1};
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [-5.0, -4.0, 5.0].map(|position| Particle::new(Vector1::new(position)));
    /// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// // The measurement all but rules out two particles, so N_eff ≈ 1 < 0.5 · 3.
    /// assert!(filter.update(&sensor, &Vector1::new(5.0))?.resampled());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn resampled(&self) -> bool {
        self.resampled
    }
}

impl<T: RealField> UpdateReport for ParticleReport<T> {
    type Scalar = T;

    fn log_marginal_likelihood(&self) -> T {
        self.log_likelihood.clone()
    }
}

/// A bootstrap / SIR particle filter on any manifold.
///
/// `X` is the state, `S` the particle storage ([`ParticleArray`], `Vec<Particle<X, T>>` or any
/// `AsRef<[Particle]> + AsMut<[Particle]> + Clone`), and `R` the random number generator the
/// filter owns. It implements [`Predict<P>`](Predict) for every `P: SampleProcess<X>` and
/// [`Update<H>`](Update) for every `H: Likelihood<X>`, so every Gaussian model works unchanged
/// through the blanket impls.
///
/// Predict and update compute into a copy of the particles and commit last, so on `Err` the
/// particles and weights are unchanged. The random number generator has still advanced.
///
/// # Examples
///
/// Global localization on a circle: a heading sensor that cannot tell $\theta$ from
/// $\theta + \pi$ leaves two modes, which no Gaussian filter can represent.
///
/// ```
/// use core::f64::consts::PI;
/// use estimate::FilterError;
/// use estimate::filter::{Filter, Update};
/// use estimate::manifold::so2::So2;
/// use estimate::model::{Likelihood, MeasurementModel};
/// use estimate::particle::{Particle, ParticleArray, ParticleFilter};
/// use rand_pcg::Pcg64Mcg;
///
/// /// Measures cos 2θ, which is the same at θ and θ + π.
/// struct DoubleAngle;
/// impl MeasurementModel<So2<f64>> for DoubleAngle {
///     type Z = f64;
/// }
/// impl Likelihood<So2<f64>> for DoubleAngle {
///     type Scalar = f64;
///     fn log_likelihood(&self, heading: &So2<f64>, z: &f64) -> Result<f64, FilterError> {
///         let residual = z - (2.0 * heading.radians()).cos();
///         Ok(-0.5 * residual * residual / 0.01)
///     }
/// }
///
/// let particles: ParticleArray<So2<f64>, 360> =
///     core::array::from_fn(|index| Particle::new(So2::from_degrees(index as f64)));
/// let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(9))?;
/// filter.update(&DoubleAngle, &1.0)?; // cos 2θ = 1: θ = 0 or π.
///
/// let near = |target: f64| {
///     filter.belief().iter().filter(|p| (p.state.radians() - target).abs() < 0.3).count()
/// };
/// assert!(near(0.0) > 50 && near(PI).max(near(-PI)) > 50);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug)]
pub struct ParticleFilter<X: Manifold, S, R>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    particles: S,
    rng: R,
    resampling: Resampling,
    resample_threshold: X::Scalar,
    mean_options: MeanOptions<X::Scalar>,
    state: PhantomData<fn() -> X>,
}

impl<T, X, S, R> ParticleFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[Particle<X, T>]> + AsMut<[Particle<X, T>]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// A particle filter from an initial set of particles.
    ///
    /// The log weights are normalized here, so equal weights can be given as all zeros
    /// ([`Particle::new`]). Resampling defaults to [`Resampling::Systematic`] when
    /// $N_{\text{eff}} < 0.5 N$, and the point estimate to [`MeanOptions::default`].
    ///
    /// # Arguments
    ///
    /// * `particles` - The initial particles; at least one.
    /// * `rng` - The random number generator, owned by the filter.
    ///
    /// # Returns
    ///
    /// The filter, with normalized weights.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no particles or every weight is zero,
    /// and [`FilterError::NonFinite`] if a state or log weight is NaN (or a log weight is $+\infty$).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::filter::Filter;
    /// use estimate::particle::{Particle, ParticleFilter};
    /// use nalgebra::Vector1;
    /// use rand_pcg::Pcg64Mcg;
    ///
    /// let particles = [Particle::new(Vector1::new(0.0)), Particle::new(Vector1::new(1.0))];
    /// let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert!((filter.belief()[0].log_weight - 0.5_f64.ln()).abs() < 1e-12);
    ///
    /// let none: [Particle<Vector1<f64>, f64>; 0] = [];
    /// assert_eq!(ParticleFilter::new(none, Pcg64Mcg::new(0)).unwrap_err(), FilterError::Degenerate);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mut particles: S, rng: R) -> Result<Self, FilterError> {
        for particle in particles.as_ref() {
            check_state(&particle.state)?;
        }
        normalize(particles.as_mut())?;
        Ok(Self {
            particles,
            rng,
            resampling: Resampling::default(),
            resample_threshold: nalgebra::convert(0.5),
            mean_options: MeanOptions::default(),
            state: PhantomData,
        })
    }

    /// Sets the resampling scheme.
    ///
    /// # Arguments
    ///
    /// * `resampling` - The scheme used whenever the filter resamples.
    ///
    /// # Returns
    ///
    /// The filter, resampling with `resampling`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::particle::{Particle, ParticleFilter, Resampling};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [Particle::new(Vector1::new(0.0)); 8];
    /// let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?.with_resampling(Resampling::Residual);
    /// assert_eq!(filter.resampling(), Resampling::Residual);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub const fn with_resampling(mut self, resampling: Resampling) -> Self {
        self.resampling = resampling;
        self
    }

    /// Sets when to resample: after an update with $N_{\text{eff}} < \text{threshold} \cdot N$.
    ///
    /// `0` or less never resamples; `1` or more resamples after every update, even when the weights
    /// are equal. The default is `0.5`. NaN is not a threshold: every update then fails with
    /// [`FilterError::InvalidArgument`].
    ///
    /// # Arguments
    ///
    /// * `threshold` - The fraction of $N$ below which $N_{\text{eff}}$ triggers resampling.
    ///
    /// # Returns
    ///
    /// The filter, with the new threshold.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [Particle::new(Vector1::new(0.0)); 8];
    /// let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?.with_resample_threshold(0.3);
    /// assert_eq!(filter.resample_threshold(), 0.3);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_resample_threshold(mut self, threshold: T) -> Self {
        self.resample_threshold = threshold;
        self
    }

    /// Sets how the weighted manifold mean behind [`Estimate::estimate`] converges.
    ///
    /// # Arguments
    ///
    /// * `options` - The [`MeanOptions`] for [`weighted_mean`].
    ///
    /// # Returns
    ///
    /// The filter, with the new mean options.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::manifold::MeanOptions;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let options = MeanOptions { tolerance: 1e-12, max_iterations: 50 };
    /// let particles = [Particle::new(Vector1::new(0.0)); 8];
    /// let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?.with_mean_options(options);
    /// assert_eq!(filter.mean_options(), &options);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_mean_options(mut self, options: MeanOptions<T>) -> Self {
        self.mean_options = options;
        self
    }

    /// The resampling scheme.
    ///
    /// # Returns
    ///
    /// The scheme used whenever the filter resamples.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::particle::{Particle, ParticleFilter, Resampling};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = ParticleFilter::new([Particle::new(Vector1::new(0.0))], Pcg64Mcg::new(0))?;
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
    /// The fraction below which $N_{\text{eff}} / N$ triggers resampling.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = ParticleFilter::new([Particle::new(Vector1::new(0.0))], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.resample_threshold(), 0.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn resample_threshold(&self) -> T {
        self.resample_threshold.clone()
    }

    /// The settings of the weighted manifold mean behind [`Estimate::estimate`].
    ///
    /// # Returns
    ///
    /// The tolerance and iteration bound.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let filter = ParticleFilter::new([Particle::new(Vector1::new(0.0))], Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.mean_options().max_iterations, 20);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn mean_options(&self) -> &MeanOptions<T> {
        &self.mean_options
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
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [Particle::new(Vector1::new(0.0)); 10];
    /// let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert!((filter.effective_sample_size() - 10.0_f64).abs() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn effective_sample_size(&self) -> T {
        effective_sample_size(self.particles.as_ref())
    }

    /// The state of the highest-weight particle: a cheap, mode-seeking point estimate.
    ///
    /// Unlike the mean, it is always one of the samples, so it stays on one mode of a
    /// multimodal posterior.
    ///
    /// # Returns
    ///
    /// The $x^i$ with the largest $w^i$; the first one on a tie.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no particles, which [`new`](Self::new) rules
    /// out.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::particle::{Particle, ParticleFilter};
    /// # use nalgebra::Vector1;
    /// # use rand_pcg::Pcg64Mcg;
    /// let particles = [
    ///     Particle { state: Vector1::new(1.0), log_weight: 0.0 },
    ///     Particle { state: Vector1::new(2.0), log_weight: 1.0 },
    /// ];
    /// let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0))?;
    /// assert_eq!(filter.highest_weight_state()?, &Vector1::new(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn highest_weight_state(&self) -> Result<&X, FilterError> {
        highest_weight(self.particles.as_ref()).map(|particle| &particle.state)
    }
}

impl<X: Manifold, S, R> Filter for ParticleFilter<X, S, R>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    type State = X;
    type Belief = S;

    fn belief(&self) -> &S {
        &self.particles
    }
}

impl<T, X, S, R> Estimate for ParticleFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[Particle<X, T>]> + AsMut<[Particle<X, T>]> + Clone,
    R: Rng,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// x̂ = mean_𝓜 {(xⁱ, wⁱ)}, started from the highest-weight particle.
    ///
    /// Particles of weight zero are left out. A zero weight does not remove an offset that overflows
    /// from the sum: 0 · ∞ is a NaN.
    fn estimate(&self) -> Result<X, FilterError> {
        let particles = self.particles.as_ref();
        let start = highest_weight(particles)?;
        let points = particles
            .iter()
            .map(|particle| (&particle.state, particle.log_weight.clone().exp()))
            .filter(|(_, weight)| *weight > T::zero());
        Ok(weighted_mean(&start.state, &points, &self.mean_options)?)
    }
}

impl<T, X, S, R, P> Predict<P> for ParticleFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[Particle<X, T>]> + AsMut<[Particle<X, T>]> + Clone,
    R: Rng,
    P: SampleProcess<X>,
    DefaultAllocator: Allocator<X::Dim>,
{
    /// xᵢ ~ p(· | xᵢ, u) for every particle; weights unchanged.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let mut moved = self.particles.clone();
        for particle in moved.as_mut() {
            let next = model.sample(&particle.state, input, &mut self.rng)?;
            check_state(&next)?;
            particle.state = next;
        }
        self.particles = moved;
        Ok(())
    }
}

impl<T, X, S, R, H> Update<H> for ParticleFilter<X, S, R>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    S: AsRef<[Particle<X, T>]> + AsMut<[Particle<X, T>]> + Clone,
    R: Rng,
    H: Likelihood<X, Scalar = T>,
    DefaultAllocator: Allocator<X::Dim>,
{
    type Report = ParticleReport<T>;

    /// log wᵢ += log p(z | xᵢ), normalize, then resample if N_eff < threshold · N.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<ParticleReport<T>, FilterError> {
        let mut weighted = self.particles.clone();
        for particle in weighted.as_mut() {
            let log_likelihood = model.log_likelihood(&particle.state, measurement)?;
            // −∞ is an impossible measurement for this particle; NaN and +∞ are errors.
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

/// Draws an equally weighted particle set from a weighted one.
///
/// Each scheme selects particle $i$ $N w^i$ times in expectation; see [`Resampling`]. A particle of
/// weight zero is never selected. Every output particle has $\log w = -\log N$.
///
/// # Arguments
///
/// * `particles` - The weighted particles. Only the ratios of the weights matter, so they need not
///   be normalized.
/// * `scheme` - The resampling scheme.
/// * `rng` - The random number generator to draw from.
///
/// # Returns
///
/// A new particle set of the same size and storage, equally weighted.
///
/// # Errors
///
/// [`FilterError::Degenerate`] if there are no particles or every weight is zero, and
/// [`FilterError::NonFinite`] if a log weight is NaN or $+\infty$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::particle::{Particle, Resampling, resample};
/// use rand_pcg::Pcg64Mcg;
///
/// // One particle has all of the weight.
/// let particles = [
///     Particle { state: 1.0_f64, log_weight: 0.0_f64 },
///     Particle { state: 2.0, log_weight: f64::NEG_INFINITY },
/// ];
/// let resampled = resample(&particles, Resampling::Systematic, &mut Pcg64Mcg::new(0))?;
/// assert!(resampled.iter().all(|particle| particle.state == 1.0));
/// assert!(resampled.iter().all(|particle| (particle.log_weight - 0.5_f64.ln()).abs() < 1e-12));
/// # Ok::<(), FilterError>(())
/// ```
pub fn resample<T, X, S, R>(particles: &S, scheme: Resampling, rng: &mut R) -> Result<S, FilterError>
where
    T: RealField,
    X: Clone,
    S: AsRef<[Particle<X, T>]> + AsMut<[Particle<X, T>]> + Clone,
    R: Rng + ?Sized,
{
    let source = particles.as_ref();
    let largest = largest_log_weight(source)?;
    let size = source.len();
    let mut resampled = particles.clone();
    let mut writer = Writer {
        source,
        target: resampled.as_mut(),
        slot: 0,
        log_weight: -count_as_scalar::<T>(size)?.ln(),
    };
    // wⁱ / maxⱼ wʲ, which cannot overflow or all underflow, whatever the weights' common factor.
    let weight = |particle: &Particle<X, T>| (particle.log_weight.clone() - largest.clone()).exp();
    match scheme {
        Resampling::Systematic => {
            let offset: T = uniform(rng);
            one_per_stratum(source, weight, size, || offset.clone(), &mut writer)?;
        }
        Resampling::Stratified => one_per_stratum(source, weight, size, || uniform(rng), &mut writer)?,
        Resampling::Multinomial => multinomial(source, weight, rng, &mut writer)?,
        Resampling::Residual => residual(source, weight, rng, &mut writer)?,
    }
    Ok(resampled)
}

/// Fills the output set slot by slot, copying the chosen source particle with the uniform weight.
struct Writer<'a, X, T> {
    source: &'a [Particle<X, T>],
    target: &'a mut [Particle<X, T>],
    slot: usize,
    log_weight: T,
}

impl<X: Clone, T: RealField> Writer<'_, X, T> {
    fn push(&mut self, index: usize) -> Result<(), FilterError> {
        let size = self.target.len();
        let state =
            self.source
                .get(index)
                .map(|particle| particle.state.clone())
                .ok_or(FilterError::DimensionMismatch {
                    expected: size,
                    found: index,
                })?;
        let slot = self.target.get_mut(self.slot).ok_or(FilterError::DimensionMismatch {
            expected: size,
            found: self.slot,
        })?;
        *slot = Particle {
            state,
            log_weight: self.log_weight.clone(),
        };
        self.slot = self.slot.saturating_add(1);
        Ok(())
    }
}

/// Walks the cumulative weights $C_i$ once, selecting for each point (ascending, in
/// $[0, \sum_i w^i]$) the particle whose interval $[C_{i-1}, C_i)$ contains it.
///
/// `weights` holds each particle's index and weight, in either direction. The walk only stops on a
/// particle that raises the cumulative weight, so it never selects one of weight zero, whatever
/// rounding does to the points. A point at or beyond the total selects the last particle that
/// raised it.
fn walk<X: Clone, T: RealField>(
    mut weights: impl Iterator<Item = (usize, T)>,
    points: impl Iterator<Item = Result<T, FilterError>>,
    writer: &mut Writer<'_, X, T>,
) -> Result<(), FilterError> {
    let mut selected = None;
    let mut cumulative = T::zero();
    for point in points {
        let point = point?;
        while cumulative <= point {
            let Some((index, weight)) = weights.next() else { break };
            let raised = cumulative.clone() + weight;
            if raised > cumulative {
                selected = Some(index);
                cumulative = raised;
            }
        }
        writer.push(selected.ok_or(FilterError::Degenerate)?)?;
    }
    Ok(())
}

/// $\sum_i w^i$.
fn total_weight<X, T: RealField>(source: &[Particle<X, T>], weight: impl Fn(&Particle<X, T>) -> T) -> T {
    source.iter().map(weight).fold(T::zero(), |sum, weight| sum + weight)
}

/// Selects one particle in each of $n$ equal strata of the total weight, at the points
/// $\frac{j + u_j}{n} \sum_i w^i$. Systematic resampling is the case where every $u_j$ is the same.
fn one_per_stratum<X: Clone, T: RealField>(
    source: &[Particle<X, T>],
    weight: impl Fn(&Particle<X, T>) -> T,
    strata: usize,
    mut offset: impl FnMut() -> T,
    writer: &mut Writer<'_, X, T>,
) -> Result<(), FilterError> {
    let total = total_weight(source, &weight);
    let stratum_count = count_as_scalar::<T>(strata)?;
    let points = (0..strata)
        .map(|stratum| Ok((count_as_scalar::<T>(stratum)? + offset()) / stratum_count.clone() * total.clone()));
    walk(source.iter().map(weight).enumerate(), points, writer)
}

/// Multinomial resampling in $O(N)$: the order statistics of $N$ uniforms, from the largest
/// down, are $u_{(N)} = v_N^{1/N}$ and $u_{(k)} = u_{(k+1)} v_k^{1/k}$ with $v_k \sim \mathcal{U}(0, 1]$.
///
/// The walk starts at the last particle, so its points are the distances $1 - u_{(k)}$ from the top.
fn multinomial<X: Clone, T: RealField, R: Rng + ?Sized>(
    source: &[Particle<X, T>],
    weight: impl Fn(&Particle<X, T>) -> T,
    rng: &mut R,
    writer: &mut Writer<'_, X, T>,
) -> Result<(), FilterError> {
    let total = total_weight(source, &weight);
    let mut order_statistic = T::one();
    let points = (1..=source.len()).rev().map(|remaining| {
        let draw: T = uniform_open_closed(rng);
        order_statistic *= (draw.ln() / count_as_scalar::<T>(remaining)?).exp();
        Ok((T::one() - order_statistic.clone()) * total.clone())
    });
    walk(source.iter().map(weight).enumerate().rev(), points, writer)
}

/// Residual resampling: $\lfloor N w^i \rfloor$ copies of each particle, then systematic
/// resampling of the remaining slots on the weights $N w^i - \lfloor N w^i \rfloor$.
fn residual<X: Clone, T: RealField, R: Rng + ?Sized>(
    source: &[Particle<X, T>],
    weight: impl Fn(&Particle<X, T>) -> T,
    rng: &mut R,
    writer: &mut Writer<'_, X, T>,
) -> Result<(), FilterError> {
    let count = count_as_scalar::<T>(source.len())?;
    let total = total_weight(source, &weight);
    let expected = |particle: &Particle<X, T>| count.clone() * weight(particle) / total.clone();
    for (index, particle) in source.iter().enumerate() {
        let copies = expected(particle).floor();
        let mut copied = T::zero();
        while copied.clone() + T::one() <= copies && writer.slot < source.len() {
            writer.push(index)?;
            copied += T::one();
        }
    }
    let remaining = source.len().saturating_sub(writer.slot);
    if remaining == 0 {
        return Ok(());
    }
    let remainder = |particle: &Particle<X, T>| {
        let expected = expected(particle);
        expected.clone() - expected.floor()
    };
    let offset: T = uniform(rng);
    if source.iter().any(|particle| remainder(particle) > T::zero()) {
        one_per_stratum(source, remainder, remaining, || offset.clone(), writer)
    } else {
        // Rounding can make every N wⁱ an integer and still leave a slot: share it by weight.
        one_per_stratum(source, weight, remaining, || offset.clone(), writer)
    }
}

/// The largest log weight, $\max_i \log w^i$: the finite scale that log-sum-exp needs.
///
/// # Errors
///
/// [`FilterError::NonFinite`] if a log weight is NaN or $+\infty$, and [`FilterError::Degenerate`] if
/// there are no particles or every log weight is $-\infty$.
fn largest_log_weight<X, T: RealField>(particles: &[Particle<X, T>]) -> Result<T, FilterError> {
    let mut largest: Option<T> = None;
    for particle in particles {
        let log_weight = &particle.log_weight;
        if is_nan_or_positive_infinity(log_weight) {
            return Err(FilterError::NonFinite);
        }
        largest = Some(match largest {
            Some(current) if current >= *log_weight => current,
            _ => log_weight.clone(),
        });
    }
    // Not finite: every log weight is −∞.
    largest.filter(T::is_finite).ok_or(FilterError::Degenerate)
}

/// Ends an update: normalizes the updated weights and resamples if it is due.
///
/// The prior weights were normalized, so the normalizer is the measurement's likelihood,
/// $\sum_i w^i \, p(z \mid x^i)$.
///
/// # Errors
///
/// [`FilterError::Degenerate`] if no weight is left, and [`FilterError::InvalidArgument`] for a NaN
/// threshold.
pub(crate) fn settle_weights<T, X, S, R>(
    mut weighted: S,
    resampling: Resampling,
    threshold: &T,
    rng: &mut R,
) -> Result<(S, ParticleReport<T>), FilterError>
where
    T: RealField,
    X: Clone,
    S: AsRef<[Particle<X, T>]> + AsMut<[Particle<X, T>]> + Clone,
    R: Rng,
{
    let log_likelihood = normalize(weighted.as_mut())?;
    let effective_sample_size = effective_sample_size(weighted.as_ref());
    let count = count_as_scalar::<T>(weighted.as_ref().len())?;
    let resampled = resampling_is_due(&effective_sample_size, threshold, &count)?;
    if resampled {
        weighted = resample(&weighted, resampling, rng)?;
    }
    let report = ParticleReport {
        log_likelihood,
        effective_fraction: effective_sample_size.clone() / count,
        effective_sample_size,
        resampled,
    };
    Ok((weighted, report))
}

/// Normalizes log weights in place with log-sum-exp and returns $\log \sum_i w^i$.
///
/// ```math
/// \log w^i \leftarrow (\log w^i - m) - \log \textstyle\sum_j e^{\log w^j - m}, \qquad m = \max_j \log w^j
/// ```
///
/// $m$ is subtracted first, on its own. Next to a large $m$ the log of the sum rounds away, and the
/// weights would each become one.
pub(crate) fn normalize<X, T: RealField>(particles: &mut [Particle<X, T>]) -> Result<T, FilterError> {
    let largest = largest_log_weight(particles)?;
    let log_relative_sum = particles
        .iter()
        .fold(T::zero(), |sum, particle| {
            sum + (particle.log_weight.clone() - largest.clone()).exp()
        })
        .ln();
    let log_sum = largest.clone() + log_relative_sum.clone();
    if !log_sum.is_finite() {
        return Err(FilterError::NonFinite);
    }
    for particle in particles.iter_mut() {
        particle.log_weight = (particle.log_weight.clone() - largest.clone()) - log_relative_sum.clone();
    }
    Ok(log_sum)
}

/// $N_{\text{eff}} = 1 / \sum_i (w^i)^2$, for normalized weights.
pub(crate) fn effective_sample_size<X, T: RealField>(particles: &[Particle<X, T>]) -> T {
    let two: T = nalgebra::convert(2.0);
    let sum_of_squares = particles.iter().fold(T::zero(), |sum, particle| {
        sum + (particle.log_weight.clone() * two.clone()).exp()
    });
    T::one() / sum_of_squares
}

pub(crate) fn highest_weight<X, T: RealField>(particles: &[Particle<X, T>]) -> Result<&Particle<X, T>, FilterError> {
    let mut iter = particles.iter();
    let first = iter.next().ok_or(FilterError::Degenerate)?;
    Ok(iter.fold(first, |best, particle| {
        if particle.log_weight > best.log_weight {
            particle
        } else {
            best
        }
    }))
}

/// Whether to resample: $N_{\text{eff}} < \text{threshold} \cdot N$.
///
/// A threshold of one or more is always due and one of zero or less never, by definition: rounding
/// can put the $N_{\text{eff}}$ of equal weights on either side of $N$.
///
/// # Errors
///
/// [`FilterError::InvalidArgument`] for a NaN threshold.
pub(crate) fn resampling_is_due<T: RealField>(
    effective_sample_size: &T,
    threshold: &T,
    count: &T,
) -> Result<bool, FilterError> {
    if *threshold >= T::one() {
        Ok(true)
    } else if *threshold > T::zero() {
        Ok(*effective_sample_size < threshold.clone() * count.clone())
    } else if *threshold <= T::zero() {
        Ok(false)
    } else {
        Err(FilterError::InvalidArgument)
    }
}

/// NaN or $+\infty$: not a usable log weight ($-\infty$ is, as weight zero).
pub(crate) fn is_nan_or_positive_infinity<T: RealField>(log_weight: &T) -> bool {
    // NaN compares false with everything, so it fails `< 0` as well as `is_finite`.
    !log_weight.is_finite() && log_weight.partial_cmp(&T::zero()) != Some(core::cmp::Ordering::Less)
}

pub(crate) fn count_as_scalar<T: RealField>(count: usize) -> Result<T, FilterError> {
    T::from_usize(count).ok_or(FilterError::NonFinite)
}

/// A state must be finite.
fn check_state<T: RealField, X: Manifold<Scalar = T>>(state: &X) -> Result<(), FilterError>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    if state.boxminus(state).iter().all(T::is_finite) {
        Ok(())
    } else {
        Err(FilterError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;
    use std::vec::Vec;

    use nalgebra::{Matrix1, RealField, Vector1};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::{Particle, ParticleFilter, Resampling, count_as_scalar, normalize, resample};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
    use crate::gaussian::Kf;
    use crate::manifold::so2::So2;
    use crate::model::{
        Likelihood, LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, SampleProcess, standard_normal,
    };
    use crate::test_models::{StuckRng, scalar};

    /// Heap storage, as a desktop caller would bring.
    type ParticleVec<X> = Vec<Particle<X, f64>>;

    const SCHEMES: [Resampling; 4] = [
        Resampling::Systematic,
        Resampling::Stratified,
        Resampling::Multinomial,
        Resampling::Residual,
    ];

    #[test]
    fn every_scheme_copies_each_particle_n_w_times_on_average() {
        let weights = [0.05, 0.15, 0.3, 0.5, 0.0];
        let particles: Vec<Particle<usize, f64>> = weights
            .iter()
            .enumerate()
            .map(|(index, weight)| Particle {
                state: index,
                log_weight: f64::ln(*weight),
            })
            .collect();
        let size = 5.0_f64;
        let trials = 4000;
        for scheme in SCHEMES {
            let mut rng = Pcg64Mcg::new(17);
            let mut totals = [0.0; 5];
            for _ in 0..trials {
                let resampled = resample(&particles, scheme, &mut rng).unwrap();
                let mut copies = [0.0; 5];
                for particle in &resampled {
                    copies[particle.state] += 1.0;
                    assert!((particle.log_weight + size.ln()).abs() < 1e-12);
                }
                for (index, weight) in weights.iter().enumerate() {
                    let expected = size * weight;
                    if matches!(scheme, Resampling::Systematic | Resampling::Residual) {
                        // Low-variance schemes: ⌊N w⌋ ≤ copies ≤ ⌈N w⌉ + slack for residual's remainder.
                        assert!(copies[index] >= expected.floor(), "{scheme:?} {index}: {copies:?}");
                        assert!(copies[index] <= expected.ceil() + 1.0, "{scheme:?} {index}: {copies:?}");
                    }
                    totals[index] += copies[index];
                }
                assert_eq!(copies[4], 0.0, "{scheme:?} selected a zero-weight particle");
            }
            for (index, weight) in weights.iter().enumerate() {
                let average = totals[index] / f64::from(trials);
                assert!(
                    (average - size * weight).abs() < 0.05,
                    "{scheme:?} {index}: {average} vs {}",
                    size * weight
                );
            }
        }
    }

    #[test]
    fn resampling_an_empty_set_is_degenerate() {
        let empty: Vec<Particle<f64, f64>> = Vec::new();
        assert_eq!(
            resample(&empty, Resampling::Systematic, &mut Pcg64Mcg::new(0)),
            Err(FilterError::Degenerate)
        );
    }

    /// x' = x + w, w ~ N(0, 0.5); z = x + v, v ~ N(0, 1); x₀ ~ N(0, 2).
    fn random_walk() -> (
        LinearProcess<f64, nalgebra::U1, nalgebra::U1>,
        LinearMeasurement<f64, nalgebra::U1, nalgebra::U1>,
    ) {
        (
            LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.5)).unwrap(),
            LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0)).unwrap(),
        )
    }

    const MEASUREMENTS: [f64; 5] = [0.8, 1.5, 1.1, 2.0, 2.4];

    /// (posterior mean, posterior variance, total log evidence) of the particle filter.
    fn particle_run(count: usize, seed: u128) -> (f64, f64, f64) {
        let (motion, sensor) = random_walk();
        let mut rng = Pcg64Mcg::new(seed);
        let particles: ParticleVec<Vector1<f64>> = (0..count)
            .map(|_| Particle::new(Vector1::new(2.0_f64.sqrt() * standard_normal::<f64, _>(&mut rng))))
            .collect();
        let mut filter = ParticleFilter::new(particles, rng).unwrap();
        let mut log_evidence = 0.0;
        for measurement in MEASUREMENTS {
            filter.predict(&motion, &Vector1::zeros()).unwrap();
            log_evidence += filter
                .update(&sensor, &Vector1::new(measurement))
                .unwrap()
                .log_marginal_likelihood();
        }
        let mean = filter.estimate().unwrap().x;
        let variance: f64 = filter
            .belief()
            .iter()
            .map(|particle| particle.log_weight.exp() * (particle.state.x - mean).powi(2))
            .sum();
        (mean, variance, log_evidence)
    }

    #[test]
    fn converges_to_the_kalman_filter_as_particles_grow() {
        let (motion, sensor) = random_walk();
        let mut kalman = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(2.0)).unwrap()).unwrap();
        let mut log_evidence = 0.0;
        for measurement in MEASUREMENTS {
            kalman.predict(&motion, &Vector1::zeros()).unwrap();
            log_evidence += kalman
                .update(&sensor, &Vector1::new(measurement))
                .unwrap()
                .log_marginal_likelihood();
        }
        let (mean, variance) = (kalman.belief().mean().x, kalman.belief().covariance().dense().x);

        let seeds = 0..8;
        let error = |count| {
            let runs = seeds.clone().map(|seed| particle_run(count, seed));
            let (mut mean_error, mut variance_error, mut evidence_error) = (0.0, 0.0, 0.0);
            for (particle_mean, particle_variance, particle_evidence) in runs {
                mean_error += (particle_mean - mean).abs() / 8.0;
                variance_error += (particle_variance - variance).abs() / 8.0;
                evidence_error += (particle_evidence - log_evidence).abs() / 8.0;
            }
            (mean_error, variance_error, evidence_error)
        };
        let (small, medium, large) = (error(100), error(1000), error(10_000));
        std::println!("N=100 {small:?}, N=1000 {medium:?}, N=10000 {large:?}");
        // Roughly 1/√N: each tenfold increase should cut the error well below half.
        assert!(large.0 < small.0 * 0.5 && large.1 < small.1 * 0.5 && large.2 < small.2 * 0.5);
        assert!(large.0 < 0.03 && large.1 < 0.03 && large.2 < 0.05, "{large:?}");
    }

    /// Rules out every state: log p(z | x) = −∞.
    struct Impossible;
    impl MeasurementModel<Vector1<f64>> for Impossible {
        type Z = ();
    }
    impl Likelihood<Vector1<f64>> for Impossible {
        type Scalar = f64;
        fn log_likelihood(&self, _state: &Vector1<f64>, _z: &()) -> Result<f64, FilterError> {
            Ok(f64::NEG_INFINITY)
        }
    }

    /// Returns NaN.
    struct Broken;
    impl MeasurementModel<Vector1<f64>> for Broken {
        type Z = ();
    }
    impl Likelihood<Vector1<f64>> for Broken {
        type Scalar = f64;
        fn log_likelihood(&self, _state: &Vector1<f64>, _z: &()) -> Result<f64, FilterError> {
            Ok(f64::NAN)
        }
    }
    impl ProcessModel<Vector1<f64>> for Broken {
        type Input = ();
    }
    impl SampleProcess<Vector1<f64>> for Broken {
        fn sample<R: rand_core::Rng + ?Sized>(
            &self,
            state: &Vector1<f64>,
            _input: &(),
            _rng: &mut R,
        ) -> Result<Vector1<f64>, FilterError> {
            if state.x > 0.5 {
                Ok(Vector1::new(f64::NAN))
            } else {
                Ok(*state)
            }
        }
    }

    type TwoParticles = ParticleFilter<Vector1<f64>, [Particle<Vector1<f64>, f64>; 2], Pcg64Mcg>;

    fn two_particles() -> TwoParticles {
        let particles = [Particle::new(Vector1::new(0.0)), Particle::new(Vector1::new(1.0))];
        ParticleFilter::new(particles, Pcg64Mcg::new(5)).unwrap()
    }

    #[test]
    fn failures_leave_the_particles_unchanged() {
        let mut filter = two_particles();
        let before = *filter.belief();
        assert_eq!(filter.update(&Impossible, &()).unwrap_err(), FilterError::Degenerate);
        assert_eq!(*filter.belief(), before);
        assert_eq!(filter.update(&Broken, &()).unwrap_err(), FilterError::NonFinite);
        assert_eq!(*filter.belief(), before);
        // The first particle moves, the second fails: neither is committed.
        assert_eq!(filter.predict(&Broken, &()).unwrap_err(), FilterError::NonFinite);
        assert_eq!(*filter.belief(), before);
    }

    #[test]
    fn construction_checks() {
        let nan = [Particle::new(Vector1::new(f64::NAN))];
        assert_eq!(
            ParticleFilter::new(nan, Pcg64Mcg::new(0)).unwrap_err(),
            FilterError::NonFinite
        );
        let zero = [Particle {
            state: Vector1::new(0.0),
            log_weight: f64::NEG_INFINITY,
        }];
        assert_eq!(
            ParticleFilter::new(zero, Pcg64Mcg::new(0)).unwrap_err(),
            FilterError::Degenerate
        );
        let infinite = [Particle {
            state: Vector1::new(0.0),
            log_weight: f64::INFINITY,
        }];
        assert_eq!(
            ParticleFilter::new(infinite, Pcg64Mcg::new(0)).unwrap_err(),
            FilterError::NonFinite
        );
    }

    #[test]
    fn resampling_follows_the_threshold() {
        let (_, sensor) = random_walk();
        // Never resample: weights stay unequal.
        let mut filter = two_particles().with_resample_threshold(0.0);
        let report = filter.update(&sensor, &Vector1::new(1.0)).unwrap();
        assert!(!report.resampled());
        assert!(filter.effective_sample_size() < 2.0);
        // Always resample: weights reset to 1/N.
        let mut filter = two_particles()
            .with_resample_threshold(2.0)
            .with_resampling(Resampling::Stratified);
        assert!(filter.update(&sensor, &Vector1::new(1.0)).unwrap().resampled());
        assert!((filter.effective_sample_size() - 2.0).abs() < 1e-12);
    }

    /// Equal weights have N_eff = N, but for rounding to either side.
    #[test]
    fn a_threshold_of_one_always_resamples_and_zero_never() {
        let (_, sensor) = random_walk();
        for count in 1..=100 {
            let particles: ParticleVec<Vector1<f64>> = std::vec![Particle::new(Vector1::new(0.0)); count];
            let filter = ParticleFilter::new(particles, Pcg64Mcg::new(5)).unwrap();
            for (threshold, expected) in [
                (1.0, true),
                (f64::INFINITY, true),
                (0.0, false),
                (-1.0, false),
                (f64::NEG_INFINITY, false),
            ] {
                let mut filter = filter.clone().with_resample_threshold(threshold);
                let report = filter.update(&sensor, &Vector1::new(1.0)).unwrap();
                assert_eq!(report.resampled(), expected, "N = {count}, threshold {threshold}");
            }
        }
    }

    #[test]
    fn a_nan_threshold_is_an_error() {
        let (_, sensor) = random_walk();
        let mut filter = two_particles().with_resample_threshold(f64::NAN);
        let before = *filter.belief();
        assert_eq!(
            filter.update(&sensor, &Vector1::new(1.0)).unwrap_err(),
            FilterError::InvalidArgument
        );
        assert_eq!(*filter.belief(), before);
    }

    #[test]
    fn estimates_on_the_circle_across_pi() {
        let particles: ParticleVec<So2<f64>> = [PI - 0.1, -PI + 0.1, PI - 0.05, -PI + 0.05]
            .into_iter()
            .map(|radians| Particle::new(So2::from_radians(radians)))
            .collect();
        let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0)).unwrap();
        let mean = filter.estimate().unwrap();
        assert!((mean.radians().abs() - PI).abs() < 1e-9, "{}", mean.radians());
        assert!((filter.highest_weight_state().unwrap().radians() - (PI - 0.1)).abs() < 1e-12);
    }

    /// Particles whose state is their index.
    fn indexed<T: Copy>(log_weights: &[T]) -> Vec<Particle<usize, T>> {
        log_weights
            .iter()
            .enumerate()
            .map(|(state, log_weight)| Particle {
                state,
                log_weight: *log_weight,
            })
            .collect()
    }

    /// Resamples, and checks that the output is equally weighted and copies no zero-weight particle.
    fn resample_checked<T: RealField + Copy, R: rand_core::Rng>(
        log_weights: &[T],
        scheme: Resampling,
        rng: &mut R,
    ) -> Vec<usize> {
        let resampled = resample(&indexed(log_weights), scheme, rng).unwrap();
        assert_eq!(resampled.len(), log_weights.len());
        let uniform_log_weight = -count_as_scalar::<T>(log_weights.len()).unwrap().ln();
        for particle in &resampled {
            assert_eq!(particle.log_weight, uniform_log_weight);
            assert!(
                log_weights[particle.state].is_finite(),
                "{scheme:?} selected zero-weight particle {}",
                particle.state
            );
        }
        resampled.iter().map(|particle| particle.state).collect()
    }

    #[test]
    fn equal_particles_stay_equal_under_a_very_unlikely_measurement() {
        // log p(z | x) = −1.125e8, where neighbouring `f32`s are 8 apart: ln 4 is lost next to it.
        let particles = [Particle::new(Vector1::new(0.0_f32)); 4];
        let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(1)).unwrap();
        let sensor = LinearMeasurement::new(Matrix1::new(1.0_f32), Matrix1::new(1.0)).unwrap();
        let report = filter.update(&sensor, &Vector1::new(15_000.0)).unwrap();
        assert!((report.effective_sample_size() - 4.0).abs() < 1e-5, "{report:?}");
        assert!((report.effective_fraction() - 1.0).abs() < 1e-5, "{report:?}");
        assert!(!report.resampled());
        assert!((report.log_marginal_likelihood() + 1.125e8).abs() <= 8.0, "{report:?}");
        for particle in filter.belief() {
            assert!((particle.log_weight + 4.0_f32.ln()).abs() < 1e-6, "{particle:?}");
        }
    }

    /// In `f32`, one rounding of a coordinate of 10⁴ is more than the mean's default tolerance.
    #[test]
    fn large_states_have_an_estimate_in_f32() {
        let mut rng = Pcg64Mcg::new(8);
        for size in [1e3_f32, 1e4, 1e5, 1e6] {
            for _ in 0..50 {
                let particles: [Particle<Vector1<f32>, f32>; 20] = core::array::from_fn(|_| Particle {
                    state: Vector1::new(size + standard_normal::<f32, _>(&mut rng)),
                    log_weight: standard_normal(&mut rng),
                });
                let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0)).unwrap();
                let weights = || {
                    filter
                        .belief()
                        .iter()
                        .map(|particle| f64::from(particle.log_weight).exp())
                };
                let expected = filter
                    .belief()
                    .iter()
                    .zip(weights())
                    .map(|(particle, weight)| f64::from(particle.state.x) * weight)
                    .sum::<f64>()
                    / weights().sum::<f64>();
                let error = f64::from(filter.estimate().unwrap().x) - expected;
                assert!(
                    error.abs() <= f64::from(size * f32::EPSILON),
                    "off by {error} at {size}"
                );
            }
        }
    }

    /// The distance between the particles overflows, and 0 · ∞ is a NaN.
    #[test]
    fn zero_weight_particles_do_not_enter_the_estimate() {
        // e⁻⁸⁰⁰ underflows, so that weight is zero too.
        for log_weight in [f64::NEG_INFINITY, -800.0] {
            let particles = [(-1e308, 0.0), (1e308, log_weight)].map(|(position, log_weight)| Particle {
                state: Vector1::new(position),
                log_weight,
            });
            let filter = ParticleFilter::new(particles, Pcg64Mcg::new(0)).unwrap();
            assert_eq!(filter.estimate(), Ok(Vector1::new(-1e308)));
        }
    }

    #[test]
    fn every_scheme_skips_a_trailing_zero_weight_in_f32() {
        // The f32 sum of 1000 equal weights falls short of one, and the last points lie beyond it.
        let mut log_weights = [-(1000.0_f32.ln()); 1001];
        log_weights[1000] = f32::NEG_INFINITY;
        let mut rng = Pcg64Mcg::new(7);
        for _ in 0..1000 {
            for scheme in SCHEMES {
                resample_checked(&log_weights, scheme, &mut rng);
            }
        }
    }

    #[test]
    fn every_scheme_skips_a_leading_zero_weight() {
        // 0.1 + 0.2 + 0.7 − 0.7 − 0.2 − 0.1 is 2.8e-17, not zero.
        let log_weights = [f64::NEG_INFINITY, 0.1_f64.ln(), 0.2_f64.ln(), 0.7_f64.ln()];
        for scheme in SCHEMES {
            resample_checked(&log_weights, scheme, &mut StuckRng(0));
        }
    }

    #[test]
    fn a_point_that_rounds_to_one_skips_a_trailing_zero_weight() {
        // (3 + (1 − 2⁻⁵³)) / 4 rounds to 1.
        let third = (1.0_f64 / 3.0).ln();
        let log_weights = [third, third, third, f64::NEG_INFINITY];
        for scheme in SCHEMES {
            resample_checked(&log_weights, scheme, &mut StuckRng(u64::MAX));
        }
    }

    #[test]
    fn resampling_rejects_weights_that_are_no_distribution() {
        let mut rng = Pcg64Mcg::new(0);
        for scheme in SCHEMES {
            let mut error = |log_weights: &[f64]| resample(&indexed(log_weights), scheme, &mut rng).unwrap_err();
            assert_eq!(error(&[f64::NEG_INFINITY; 3]), FilterError::Degenerate);
            assert_eq!(error(&[f64::NAN, 0.0]), FilterError::NonFinite);
            assert_eq!(error(&[0.0, f64::INFINITY]), FilterError::NonFinite);
            assert_eq!(error(&[f64::NEG_INFINITY, f64::NAN]), FilterError::NonFinite);
        }
    }

    #[test]
    fn residual_slots_without_remainders_go_to_live_particles() {
        // One weight of 1, 3506 of 7/9 and the rest zero. Their f32 sum rounds up to exactly N/9, so
        // N w is exactly 9 and 7: 24551 copies, one slot left over and no remainder to fill it from.
        let below = (7.0_f32 / 9.0).ln() - 1e-7;
        let log_weight = core::iter::successors(Some(below), |log_weight| Some(log_weight.next_up()))
            .take(20)
            .find(|log_weight| log_weight.exp().to_bits() == (7.0_f32 / 9.0).to_bits())
            .unwrap();
        let mut log_weights = std::vec![f32::NEG_INFINITY; 24_552];
        log_weights[..3507].fill(log_weight);
        log_weights[0] = 0.0;
        for word in [0, 1 << 63, u64::MAX] {
            let states = resample_checked(&log_weights, Resampling::Residual, &mut StuckRng(word));
            assert_eq!(states[..9], [0; 9]);
            assert_eq!(states[9..16], [1; 7]);
        }
    }

    #[test]
    fn zero_weights_and_a_common_offset_leave_the_averages_unbiased() {
        let weights = [0.0_f32, 0.05, 0.0, 0.15, 0.3, 0.5, 0.0];
        // As from a caller who has not normalized: e⁻⁵⁰⁰ and e⁵⁰⁰ are 0 and ∞ in `f32`.
        for offset in [-500.0_f32, 0.0, 500.0] {
            let log_weights = weights.map(|weight| weight.ln() + offset);
            for scheme in SCHEMES {
                let mut rng = Pcg64Mcg::new(23);
                let mut totals = [0.0_f64; 7];
                let trials = 4000;
                for _ in 0..trials {
                    for state in resample_checked(&log_weights, scheme, &mut rng) {
                        totals[state] += 1.0;
                    }
                }
                for (total, weight) in totals.into_iter().zip(weights) {
                    let (average, expected) = (total / f64::from(trials), 7.0 * f64::from(weight));
                    assert!(
                        (average - expected).abs() < 0.07,
                        "{scheme:?}, offset {offset}: {average} vs {expected}"
                    );
                }
            }
        }
    }

    proptest! {
        #[test]
        fn normalized_weights_sum_to_one_whatever_the_offset(
            log_weights in prop::collection::vec(prop_oneof![4 => -30.0..0.0_f64, 1 => Just(f64::NEG_INFINITY)], 0..50),
            mantissa in -1.0..1.0_f64,
            exponent in 0..37_i32,
        ) {
            let offset = mantissa * 10.0_f64.powi(exponent);
            // At least one particle is alive.
            let shifted = || log_weights.iter().chain([&0.0]).map(|log_weight| log_weight + offset);
            let mut double = indexed(&shifted().collect::<Vec<f64>>());
            let largest = shifted().fold(f64::NEG_INFINITY, f64::max);
            let relative_sum: f64 = shifted().map(|log_weight| (log_weight - largest).exp()).sum();
            let evidence = normalize(&mut double).unwrap();
            prop_assert!((evidence - (largest + relative_sum.ln())).abs() <= 1e-14 * largest.abs() + 1e-13);
            let sum: f64 = double.iter().map(|particle| particle.log_weight.exp()).sum();
            prop_assert!((sum - 1.0).abs() < 1e-13, "{sum}");

            let mut single = indexed(&shifted().map(scalar::<f32>).collect::<Vec<f32>>());
            normalize(&mut single).unwrap();
            let sum: f32 = single.iter().map(|particle| particle.log_weight.exp()).sum();
            prop_assert!((sum - 1.0).abs() < 1e-5, "{sum}");
        }

        #[test]
        fn a_zero_weight_is_never_selected(
            log_weights in prop::collection::vec(prop_oneof![1 => -30.0..0.0_f64, 1 => Just(f64::NEG_INFINITY)], 0..40),
            live in 0..41_usize,
            offset in -80.0..80.0_f64,
            seed in any::<u64>(),
            word in prop_oneof![Just(0), Just(u64::MAX), any::<u64>()],
        ) {
            let mut double: Vec<f64> = log_weights.iter().map(|log_weight| log_weight + offset).collect();
            // At least one particle is alive, anywhere in the set.
            double.insert(live.min(double.len()), offset);
            let single: Vec<f32> = double.iter().map(|log_weight| scalar::<f32>(*log_weight)).collect();
            for scheme in SCHEMES {
                resample_checked(&double, scheme, &mut Pcg64Mcg::new(seed.into()));
                resample_checked(&double, scheme, &mut StuckRng(word));
                resample_checked(&single, scheme, &mut Pcg64Mcg::new(seed.into()));
                resample_checked(&single, scheme, &mut StuckRng(word));
            }
        }
    }
}
