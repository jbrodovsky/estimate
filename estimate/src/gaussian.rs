//! Gaussian filters: mean on the manifold, covariance in its tangent space.
//!
//! - [`KalmanFilter`] — the KF, EKF and ESKF, which are one filter. [`Kf`] and [`Ekf`]
//!   are aliases of it, not separate types
//! - [`UnscentedKalmanFilter`] ([`Ukf`]) — sigma points through $f$ and $h$, no Jacobians, on any
//!   manifold; scaled by [`UnscentedParameters`]
//! - [`InformationFilter`] — the information filter (and extended information filter), with
//!   [`Information`] beliefs that can start from nothing and summable [`InformationContribution`]s
//! - [`Gaussian`] — the belief: a mean $x \in \mathcal{M}$ and a covariance in its tangent space, with
//!   [`intersect`](Gaussian::intersect) to fuse one from another filter and [`smooth`](Gaussian::smooth) to
//!   look back on a recording
//! - [`GaussianReport`] — what a Gaussian update reports: innovation, its covariance, NIS and
//!   $\log p(z_k \mid z_{1:k-1})$
//!
//! The ensemble Kalman filter is Gaussian in its analysis too, but its belief is an ensemble, so it
//! lives in [`ensemble`](crate::ensemble).
//!
//! # Examples
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::{Covariance, Dense};
//! use estimate::filter::UpdateReport;
//! use estimate::gaussian::GaussianReport;
//! use estimate::nalgebra::{Matrix1, Vector1};
//!
//! let gain = Dense::new(Matrix1::new(3.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
//! let report = GaussianReport::new(&gain, Vector1::new(2.0))?;
//! assert_eq!(report.nis(), 1.0);
//! assert!(report.log_marginal_likelihood() < 0.0);
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, DimName, Matrix, OMatrix, OVector, RealField};

use crate::FilterError;
use crate::covariance::{Covariance, Dense, Gain, inflate_covariance};
use crate::filter::{Estimate, Filter, InflateObserved, Predict, Update, UpdateReport};
use crate::manifold::{Manifold, MeanOptions, Tangent, weighted_mean};
use crate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, StateMatrix, central_difference,
};

/// The report of a Gaussian measurement update.
///
/// ```math
/// y = z \boxminus h(x), \qquad S = H P H^\top + R, \qquad
/// \epsilon_\nu = y^\top S^{-1} y, \qquad
/// \log p(z_k \mid z_{1:k-1}) = -\tfrac{1}{2} \left( \epsilon_\nu + \log\lvert 2\pi S \rvert \right)
/// ```
///
/// The innovation $y$ and its covariance $S$ are what a Gaussian filter knows beyond the
/// log-likelihood. The NIS $\epsilon_\nu$ is $\chi^2_m$-distributed for a linear Gaussian filter with
/// the right model, and [approximately](crate::consistency#when-the-bounds-hold) for others, so it is
/// the usual statistic for gating and for consistency tests.
///
/// # Examples
///
/// Gating on the NIS at the 99% point of $\chi^2_1$:
///
/// ```
/// use estimate::FilterError;
/// use estimate::consistency::chi_squared_quantile;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::gaussian::GaussianReport;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let gain = Dense::new(Matrix1::new(0.5))?.gain(&Matrix1::new(1.0), &Matrix1::new(0.5))?;
/// let outlier = GaussianReport::new(&gain, Vector1::new(10.0))?;
/// assert!(outlier.nis() > chi_squared_quantile(0.99, 1)?);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianReport<T: RealField, M: DimName>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    /// $y = z \boxminus h(x)$.
    innovation: OVector<T, M>,
    /// $S$.
    innovation_covariance: OMatrix<T, M, M>,
    /// $y^\top S^{-1} y$.
    nis: T,
    /// $\log p(z_k \mid z_{1:k-1})$.
    log_likelihood: T,
}

impl<T: RealField, M: DimName> GaussianReport<T, M>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    /// Builds the report from the update's gain and innovation.
    ///
    /// # Arguments
    ///
    /// * `gain` - The [`Gain`] used for the update; supplies $S$ and its Cholesky factor.
    /// * `innovation` - The innovation $y = z \boxminus h(x)$, with $m$ rows.
    ///
    /// # Returns
    ///
    /// The report, with NIS and log-likelihood computed from the stored factor of $S$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the NIS or log-likelihood is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::gaussian::GaussianReport;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let gain = Dense::new(Matrix1::new(3.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// let report = GaussianReport::new(&gain, Vector1::new(2.0))?;
    /// assert_eq!(report.innovation(), &Vector1::new(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new<N: DimName>(gain: &Gain<T, N, M>, innovation: OVector<T, M>) -> Result<Self, FilterError>
    where
        DefaultAllocator: Allocator<N, M>,
    {
        let nis = gain.nis(&innovation)?;
        let log_likelihood = gain.log_likelihood(&innovation)?;
        Ok(Self {
            innovation,
            innovation_covariance: gain.innovation_covariance().clone(),
            nis,
            log_likelihood,
        })
    }

    /// The innovation $y = z \boxminus h(x)$.
    ///
    /// # Returns
    ///
    /// $y$, $m$ rows, in the tangent space of the predicted measurement.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::{Covariance, Dense};
    /// # use estimate::gaussian::GaussianReport;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # let gain = Dense::new(Matrix1::new(3.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// let report = GaussianReport::new(&gain, Vector1::new(-0.5))?;
    /// assert_eq!(report.innovation().x, -0.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn innovation(&self) -> &OVector<T, M> {
        &self.innovation
    }

    /// The innovation covariance $S = H P H^\top + R$.
    ///
    /// # Returns
    ///
    /// $S$, $m \times m$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::{Covariance, Dense};
    /// # use estimate::gaussian::GaussianReport;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let gain = Dense::new(Matrix1::new(3.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// let report = GaussianReport::new(&gain, Vector1::new(0.0))?;
    /// assert_eq!(report.innovation_covariance(), &Matrix1::new(4.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn innovation_covariance(&self) -> &OMatrix<T, M, M> {
        &self.innovation_covariance
    }

    /// The normalized innovation squared $\epsilon_\nu = y^\top S^{-1} y$.
    ///
    /// # Returns
    ///
    /// $\epsilon_\nu \ge 0$, to [compare with](crate::consistency#when-the-bounds-hold) $\chi^2_m$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::{Covariance, Dense};
    /// # use estimate::gaussian::GaussianReport;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let gain = Dense::new(Matrix1::new(3.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// assert_eq!(GaussianReport::new(&gain, Vector1::new(2.0))?.nis(), 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn nis(&self) -> T {
        self.nis.clone()
    }
}

impl<T: RealField, M: DimName> UpdateReport for GaussianReport<T, M>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    type Scalar = T;
    fn log_marginal_likelihood(&self) -> T {
        self.log_likelihood.clone()
    }
}

/// A Gaussian belief on a manifold.
///
/// The mean $x \in \mathcal{M}$ is a state; the covariance $P$ lives in the tangent space at $x$.
///
/// ```math
/// x_{\text{true}} = x \boxplus \delta, \qquad \delta \sim \mathcal{N}(0, P)
/// ```
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::filter::Filter;
/// use estimate::gaussian::Ekf;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// let filter = Ekf::new(Vector2::new(1.0, 0.0), Dense::new(Matrix2::identity())?)?;
/// assert_eq!(filter.belief().mean(), &Vector2::new(1.0, 0.0));
/// assert_eq!(filter.belief().covariance().dense(), Matrix2::identity());
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gaussian<X, C> {
    /// $x$.
    mean: X,
    /// $P$, in the tangent space at $x$.
    covariance: C,
}

impl<X, C> Gaussian<X, C> {
    /// The mean $x \in \mathcal{M}$.
    ///
    /// # Returns
    ///
    /// A reference to $x$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Filter;
    /// # use estimate::gaussian::Ekf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let filter = Ekf::new(Vector1::new(3.0), Dense::new(Matrix1::new(1.0))?)?;
    /// assert_eq!(filter.belief().mean().x, 3.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn mean(&self) -> &X {
        &self.mean
    }

    /// The covariance representation of $P$.
    ///
    /// # Returns
    ///
    /// A reference to the representation; call [`Covariance::dense`] for the matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::{Covariance, Dense};
    /// # use estimate::filter::Filter;
    /// # use estimate::gaussian::Ekf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let filter = Ekf::new(Vector1::new(3.0), Dense::new(Matrix1::new(2.0))?)?;
    /// assert_eq!(filter.belief().covariance().dense(), Matrix1::new(2.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn covariance(&self) -> &C {
        &self.covariance
    }
}

impl<T, X, C> Gaussian<X, C>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// A belief from its parts, such as an estimate received from another filter.
    ///
    /// # Arguments
    ///
    /// * `mean` - The mean $x \in \mathcal{M}$.
    /// * `covariance` - The covariance $P$, in the tangent space at $x$.
    ///
    /// # Returns
    ///
    /// The belief $\mathcal{N}(x, P)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if $x$ holds a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let received = Gaussian::new(Vector2::new(3.0, 1.0), Dense::new(Matrix2::identity())?)?;
    /// assert_eq!(received.mean().x, 3.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mean: X, covariance: C) -> Result<Self, FilterError> {
        if is_finite(&mean) {
            Ok(Self { mean, covariance })
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// Fuses two estimates of the same state whose correlation isn't known: covariance intersection.
    ///
    /// Two filters that have exchanged data, or that share a sensor or a process, share some of their
    /// errors. Fusing them as if they were independent counts that part twice, and the result is too
    /// sure of itself. This fusion is safe for every correlation (Julier and Uhlmann, 1997). It is a
    /// weighted sum of the two informations, with one weight $\omega \in [0, 1]$:
    ///
    /// ```math
    /// \begin{aligned}
    /// P^{-1} &= \omega P_a^{-1} + (1 - \omega) P_b^{-1}, \qquad e = x_b \boxminus x_a \\
    /// x &= x_a \boxplus (1 - \omega)\, P P_b^{-1} e
    /// \end{aligned}
    /// ```
    ///
    /// If both inputs are honest, that is, if neither claims less than the covariance of its error, then
    /// so is the result, for any $\omega$. The price is that it claims less than a fusion that knows the
    /// correlation could. If the two are known to be independent, use an ordinary
    /// [`Update`] instead.
    ///
    /// # Choice of the weight
    ///
    /// $\omega$ makes $\det P$ smallest, which does not depend on the units of the state, as the trace of
    /// $P$ would. An estimate that adds nothing by that measure gets no weight, and the other comes back
    /// exactly as it was. The search takes a fixed number of steps, each a Cholesky factorization and a
    /// solve in $n$ dimensions.
    ///
    /// # On a manifold
    ///
    /// $P_b$ lives in the tangent space at $x_b$, so it is first moved to the one at $x_a$, and $P$ is
    /// moved to the one at $x$. As in an EKF that is a first-order approximation, exact on $\mathbb{R}^n$:
    /// the promise above holds as far as the errors are small compared with the curvature. The two means
    /// must be closer than $\boxminus$ is unique, on $SO(3)$ less than half a turn.
    ///
    /// # Arguments
    ///
    /// * `other` - The other estimate $\mathcal{N}(x_b, P_b)$ of the same state.
    ///
    /// # Returns
    ///
    /// The fused belief $\mathcal{N}(x, P)$. Which states a [`Considered`](crate::covariance::Considered) covariance considers is
    /// taken from this estimate, and not from the other.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if $P_a$ or $P_b$ has no Cholesky factor, as when part of the
    /// state is known exactly, and [`FilterError::NonFinite`] if a result is not finite.
    ///
    /// # Examples
    ///
    /// Two robots know a beacon's position, each precisely along another axis. They have talked before,
    /// so nobody knows how much of their errors they share:
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let own = Gaussian::new(Vector2::new(1.0, 9.0), Dense::new(Matrix2::new(1.0, 0.0, 0.0, 100.0))?)?;
    /// let received = Gaussian::new(Vector2::new(8.0, 2.0), Dense::new(Matrix2::new(100.0, 0.0, 0.0, 1.0))?)?;
    /// let fused = own.intersect(&received)?;
    /// // Good along both axes, with twice the variance that independent estimates would give.
    /// assert!((fused.mean() - Vector2::new(1.07, 2.07)).norm() < 0.01);
    /// assert!((fused.covariance().dense() - Matrix2::identity() * 1.98).norm() < 0.01);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn intersect(&self, other: &Self) -> Result<Self, FilterError> {
        self.covariance.square_root()?;
        other.covariance.square_root()?;
        let offset = other.mean.boxminus(&self.mean);
        let own_covariance = self.covariance.dense();
        let other_covariance = transport_covariance(self, other, &offset)?;
        let weight = intersection_weight(&own_covariance, &other_covariance)?;
        if weight == T::one() {
            return Ok(self.clone());
        }
        if weight.is_zero() {
            let covariance = self.covariance.with_dense(other.covariance.dense())?;
            return Self::new(other.mean.clone(), covariance);
        }
        // P M⁻¹ = (M⁻¹ P)ᵀ, since both are symmetric.
        let factor = mixed_factor(&own_covariance, &other_covariance, &weight)?;
        let own_share = factor.solve(&own_covariance).transpose();
        let other_share = factor.solve(&other_covariance).transpose();
        let covariance = intersection_covariance(
            (&own_covariance, &own_share),
            (&other_covariance, &other_share),
            &weight,
        );
        let mean = self.mean.boxplus(&(own_share * offset * (T::one() - weight)));
        let mut covariance = self.covariance.with_dense(covariance)?;
        reset_covariance(&self.mean, &mean, &mut covariance)?;
        Self::new(mean, covariance)
    }
}

/// The Kalman filter on a manifold: one type that is the KF, the EKF and the ESKF.
///
/// **There is no separate EKF type.** [`Kf`] and [`Ekf`] are both aliases of this struct with a
/// dense covariance; which one you write documents your model, not a different algorithm.
///
/// ```math
/// \begin{aligned}
/// \text{predict:}\quad & x^- = f(x, u), \qquad P^- = F P F^\top + Q \\
/// \text{update:}\quad & y = z \boxminus h(x^-), \qquad S = H P^- H^\top + R,
///   \qquad K = P^- H^\top S^{-1} \\
/// & x = x^- \boxplus K y, \qquad
///   P = (I - K H) P^- (I - K H)^\top + K R K^\top
/// \end{aligned}
/// ```
///
/// $F$ and $H$ come from the model's [`LinearizeProcess`] and [`LinearizeMeasurement`] at the
/// current estimate.
///
/// - **KF:** a linear model on $\mathbb{R}^n$ (e.g. [`LinearProcess`](crate::model::LinearProcess)).
///   $F$ and $H$ are the model's own matrices and $\boxplus$, $\boxminus$ are $+$, $-$, so these
///   are the textbook equations, and the result is exact.
/// - **EKF:** a nonlinear model. The same code, linearized at the estimate; the result is a
///   first-order approximation.
/// - **ESKF:** a state on a manifold such as $SO(3)$. The covariance lives in the tangent space,
///   so $\delta$ is the error state, and $x^- \boxplus K y$ is the error injection. Nothing else
///   changes.
///
/// # Covariance reset
///
/// After $x = x^- \boxplus K y$, $P$ is still expressed in the tangent space at $x^-$. The
/// optional reset moves it to the tangent space at $x$:
///
/// ```math
/// P \leftarrow G P G^\top, \qquad
/// G = \left. \frac{\partial \left[ (x^- \boxplus (c + \delta)) \boxminus (x^- \boxplus c)
///   \right]}{\partial \delta} \right|_{\delta = 0}, \qquad
/// c = x \boxminus x^-
/// ```
///
/// It is off by default; turn it on with [`with_covariance_reset`](KalmanFilter::with_covariance_reset).
/// On $\mathbb{R}^n$, $G = I$, so it changes nothing. On a manifold, $G \approx I$ for small
/// corrections, which is why many ESKFs skip it; it matters after large corrections, such as the
/// first GNSS fix or a large attitude error. $c$ is $K y$ read back through $\boxminus$: the same
/// vector unless $K y$ is past the region where $\boxminus$ undoes $\boxplus$ (over $\pi$ on
/// $SO(3)$). There $G$ at $K y$ would be ill-conditioned, and singular for a full turn, while $c$
/// is the shorter correction to the same posterior. $G$ is [`Manifold::reset_jacobian`] when the
/// state provides it, else central differences, which cost $2n + 1$ evaluations of $\boxplus$ and
/// $\boxminus$. The [`UnscentedKalmanFilter`] has the same reset.
///
/// # Error handling
///
/// [`predict`](Predict::predict) and [`update`](Update::update) never panic. On any error the
/// belief is bit-for-bit unchanged: everything is computed into temporaries and committed last.
///
/// # Examples
///
/// A constant-velocity tracker on $\mathbb{R}^2$ (position, velocity):
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::filter::{Filter, Predict, Update, UpdateReport};
/// use estimate::gaussian::Kf;
/// use estimate::model::{LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Vector1, Vector2};
///
/// let time_step = 1.0;
/// let motion = LinearProcess::new(
///     Matrix2::new(1.0, time_step, 0.0, 1.0),
///     Matrix2x1::zeros(),
///     Matrix2::new(0.25, 0.5, 0.5, 1.0) * 0.01,
/// )?;
/// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5))?;
///
/// let mut filter = Kf::new(Vector2::new(0.0_f64, 0.0), Dense::new(Matrix2::identity() * 10.0)?)?;
/// for (k, position) in [1.1, 1.9, 3.2, 3.9, 5.1].iter().enumerate() {
///     filter.predict(&motion, &Vector1::zeros())?;
///     let report = filter.update(&sensor, &Vector1::new(*position))?;
///     assert!(report.log_marginal_likelihood().is_finite(), "step {k}");
/// }
/// // Moving at about one unit per step.
/// assert!((filter.belief().mean().y - 1.0).abs() < 0.2);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KalmanFilter<X, C> {
    /// The belief $\mathcal{N}(x, P)$.
    belief: Gaussian<X, C>,
    /// Whether to apply $P \leftarrow G P G^\top$ after each update.
    covariance_reset: bool,
}

/// The Kalman filter on state `X`, with a dense covariance.
///
/// An alias of [`KalmanFilter`], and the same type as [`Ekf`]: there is one Kalman filter in
/// this crate. Use this name when the model is linear, where the filter is exact.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::gaussian::Kf;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// let filter: Kf<Vector2<f64>> = Kf::new(Vector2::zeros(), Dense::new(Matrix2::identity())?)?;
/// # let _ = filter;
/// # Ok::<(), FilterError>(())
/// ```
pub type Kf<X> = KalmanFilter<X, Dense<<X as Manifold>::Scalar, <X as Manifold>::Dim>>;

/// The extended Kalman filter on state `X`, with a dense covariance.
///
/// An alias of [`KalmanFilter`], and the same type as [`Kf`]. The EKF is not a separate
/// filter: it is the Kalman filter run with a nonlinear model, linearized at the current
/// estimate. On a manifold state such as $SO(3)$ the same type is the error-state KF (ESKF).
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::gaussian::{Ekf, Kf};
/// use estimate::manifold::so3::{Right, So3};
/// use estimate::nalgebra::Matrix3;
///
/// let attitude: Ekf<So3<f64, Right>> = Ekf::new(So3::identity(), Dense::new(Matrix3::identity() * 0.1)?)?;
/// // The same type under its other name.
/// let same: Kf<So3<f64, Right>> = attitude;
/// # let _ = same;
/// # Ok::<(), FilterError>(())
/// ```
pub type Ekf<X> = Kf<X>;

impl<X: Manifold, C: Covariance<X::Scalar, X::Dim>> KalmanFilter<X, C>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// A filter with prior $\mathcal{N}(x_0, P_0)$ and the covariance reset off.
    ///
    /// # Arguments
    ///
    /// * `mean` - The prior mean $x_0 \in \mathcal{M}$.
    /// * `covariance` - The prior covariance $P_0$, in the tangent space at $x_0$.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if $x_0$
    /// holds a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Kf;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let bad = Kf::new(Vector1::new(f64::NAN), Dense::new(Matrix1::new(1.0))?);
    /// assert_eq!(bad.unwrap_err(), FilterError::NonFinite);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mean: X, covariance: C) -> Result<Self, FilterError> {
        Ok(Self {
            belief: Gaussian::new(mean, covariance)?,
            covariance_reset: false,
        })
    }

    /// Fuses another estimate of the same state, whose correlation with this one isn't known.
    ///
    /// The belief becomes [`Gaussian::intersect`] of the two; see there for what that promises. Use it for
    /// an estimate from a filter that this one has exchanged data with. For an independent measurement use
    /// [`update`](Update::update), which gives a better result.
    ///
    /// # Arguments
    ///
    /// * `other` - The other estimate $\mathcal{N}(x_b, P_b)$.
    ///
    /// # Returns
    ///
    /// Nothing: the belief is replaced by the fused one.
    ///
    /// # Errors
    ///
    /// Those of [`Gaussian::intersect`]. The belief is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::filter::Filter;
    /// use estimate::gaussian::{Gaussian, Kf};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let mut filter = Kf::new(Vector1::new(1.0), Dense::new(Matrix1::new(4.0))?)?;
    /// let received = Gaussian::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// filter.intersect(&received)?;
    /// // Of two scalars, the better one is all that is certain.
    /// assert_eq!(filter.belief(), &received);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn intersect(&mut self, other: &Gaussian<X, C>) -> Result<(), FilterError> {
        self.belief = self.belief.intersect(other)?;
        Ok(())
    }

    /// Turns the covariance reset $P \leftarrow G P G^\top$ on or off.
    ///
    /// See [Covariance reset](KalmanFilter#covariance-reset).
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether to reset the covariance after each update.
    ///
    /// # Returns
    ///
    /// The filter, with the setting applied.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Ekf;
    /// use estimate::manifold::so3::{Right, So3};
    /// use estimate::nalgebra::Matrix3;
    ///
    /// let filter: Ekf<So3<f64, Right>> =
    ///     Ekf::new(So3::identity(), Dense::new(Matrix3::identity())?)?.with_covariance_reset(true);
    /// assert!(filter.covariance_reset());
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub const fn with_covariance_reset(mut self, enabled: bool) -> Self {
        self.covariance_reset = enabled;
        self
    }

    /// Whether the covariance reset is on.
    ///
    /// # Returns
    ///
    /// `true` if updates apply $P \leftarrow G P G^\top$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Kf;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// assert!(!filter.covariance_reset());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn covariance_reset(&self) -> bool {
        self.covariance_reset
    }
}

impl<X, C> Filter for KalmanFilter<X, C> {
    type State = X;
    type Belief = Gaussian<X, C>;
    fn belief(&self) -> &Gaussian<X, C> {
        &self.belief
    }
}

impl<X: Clone, C> Estimate for KalmanFilter<X, C> {
    /// x̂ = the mean.
    fn estimate(&self) -> Result<X, FilterError> {
        Ok(self.belief.mean.clone())
    }
}

impl<X, C, P> Predict<P> for KalmanFilter<X, C>
where
    X: Manifold,
    C: Covariance<X::Scalar, X::Dim>,
    P: GaussianProcess<X> + LinearizeProcess<X>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// $x^- = f(x, u)$, $P^- = F P F^\top + Q$.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let state = &self.belief.mean;
        let transition_jacobian = model.transition_jacobian(state, input)?;
        let process_noise = model.process_noise(state, input);
        let predicted = model.transition(state, input);
        if !is_finite(&predicted) {
            return Err(FilterError::NonFinite);
        }
        // No copy is kept: a covariance that can't be propagated stays as it was.
        self.belief.covariance.propagate(&transition_jacobian, &process_noise)?;
        self.belief.mean = predicted;
        Ok(())
    }
}

impl<X, C> KalmanFilter<X, C>
where
    X: Manifold,
    C: Covariance<X::Scalar, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// The covariance update followed by the reset, on a copy that replaces $P$ only if both succeed.
    ///
    /// It is a function of its own so that the copy is on the stack only when the reset is on.
    #[inline(never)]
    fn update_and_reset_covariance<M: DimName>(
        &mut self,
        posterior: &X,
        gain: &Gain<X::Scalar, X::Dim, M>,
        observation_jacobian: &OMatrix<X::Scalar, M, X::Dim>,
        measurement_noise: &OMatrix<X::Scalar, M, M>,
    ) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, X::Dim> + Allocator<X::Dim, M> + Allocator<M, M>,
    {
        let mut covariance = self.belief.covariance.clone();
        covariance.update(gain, observation_jacobian, measurement_noise)?;
        reset_covariance(&self.belief.mean, posterior, &mut covariance)?;
        self.belief.covariance = covariance;
        Ok(())
    }
}

impl<X, C, H> Update<H> for KalmanFilter<X, C>
where
    X: Manifold,
    C: Covariance<X::Scalar, X::Dim>,
    H: GaussianMeasurement<X> + LinearizeMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<X::Dim, X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>
        + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
{
    type Report = GaussianReport<X::Scalar, <H::Z as Manifold>::Dim>;

    /// $y = z \boxminus h(x^-)$, $K = P^- H^\top S^{-1}$, $x = x^- \boxplus K y$, Joseph update
    /// of $P$, then the optional reset.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<Self::Report, FilterError> {
        let prior = &self.belief.mean;
        let observation_jacobian = model.observation_jacobian(prior)?;
        let measurement_noise = model.measurement_noise(prior);
        let predicted_measurement = model.observe(prior);
        let innovation = measurement.boxminus(&predicted_measurement);
        let gain = self.belief.covariance.gain(&observation_jacobian, &measurement_noise)?;
        let report = GaussianReport::new(&gain, innovation)?;
        let correction: Tangent<X> = self.belief.covariance.applied_gain(&gain) * report.innovation();
        let posterior = prior.boxplus(&correction);
        if !is_finite(&posterior) {
            return Err(FilterError::NonFinite);
        }
        if self.covariance_reset {
            self.update_and_reset_covariance(&posterior, &gain, &observation_jacobian, &measurement_noise)?;
        } else {
            // No copy is kept: a covariance that can't be updated stays as it was.
            self.belief
                .covariance
                .update(&gain, &observation_jacobian, &measurement_noise)?;
        }
        self.belief.mean = posterior;
        Ok(report)
    }
}

impl<X, C, H> InflateObserved<H> for KalmanFilter<X, C>
where
    X: Manifold,
    C: Covariance<X::Scalar, X::Dim>,
    H: GaussianMeasurement<X> + LinearizeMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<X::Dim, X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>
        + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
{
    /// $G = P H^\top$, $M = H P H^\top$.
    ///
    /// Not inlined, so that a gate has its matrices on the stack only when it rejects a measurement.
    #[inline(never)]
    fn inflate_observed(&mut self, model: &H, factor: X::Scalar) -> Result<(), FilterError> {
        let observation_jacobian = model.observation_jacobian(&self.belief.mean)?;
        let cross_covariance = &observation_jacobian * self.belief.covariance.dense();
        let predicted_covariance = &cross_covariance * observation_jacobian.transpose();
        inflate_covariance(
            &mut self.belief.covariance,
            cross_covariance,
            &predicted_covariance,
            factor,
        )
    }
}

/// The scaling of the unscented transform: how far sigma points spread, and their weights.
///
/// ```math
/// \lambda = \alpha^2 (n + \kappa) - n, \qquad
/// w_0^m = \frac{\lambda}{n + \lambda}, \qquad
/// w_0^c = w_0^m + 1 - \alpha^2 + \beta, \qquad
/// w_i^m = w_i^c = \frac{1}{2 (n + \lambda)}
/// ```
///
/// The sigma points sit at $x \boxplus \pm\left(\sqrt{(n + \lambda) P}\right)_i$, a distance
/// $\alpha \sqrt{n + \kappa}$ standard deviations from the mean.
///
/// The default is $\alpha = 1$, $\beta = 2$, $\kappa = 0$, so $\lambda = 0$ and $w_0^m = 0$. The
/// frequently quoted $\alpha = 10^{-3}$ makes $w_0^m$ large and negative ($\approx -10^6$ for
/// small $n$), which amplifies rounding error and can make $P$ indefinite; it also keeps the
/// sigma points so close to the mean that the transform sees little of the nonlinearity.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::gaussian::UnscentedParameters;
///
/// let parameters = UnscentedParameters::<f64>::default();
/// assert_eq!((parameters.spread(), parameters.distribution_correction(), parameters.secondary_scaling()), (1.0, 2.0, 0.0));
/// assert_eq!(UnscentedParameters::new(0.0, 2.0, 0.0), Err(FilterError::InvalidArgument));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnscentedParameters<T> {
    spread: T,
    distribution_correction: T,
    secondary_scaling: T,
}

impl<T: RealField> Default for UnscentedParameters<T> {
    fn default() -> Self {
        Self {
            spread: T::one(),
            distribution_correction: nalgebra::convert(2.0),
            secondary_scaling: T::zero(),
        }
    }
}

impl<T: RealField> UnscentedParameters<T> {
    /// Unscented scaling parameters.
    ///
    /// # Arguments
    ///
    /// * `spread` - $\alpha > 0$: how far the sigma points spread, in units of
    ///   $\sqrt{n + \kappa}$ standard deviations.
    /// * `distribution_correction` - $\beta$: prior knowledge of the distribution's kurtosis,
    ///   added to the central covariance weight; $2$ is optimal for a Gaussian.
    /// * `secondary_scaling` - $\kappa$: usually $0$, or $3 - n$ to match the fourth moment of a
    ///   Gaussian.
    ///
    /// # Returns
    ///
    /// The parameters.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if $\alpha \le 0$, or for a NaN or infinite parameter.
    ///
    /// The weights also depend on $n$, which is not known here, so the filter checks them at each
    /// step. It returns [`FilterError::NotPositiveDefinite`] if $n + \kappa \le 0$, and
    /// [`FilterError::NonFinite`] if $\alpha$, $\beta$ or $\kappa$ is so extreme that a weight
    /// overflows or $w_i$ underflows to zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gaussian::UnscentedParameters;
    ///
    /// let parameters = UnscentedParameters::new(0.5, 2.0, 1.0)?;
    /// assert_eq!(parameters.spread(), 0.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(spread: T, distribution_correction: T, secondary_scaling: T) -> Result<Self, FilterError> {
        let finite = spread.is_finite() && distribution_correction.is_finite() && secondary_scaling.is_finite();
        if finite && spread > T::zero() {
            Ok(Self {
                spread,
                distribution_correction,
                secondary_scaling,
            })
        } else {
            Err(FilterError::InvalidArgument)
        }
    }

    /// The spread $\alpha$.
    ///
    /// # Returns
    ///
    /// $\alpha > 0$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::UnscentedParameters;
    /// assert_eq!(UnscentedParameters::<f64>::default().spread(), 1.0);
    /// ```
    pub fn spread(&self) -> T {
        self.spread.clone()
    }

    /// The distribution correction $\beta$.
    ///
    /// # Returns
    ///
    /// $\beta$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::UnscentedParameters;
    /// assert_eq!(UnscentedParameters::<f64>::default().distribution_correction(), 2.0);
    /// ```
    pub fn distribution_correction(&self) -> T {
        self.distribution_correction.clone()
    }

    /// The secondary scaling $\kappa$.
    ///
    /// # Returns
    ///
    /// $\kappa$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::UnscentedParameters;
    /// assert_eq!(UnscentedParameters::<f64>::default().secondary_scaling(), 0.0);
    /// ```
    pub fn secondary_scaling(&self) -> T {
        self.secondary_scaling.clone()
    }

    /// The weights for an $n$-dimensional state.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if $n + \kappa \le 0$, and [`FilterError::NonFinite`]
    /// if a weight overflows or $w_i$ underflows to zero.
    fn weights(&self, state_dim: usize) -> Result<UnscentedWeights<T>, FilterError> {
        let dimension = T::from_usize(state_dim).ok_or(FilterError::NonFinite)?;
        let shifted_dimension = dimension.clone() + self.secondary_scaling.clone();
        if shifted_dimension <= T::zero() {
            return Err(FilterError::NotPositiveDefinite);
        }
        let alpha_squared = self.spread.clone() * self.spread.clone();
        // n + λ = α² (n + κ)
        let scale = alpha_squared.clone() * shifted_dimension;
        let lambda = scale.clone() - dimension;
        let center_mean = lambda / scale.clone();
        let center_covariance = center_mean.clone() + T::one() - alpha_squared + self.distribution_correction.clone();
        let two: T = nalgebra::convert(2.0);
        let other = T::one() / (two * scale.clone());
        // With wᵢ = 0 the sigma points, and so P, would drop out of every sum.
        if [&scale, &center_mean, &center_covariance, &other]
            .into_iter()
            .all(T::is_finite)
            && other > T::zero()
        {
            Ok(UnscentedWeights {
                center_mean,
                center_covariance,
                other,
                scale,
            })
        } else {
            Err(FilterError::NonFinite)
        }
    }
}

/// $\sqrt{(n + \lambda) P}$ and the weights it was scaled with.
type SigmaSpread<T, N> = (OMatrix<T, N, N>, UnscentedWeights<T>);

/// $w_0^m$, $w_0^c$, $w_i$ and $n + \lambda$ for one state dimension.
struct UnscentedWeights<T> {
    center_mean: T,
    center_covariance: T,
    other: T,
    scale: T,
}

/// Where the sigma points are: $\mathcal{X}_{\pm i} \boxminus x$, one column per $i$.
struct SigmaOffsets<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N, N>,
{
    plus: OMatrix<T, N, N>,
    minus: OMatrix<T, N, N>,
    /// Whether a sigma point came round, so that its offset is not $\pm L_i$.
    has_wrapped: bool,
}

impl<T: RealField, N: DimName> SigmaOffsets<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// The offsets of $x \boxplus \pm L_i$: $\pm L_i$, unless the points come round.
    ///
    /// Reading every point back through $\boxminus$ is slow on a rotation. So one step is read back
    /// first, which in each component $j$ is at least as long as every $L_i$:
    /// $\sqrt{\sum_i L_{ji}^2}$. If it does not come round, no sigma point does.
    fn new<X>(mean: &X, root: OMatrix<T, N, N>) -> Self
    where
        X: Manifold<Scalar = T, Dim = N>,
    {
        let longest_step = OVector::<T, N>::from_iterator(root.row_iter().map(|row| row.norm()));
        let may_wrap = sigma_offset(mean, &longest_step) != longest_step;
        let mut offsets = Self {
            minus: -&root,
            plus: root,
            has_wrapped: false,
        };
        if may_wrap {
            for mut column in offsets.plus.column_iter_mut().chain(offsets.minus.column_iter_mut()) {
                let step = column.clone_owned();
                let offset = sigma_offset(mean, &step);
                offsets.has_wrapped |= offset != step;
                column.copy_from(&offset);
            }
        }
        offsets
    }

    /// The columns of both signs, in the order of [`SigmaImage::others`].
    fn iter(&self) -> impl Iterator<Item = OVector<T, N>> + '_ {
        self.plus
            .column_iter()
            .chain(self.minus.column_iter())
            .map(Matrix::into_owned)
    }

    /// The covariance the update starts from: $P$, with the correlations of the sigma points where
    /// they came round.
    ///
    /// ```math
    /// P_\sigma + \operatorname{diag}(P - P_\sigma), \qquad
    /// P_\sigma = \textstyle\sum_i w_i^c (\mathcal{X}_i \boxminus x)(\mathcal{X}_i \boxminus x)^\top
    /// ```
    ///
    /// $P_\sigma = P$ unless a point came round. Then $P_{xz}$ no longer has the correlations of
    /// $P$, and $P - K S K^\top$ can be indefinite. $P_\sigma - K S K^\top$ cannot, but it takes the
    /// shorter offsets for a narrower belief, so the variance they lost is added back.
    fn prior_covariance<C>(&self, covariance: &C, weights: &UnscentedWeights<T>) -> Result<C, FilterError>
    where
        C: Covariance<T, N>,
    {
        if !self.has_wrapped {
            return Ok(covariance.clone());
        }
        let mut sigma_covariance = OMatrix::<T, N, N>::zeros();
        for offset in self.iter() {
            sigma_covariance.ger(weights.other.clone(), &offset, &offset, T::one());
        }
        let lost_variance = (covariance.dense() - &sigma_covariance)
            .diagonal()
            .map(|variance| variance.max(T::zero()));
        covariance.with_dense(sigma_covariance + OMatrix::from_diagonal(&lost_variance))
    }
}

/// The offset $(x \boxplus \delta) \boxminus x$ of a sigma point from its step $\delta$.
///
/// Where $\boxminus$ undoes $\boxplus$, the offset is $\delta$. The step is then the better value:
/// what is read back has lost the digits that a large $x$ cannot hold, and $K S K^\top$ could exceed
/// $P$. Past that region (over $\pi$ on a rotation) the point has come round, and its offset is the
/// shorter way there: at most a third of $\delta$, or opposite to it. Rounding alone gives zero, or
/// at least half of $\delta$, which tells the two apart in any unit. Each component is judged by
/// itself, since only some of them wrap in a product such as a pose.
fn sigma_offset<T, X>(mean: &X, step: &Tangent<X>) -> Tangent<X>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim>,
{
    let half: T = nalgebra::convert(0.5);
    step.zip_map(&mean.boxplus(step).boxminus(mean), |step, read_back| {
        // read_back / step < 1/2, for a step that may be zero.
        let has_wrapped =
            !read_back.is_zero() && read_back.clone() * step.clone() < half.clone() * step.clone() * step.clone();
        if has_wrapped { read_back } else { step }
    })
}

/// Where $2n + 1$ sigma points landed under a function $g$: $g(\mathcal{X}_0)$, and the others as
/// offsets from it, $g(\mathcal{X}_{\pm i}) \boxminus g(\mathcal{X}_0)$, one column per $i$.
///
/// Storing offsets in two $m \times n$ matrices keeps the transform on the stack: no
/// $(2n + 1)$-sized type is needed.
struct SigmaImage<Y: Manifold, N: DimName>
where
    DefaultAllocator: Allocator<Y::Dim> + Allocator<Y::Dim, N>,
{
    center: Y,
    plus: OMatrix<Y::Scalar, Y::Dim, N>,
    minus: OMatrix<Y::Scalar, Y::Dim, N>,
}

impl<T, Y, N> SigmaImage<Y, N>
where
    T: RealField,
    Y: Manifold<Scalar = T>,
    N: DimName,
    DefaultAllocator: Allocator<Y::Dim> + Allocator<Y::Dim, N>,
{
    /// Maps the sigma points $x \boxplus \pm L_i$ through `function`.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a sigma point or its image holds a NaN or $\pm\infty$.
    fn new<X, F>(mean: &X, root: &OMatrix<T, X::Dim, N>, function: F) -> Result<Self, FilterError>
    where
        X: Manifold<Scalar = T, Dim = N>,
        F: Fn(&X) -> Y,
        DefaultAllocator: Allocator<N> + Allocator<N, N>,
    {
        let center = function(mean);
        if !is_finite(&center) {
            return Err(FilterError::NonFinite);
        }
        let image_offset = |step: &Tangent<X>| {
            let sigma_point = mean.boxplus(step);
            if !is_finite(&sigma_point) {
                return Err(FilterError::NonFinite);
            }
            // Only the offset is used from here on, so checking it checks the image.
            let offset = function(&sigma_point).boxminus(&center);
            if offset.iter().all(T::is_finite) {
                Ok(offset)
            } else {
                Err(FilterError::NonFinite)
            }
        };
        let mut plus = OMatrix::<T, Y::Dim, N>::zeros();
        let mut minus = OMatrix::<T, Y::Dim, N>::zeros();
        for ((step, mut plus_column), mut minus_column) in root
            .column_iter()
            .zip(plus.column_iter_mut())
            .zip(minus.column_iter_mut())
        {
            let step: Tangent<X> = step.into_owned();
            plus_column.copy_from(&image_offset(&step)?);
            minus_column.copy_from(&image_offset(&-step)?);
        }
        Ok(Self { center, plus, minus })
    }

    /// The images $g(\mathcal{X}_{\pm i})$ other than the center, rebuilt as
    /// $g(\mathcal{X}_0) \boxplus \text{offset}$.
    fn others(&self) -> impl Iterator<Item = Y> + Clone + '_ {
        self.plus
            .column_iter()
            .chain(self.minus.column_iter())
            .map(|offset| self.center.boxplus(&offset.into_owned()))
    }

    /// The weighted mean on the manifold of the images, started from the center.
    fn mean(&self, weights: &UnscentedWeights<T>, options: &MeanOptions<T>) -> Result<Y, FilterError> {
        let points = core::iter::once((self.center.clone(), weights.center_mean.clone()))
            .chain(self.others().map(|point| (point, weights.other.clone())));
        Ok(weighted_mean(&self.center, &points, options)?)
    }

    /// $\sum_i w_i^c (\mathcal{Y}_i \boxminus \bar y)(\mathcal{Y}_i \boxminus \bar y)^\top$.
    fn covariance(&self, mean: &Y, weights: &UnscentedWeights<T>) -> OMatrix<T, Y::Dim, Y::Dim>
    where
        DefaultAllocator: Allocator<Y::Dim, Y::Dim>,
    {
        let center = self.center.boxminus(mean);
        let mut covariance = OMatrix::<T, Y::Dim, Y::Dim>::zeros();
        // Rank-one updates w d dᵀ, with no row-vector temporary.
        covariance.ger(weights.center_covariance.clone(), &center, &center, T::one());
        for point in self.others() {
            let deviation = point.boxminus(mean);
            covariance.ger(weights.other.clone(), &deviation, &deviation, T::one());
        }
        covariance
    }

    /// $P_{xz} = \sum_i w_i^c (\mathcal{X}_i \boxminus x)(\mathcal{Y}_i \boxminus \bar y)^\top$.
    fn cross_covariance(
        &self,
        state_offsets: &SigmaOffsets<T, N>,
        mean: &Y,
        weights: &UnscentedWeights<T>,
    ) -> OMatrix<T, N, Y::Dim>
    where
        DefaultAllocator: Allocator<N, N> + Allocator<N> + Allocator<N, Y::Dim>,
    {
        // 𝒳₀ ⊟ x = 0. 𝒳ᵢ and 𝒳₋ᵢ are summed apart because their offsets need not be mirror images:
        // a half turn either way is the same rotation, with one offset.
        let mut cross_covariance = OMatrix::<T, N, Y::Dim>::zeros();
        for (state_offset, point) in state_offsets.iter().zip(self.others()) {
            let deviation = point.boxminus(mean);
            cross_covariance.ger(weights.other.clone(), &state_offset, &deviation, T::one());
        }
        cross_covariance
    }
}

/// The unscented Kalman filter on any manifold.
///
/// ```math
/// \begin{aligned}
/// \text{sigma points:}\quad & \mathcal{X}_0 = x, \qquad
///   \mathcal{X}_{\pm i} = x \boxplus \left(\pm \sqrt{(n+\lambda) P}\right)_i, \quad i = 1, \dots, n \\
/// \text{predict:}\quad & \mathcal{Y}_i = f(\mathcal{X}_i, u), \qquad
///   x^- = \operatorname{mean}_{\mathcal{M}} \lbrace \mathcal{Y}_i \rbrace, \qquad
///   P^- = \textstyle\sum_i w_i^c (\mathcal{Y}_i \boxminus x^-)(\mathcal{Y}_i \boxminus x^-)^\top + Q \\
/// \text{update:}\quad & \mathcal{Z}_i = h(\mathcal{X}_i^-), \qquad
///   \hat z = \operatorname{mean}_{\mathcal{M}} \lbrace \mathcal{Z}_i \rbrace, \qquad
///   S = \textstyle\sum_i w_i^c (\mathcal{Z}_i \boxminus \hat z)(\mathcal{Z}_i \boxminus \hat z)^\top + R \\
///   & P_{xz} = \textstyle\sum_i w_i^c (\mathcal{X}_i^- \boxminus x^-)(\mathcal{Z}_i \boxminus \hat z)^\top,
///   \qquad K = P_{xz} S^{-1} \\
///   & x = x^- \boxplus K (z \boxminus \hat z), \qquad P = P^- - K S K^\top
/// \end{aligned}
/// ```
///
/// It needs only [`GaussianProcess`] and [`GaussianMeasurement`]: no Jacobians. Sigma points are
/// generated with $\boxplus$ and averaged with [`weighted_mean`] (an iterated $\boxminus$/$\boxplus$
/// with a bounded iteration count), so it runs on rotations and other manifolds as well as on
/// $\mathbb{R}^n$. On a linear model it reproduces the Kalman filter exactly.
///
/// `X` is the state and `C` the [`Covariance`] representation. The sigma-point images are kept as
/// offsets in $n \times n$ (and $m \times n$) matrices, on the stack.
/// The scaling is set by [`UnscentedParameters`].
///
/// # Wide beliefs on a rotation
///
/// On $SO(2)$ or $SO(3)$ a sigma point more than $\pi$ from the mean comes round to the other side,
/// and $\mathcal{X}_i \boxminus x$ is the shorter way to it. The update uses that offset in $P_{xz}$,
/// so it still moves toward the measurement. It then starts from the variances of $P$ with the
/// correlations the points have, which are no longer those of $P$:
///
/// ```math
/// P^- \leftarrow P_\sigma + \operatorname{diag}(P^- - P_\sigma), \qquad
/// P_\sigma = \textstyle\sum_i w_i^c
///   (\mathcal{X}_i^- \boxminus x^-)(\mathcal{X}_i^- \boxminus x^-)^\top
/// ```
///
/// The prediction takes $P^-$ from the points alone, and at a full turn they are all back at the
/// mean, so it can come out far too certain. Keep standard deviations below
/// $\pi / \sqrt{n + \lambda}$ rad, which is $\pi / \sqrt{n}$ by default. For $n = 3$ that is
/// 1.8 rad, as wide as a heading that is not known at all.
///
/// # Covariance reset
///
/// After $x = x^- \boxplus K (z \boxminus \hat z)$, $P$ is still expressed in the tangent space
/// at $x^-$. The optional reset moves it to the tangent space at $x$, exactly as the
/// [`KalmanFilter`'s](KalmanFilter#covariance-reset) does:
///
/// ```math
/// P \leftarrow G P G^\top, \qquad
/// G = \left. \frac{\partial \left[ (x^- \boxplus (c + \delta)) \boxminus (x^- \boxplus c)
///   \right]}{\partial \delta} \right|_{\delta = 0}, \qquad
/// c = x \boxminus x^-
/// ```
///
/// It is off by default; turn it on with
/// [`with_covariance_reset`](UnscentedKalmanFilter::with_covariance_reset). On $\mathbb{R}^n$,
/// $G = I$, so it changes nothing. On a manifold, $G \approx I$ for small corrections, where the
/// difference is second order. After large ones, such as a large initial attitude error on
/// $SO(3)$, the filter without it is overconfident, and a gate on the NIS can then reject good
/// measurements. $c$ is the correction $K (z \boxminus \hat z)$ read back through $\boxminus$,
/// which keeps $G$ well-conditioned when the correction is past $\pi$ on $SO(3)$. $G$ is
/// [`Manifold::reset_jacobian`] when the state provides it, else central differences, which cost
/// $2n + 1$ evaluations of $\boxplus$ and $\boxminus$.
///
/// # Error handling
///
/// As with [`KalmanFilter`], [`predict`](Predict::predict) and [`update`](Update::update) compute
/// into temporaries and commit last, so on any error the belief is unchanged.
///
/// - [`FilterError::NotPositiveDefinite`] if $S$ or the new $P$ has no Cholesky factor. Sigma points
///   come from the factor of $P$, so a filter that kept such a $P$ could not take another step. A
///   negative $w_0^c$ can make $P$ indefinite. A step without noise can make it singular, such as a
///   perfect measurement or a transition that forgets part of the state.
/// - [`FilterError::NonFinite`] if a sigma point, a model output or a weight overflows (see
///   [`UnscentedParameters::new`]).
/// - [`FilterError::NotConverged`] if the mean of the sigma points does not settle within
///   [`mean_options`](UnscentedKalmanFilter::mean_options).
///
/// # Examples
///
/// A range-only sensor on a 2-D position, with no Jacobian written:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::filter::{Filter, Update};
/// use estimate::gaussian::Ukf;
/// use estimate::model::{GaussianMeasurement, MeasurementModel};
/// use nalgebra::{Matrix1, Matrix2, Vector1, Vector2};
///
/// /// z = ‖p‖.
/// struct Range;
/// impl MeasurementModel<Vector2<f64>> for Range {
///     type Z = Vector1<f64>;
/// }
/// impl GaussianMeasurement<Vector2<f64>> for Range {
///     fn observe(&self, position: &Vector2<f64>) -> Vector1<f64> {
///         Vector1::new(position.norm())
///     }
///     fn measurement_noise(&self, _position: &Vector2<f64>) -> Matrix1<f64> {
///         Matrix1::new(0.01)
///     }
/// }
///
/// let mut filter = Ukf::new(Vector2::new(3.0, 4.0), Dense::new(Matrix2::identity())?)?;
/// filter.update(&Range, &Vector1::new(5.5))?;
/// // The range moved the estimate outward, along the line of sight.
/// assert!((filter.belief().mean().norm() - 5.5).abs() < 0.2);
/// assert!(filter.belief().covariance().dense()[(0, 0)] < 1.0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnscentedKalmanFilter<X: Manifold, C>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    belief: Gaussian<X, C>,
    parameters: UnscentedParameters<X::Scalar>,
    mean_options: MeanOptions<X::Scalar>,
    /// Whether to apply $P \leftarrow G P G^\top$ after each update.
    covariance_reset: bool,
}

/// The unscented Kalman filter with a dense covariance.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::gaussian::Ukf;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// let filter = Ukf::new(Vector2::new(0.0, 1.0), Dense::new(Matrix2::identity())?)?;
/// assert_eq!(filter.parameters().spread(), 1.0);
/// # Ok::<(), FilterError>(())
/// ```
pub type Ukf<X> = UnscentedKalmanFilter<X, Dense<<X as Manifold>::Scalar, <X as Manifold>::Dim>>;

impl<T, X, C> UnscentedKalmanFilter<X, C>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// An unscented Kalman filter from an initial mean and covariance.
    ///
    /// The scaling defaults to [`UnscentedParameters::default`], the sigma-point mean to
    /// [`MeanOptions::default`], and the covariance reset is off.
    ///
    /// # Arguments
    ///
    /// * `mean` - The initial mean $x_0 \in \mathcal{M}$.
    /// * `covariance` - The initial covariance $P_0$ in the tangent space at $x_0$.
    ///
    /// # Returns
    ///
    /// The filter with belief $\mathcal{N}(x_0, P_0)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the mean has a NaN or infinite component.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::filter::Filter;
    /// use estimate::gaussian::Ukf;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let filter = Ukf::new(Vector2::new(1.0, 2.0), Dense::new(Matrix2::identity())?)?;
    /// assert_eq!(*filter.belief().mean(), Vector2::new(1.0, 2.0));
    ///
    /// let nan = Ukf::new(Vector2::new(f64::NAN, 0.0), Dense::new(Matrix2::identity())?);
    /// assert_eq!(nan.unwrap_err(), FilterError::NonFinite);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mean: X, covariance: C) -> Result<Self, FilterError> {
        Ok(Self {
            belief: Gaussian::new(mean, covariance)?,
            parameters: UnscentedParameters::default(),
            mean_options: MeanOptions::default(),
            covariance_reset: false,
        })
    }

    /// Sets the unscented scaling.
    ///
    /// # Arguments
    ///
    /// * `parameters` - $\alpha$, $\beta$ and $\kappa$.
    ///
    /// # Returns
    ///
    /// The filter, using `parameters` for every later step.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::{Ukf, UnscentedParameters};
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let parameters = UnscentedParameters::new(0.5, 2.0, 1.0)?;
    /// let filter = Ukf::new(Vector2::new(0.0, 0.0), Dense::new(Matrix2::identity())?)?.with_parameters(parameters);
    /// assert_eq!(filter.parameters(), &parameters);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_parameters(mut self, parameters: UnscentedParameters<T>) -> Self {
        self.parameters = parameters;
        self
    }

    /// Sets how the sigma-point mean on the manifold converges.
    ///
    /// # Arguments
    ///
    /// * `options` - The tolerance and iteration bound of [`weighted_mean`].
    ///
    /// # Returns
    ///
    /// The filter, using `options` for every later step.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Ukf;
    /// use estimate::manifold::MeanOptions;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let options = MeanOptions::new(1e-12, 50)?;
    /// let filter = Ukf::new(Vector2::new(0.0, 0.0), Dense::new(Matrix2::identity())?)?.with_mean_options(options);
    /// assert_eq!(filter.mean_options(), &options);
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_mean_options(mut self, options: MeanOptions<T>) -> Self {
        self.mean_options = options;
        self
    }

    /// Fuses another estimate of the same state, whose correlation with this one isn't known.
    ///
    /// The belief becomes [`Gaussian::intersect`] of the two; see there for what that promises. Use it for
    /// an estimate from a filter that this one has exchanged data with. For an independent measurement use
    /// [`update`](Update::update), which gives a better result.
    ///
    /// # Arguments
    ///
    /// * `other` - The other estimate $\mathcal{N}(x_b, P_b)$.
    ///
    /// # Returns
    ///
    /// Nothing: the belief is replaced by the fused one.
    ///
    /// # Errors
    ///
    /// Those of [`Gaussian::intersect`]. The belief is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::filter::Filter;
    /// use estimate::gaussian::{Gaussian, Ukf};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let mut filter = Ukf::new(Vector1::new(1.0), Dense::new(Matrix1::new(4.0))?)?;
    /// let received = Gaussian::new(Vector1::new(2.0), Dense::new(Matrix1::new(1.0))?)?;
    /// filter.intersect(&received)?;
    /// // Of two scalars, the better one is all that is certain.
    /// assert_eq!(filter.belief(), &received);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn intersect(&mut self, other: &Gaussian<X, C>) -> Result<(), FilterError> {
        self.belief = self.belief.intersect(other)?;
        Ok(())
    }

    /// Turns the covariance reset $P \leftarrow G P G^\top$ on or off.
    ///
    /// See [Covariance reset](UnscentedKalmanFilter#covariance-reset).
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether to reset the covariance after each update.
    ///
    /// # Returns
    ///
    /// The filter, with the setting applied.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Ukf;
    /// use estimate::manifold::so3::{Right, So3};
    /// use estimate::nalgebra::Matrix3;
    ///
    /// let filter: Ukf<So3<f64, Right>> =
    ///     Ukf::new(So3::identity(), Dense::new(Matrix3::identity())?)?.with_covariance_reset(true);
    /// assert!(filter.covariance_reset());
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub const fn with_covariance_reset(mut self, enabled: bool) -> Self {
        self.covariance_reset = enabled;
        self
    }

    /// The unscented scaling.
    ///
    /// # Returns
    ///
    /// $\alpha$, $\beta$ and $\kappa$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Ukf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let filter = Ukf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// assert_eq!(filter.parameters().distribution_correction(), 2.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn parameters(&self) -> &UnscentedParameters<T> {
        &self.parameters
    }

    /// The settings of the sigma-point mean.
    ///
    /// # Returns
    ///
    /// The tolerance and iteration bound.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::covariance::Dense;
    /// # use estimate::gaussian::Ukf;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let filter = Ukf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// assert_eq!(filter.mean_options().max_iterations(), 20);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn mean_options(&self) -> &MeanOptions<T> {
        &self.mean_options
    }

    /// Whether the covariance reset is on.
    ///
    /// # Returns
    ///
    /// `true` if updates apply $P \leftarrow G P G^\top$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Ukf;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let filter = Ukf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// assert!(!filter.covariance_reset());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn covariance_reset(&self) -> bool {
        self.covariance_reset
    }

    /// $\sqrt{(n + \lambda) P}$ and the weights, for the current belief.
    fn sigma_spread(&self) -> Result<SigmaSpread<T, X::Dim>, FilterError> {
        let weights = self.parameters.weights(X::Dim::DIM)?;
        let root = self.belief.covariance.square_root()? * weights.scale.clone().sqrt();
        Ok((root, weights))
    }
}

impl<X: Manifold, C> Filter for UnscentedKalmanFilter<X, C>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    type State = X;
    type Belief = Gaussian<X, C>;

    fn belief(&self) -> &Gaussian<X, C> {
        &self.belief
    }
}

impl<X: Manifold, C> Estimate for UnscentedKalmanFilter<X, C>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// x̂ = the mean.
    fn estimate(&self) -> Result<X, FilterError> {
        Ok(self.belief.mean.clone())
    }
}

impl<T, X, C, P> Predict<P> for UnscentedKalmanFilter<X, C>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    P: GaussianProcess<X>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// 𝒴ᵢ = f(𝒳ᵢ, u), x⁻ = mean_𝓜 𝒴ᵢ, P⁻ = Σ wᵢᶜ (𝒴ᵢ ⊟ x⁻)(𝒴ᵢ ⊟ x⁻)ᵀ + Q.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let state = &self.belief.mean;
        let (root, weights) = self.sigma_spread()?;
        let image = SigmaImage::new(state, &root, |sigma_point: &X| model.transition(sigma_point, input))?;
        let predicted_mean = image.mean(&weights, &self.mean_options)?;
        let process_noise = model.process_noise(state, input);
        let predicted_covariance = self
            .belief
            .covariance
            .with_dense(image.covariance(&predicted_mean, &weights) + process_noise)?;
        if !is_finite(&predicted_mean) {
            return Err(FilterError::NonFinite);
        }
        // The next step's sigma points need this factor.
        predicted_covariance.square_root()?;
        self.belief = Gaussian {
            mean: predicted_mean,
            covariance: predicted_covariance,
        };
        Ok(())
    }
}

impl<T, X, C, H> Update<H> for UnscentedKalmanFilter<X, C>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    H: GaussianMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<X::Dim, X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>
        + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
{
    type Report = GaussianReport<T, <H::Z as Manifold>::Dim>;

    /// ẑ = mean_𝓜 h(𝒳ᵢ), S = Σ wᵢᶜ (𝒵ᵢ ⊟ ẑ)(·)ᵀ + R, K = P_xz S⁻¹,
    /// x = x⁻ ⊞ K (z ⊟ ẑ), P = P⁻ − K S Kᵀ, then the optional reset.
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<Self::Report, FilterError> {
        let prior = &self.belief.mean;
        let (root, weights) = self.sigma_spread()?;
        let image = SigmaImage::new(prior, &root, |sigma_point: &X| model.observe(sigma_point))?;
        let predicted_measurement = image.mean(&weights, &self.mean_options)?;
        let measurement_noise = model.measurement_noise(prior);
        let innovation_covariance = image.covariance(&predicted_measurement, &weights) + measurement_noise;

        let state_offsets = SigmaOffsets::new(prior, root);
        let cross_covariance = image.cross_covariance(&state_offsets, &predicted_measurement, &weights);
        let gain = Gain::from_cross_covariance(&cross_covariance, innovation_covariance)?;
        let innovation = measurement.boxminus(&predicted_measurement);
        let report = GaussianReport::new(&gain, innovation)?;
        let correction: Tangent<X> = self.belief.covariance.applied_gain(&gain) * report.innovation();
        let posterior = prior.boxplus(&correction);
        if !is_finite(&posterior) {
            return Err(FilterError::NonFinite);
        }
        let mut covariance = state_offsets.prior_covariance(&self.belief.covariance, &weights)?;
        covariance.update_from_gain(&gain)?;
        if self.covariance_reset {
            reset_covariance(prior, &posterior, &mut covariance)?;
        }
        // The next step's sigma points need this factor.
        covariance.square_root()?;
        self.belief = Gaussian {
            mean: posterior,
            covariance,
        };
        Ok(report)
    }
}

impl<T, X, C, H> InflateObserved<H> for UnscentedKalmanFilter<X, C>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    H: GaussianMeasurement<X>,
    DefaultAllocator: Allocator<X::Dim>
        + Allocator<X::Dim, X::Dim>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, X::Dim>
        + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
{
    /// $G$ and $M$ from the sigma points, as in the update.
    fn inflate_observed(&mut self, model: &H, factor: T) -> Result<(), FilterError> {
        let (root, weights) = self.sigma_spread()?;
        let image = SigmaImage::new(&self.belief.mean, &root, |sigma_point: &X| model.observe(sigma_point))?;
        let predicted_measurement = image.mean(&weights, &self.mean_options)?;
        let predicted_covariance = image.covariance(&predicted_measurement, &weights);
        let state_offsets = SigmaOffsets::new(&self.belief.mean, root);
        let cross_covariance = image.cross_covariance(&state_offsets, &predicted_measurement, &weights);
        let mut covariance = self.belief.covariance.clone();
        inflate_covariance(
            &mut covariance,
            cross_covariance.transpose(),
            &predicted_covariance,
            factor,
        )?;
        // The next step's sigma points need this factor, which a huge increase can round away.
        covariance.square_root()?;
        self.belief.covariance = covariance;
        Ok(())
    }
}

/// A Gaussian belief in information form: $Y = P^{-1}$ and $y = P^{-1} x$.
///
/// $Y = 0$, $y = 0$ is a valid belief meaning "nothing known", which the covariance form can
/// only fake with a huge $P$. The mean and covariance exist only once $Y$ is positive definite.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::gaussian::Information;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// let belief = Information::from_mean_and_covariance(&Vector2::new(1.0, 2.0), &(Matrix2::identity() * 4.0))?;
/// assert!((belief.mean()? - Vector2::new(1.0, 2.0)).norm() < 1e-12);
///
/// let nothing = Information::new(Vector2::zeros(), Matrix2::<f64>::zeros())?;
/// assert_eq!(nothing.mean(), Err(FilterError::NotPositiveDefinite));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Information<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    vector: OVector<T, N>,
    matrix: OMatrix<T, N, N>,
}

impl<T: RealField, N: DimName> Information<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// An information-form belief from its vector and matrix.
    ///
    /// # Arguments
    ///
    /// * `vector` - The information vector $y = Y x$.
    /// * `matrix` - The information matrix $Y = P^{-1}$, symmetric positive semi-definite;
    ///   symmetrized here.
    ///
    /// # Returns
    ///
    /// The belief $(y, Y)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`]
    /// for a NaN or infinite entry.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gaussian::Information;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let belief = Information::new(Vector1::new(2.0), Matrix1::new(4.0))?;
    /// assert_eq!(belief.mean()?, Vector1::new(0.5));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(vector: OVector<T, N>, matrix: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        if !vector.iter().chain(matrix.iter()).all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        Ok(Self {
            vector,
            matrix: symmetrize(matrix),
        })
    }

    /// The information form of $\mathcal{N}(x, P)$.
    ///
    /// ```math
    /// Y = P^{-1}, \qquad y = P^{-1} x
    /// ```
    ///
    /// # Arguments
    ///
    /// * `mean` - The mean $x$.
    /// * `covariance` - The covariance $P$, symmetric positive definite.
    ///
    /// # Returns
    ///
    /// The belief $(y, Y)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] for a NaN or infinite entry, or if $P^{-1}$ or $P^{-1} x$ overflows,
    /// and [`FilterError::NotPositiveDefinite`] if $P$ has no Cholesky factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gaussian::Information;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let belief = Information::from_mean_and_covariance(&Vector1::new(3.0), &Matrix1::new(2.0))?;
    /// assert!((belief.matrix() - Matrix1::new(0.5)).norm() < 1e-12);
    /// assert!((belief.vector() - Vector1::new(1.5)).norm() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn from_mean_and_covariance(mean: &OVector<T, N>, covariance: &OMatrix<T, N, N>) -> Result<Self, FilterError> {
        // An infinite variance has a Cholesky factor, and would come back as Y = 0.
        if !mean.iter().chain(covariance.iter()).all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        let cholesky = Cholesky::new(symmetrize(covariance.clone())).ok_or(FilterError::NotPositiveDefinite)?;
        Self::new(cholesky.solve(mean), cholesky.inverse())
    }

    /// The information vector $y = P^{-1} x$.
    ///
    /// # Returns
    ///
    /// $y$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::Information;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let belief = Information::new(Vector1::new(2.0), Matrix1::new(4.0))?;
    /// assert!((belief.vector() - Vector1::new(2.0)).norm() < 1e-12);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub const fn vector(&self) -> &OVector<T, N> {
        &self.vector
    }

    /// The information matrix $Y = P^{-1}$.
    ///
    /// # Returns
    ///
    /// $Y$, symmetric positive semi-definite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::Information;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let belief = Information::new(Vector1::new(2.0), Matrix1::new(4.0))?;
    /// assert!((belief.matrix() - Matrix1::new(4.0)).norm() < 1e-12);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub const fn matrix(&self) -> &OMatrix<T, N, N> {
        &self.matrix
    }

    /// The mean $x = Y^{-1} y$, once $Y$ is positive definite.
    ///
    /// # Returns
    ///
    /// $x$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] while $Y$ is singular: some direction of the state is
    /// still unobserved, or its information is within rounding of zero in any units.
    /// [`FilterError::NonFinite`] if $x$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::gaussian::Information;
    /// # use estimate::nalgebra::{Matrix2, Vector2};
    /// // Only the first component is known.
    /// let partial = Information::new(Vector2::new(1.0, 0.0), Matrix2::new(1.0, 0.0, 0.0, 0.0))?;
    /// assert_eq!(partial.mean(), Err(FilterError::NotPositiveDefinite));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn mean(&self) -> Result<OVector<T, N>, FilterError> {
        let mean = self.cholesky()?.solve(&self.vector);
        if mean.iter().all(T::is_finite) {
            Ok(mean)
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The covariance $P = Y^{-1}$, once $Y$ is positive definite.
    ///
    /// # Returns
    ///
    /// $P$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] while $Y$ is singular, as for [`mean`](Self::mean), and
    /// [`FilterError::NonFinite`] if $P$ overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::Information;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let belief = Information::new(Vector1::new(2.0), Matrix1::new(4.0))?;
    /// assert_eq!(belief.covariance()?, Matrix1::new(0.25));
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn covariance(&self) -> Result<OMatrix<T, N, N>, FilterError> {
        let covariance = self.cholesky()?.inverse();
        if covariance.iter().all(T::is_finite) {
            Ok(covariance)
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The Cholesky factor of $Y$, refused unless $Y$ has full rank.
    ///
    /// A singular $Y$ that has been through a prediction or a sum carries rounding error and can
    /// factor anyway, which would invent a mean for an unobserved direction, so
    /// [`InformationRoot`] judges the rank.
    fn cholesky(&self) -> Result<Cholesky<T, N>, FilterError> {
        if InformationRoot::new(&self.matrix, self.vector.clone())?.has_full_rank() {
            Cholesky::new(self.matrix.clone()).ok_or(FilterError::NotPositiveDefinite)
        } else {
            Err(FilterError::NotPositiveDefinite)
        }
    }

    /// The point a nonlinear model is linearized at: the mean, or the origin while there is none
    /// ($Y$ is singular, or the mean overflows). The origin is exact for linear models.
    fn linearization_point(&self) -> OVector<T, N> {
        self.mean().unwrap_or_else(|_| self.vector.map(|_| T::zero()))
    }
}

/// An information-form belief as a least-squares problem, one column of $A$ and one entry of $b$
/// per observed direction.
///
/// ```math
/// Y = A A^\top, \qquad y = A b, \qquad
/// -\log p(x) = \tfrac{1}{2} \lVert A^\top x - b \rVert^2 + \text{const}
/// ```
///
/// $A$ has zero columns for the directions $Y$ knows nothing about.
struct InformationRoot<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// $A$.
    root: OMatrix<T, N, N>,
    /// $b$.
    whitened: OVector<T, N>,
}

impl<T: RealField, N: DimName> InformationRoot<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// Factors $Y$ by Cholesky with pivoting, stopping where only rounding error is left.
    ///
    /// ```math
    /// D^{-1} Y D^{-1} = B B^\top, \qquad A = D B, \qquad D = \operatorname{diag}(\sqrt{Y_{ii}})
    /// ```
    ///
    /// The unit diagonal of $D^{-1} Y D^{-1}$ makes the result independent of the state's units.
    /// Taking the largest pivot first keeps rounding error in the later ones near
    /// $n \varepsilon$; in index order, two strongly correlated components would magnify it. A
    /// direction counts as observed if its pivot is over $16 n \varepsilon$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if what is left of $D^{-1} Y D^{-1}$ is over
    /// $\sqrt{\varepsilon}$, too much for rounding: $Y$ is indefinite.
    fn new(matrix: &OMatrix<T, N, N>, mut vector: OVector<T, N>) -> Result<Self, FilterError> {
        let deviation = matrix.diagonal().map(|information| information.max(T::zero()).sqrt());
        let inverse_deviation = deviation.map(|value| if value > T::zero() { T::one() / value } else { value });
        let mut remaining = matrix.clone();
        for (mut column, scale) in remaining.column_iter_mut().zip(inverse_deviation.iter()) {
            // Yᵢᵢ ≤ 0 allows no other entry in the column than zeros.
            if *scale == T::zero() && column.iter().any(|entry| *entry != T::zero()) {
                return Err(FilterError::NotPositiveDefinite);
            }
            column *= scale.clone();
            column.component_mul_assign(&inverse_deviation);
        }
        vector.component_mul_assign(&inverse_deviation);

        let mut root = OMatrix::<T, N, N>::zeros();
        let mut whitened = OVector::<T, N>::zeros();
        for (mut column, entry) in root.column_iter_mut().zip(whitened.iter_mut()) {
            let (index, pivot) = remaining.diagonal().argmax();
            if pivot <= rounding_tolerance::<T, N>() {
                break;
            }
            let pivot_root = pivot.sqrt();
            let pivot_column = remaining.column(index) / pivot_root.clone();
            // b by forward substitution, in the order of the pivots.
            *entry = vector.get(index).cloned().unwrap_or_else(T::zero) / pivot_root;
            vector -= &pivot_column * entry.clone();
            // C ← C − c cᵀ
            remaining.ger(-T::one(), &pivot_column, &pivot_column, T::one());
            column.copy_from(&pivot_column.component_mul(&deviation));
        }
        let largest_error = T::default_epsilon().sqrt();
        if remaining.iter().all(|error| error.clone().abs() <= largest_error) {
            Ok(Self { root, whitened })
        } else {
            Err(FilterError::NotPositiveDefinite)
        }
    }

    /// Whether every direction is observed, so that $Y$ is positive definite.
    fn has_full_rank(&self) -> bool {
        self.root
            .column_iter()
            .all(|column| column.iter().any(|entry| *entry != T::zero()))
    }

    /// The belief after $x \leftarrow F x + L \xi$ with $\xi \sim \mathcal{N}(0, I)$.
    ///
    /// ```math
    /// A A^\top \leftarrow (I + M L L^\top)^{-1} M, \qquad
    /// A b \leftarrow (I + M L L^\top)^{-1} F^{-\top} A b, \qquad
    /// M = F^{-\top} A A^\top F^{-1}
    /// ```
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a noise column is too large to be measured against $A$.
    fn propagate(
        mut self,
        inverse_transition: &OMatrix<T, N, N>,
        noise_root: &OMatrix<T, N, N>,
    ) -> Result<Self, FilterError> {
        self.root = inverse_transition.tr_mul(&self.root);
        for direction in noise_root.column_iter() {
            self.add_noise(&direction.into_owned())?;
        }
        Ok(self)
    }

    /// The belief in $\bar x + x$, where this one is in $x$: $Y = A A^\top$, $y = Y \bar x + A b$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if $Y$ or $y$ overflows.
    fn belief_about(&self, point: &OVector<T, N>) -> Result<Information<T, N>, FilterError> {
        let matrix = &self.root * self.root.transpose();
        let vector = &matrix * point + &self.root * &self.whitened;
        Information::new(vector, matrix)
    }

    /// The belief after $x \leftarrow x + l \xi$ with a scalar $\xi \sim \mathcal{N}(0, 1)$.
    ///
    /// The old state is $x - l \xi$, so the problem gains the unknown $\xi$ and the row
    /// $\xi = 0$. Givens rotations $\Theta$ move $\xi$ out of every other row, which then hold the
    /// new belief:
    ///
    /// ```math
    /// \Theta \begin{bmatrix} 0 & 1 & 0 \\ A^\top & -A^\top l & b \end{bmatrix}
    ///   = \begin{bmatrix} * & * & * \\ A'^\top & 0 & b' \end{bmatrix}, \qquad
    /// A' A'^\top = A \left( I - \frac{a a^\top}{1 + a^\top a} \right) A^\top, \quad a = A^\top l
    /// ```
    ///
    /// Subtracting that last fraction instead loses everything once $a^\top a$ is over
    /// $1 / \varepsilon$, when the noise is much larger than the old uncertainty. Rotations have
    /// nothing to cancel, and $A' A'^\top$ is positive semi-definite whatever they round to.
    fn add_noise(&mut self, direction: &OVector<T, N>) -> Result<(), FilterError> {
        let projections = self.root.tr_mul(direction);
        // The row that starts as ξ = 0: its part in x, its part in ξ and its right-hand side.
        let mut noise_column = OVector::<T, N>::zeros();
        let mut noise_length = T::one();
        let mut noise_entry = T::zero();
        for ((mut column, entry), projection) in self
            .root
            .column_iter_mut()
            .zip(self.whitened.iter_mut())
            .zip(projections.iter())
        {
            let length = noise_length.clone().hypot(projection.clone());
            let cosine = noise_length / length.clone();
            let sine = projection.clone() / length.clone();
            let rotated_column = &column * cosine.clone() + &noise_column * sine.clone();
            let rotated_entry = entry.clone() * cosine.clone() + noise_entry.clone() * sine.clone();
            noise_column = noise_column * cosine.clone() - &column * sine.clone();
            noise_entry = noise_entry * cosine - entry.clone() * sine;
            noise_length = length;
            column.copy_from(&rotated_column);
            *entry = rotated_entry;
        }
        // An infinite length would have divided the belief away to nothing.
        if noise_length.is_finite() {
            Ok(())
        } else {
            Err(FilterError::NonFinite)
        }
    }
}

/// $16 n \varepsilon$: a few units of rounding for each term of a sum over the state, relative to
/// terms of order one.
fn rounding_tolerance<T: RealField, N: DimName>() -> T {
    let sixteen_epsilon: T = T::default_epsilon() * nalgebra::convert::<f64, T>(16.0);
    (0..N::DIM).fold(T::zero(), |sum, _| sum + sixteen_epsilon.clone())
}

/// $F^{-1}$, or `None` if $F$ is singular to working precision.
///
/// The computed inverse $G$ is judged by its residual $R = I - F G$ and by how many digits cancel
/// in the sums $\sum_j F_{ij} G_{ji} = 1$:
///
/// ```math
/// \lvert R_{ii} \rvert \le 0.01, \qquad
/// \sum_j \lvert F_{ij} \rvert \, \lvert G_{ji} \rvert < \frac{1}{16 n \varepsilon}
/// ```
///
/// Unlike the condition number, neither depends on the state's units, which cancel in every term.
/// The residual also catches a determinant that overflowed or lost its digits near zero.
///
/// One Newton step, $F^{-1} \approx G + G R$, then corrects $G$. An entry that the step cancels, to
/// within 1%, held no correct digit and is set to zero. Where $F^{-1}$ has a zero, the row swaps of an
/// LU inverse leave rounding instead, which would pass a little information on to a component that
/// was never observed.
fn accurate_inverse<T: RealField, N: DimName>(matrix: &OMatrix<T, N, N>) -> Option<OMatrix<T, N, N>>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    let mut inverse = matrix.clone().try_inverse()?;
    let residual = OMatrix::<T, N, N>::identity() - matrix * &inverse;
    let largest_error: T = nalgebra::convert(0.01);
    // Every entry of the inverse is in one of these sums, and a NaN or infinite one fails them.
    let is_accurate = matrix
        .row_iter()
        .zip(inverse.column_iter())
        .zip(residual.diagonal().iter())
        .all(|((row, column), error)| {
            let cancellation = row
                .iter()
                .zip(column.iter())
                .fold(T::zero(), |sum, (entry, inverse_entry)| {
                    sum + (entry.clone() * inverse_entry.clone()).abs()
                });
            error.clone().abs() <= largest_error && cancellation * rounding_tolerance::<T, N>() < T::one()
        });
    if !is_accurate {
        return None;
    }
    let correction = &inverse * residual;
    inverse.zip_apply(&correction, |entry, correction| {
        let corrected = entry.clone() + correction;
        *entry = if corrected.clone().abs() <= entry.clone().abs() * largest_error.clone() || *entry == T::zero() {
            T::zero()
        } else {
            corrected
        };
    });
    Some(inverse)
}

/// One measurement's contribution to an information-form belief.
///
/// ```math
/// \Delta Y = H^\top R^{-1} H, \qquad
/// \Delta y = H^\top R^{-1} \left( z \boxminus h(\bar x) + H \bar x \right)
/// ```
///
/// $\bar x$ is the linearization point; for a linear model $h(\bar x) = H \bar x$ and
/// $\Delta y = H^\top R^{-1} z$ whatever it is. Contributions are independent of the belief, so
/// they can be computed elsewhere (another sensor node, another thread) and summed in any order:
/// fusing their sum equals fusing them one by one.
///
/// # Examples
///
/// Two sensors, fused as one sum:
///
/// ```
/// use estimate::FilterError;
/// use estimate::gaussian::InformationContribution;
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(2.0))?;
/// let first = InformationContribution::from_measurement(&sensor, &Vector1::new(1.0), &Vector1::zeros())?;
/// let second = InformationContribution::from_measurement(&sensor, &Vector1::new(3.0), &Vector1::zeros())?;
/// let both = first.combined(&second)?;
/// assert!((both.matrix() - Matrix1::new(1.0)).norm() < 1e-12); // 1/2 + 1/2
/// assert!((both.vector() - Vector1::new(2.0)).norm() < 1e-12); // (1 + 3)/2
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InformationContribution<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    matrix: OMatrix<T, N, N>,
    vector: OVector<T, N>,
}

impl<T: RealField, N: DimName> InformationContribution<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// The contribution of one measurement, linearized at a given point.
    ///
    /// ```math
    /// \Delta Y = H^\top R^{-1} H, \qquad
    /// \Delta y = H^\top R^{-1} \left( z \boxminus h(\bar x) + H \bar x \right)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `model` - The measurement model, with $h$, $R$ and $H$.
    /// * `measurement` - The measurement $z$.
    /// * `linearization_point` - $\bar x$, where $h$ and $H$ are evaluated.
    ///
    /// # Returns
    ///
    /// $(\Delta y, \Delta Y)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if $R$ has no Cholesky factor, and [`FilterError::NonFinite`]
    /// for a NaN or infinite value, including one from the model.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::gaussian::InformationContribution;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1x2, Matrix1, Matrix2, Vector1, Vector2};
    ///
    /// // z = x₀ with R = 0.5: ΔY = Hᵀ H / 0.5.
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5))?;
    /// let contribution = InformationContribution::from_measurement(&sensor, &Vector1::new(3.0), &Vector2::zeros())?;
    /// assert!((contribution.matrix() - Matrix2::new(2.0, 0.0, 0.0, 0.0)).norm() < 1e-12);
    /// assert!((contribution.vector() - Vector2::new(6.0, 0.0)).norm() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn from_measurement<H>(
        model: &H,
        measurement: &H::Z,
        linearization_point: &OVector<T, N>,
    ) -> Result<Self, FilterError>
    where
        H: GaussianMeasurement<OVector<T, N>> + LinearizeMeasurement<OVector<T, N>>,
        DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, N>
            + Allocator<N, <H::Z as Manifold>::Dim>,
    {
        let linearized = Linearized::new(model, measurement, linearization_point)?;
        // Rᵀ⁻¹ H via Cholesky: R⁻¹ H = solve(R, H), R⁻¹ r = solve(R, r).
        let weighted_jacobian = linearized.noise.solve(&linearized.observation_jacobian);
        let pseudo_measurement = &linearized.innovation + &linearized.observation_jacobian * linearization_point;
        let matrix = symmetrize(linearized.observation_jacobian.transpose() * &weighted_jacobian);
        let vector = weighted_jacobian.transpose() * pseudo_measurement;
        if matrix.iter().chain(vector.iter()).all(T::is_finite) {
            Ok(Self { matrix, vector })
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The sum of two contributions, as one.
    ///
    /// ```math
    /// (\Delta Y_1 + \Delta Y_2, \; \Delta y_1 + \Delta y_2)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `other` - The contribution to add.
    ///
    /// # Returns
    ///
    /// The combined contribution.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the sum overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::gaussian::InformationContribution;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let one = InformationContribution::from_measurement(&sensor, &Vector1::new(1.0), &Vector1::zeros())?;
    /// assert!((one.combined(&one)?.matrix() - Matrix1::new(2.0)).norm() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn combined(&self, other: &Self) -> Result<Self, FilterError> {
        let matrix = &self.matrix + &other.matrix;
        let vector = &self.vector + &other.vector;
        if matrix.iter().chain(vector.iter()).all(T::is_finite) {
            Ok(Self { matrix, vector })
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The information matrix increment $\Delta Y = H^\top R^{-1} H$.
    ///
    /// # Returns
    ///
    /// $\Delta Y$, symmetric positive semi-definite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::InformationContribution;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let sensor = LinearMeasurement::new(Matrix1::new(2.0), Matrix1::new(4.0))?;
    /// let contribution = InformationContribution::from_measurement(&sensor, &Vector1::new(1.0), &Vector1::zeros())?;
    /// assert!((contribution.matrix() - Matrix1::new(1.0)).norm() < 1e-12); // 2 · 2 / 4
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub const fn matrix(&self) -> &OMatrix<T, N, N> {
        &self.matrix
    }

    /// The information vector increment $\Delta y = H^\top R^{-1} z$ (for a linear model).
    ///
    /// # Returns
    ///
    /// $\Delta y$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::gaussian::InformationContribution;
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let sensor = LinearMeasurement::new(Matrix1::new(2.0), Matrix1::new(4.0))?;
    /// let contribution = InformationContribution::from_measurement(&sensor, &Vector1::new(1.0), &Vector1::zeros())?;
    /// assert!((contribution.vector() - Vector1::new(0.5)).norm() < 1e-12); // 2 · 1 / 4
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub const fn vector(&self) -> &OVector<T, N> {
        &self.vector
    }
}

/// $h$, $H$, $R$ and the residual $z \boxminus h(\bar x)$ at one linearization point.
struct Linearized<T: RealField, N: DimName, M: DimName>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M> + Allocator<M, N>,
{
    innovation: OVector<T, M>,
    observation_jacobian: OMatrix<T, M, N>,
    noise: Cholesky<T, M>,
}

impl<T: RealField, N: DimName, M: DimName> Linearized<T, N, M>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N> + Allocator<M> + Allocator<M, M> + Allocator<M, N>,
{
    fn new<H>(model: &H, measurement: &H::Z, point: &OVector<T, N>) -> Result<Self, FilterError>
    where
        H: GaussianMeasurement<OVector<T, N>> + LinearizeMeasurement<OVector<T, N>>,
        H::Z: Manifold<Dim = M>,
    {
        let predicted = model.observe(point);
        let innovation = measurement.boxminus(&predicted);
        let observation_jacobian = model.observation_jacobian(point)?;
        let measurement_noise = model.measurement_noise(point);
        if !innovation
            .iter()
            .chain(observation_jacobian.iter())
            .chain(measurement_noise.iter())
            .all(T::is_finite)
        {
            return Err(FilterError::NonFinite);
        }
        let noise = Cholesky::new(symmetrize(measurement_noise)).ok_or(FilterError::NotPositiveDefinite)?;
        Ok(Self {
            innovation,
            observation_jacobian,
            noise,
        })
    }
}

/// What an information filter update reports.
///
/// ```math
/// \log p(z_k \mid z_{1:k-1}) = -\tfrac{1}{2}\left( \nu^\top S^{-1} \nu + \log \lvert 2\pi S \rvert \right),
/// \qquad S = H Y^{-1} H^\top + R
/// ```
///
/// $S$ needs the prior covariance $Y^{-1}$, which does not exist while $Y$ is singular: under an
/// improper (partly flat) prior the evidence is not a number. Then, and if the prior mean or
/// covariance overflows,
/// [`log_likelihood`](Self::log_likelihood) is `None` and
/// [`log_marginal_likelihood`](UpdateReport::log_marginal_likelihood) returns $0$: the update
/// contributes nothing to a summed log-likelihood. Check [`log_likelihood`](Self::log_likelihood)
/// before comparing models.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Update, UpdateReport};
/// use estimate::gaussian::{Information, InformationFilter};
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// let mut filter = InformationFilter::new(Information::new(Vector1::zeros(), Matrix1::zeros())?);
/// let first = filter.update(&sensor, &Vector1::new(2.0))?;
/// assert_eq!(first.log_likelihood(), None); // no prior yet
/// assert_eq!(first.log_marginal_likelihood(), 0.0);
/// let second = filter.update(&sensor, &Vector1::new(2.0))?;
/// assert!(second.log_likelihood().is_some());
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InformationReport<T> {
    log_likelihood: Option<T>,
}

impl<T: RealField> InformationReport<T> {
    /// $\log p(z_k \mid z_{1:k-1})$, if the prior was proper.
    ///
    /// # Returns
    ///
    /// `Some` once the prior information matrix was positive definite, `None` before, or if the prior
    /// mean or covariance overflowed.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::Update;
    /// # use estimate::gaussian::{Information, InformationFilter};
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// // Prior N(0, 1), so z ~ N(0, 2).
    /// let prior = Information::from_mean_and_covariance(&Vector1::new(0.0), &Matrix1::new(1.0))?;
    /// let mut filter = InformationFilter::new(prior);
    /// let log_likelihood = filter.update(&sensor, &Vector1::new(0.0))?.log_likelihood();
    /// let expected = -0.5 * (4.0 * core::f64::consts::PI).ln();
    /// assert!(log_likelihood.is_some_and(|value| (value - expected).abs() < 1e-12));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn log_likelihood(&self) -> Option<T> {
        self.log_likelihood.clone()
    }
}

impl<T: RealField> UpdateReport for InformationReport<T> {
    type Scalar = T;

    fn log_marginal_likelihood(&self) -> T {
        self.log_likelihood.clone().unwrap_or_else(T::zero)
    }
}

/// The information filter: a Kalman filter in information form, on $\mathbb{R}^n$.
///
/// ```math
/// \begin{aligned}
/// \text{update:}\quad & Y = Y^- + H^\top R^{-1} H, \qquad
///   y = y^- + H^\top R^{-1} \left( z \boxminus h(\bar x) + H \bar x \right) \\
/// \text{predict:}\quad & M = F^{-\top} Y F^{-1}, \qquad
///   Y^- = (I + M Q)^{-1} M, \qquad
///   y^- = Y^- f(\bar x, u) + (I + M Q)^{-1} F^{-\top} \left( y - Y \bar x \right)
/// \end{aligned}
/// ```
///
/// It can start from "nothing known" ($Y = 0$), and an update is a sum, so contributions from
/// many sensors or nodes ([`InformationContribution`]) can be computed separately and fused in
/// any order with [`fuse`](Self::fuse). With linear models it is the information filter; with
/// [`LinearizeProcess`] / [`LinearizeMeasurement`] models it is the extended information filter.
///
/// - **Linearization point.** $\bar x = Y^{-1} y$, the mean, once $Y$ is positive definite. Before
///   that, or if the mean overflows, it is the origin, which is exact for linear models (where
///   $f(\bar x, u) - F \bar x = B u$ and $H \bar x - h(\bar x) = 0$ anywhere) but not for nonlinear
///   ones: a nonlinear model needs enough information for a mean before its first step.
/// - **Prediction.** The information-form recursion above needs $F$ invertible and works with any
///   $Y$, including $Y = 0$ (prediction adds no information, so $Y^- = 0$). It is computed from a
///   square root of $Y$ without subtracting, so $Y^-$ stays accurate and positive semi-definite
///   however large $M Q$ is. If $F$ is singular, or so close to it that $F^{-1}$ is mostly rounding
///   error or overflows, and $Y$ is positive definite, it predicts in covariance form instead,
///   $Y^- = (F Y^{-1} F^\top + Q)^{-1}$. With both singular it returns
///   [`FilterError::NotPositiveDefinite`].
/// - **Rank.** Whether $Y$ is positive definite is judged after scaling it to a unit diagonal, so it
///   doesn't depend on the units of the state. A direction whose information is within rounding of
///   zero, relative to its own components, counts as unobserved.
/// - **Log-likelihood.** Reported only once the prior is proper; see [`InformationReport`].
///
/// The state is an `OVector` ($y = Y x$ needs a vector space). On `Err` the belief is unchanged.
///
/// # Examples
///
/// Three range-rate sensors with no prior at all:
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Filter, Update};
/// use estimate::gaussian::{Information, InformationFilter};
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1x2, Matrix1, Matrix2, Vector1, Vector2};
///
/// let mut filter = InformationFilter::new(Information::new(Vector2::zeros(), Matrix2::zeros())?);
/// let along_x = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(1.0))?;
/// let along_y = LinearMeasurement::new(Matrix1x2::new(0.0, 1.0), Matrix1::new(1.0))?;
/// filter.update(&along_x, &Vector1::new(3.0))?;
/// assert!(filter.belief().mean().is_err()); // y still unknown
/// filter.update(&along_y, &Vector1::new(-1.0))?;
/// assert!((filter.belief().mean()? - Vector2::new(3.0, -1.0)).norm() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InformationFilter<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    belief: Information<T, N>,
}

impl<T: RealField, N: DimName> InformationFilter<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// An information filter from an initial belief.
    ///
    /// # Arguments
    ///
    /// * `belief` - The initial $(y_0, Y_0)$; $(0, 0)$ for no prior.
    ///
    /// # Returns
    ///
    /// The filter.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::filter::Filter;
    /// use estimate::gaussian::{Information, InformationFilter};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let filter = InformationFilter::new(Information::new(Vector1::new(0.0), Matrix1::new(0.0))?);
    /// assert!((filter.belief().matrix() - Matrix1::new(0.0)).norm() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn new(belief: Information<T, N>) -> Self {
        Self { belief }
    }

    /// One measurement's contribution, linearized at the current mean.
    ///
    /// While the mean does not exist ($Y$ singular) it is linearized at the origin, which is exact
    /// for linear models.
    ///
    /// # Arguments
    ///
    /// * `model` - The measurement model.
    /// * `measurement` - The measurement $z$.
    ///
    /// # Returns
    ///
    /// $(\Delta y, \Delta Y)$, ready for [`fuse`](Self::fuse) here or on another node.
    ///
    /// # Errors
    ///
    /// As [`InformationContribution::from_measurement`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::gaussian::{Information, InformationFilter};
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let filter = InformationFilter::new(Information::new(Vector1::zeros(), Matrix1::zeros())?);
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.25))?;
    /// let contribution = filter.contribution(&sensor, &Vector1::new(1.0))?;
    /// assert!((contribution.matrix() - Matrix1::new(4.0)).norm() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn contribution<H>(&self, model: &H, measurement: &H::Z) -> Result<InformationContribution<T, N>, FilterError>
    where
        H: GaussianMeasurement<OVector<T, N>> + LinearizeMeasurement<OVector<T, N>>,
        DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, N>
            + Allocator<N, <H::Z as Manifold>::Dim>,
    {
        InformationContribution::from_measurement(model, measurement, &self.belief.linearization_point())
    }

    /// Adds a contribution to the belief.
    ///
    /// ```math
    /// Y \leftarrow Y + \Delta Y, \qquad y \leftarrow y + \Delta y
    /// ```
    ///
    /// # Arguments
    ///
    /// * `contribution` - One measurement's contribution, or a sum of several.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the belief includes it.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the sum overflows. The belief is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// use estimate::filter::Filter;
    /// # use estimate::gaussian::{Information, InformationFilter};
    /// # use estimate::model::LinearMeasurement;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// let mut filter = InformationFilter::new(Information::new(Vector1::zeros(), Matrix1::zeros())?);
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let total = filter.contribution(&sensor, &Vector1::new(1.0))?.combined(&filter.contribution(&sensor, &Vector1::new(3.0))?)?;
    /// filter.fuse(&total)?;
    /// assert!((filter.belief().mean()? - Vector1::new(2.0)).norm() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn fuse(&mut self, contribution: &InformationContribution<T, N>) -> Result<(), FilterError> {
        let belief = Information::new(
            &self.belief.vector + &contribution.vector,
            &self.belief.matrix + &contribution.matrix,
        )?;
        self.belief = belief;
        Ok(())
    }
}

impl<T: RealField, N: DimName> Filter for InformationFilter<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    type State = OVector<T, N>;
    type Belief = Information<T, N>;

    fn belief(&self) -> &Information<T, N> {
        &self.belief
    }
}

impl<T: RealField, N: DimName> Estimate for InformationFilter<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// x̂ = Y⁻¹ y.
    fn estimate(&self) -> Result<OVector<T, N>, FilterError> {
        self.belief.mean()
    }
}

impl<T, N, P> Predict<P> for InformationFilter<T, N>
where
    T: RealField,
    N: DimName,
    P: GaussianProcess<OVector<T, N>> + LinearizeProcess<OVector<T, N>>,
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// M = F⁻ᵀ Y F⁻¹, Y⁻ = (I + M Q)⁻¹ M, y⁻ = Y⁻ f(x̄, u) + (I + M Q)⁻¹ F⁻ᵀ (y − Y x̄).
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let mean = self.belief.mean();
        let point = mean.clone().unwrap_or_else(|_| OVector::<T, N>::zeros());
        let transition_jacobian = model.transition_jacobian(&point, input)?;
        let process_noise = model.process_noise(&point, input);
        let predicted_point = model.transition(&point, input);
        if !predicted_point
            .iter()
            .chain(transition_jacobian.iter())
            .chain(process_noise.iter())
            .all(T::is_finite)
        {
            return Err(FilterError::NonFinite);
        }
        let information_form = if let Some(inverse_transition) = accurate_inverse(&transition_jacobian) {
            let noise_root = crate::model::semidefinite_cholesky(&process_noise)?;
            // y − Y x̄ is zero at the mean, and y at the origin.
            let deviation = if mean.is_ok() {
                OVector::<T, N>::zeros()
            } else {
                self.belief.vector.clone()
            };
            InformationRoot::new(&self.belief.matrix, deviation)?
                .propagate(&inverse_transition, &noise_root)
                .and_then(|predicted| predicted.belief_about(&predicted_point))
                .ok()
        } else {
            None
        };
        self.belief = if let Some(belief) = information_form {
            belief
        } else {
            // F is singular, or F⁻ᵀ Y F⁻¹ overflows: predict in covariance form, which needs a mean.
            mean?;
            let predicted_covariance =
                &transition_jacobian * self.belief.covariance()? * transition_jacobian.transpose() + process_noise;
            Information::from_mean_and_covariance(&predicted_point, &predicted_covariance)?
        };
        Ok(())
    }
}

impl<T, N, H> Update<H> for InformationFilter<T, N>
where
    T: RealField,
    N: DimName,
    H: GaussianMeasurement<OVector<T, N>> + LinearizeMeasurement<OVector<T, N>>,
    DefaultAllocator: Allocator<N>
        + Allocator<N, N>
        + Allocator<<H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
        + Allocator<<H::Z as Manifold>::Dim, N>
        + Allocator<N, <H::Z as Manifold>::Dim>,
{
    type Report = InformationReport<T>;

    /// Y = Y⁻ + Hᵀ R⁻¹ H, y = y⁻ + Hᵀ R⁻¹ (z ⊟ h(x̄) + H x̄).
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<InformationReport<T>, FilterError> {
        let mean = self.belief.mean();
        let point = mean.clone().unwrap_or_else(|_| OVector::<T, N>::zeros());
        let contribution = InformationContribution::from_measurement(model, measurement, &point)?;
        // log p(z | z_{1:k−1}) from S = H Y⁻¹ Hᵀ + R, only with a proper prior. The innovation is
        // about the mean, so P alone is not enough.
        let log_likelihood = match mean.and_then(|_| self.belief.covariance()) {
            Ok(covariance) => {
                let linearized = Linearized::new(model, measurement, &point)?;
                let measurement_noise = linearized.noise.l() * linearized.noise.l().transpose();
                let gain = Dense::new(covariance)?.gain(&linearized.observation_jacobian, &measurement_noise)?;
                Some(gain.log_likelihood(&linearized.innovation)?)
            }
            Err(_) => None,
        };
        self.fuse(&contribution)?;
        Ok(InformationReport { log_likelihood })
    }
}

/// $(A + A^\top) / 2$, halving first so finite entries cannot overflow.
fn symmetrize<T: RealField, N: DimName>(matrix: OMatrix<T, N, N>) -> OMatrix<T, N, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    let half: T = nalgebra::convert(0.5);
    let transposed = matrix.transpose();
    matrix * half.clone() + transposed * half
}

/// The covariance reset shared by the Kalman and unscented filters: moves $P$ from the tangent
/// space at the prior $x^-$ to the one at the posterior $x$.
///
/// ```math
/// P \leftarrow G P G^\top, \qquad
/// G = \left. \frac{\partial \left[ (x^- \boxplus (c + \delta)) \boxminus (x^- \boxplus c)
///   \right]}{\partial \delta} \right|_{\delta = 0}, \qquad
/// c = x \boxminus x^-
/// ```
///
/// $c$ is the update's correction $K y$ read back through $\boxminus$. The two are equal while
/// $K y$ is inside the region where $\boxminus$ undoes $\boxplus$. Past it, such as a correction
/// over $\pi$ on $SO(3)$, $c$ is the shorter correction to the same posterior. $G$ at $K y$ would
/// be ill-conditioned there, and singular for a full turn, where it would collapse $P$.
///
/// $G$ is [`Manifold::reset_jacobian`] when the state knows it, else central differences. Callers
/// pass a temporary covariance and commit it only on `Ok`, so an error leaves their belief as it
/// was.
#[inline(never)]
pub(crate) fn reset_covariance<T, X, C>(prior: &X, posterior: &X, covariance: &mut C) -> Result<(), FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    covariance.propagate(
        &reset_jacobian(prior, posterior)?,
        &OMatrix::<T, X::Dim, X::Dim>::zeros(),
    )
}

/// The $G$ of [`reset_covariance`].
pub(crate) fn reset_jacobian<T, X>(prior: &X, posterior: &X) -> Result<StateMatrix<X>, FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let correction = posterior.boxminus(prior);
    prior.reset_jacobian(&correction).map_or_else(
        || central_difference(&correction, |delta: &Tangent<X>| prior.boxplus(delta)),
        Ok,
    )
}

/// $J P_b J^\top$: the covariance of `other` in the tangent space at the mean of `own`.
///
/// ```math
/// J = \left. \frac{\partial \left[ (x_b \boxplus \delta) \boxminus x_a \right]}{\partial \delta}
///   \right|_{\delta = 0}
/// ```
///
/// $J$ is the inverse of the reset Jacobian at $c = x_b \boxminus x_a$ when the state knows that, else it
/// comes from central differences.
pub(crate) fn transport_covariance<T, X, C>(
    own: &Gaussian<X, C>,
    other: &Gaussian<X, C>,
    offset: &Tangent<X>,
) -> Result<OMatrix<T, X::Dim, X::Dim>, FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let jacobian = match own.mean.reset_jacobian(offset) {
        Some(reset) => reset.try_inverse().ok_or(FilterError::NonFinite)?,
        None => central_difference(&other.mean, |state: &X| state.boxminus(&own.mean))?,
    };
    let mut covariance = other.covariance.clone();
    covariance.propagate(&jacobian, &OMatrix::<T, X::Dim, X::Dim>::zeros())?;
    Ok(covariance.dense())
}

/// Halvings of $[0, 1]$ in the search for the weight, so that it is within $2^{-16}$ of the best.
///
/// Any weight is safe, so this only decides how much is given away. $\ln \det P$ is flat at the best
/// weight, with a curvature of about $n^2$ at most, so the loss is about $n^2 2^{-32}$.
const WEIGHT_HALVINGS: usize = 16;

/// The weight $\omega$ of $P_a$ that makes the determinant of the intersection smallest.
///
/// ```math
/// \det P = \frac{\det P_a \det P_b}{\det M(\omega)}, \qquad M(\omega) = \omega P_b + (1 - \omega) P_a
/// ```
///
/// $\ln \det M$ is concave, so its slope changes sign once: bisection finds where. If it does not change
/// sign inside the interval, the weight is exactly 0 or 1. For equal covariances, where every weight is the
/// best one, it is $1/2$, which does not depend on the order.
///
/// The slope is $n - \operatorname{tr}(P_b^{-1} P_a)$ at $\omega = 1$, and
/// $\operatorname{tr}(P_a^{-1} P_b) - n$ at $\omega = 0$. A trace too large for `T` has the same sign as
/// one that fits, so covariances of any two sizes have an answer.
fn intersection_weight<T: RealField, N: DimName>(
    first: &OMatrix<T, N, N>,
    second: &OMatrix<T, N, N>,
) -> Result<T, FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    let first_root = Cholesky::new(first.clone()).ok_or(FilterError::NotPositiveDefinite)?;
    let second_root = Cholesky::new(second.clone()).ok_or(FilterError::NotPositiveDefinite)?;
    let dimension = OMatrix::<T, N, N>::identity().trace();
    if relative_trace(&second_root, &first_root) < dimension {
        return Ok(T::one());
    }
    if relative_trace(&first_root, &second_root) < dimension {
        return Ok(T::zero());
    }
    let (mut lower, mut upper) = (T::zero(), T::one());
    let half: T = nalgebra::convert(0.5);
    for _ in 0..WEIGHT_HALVINGS {
        let middle = (lower.clone() + upper.clone()) * half.clone();
        let mixed = mixed_factor(first, second, &middle)?;
        // d/dω ln det M = tr(M⁻¹ P_b) - tr(M⁻¹ P_a). M is at least ω P_b and (1 - ω) P_a, so the two
        // traces are at most n / ω and n / (1 - ω): neither overflows.
        let slope = relative_trace(&mixed, &second_root) - relative_trace(&mixed, &first_root);
        if slope.is_zero() {
            return Ok(middle);
        }
        if slope > T::zero() {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Ok((lower + upper) * half)
}

/// $\operatorname{tr}(A^{-1} B) = \lVert L_A^{-1} L_B \rVert_F^2$, from the Cholesky factors of $A$ and $B$.
///
/// Not finite if $B$ is so much larger than $A$ that the trace overflows.
fn relative_trace<T: RealField, N: DimName>(denominator: &Cholesky<T, N>, numerator: &Cholesky<T, N>) -> T
where
    DefaultAllocator: Allocator<N, N>,
{
    let mut ratio = numerator.l();
    // Only false for a zero on the diagonal, which a Cholesky factor doesn't have.
    denominator.l_dirty().solve_lower_triangular_mut(&mut ratio);
    ratio.norm_squared()
}

/// The Cholesky factor of $M(\omega) = \omega P_b + (1 - \omega) P_a$.
fn mixed_factor<T: RealField, N: DimName>(
    first: &OMatrix<T, N, N>,
    second: &OMatrix<T, N, N>,
    weight: &T,
) -> Result<Cholesky<T, N>, FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    let mixed = second * weight.clone() + first * (T::one() - weight.clone());
    Cholesky::new(mixed).ok_or(FilterError::NotPositiveDefinite)
}

/// The covariance of the intersection, in the tangent space at $x_a$, from the shares
/// $A = P_a M^{-1}$ and $B = P_b M^{-1}$.
///
/// ```math
/// P = \omega\, B P_a B^\top + (1 - \omega)\, A P_b A^\top
/// ```
///
/// This is the Joseph form of an update with $P_a / \omega$ and $P_b / (1 - \omega)$, whose gain is
/// $K = (1 - \omega) A$, with $I - K = \omega B$. It inverts neither covariance and is a sum of positive
/// terms, so nothing cancels.
fn intersection_covariance<T: RealField, N: DimName>(
    (first, first_share): (&OMatrix<T, N, N>, &OMatrix<T, N, N>),
    (second, second_share): (&OMatrix<T, N, N>, &OMatrix<T, N, N>),
    weight: &T,
) -> OMatrix<T, N, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    second_share * first * second_share.transpose() * weight.clone()
        + first_share * second * first_share.transpose() * (T::one() - weight.clone())
}

/// Whether a state holds only finite values, checked through $x \boxminus x$ so it works on any
/// manifold: a NaN or $\pm\infty$ anywhere in $x$ makes it NaN.
fn is_finite<T: RealField, X: Manifold<Scalar = T>>(state: &X) -> bool
where
    DefaultAllocator: Allocator<X::Dim>,
{
    state.boxminus(state).iter().all(T::is_finite)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Matrix3, SMatrix, SVector, Vector1, Vector2, Vector3};
    use proptest::prelude::*;

    use super::{Ekf, Kf};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Filter, Predict, Update, UpdateReport};
    use crate::manifold::Manifold;
    use crate::manifold::so3::{Right, So3};
    use crate::model::{
        GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearProcess, LinearizeMeasurement, LinearizeProcess,
        MeasurementModel, ProcessModel,
    };

    /// A small deterministic generator (SplitMix64 + Box–Muller), so Monte Carlo tests are
    /// reproducible without a `rand` dependency.
    struct Normal {
        seed: u64,
    }

    impl Normal {
        fn uniform(&mut self) -> f64 {
            self.seed = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = self.seed;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^= mixed >> 31;
            // 32 random bits in (0, 1].
            (f64::from(u32::try_from(mixed >> 32).unwrap()) + 1.0) / 4_294_967_296.0
        }

        fn sample(&mut self) -> f64 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }

        /// A sample of $\mathcal{N}(0, \Sigma)$ via the Cholesky factor of $\Sigma$.
        fn vector<const N: usize>(&mut self, covariance: &nalgebra::SMatrix<f64, N, N>) -> SVector<f64, N> {
            let factor = covariance.cholesky().unwrap().l();
            factor * SVector::<f64, N>::from_fn(|_, _| self.sample())
        }
    }

    const TIME_STEP: f64 = 1.0;

    fn constant_velocity() -> LinearProcess<f64, nalgebra::U2, nalgebra::U1> {
        let process_noise = Matrix2::new(
            TIME_STEP.powi(3) / 3.0,
            TIME_STEP.powi(2) / 2.0,
            TIME_STEP.powi(2) / 2.0,
            TIME_STEP,
        ) * 0.1;
        LinearProcess::new(
            Matrix2::new(1.0, TIME_STEP, 0.0, 1.0),
            Matrix2x1::zeros(),
            process_noise,
        )
        .unwrap()
    }

    fn position_sensor() -> LinearMeasurement<f64, nalgebra::U1, nalgebra::U2> {
        LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5)).unwrap()
    }

    /// Three steps against the textbook equations, written out with explicit inverses.
    #[test]
    fn constant_velocity_matches_hand_reference() {
        let (motion, sensor) = (constant_velocity(), position_sensor());
        let transition = *motion.transition_matrix();
        let process_noise = motion.process_noise(&Vector2::zeros(), &Vector1::zeros());
        let observation = *sensor.observation_matrix();
        let measurement_noise = Matrix1::new(0.5);

        let (mut mean, mut covariance) = (Vector2::new(0.0, 1.0), Matrix2::identity() * 4.0);
        let mut filter = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        for measurement in [1.2, 1.9, 3.1] {
            mean = transition * mean;
            covariance = transition * covariance * transition.transpose() + process_noise;
            let innovation_covariance = observation * covariance * observation.transpose() + measurement_noise;
            let gain = covariance * observation.transpose() * innovation_covariance.try_inverse().unwrap();
            mean += gain * (Vector1::new(measurement) - observation * mean);
            covariance = (Matrix2::identity() - gain * observation) * covariance;

            filter.predict(&motion, &Vector1::zeros()).unwrap();
            filter.update(&sensor, &Vector1::new(measurement)).unwrap();
            assert!((filter.belief().mean() - mean).norm() < 1e-12);
            assert!((filter.belief().covariance().dense() - covariance).norm() < 1e-12);
        }
    }

    /// $\log p(z_k \mid z_{1:k-1})$ is the density $\mathcal{N}(z; H x^-, S)$, written out.
    #[test]
    fn log_likelihood_matches_density() {
        let (motion, sensor) = (constant_velocity(), position_sensor());
        let mut filter = Kf::new(Vector2::new(0.0, 1.0), Dense::new(Matrix2::identity()).unwrap()).unwrap();
        filter.predict(&motion, &Vector1::zeros()).unwrap();
        let predicted_mean = *filter.belief().mean();
        let predicted_covariance = filter.belief().covariance().dense();
        let observation = sensor.observation_matrix();
        let variance = (observation * predicted_covariance * observation.transpose()).x + 0.5;
        let measurement = 2.3;
        let residual = measurement - (observation * predicted_mean).x;
        let expected = -0.5 * (residual * residual / variance + (2.0 * PI * variance).ln());
        let report = filter.update(&sensor, &Vector1::new(measurement)).unwrap();
        assert!((report.log_marginal_likelihood() - expected).abs() < 1e-12);
        assert!((report.innovation_covariance().x - variance).abs() < 1e-12);
    }

    /// Monte Carlo consistency: average NEES $\approx n = 2$ and NIS $\approx m = 1$ over 50 runs
    /// of 100 steps, inside their $\chi^2$ bounds.
    #[test]
    fn constant_velocity_is_consistent() {
        let (motion, sensor) = (constant_velocity(), position_sensor());
        let process_noise = motion.process_noise(&Vector2::zeros(), &Vector1::zeros());
        let initial_covariance = Matrix2::identity();
        let mut normal = Normal { seed: 7 };
        let (runs, steps) = (50, 100);
        let (mut nees_sum, mut nis_sum) = (0.0, 0.0);
        for _ in 0..runs {
            let mut truth = Vector2::new(0.0, 1.0);
            let start = truth + normal.vector(&initial_covariance);
            let mut filter = Kf::new(start, Dense::new(initial_covariance).unwrap()).unwrap();
            for _ in 0..steps {
                truth = motion.transition_matrix() * truth + normal.vector(&process_noise);
                let measurement = Vector1::new(truth.x + normal.sample() * 0.5_f64.sqrt());
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                nis_sum += filter.update(&sensor, &measurement).unwrap().nis();
                let error = truth - filter.belief().mean();
                let covariance = filter.belief().covariance().dense();
                nees_sum += (error.transpose() * covariance.try_inverse().unwrap() * error).x;
            }
        }
        let samples = f64::from(runs * steps);
        let (nees, nis) = (nees_sum / samples, nis_sum / samples);
        // 5000 samples: χ² means within a few percent; bounds leave room for time correlation.
        std::println!("average NEES {nees}, NIS {nis}");
        assert!((1.8..2.2).contains(&nees), "average NEES {nees}");
        assert!((0.9..1.1).contains(&nis), "average NIS {nis}");
    }

    /// A non-positive-definite $S$ is an error, and the belief is bit-identical afterwards.
    #[test]
    fn failed_update_leaves_belief_unchanged() {
        let mut filter = Kf::new(Vector2::new(1.0, 2.0), Dense::new(Matrix2::identity()).unwrap()).unwrap();
        let before = filter.clone();
        let broken = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(-10.0)).unwrap();
        assert_eq!(
            filter.update(&broken, &Vector1::new(0.0)).unwrap_err(),
            FilterError::NotPositiveDefinite
        );
        assert_eq!(filter, before);
        let nan = LinearProcess::new(Matrix2::identity(), Matrix2x1::new(1.0, 0.0), Matrix2::identity()).unwrap();
        assert_eq!(
            filter.predict(&nan, &Vector1::new(f64::NAN)),
            Err(FilterError::NonFinite)
        );
        assert_eq!(filter, before);
    }

    /// The filter keeps no copy of its covariance, so one that overflows must leave the mean alone, too.
    #[test]
    fn an_overflowing_covariance_leaves_the_belief_unchanged() {
        let mut filter = Kf::new(Vector2::new(1.0, 2.0), Dense::new(Matrix2::identity()).unwrap()).unwrap();
        let before = filter.clone();
        let huge = LinearProcess::new(
            Matrix2::identity() * 1e200,
            Matrix2x1::new(1.0, 0.0),
            Matrix2::identity(),
        )
        .unwrap();
        assert_eq!(filter.predict(&huge, &Vector1::new(0.0)), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
    }

    /// A pendulum, state (angle, rate): nonlinear transition, nonlinear horizontal-position
    /// measurement.
    struct Pendulum;

    impl ProcessModel<Vector2<f64>> for Pendulum {
        type Input = ();
    }

    impl GaussianProcess<Vector2<f64>> for Pendulum {
        fn transition(&self, state: &Vector2<f64>, _input: &()) -> Vector2<f64> {
            let step = 0.05;
            Vector2::new(state.x + state.y * step, state.y - 9.81 * state.x.sin() * step)
        }
        fn process_noise(&self, _state: &Vector2<f64>, _input: &()) -> Matrix2<f64> {
            Matrix2::identity() * 1e-4
        }
    }

    impl LinearizeProcess<Vector2<f64>> for Pendulum {}

    /// The same pendulum with its analytic Jacobian.
    struct AnalyticPendulum;

    impl ProcessModel<Vector2<f64>> for AnalyticPendulum {
        type Input = ();
    }

    impl GaussianProcess<Vector2<f64>> for AnalyticPendulum {
        fn transition(&self, state: &Vector2<f64>, input: &()) -> Vector2<f64> {
            Pendulum.transition(state, input)
        }
        fn process_noise(&self, state: &Vector2<f64>, input: &()) -> Matrix2<f64> {
            Pendulum.process_noise(state, input)
        }
    }

    impl LinearizeProcess<Vector2<f64>> for AnalyticPendulum {
        fn transition_jacobian(&self, state: &Vector2<f64>, _input: &()) -> Result<Matrix2<f64>, FilterError> {
            let step = 0.05;
            Ok(Matrix2::new(1.0, step, -9.81 * state.x.cos() * step, 1.0))
        }
    }

    /// Horizontal position of the bob, $\sin\theta$.
    struct BobPosition;

    impl MeasurementModel<Vector2<f64>> for BobPosition {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector2<f64>> for BobPosition {
        fn observe(&self, state: &Vector2<f64>) -> Vector1<f64> {
            Vector1::new(state.x.sin())
        }
        fn measurement_noise(&self, _state: &Vector2<f64>) -> Matrix1<f64> {
            Matrix1::new(0.01)
        }
    }

    impl LinearizeMeasurement<Vector2<f64>> for BobPosition {}

    /// The finite-difference default and an analytic Jacobian give the same belief.
    #[test]
    fn finite_difference_matches_analytic_jacobian() {
        let start = Dense::new(Matrix2::identity() * 0.1).unwrap();
        let mut numeric = Ekf::new(Vector2::new(0.5, 0.0), start.clone()).unwrap();
        let mut analytic = Ekf::new(Vector2::new(0.5, 0.0), start).unwrap();
        for k in 0..40 {
            let measurement = Vector1::new((0.6 * (f64::from(k) * 0.15).cos()).sin());
            numeric.predict(&Pendulum, &()).unwrap();
            analytic.predict(&AnalyticPendulum, &()).unwrap();
            numeric.update(&BobPosition, &measurement).unwrap();
            analytic.update(&BobPosition, &measurement).unwrap();
        }
        assert!((numeric.belief().mean() - analytic.belief().mean()).norm() < 1e-7);
        let difference = numeric.belief().covariance().dense() - analytic.belief().covariance().dense();
        assert!(difference.norm() < 1e-7);
    }

    /// On $\mathbb{R}^n$, $G = I$: the reset changes nothing.
    #[test]
    fn covariance_reset_is_identity_on_euclidean() {
        let (motion, sensor) = (constant_velocity(), position_sensor());
        let start = Dense::new(Matrix2::identity() * 4.0).unwrap();
        let mut plain = Kf::new(Vector2::new(0.0, 1.0), start.clone()).unwrap();
        let mut reset = Kf::new(Vector2::new(0.0, 1.0), start)
            .unwrap()
            .with_covariance_reset(true);
        for measurement in [1.2, 1.9, 3.1, 4.2] {
            for filter in [&mut plain, &mut reset] {
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                filter.update(&sensor, &Vector1::new(measurement)).unwrap();
            }
        }
        assert!((plain.belief().mean() - reset.belief().mean()).norm() < 1e-9);
        let difference = plain.belief().covariance().dense() - reset.belief().covariance().dense();
        assert!(difference.norm() < 1e-9);
    }

    type Attitude = So3<f64, Right>;

    const GYRO_NOISE: f64 = 0.01;
    const VECTOR_NOISE: f64 = 0.05;
    const STEP: f64 = 0.1;

    /// Attitude propagated by a measured body rate: $x' = x \operatorname{Exp}(\omega \Delta t)$.
    struct Gyro;

    impl ProcessModel<Attitude> for Gyro {
        type Input = Vector3<f64>;
    }

    impl GaussianProcess<Attitude> for Gyro {
        fn transition(&self, state: &Attitude, rate: &Vector3<f64>) -> Attitude {
            state.boxplus(&(rate * STEP))
        }
        fn process_noise(&self, _state: &Attitude, _rate: &Vector3<f64>) -> Matrix3<f64> {
            Matrix3::identity() * (GYRO_NOISE * STEP).powi(2)
        }
    }

    impl LinearizeProcess<Attitude> for Gyro {}

    /// A known world-frame unit vector seen in the body frame: gravity or magnetic north.
    struct VectorSensor(Vector3<f64>);

    impl MeasurementModel<Attitude> for VectorSensor {
        type Z = Vector3<f64>;
    }

    impl GaussianMeasurement<Attitude> for VectorSensor {
        fn observe(&self, state: &Attitude) -> Vector3<f64> {
            state.unit_quaternion().inverse() * self.0
        }
        fn measurement_noise(&self, _state: &Attitude) -> Matrix3<f64> {
            Matrix3::identity() * VECTOR_NOISE.powi(2)
        }
    }

    impl LinearizeMeasurement<Attitude> for VectorSensor {}

    /// Runs one attitude estimation; returns the final NEES over the last `tail` steps, summed,
    /// and the final angular error.
    fn run_attitude(normal: &mut Normal, initial_error: Vector3<f64>, initial_variance: f64, tail: u32) -> (f64, f64) {
        let gravity = VectorSensor(Vector3::new(0.0, 0.0, 1.0));
        let north = VectorSensor(Vector3::new(1.0, 0.0, 0.0));
        let mut truth = Attitude::from_rotation_vector(&Vector3::new(0.3, -0.2, 1.0));
        let start = truth.boxplus(&initial_error);
        let mut filter = Ekf::new(start, Dense::new(Matrix3::identity() * initial_variance).unwrap()).unwrap();
        let steps: u32 = 200;
        let mut nees_sum = 0.0;
        for k in 0..steps {
            let time = f64::from(k) * STEP;
            let rate = Vector3::new(0.5 * time.sin(), 0.3, -0.2 * time.cos());
            truth = truth.boxplus(&(rate * STEP));
            let measured_rate = rate + Vector3::from_fn(|_, _| normal.sample() * GYRO_NOISE);
            filter.predict(&Gyro, &measured_rate).unwrap();
            for sensor in [&gravity, &north] {
                let noise = Vector3::from_fn(|_, _| normal.sample() * VECTOR_NOISE);
                filter.update(sensor, &(sensor.observe(&truth) + noise)).unwrap();
            }
            if k >= steps.saturating_sub(tail) {
                let error = truth.boxminus(filter.belief().mean());
                let covariance = filter.belief().covariance().dense();
                nees_sum += (error.transpose() * covariance.try_inverse().unwrap() * error).x;
            }
        }
        let final_error = truth.boxminus(filter.belief().mean()).norm();
        (nees_sum, final_error)
    }

    /// $SO(3)$ ESKF: gyro predict, gravity and north updates. Converges from a 120° error.
    #[test]
    fn attitude_converges_from_large_error() {
        let mut normal = Normal { seed: 11 };
        let initial_error = Vector3::new(1.0, -1.0, 0.5).normalize() * (2.0 * PI / 3.0);
        let (_, final_error) = run_attitude(&mut normal, initial_error, 1.0, 1);
        assert!(
            final_error < 2.0_f64.to_radians(),
            "final error {} deg",
            final_error.to_degrees()
        );
    }

    /// Once converged, the attitude filter is consistent: average NEES $\approx 3$.
    #[test]
    fn attitude_is_consistent() {
        let mut normal = Normal { seed: 3 };
        let (runs, tail): (u32, u32) = (30, 50);
        let initial_variance: f64 = 0.1;
        let mut nees_sum = 0.0;
        for _ in 0..runs {
            let initial_error = Vector3::from_fn(|_, _| normal.sample() * initial_variance.sqrt());
            nees_sum += run_attitude(&mut normal, initial_error, initial_variance, tail).0;
        }
        let nees = nees_sum / f64::from(runs * tail);
        std::println!("average NEES {nees}");
        assert!((2.6..3.4).contains(&nees), "average NEES {nees}");
    }

    /// With the reset on, a scalar state far from the origin keeps its posterior variance: ℝⁿ's
    /// exact reset Jacobian (I) is used, not a finite difference that rounds to zero at 1e12.
    #[test]
    fn covariance_reset_survives_large_offsets() {
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0)).unwrap();
        let mut filter = Kf::new(Vector1::new(1e12_f64), Dense::new(Matrix1::new(1.0)).unwrap())
            .unwrap()
            .with_covariance_reset(true);
        filter.update(&sensor, &Vector1::new(1e12 + 1.0)).unwrap();
        assert!((filter.belief().covariance().dense().x - 0.5).abs() < 1e-12);
    }

    /// A process with an exact identity Jacobian whose transition can be made to misbehave, so
    /// the checks after the Jacobian are reached.
    struct Misbehaving {
        transition: fn(&Vector2<f64>) -> Vector2<f64>,
    }

    impl ProcessModel<Vector2<f64>> for Misbehaving {
        type Input = ();
    }

    impl GaussianProcess<Vector2<f64>> for Misbehaving {
        fn transition(&self, state: &Vector2<f64>, _input: &()) -> Vector2<f64> {
            (self.transition)(state)
        }
        fn process_noise(&self, _state: &Vector2<f64>, _input: &()) -> Matrix2<f64> {
            Matrix2::identity()
        }
    }

    impl LinearizeProcess<Vector2<f64>> for Misbehaving {
        fn transition_jacobian(&self, _state: &Vector2<f64>, _input: &()) -> Result<Matrix2<f64>, FilterError> {
            Ok(Matrix2::identity())
        }
    }

    #[test]
    fn new_rejects_bad_initial_beliefs() {
        assert_eq!(
            Kf::new(Vector2::new(f64::NAN, 0.0), Dense::new(Matrix2::identity()).unwrap()),
            Err(FilterError::NonFinite)
        );
    }

    #[test]
    fn non_finite_prediction_is_rejected_and_belief_kept() {
        let mut filter = Kf::new(Vector2::new(1.0, 2.0), Dense::new(Matrix2::identity()).unwrap()).unwrap();
        let before = filter.clone();
        let model = Misbehaving {
            transition: |_| Vector2::new(f64::INFINITY, 0.0),
        };
        assert_eq!(filter.predict(&model, &()), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
    }

    // ---- Unscented Kalman filter ----

    use nalgebra::allocator::Allocator;
    use nalgebra::{DefaultAllocator, RealField, U1, U3};

    use super::{Ukf, UnscentedParameters};
    use crate::filter::InflateObserved;
    use crate::manifold::so2::So2;
    use crate::manifold::so3::Left;
    use crate::manifold::{MeanOptions, Tangent};
    use crate::test_models::{Drift, Pose, Whole, covariance, scalar};

    /// On a linear model the unscented transform is exact, so the UKF is the KF.
    #[test]
    fn ukf_matches_kf_on_linear_models() {
        let (motion, sensor) = (constant_velocity(), position_sensor());
        let (mean, covariance) = (Vector2::new(0.0, 1.0), Matrix2::new(4.0, 0.5, 0.5, 2.0));
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        for parameters in [
            UnscentedParameters::default(),
            UnscentedParameters::new(0.5, 2.0, 1.0).unwrap(),
            UnscentedParameters::new(2.0, 0.0, 0.0).unwrap(),
        ] {
            let mut unscented = Ukf::new(mean, Dense::new(covariance).unwrap())
                .unwrap()
                .with_parameters(parameters);
            let mut kalman = kalman.clone();
            for measurement in [1.2, 1.9, 3.1, 3.8] {
                kalman.predict(&motion, &Vector1::zeros()).unwrap();
                unscented.predict(&motion, &Vector1::zeros()).unwrap();
                let expected = kalman.update(&sensor, &Vector1::new(measurement)).unwrap();
                let report = unscented.update(&sensor, &Vector1::new(measurement)).unwrap();
                assert!((unscented.belief().mean() - kalman.belief().mean()).norm() < 1e-10);
                assert!(
                    (unscented.belief().covariance().dense() - kalman.belief().covariance().dense()).norm() < 1e-10
                );
                assert!((report.log_marginal_likelihood() - expected.log_marginal_likelihood()).abs() < 1e-10);
                assert!((report.nis() - expected.nis()).abs() < 1e-10);
            }
        }
        kalman.predict(&motion, &Vector1::zeros()).unwrap();
    }

    /// Range and bearing from a radar at the origin.
    struct RangeBearing;

    impl MeasurementModel<nalgebra::Vector4<f64>> for RangeBearing {
        type Z = Vector2<f64>;
    }

    impl GaussianMeasurement<nalgebra::Vector4<f64>> for RangeBearing {
        fn observe(&self, state: &nalgebra::Vector4<f64>) -> Vector2<f64> {
            Vector2::new(state.x.hypot(state.y), state.y.atan2(state.x))
        }
        fn measurement_noise(&self, _state: &nalgebra::Vector4<f64>) -> Matrix2<f64> {
            Matrix2::from_diagonal(&Vector2::new(0.1_f64.powi(2), 0.5_f64.to_radians().powi(2)))
        }
    }

    impl LinearizeMeasurement<nalgebra::Vector4<f64>> for RangeBearing {}

    /// 2-D constant velocity, state (x, y, vx, vy).
    fn planar_constant_velocity() -> LinearProcess<f64, nalgebra::U4, nalgebra::U1> {
        let time_step: f64 = 1.0;
        let transition = nalgebra::Matrix4::new(
            1.0, 0.0, time_step, 0.0, //
            0.0, 1.0, 0.0, time_step, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        );
        // Per axis, [[Δt³/3, Δt²/2], [Δt²/2, Δt]] q, interleaved for (x, y, vx, vy).
        let (cube, square, q) = (time_step.powi(3) / 3.0, time_step.powi(2) / 2.0, 0.01);
        let process_noise = nalgebra::Matrix4::new(
            cube, 0.0, square, 0.0, //
            0.0, cube, 0.0, square, //
            square, 0.0, time_step, 0.0, //
            0.0, square, 0.0, time_step,
        ) * q;
        LinearProcess::new(transition, nalgebra::Matrix4x1::zeros(), process_noise).unwrap()
    }

    /// A seeded Monte Carlo of a close pass by the radar: (position RMSE, average NEES).
    fn close_pass<F>(make: impl Fn(nalgebra::Vector4<f64>, nalgebra::Matrix4<f64>) -> F) -> (f64, f64)
    where
        F: Filter<
                State = nalgebra::Vector4<f64>,
                Belief = super::Gaussian<nalgebra::Vector4<f64>, Dense<f64, nalgebra::U4>>,
            > + Predict<LinearProcess<f64, nalgebra::U4, nalgebra::U1>>
            + Update<RangeBearing>,
    {
        let motion = planar_constant_velocity();
        let process_noise = motion.process_noise(&nalgebra::Vector4::zeros(), &Vector1::zeros());
        let initial_covariance = nalgebra::Matrix4::from_diagonal(&nalgebra::Vector4::new(1.0, 1.0, 0.25, 0.25));
        let mut normal = Normal { seed: 99 };
        let (runs, steps) = (100_u32, 12_u32);
        let (mut squared_error, mut nees) = (0.0, 0.0);
        for _ in 0..runs {
            // Moves up the line x = 1, passing 1 m from the radar at step 6; the bearing stays in
            // (−π/2, π/2), away from the ±π wrap.
            let mut truth = nalgebra::Vector4::new(1.0, -6.0, 0.0, 1.0);
            let start = truth + normal.vector(&initial_covariance);
            let mut filter = make(start, initial_covariance);
            for _ in 0..steps {
                truth = motion.transition_matrix() * truth + normal.vector(&process_noise);
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                let noise = normal.vector(&RangeBearing.measurement_noise(&truth));
                filter
                    .update(&RangeBearing, &(RangeBearing.observe(&truth) + noise))
                    .unwrap();
                let error = truth - filter.belief().mean();
                squared_error += error.x.powi(2) + error.y.powi(2);
                let covariance = filter.belief().covariance().dense();
                nees += (error.transpose() * covariance.try_inverse().unwrap() * error).x;
            }
        }
        let samples = f64::from(runs) * f64::from(steps);
        ((squared_error / samples).sqrt(), nees / samples)
    }

    #[test]
    fn ukf_beats_ekf_on_a_close_radar_pass() {
        let (ekf_rmse, ekf_nees) =
            close_pass(|mean, covariance| Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap());
        let (ukf_rmse, ukf_nees) =
            close_pass(|mean, covariance| Ukf::new(mean, Dense::new(covariance).unwrap()).unwrap());
        std::println!("EKF RMSE {ekf_rmse}, NEES {ekf_nees}; UKF RMSE {ukf_rmse}, NEES {ukf_nees}");
        assert!(ukf_rmse < ekf_rmse, "UKF RMSE {ukf_rmse} vs EKF {ekf_rmse}");
        // NEES should be 4 (the state dimension) for a consistent filter.
        assert!(
            (ukf_nees - 4.0).abs() < (ekf_nees - 4.0).abs(),
            "UKF NEES {ukf_nees} vs EKF {ekf_nees}"
        );
    }

    /// The identity process on SO(3).
    struct Hold;

    impl ProcessModel<Attitude> for Hold {
        type Input = ();
    }

    impl GaussianProcess<Attitude> for Hold {
        fn transition(&self, state: &Attitude, _input: &()) -> Attitude {
            *state
        }
        fn process_noise(&self, _state: &Attitude, _input: &()) -> Matrix3<f64> {
            Matrix3::identity() * 1e-4
        }
    }

    #[test]
    fn ukf_sigma_points_across_pi_on_so3() {
        let mean = Attitude::from_rotation_vector(&Vector3::new(0.0, 0.0, PI - 0.05));
        let covariance = Matrix3::from_diagonal(&Vector3::new(0.01, 0.01, 0.09));
        let mut filter = Ukf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        filter.predict(&Hold, &()).unwrap();
        let quaternion = filter.belief().mean().unit_quaternion();
        assert!(quaternion.coords.iter().all(|value| value.is_finite()));
        assert!((quaternion.coords.norm() - 1.0).abs() < 1e-12);
        // The sigma points are symmetric about the mean, so the mean stays put.
        assert!(filter.belief().mean().boxminus(&mean).norm() < 1e-9);
        let expected = covariance + Matrix3::identity() * 1e-4;
        assert!((filter.belief().covariance().dense() - expected).norm() < 1e-9);
        // A gravity update through sigma points straddling π.
        let gravity = VectorSensor(Vector3::new(0.0, 0.0, 1.0));
        filter.update(&gravity, &gravity.observe(&mean)).unwrap();
        assert!(filter.belief().mean().boxminus(&mean).norm() < 1e-6);
    }

    #[test]
    fn ukf_mean_that_does_not_converge_is_an_error() {
        let mean = Attitude::from_rotation_vector(&Vector3::zeros());
        let mut filter = Ukf::new(mean, Dense::new(Matrix3::identity() * 0.8).unwrap())
            .unwrap()
            .with_mean_options(MeanOptions::new(1e-14, 1).unwrap());
        let before = filter.clone();
        // h(𝒳ᵢ) averages to a shorter vector than h(x), so one step cannot confirm the mean.
        let gravity = VectorSensor(Vector3::new(0.0, 0.0, 1.0));
        assert_eq!(
            filter.update(&gravity, &Vector3::new(0.0, 0.0, 1.0)),
            Err(FilterError::NotConverged)
        );
        assert_eq!(filter, before);
    }

    /// x' = √(1 − x): NaN for x > 1.
    struct Broken;

    impl ProcessModel<Vector1<f64>> for Broken {
        type Input = ();
    }

    impl GaussianProcess<Vector1<f64>> for Broken {
        fn transition(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
            Vector1::new((1.0 - state.x).sqrt())
        }
        fn process_noise(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
            Matrix1::identity()
        }
    }

    /// h(x) = 1 with R = 0: a singular innovation covariance.
    struct Constant;
    impl MeasurementModel<Vector1<f64>> for Constant {
        type Z = Vector1<f64>;
    }
    impl GaussianMeasurement<Vector1<f64>> for Constant {
        fn observe(&self, _state: &Vector1<f64>) -> Vector1<f64> {
            Vector1::new(1.0)
        }
        fn measurement_noise(&self, _state: &Vector1<f64>) -> Matrix1<f64> {
            Matrix1::new(0.0)
        }
    }

    #[test]
    fn ukf_failures_leave_the_belief_unchanged() {
        let mut filter = Ukf::new(Vector1::new(0.5), Dense::new(Matrix1::new(1.0)).unwrap()).unwrap();
        let before = filter.clone();
        // √(1 − x) is NaN for some sigma points.
        assert_eq!(filter.predict(&Broken, &()), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
        // A singular innovation covariance: R = 0 and h constant.
        assert_eq!(
            filter.update(&Constant, &Vector1::new(1.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter, before);
    }

    /// $x' = x^2$ with $Q = 1/2$.
    struct Square;

    impl ProcessModel<Vector1<f64>> for Square {
        type Input = ();
    }

    impl GaussianProcess<Vector1<f64>> for Square {
        fn transition(&self, state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
            Vector1::new(state.x * state.x)
        }
        fn process_noise(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
            Matrix1::new(0.5)
        }
    }

    /// $h(x) = x + 0.3 x^2$ with $R = 0.1$.
    struct Bent;

    impl MeasurementModel<Vector1<f64>> for Bent {
        type Z = Vector1<f64>;
    }

    impl GaussianMeasurement<Vector1<f64>> for Bent {
        fn observe(&self, state: &Vector1<f64>) -> Vector1<f64> {
            Vector1::new(state.x + 0.3 * state.x * state.x)
        }
        fn measurement_noise(&self, _state: &Vector1<f64>) -> Matrix1<f64> {
            Matrix1::new(0.1)
        }
    }

    /// Valid parameters whose central covariance weight is about $-5.2$: a step that gives a
    /// negative $P$ is an error, and the filter can still take the next one (#121).
    #[test]
    fn ukf_never_commits_a_negative_covariance() {
        let parameters = UnscentedParameters::new(3.0, 2.0, -0.5).unwrap();
        let mut filter = Ukf::new(Vector1::new(0.0), covariance::<f64, U1>(1.0))
            .unwrap()
            .with_parameters(parameters);
        let before = filter.clone();
        // P⁻ = Σ wᵢᶜ dᵢ² + Q = -2.5 + 0.5.
        assert_eq!(filter.predict(&Square, &()), Err(FilterError::NotPositiveDefinite));
        assert_eq!(filter, before);
        // S = 1 - 0.225 + 0.1 and P_xz = 1, so P - K S K = 1 - 1/0.875.
        assert_eq!(
            filter.update(&Bent, &Vector1::new(0.1)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter, before);
        filter.predict(&Drift(0.1), &()).unwrap();
        filter.update(&Whole(1.0), &Vector1::new(0.1)).unwrap();
        assert!(filter.belief().covariance().square_root().is_ok());
    }

    /// $x' = 0$ without noise: the prediction is certain.
    struct Collapse;

    impl ProcessModel<Vector1<f64>> for Collapse {
        type Input = ();
    }

    impl GaussianProcess<Vector1<f64>> for Collapse {
        fn transition(&self, _state: &Vector1<f64>, _input: &()) -> Vector1<f64> {
            Vector1::new(0.0)
        }
        fn process_noise(&self, _state: &Vector1<f64>, _input: &()) -> Matrix1<f64> {
            Matrix1::new(0.0)
        }
    }

    /// A singular $P$ has no Cholesky factor, so no sigma points: it is reported by the step that
    /// would make it, not by every step after it (#121).
    #[test]
    fn ukf_never_commits_a_singular_covariance() {
        let mut filter = Ukf::new(Vector1::new(1.0), covariance::<f64, U1>(1.0)).unwrap();
        let before = filter.clone();
        assert_eq!(filter.predict(&Collapse, &()), Err(FilterError::NotPositiveDefinite));
        assert_eq!(filter, before);
        // A perfect sensor: P - K S K = 1 - 1.
        assert_eq!(
            filter.update(&Whole(0.0), &Vector1::new(2.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter, before);
        filter.predict(&Drift(0.1), &()).unwrap();
    }

    /// Weights that overflow or underflow are [`FilterError::NonFinite`], in every method that
    /// uses them. They used to drop $P$ or fill it with NaN (#121).
    #[test]
    fn ukf_rejects_weights_the_scalar_cannot_hold() {
        fn check<T: RealField>(spread: T, distribution_correction: T, secondary_scaling: T, expected: FilterError) {
            let parameters = UnscentedParameters::new(spread, distribution_correction, secondary_scaling).unwrap();
            let mut filter = Ukf::new(Vector1::new(T::zero()), covariance::<T, U1>(1.0))
                .unwrap()
                .with_parameters(parameters.clone());
            let before = filter.clone();
            let sensor = Whole(T::one());
            assert_eq!(filter.predict(&Drift(T::one()), &()), Err(expected), "{parameters:?}");
            assert_eq!(
                filter.update(&sensor, &Vector1::new(T::one())).unwrap_err(),
                expected,
                "{parameters:?}"
            );
            assert_eq!(
                filter.inflate_observed(&sensor, scalar(2.0)),
                Err(expected),
                "{parameters:?}"
            );
            assert_eq!(filter, before);
        }
        // 2(n + λ), α² and n + λ overflow, 1/(n + λ) overflows, and α² underflows to zero.
        for (spread, secondary_scaling) in [
            (1.0, f64::MAX),
            (1e200, 0.0),
            (1e100, 1e200),
            (1e-160, 0.0),
            (1e-170, 0.0),
        ] {
            check(spread, 2.0, secondary_scaling, FilterError::NonFinite);
        }
        for (spread, secondary_scaling) in [(1.0, f32::MAX), (1e20, 0.0), (1e10, 1e30), (1e-20, 0.0), (1e-23, 0.0)] {
            check(spread, 2.0, secondary_scaling, FilterError::NonFinite);
        }
        // w₀ᶜ = λ/(n + λ) + 1 - α² + β overflows by itself.
        check(1.3e154, -f64::MAX, -0.9, FilterError::NonFinite);
        // n + κ ≤ 0 leaves nothing to take the square root of, whatever α is.
        for spread in [1.0, 1e200, 1e-170] {
            check(spread, 2.0, -1.0, FilterError::NotPositiveDefinite);
            check(spread, 2.0, -3.0, FilterError::NotPositiveDefinite);
        }
    }

    /// The largest $\kappa$ whose weights are still finite gives the Kalman filter's answer.
    #[test]
    fn ukf_is_exact_up_to_the_largest_weights() {
        let parameters = UnscentedParameters::new(1.0, 2.0, 1e300).unwrap();
        let mut filter = Ukf::new(Vector1::new(0.0), covariance::<f64, U1>(1.0))
            .unwrap()
            .with_parameters(parameters);
        filter.predict(&Drift(1.0), &()).unwrap();
        assert!((filter.belief().covariance().dense().x - 2.0).abs() < 1e-12);
    }

    /// A positive number with $x \boxplus \delta = x e^\delta$, which overflows for an ordinary
    /// $\delta$.
    #[derive(Clone, Debug, PartialEq)]
    struct Positive(f64);

    impl Manifold for Positive {
        type Scalar = f64;
        type Dim = U1;
        fn boxplus(&self, delta: &Vector1<f64>) -> Self {
            Self(self.0 * delta.x.exp())
        }
        fn boxminus(&self, base: &Self) -> Vector1<f64> {
            Vector1::new((self.0 / base.0).ln())
        }
    }

    /// $f(x) = h(x) = \min(x, 10)$, which hides an infinite $x$.
    struct Saturating;

    impl ProcessModel<Positive> for Saturating {
        type Input = ();
    }

    impl GaussianProcess<Positive> for Saturating {
        fn transition(&self, state: &Positive, _input: &()) -> Positive {
            Positive(state.0.clamp(0.1, 10.0))
        }
        fn process_noise(&self, _state: &Positive, _input: &()) -> Matrix1<f64> {
            Matrix1::new(0.1)
        }
    }

    impl MeasurementModel<Positive> for Saturating {
        type Z = Positive;
    }

    impl GaussianMeasurement<Positive> for Saturating {
        fn observe(&self, state: &Positive) -> Positive {
            Positive(state.0.clamp(0.1, 10.0))
        }
        fn measurement_noise(&self, _state: &Positive) -> Matrix1<f64> {
            Matrix1::new(0.1)
        }
    }

    /// A sigma point that overflows is an error even if the model's output is finite (#121).
    #[test]
    fn ukf_rejects_sigma_points_that_overflow() {
        let mut filter = Ukf::new(Positive(1.0), covariance::<f64, U1>(1e6)).unwrap();
        let before = filter.clone();
        assert_eq!(filter.predict(&Saturating, &()), Err(FilterError::NonFinite));
        assert_eq!(
            filter.update(&Saturating, &Positive(2.0)).unwrap_err(),
            FilterError::NonFinite
        );
        assert_eq!(filter, before);
    }

    /// A direct observation moves the estimate toward it however wide the prior is, past a half
    /// turn and past whole turns (#122).
    #[test]
    fn ukf_moves_toward_a_direct_observation_of_a_rotation() {
        fn check<T: RealField, X: Manifold<Scalar = T>>(prior: &X, tolerance: f64)
        where
            DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
        {
            let offset = Tangent::<X>::from_fn(|row, _| if row == 0 { scalar(0.5) } else { T::zero() });
            let measurement = prior.boxplus(&offset);
            for tenths in 1..200_u32 {
                let deviation = f64::from(tenths) / 10.0;
                let mut filter = Ukf::new(prior.clone(), covariance::<T, X::Dim>(deviation * deviation)).unwrap();
                filter.update(&Whole(scalar::<T>(0.1)), &measurement).unwrap();
                let moved = filter.belief().mean().boxminus(prior);
                let along = moved.dot(&offset) / offset.norm_squared();
                assert!(
                    along >= scalar(-tolerance) && along <= scalar(1.0 + tolerance),
                    "a deviation of {deviation} rad moved the estimate by {moved}"
                );
                assert!((moved - offset.clone() * along).norm() <= scalar(tolerance));
            }
        }
        check(&So2::from_radians(0.0_f64), 1e-9);
        check(&So2::from_radians(2.5_f64), 1e-9);
        check(&So2::from_radians(2.5_f32), 1e-4);
        let axis = Vector3::new(0.8, -1.3, 1.9);
        check(&Attitude::from_rotation_vector(&axis), 1e-9);
        check(&So3::<f64, Left>::from_rotation_vector(&axis), 1e-9);
        check(&So3::<f32, Right>::from_rotation_vector(&nalgebra::convert(axis)), 1e-3);
    }

    /// The issue's two cases by hand: $d = 4 - 2\pi$ on $SO(2)$ and $\sqrt{12} - 2\pi$ on $SO(3)$,
    /// so $P_{xz} = w \sum d^2$, $S = P_{xz} + R$ and the estimate moves by $K z$ (#122).
    #[test]
    fn ukf_gain_uses_the_offsets_the_sigma_points_have() {
        let mut filter = Ukf::new(So2::from_radians(0.0), covariance::<f64, U1>(16.0)).unwrap();
        filter.update(&Whole(0.1), &So2::from_radians(0.5)).unwrap();
        let cross_covariance = (4.0 - 2.0 * PI).powi(2);
        let gain = cross_covariance / (cross_covariance + 0.1);
        assert!((filter.belief().mean().radians() - gain * 0.5).abs() < 1e-9);
        let expected = 16.0 - gain * cross_covariance;
        assert!((filter.belief().covariance().dense().x - expected).abs() < 1e-9);

        let mut filter = Ukf::new(Attitude::identity(), covariance::<f64, U3>(4.0)).unwrap();
        let measurement = Vector3::new(0.5, 0.0, 0.0);
        filter
            .update(&Whole(0.1), &Attitude::from_rotation_vector(&measurement))
            .unwrap();
        let cross_covariance = (12.0_f64.sqrt() - 2.0 * PI).powi(2) / 3.0;
        let gain = cross_covariance / (cross_covariance + 0.1);
        let moved = filter.belief().mean().boxminus(&Attitude::identity());
        assert!((moved - measurement * gain).norm() < 1e-9);
    }

    /// At a spread of exactly $\pi$ both sigma points are the same half turn, so their offsets are
    /// not mirror images. They say nothing about which way to turn, and the update must not either
    /// (#122).
    #[test]
    fn ukf_offsets_that_are_not_mirror_images_cancel() {
        let mut filter = Ukf::new(So2::from_radians(0.0), covariance::<f64, U1>(PI * PI)).unwrap();
        filter.update(&Whole(0.1), &So2::from_radians(0.5)).unwrap();
        assert!(filter.belief().mean().radians().abs() < 1e-9);
        assert!((filter.belief().covariance().dense().x - PI * PI).abs() < 1e-9);
    }

    /// Observes the heading of a pose.
    struct Compass;

    impl MeasurementModel<Pose<f64>> for Compass {
        type Z = So2<f64>;
    }

    impl GaussianMeasurement<Pose<f64>> for Compass {
        fn observe(&self, state: &Pose<f64>) -> So2<f64> {
            state.heading
        }
        fn measurement_noise(&self, _state: &Pose<f64>) -> Matrix1<f64> {
            Matrix1::new(1.0)
        }
    }

    /// A heading that wraps beside a position that does not, in one sigma point: each component
    /// gets its own offset, whatever unit the position is in (#122).
    #[test]
    fn ukf_wraps_only_the_components_that_wrap() {
        for unit in [1.0, 1e-3, 1e3, 1e6] {
            // Heading deviation 4 rad, and a position that moves 100 units per radian with it.
            let factor = Matrix3::new(4.0, 0.0, 0.0, 400.0 * unit, unit, 0.0, 0.0, 0.0, unit);
            let prior = Pose {
                heading: So2::from_radians(1.0),
                position: Vector2::zeros(),
            };
            let mut filter = Ukf::new(prior.clone(), Dense::new(factor * factor.transpose()).unwrap()).unwrap();
            filter.update(&Compass, &So2::from_radians(1.5)).unwrap();
            // n + λ = 3: the heading's offset is 4√3 - 2π, and the position's is 400√3.
            let offset = 4.0 * 3.0_f64.sqrt() - 2.0 * PI;
            let innovation_covariance = offset * offset / 3.0 + 1.0;
            let moved = filter.belief().mean().boxminus(&prior);
            let turn = offset * offset / 3.0 / innovation_covariance * 0.5;
            let shift = 400.0 * 3.0_f64.sqrt() * offset / 3.0 / innovation_covariance * 0.5;
            assert!((moved.x - turn).abs() < 1e-9, "turned {} not {turn}", moved.x);
            assert!(
                (moved.y / unit - shift).abs() < 1e-9 * shift,
                "moved {} not {shift}",
                moved.y / unit
            );
        }
    }

    /// `f32` states so large that a sigma point cannot be stored where the spread puts it. The
    /// offset read back is then the rounded one, and the filter must keep using the exact spread:
    /// with the read-back offset, $K S K^\top$ exceeds $P$ (#122).
    #[test]
    fn ukf_keeps_the_exact_spread_of_a_large_euclidean_state() {
        // 1e6 + 0.1 is stored as 1e6 + 0.125.
        let mut filter = Ukf::new(Vector1::new(1e6_f32), covariance::<f32, U1>(0.01)).unwrap();
        filter.update(&Whole(1e-4_f32), &Vector1::new(1e6_f32)).unwrap();
        // K = 0.1 · 0.125 / (0.125² + R).
        let gain = 0.1_f32 * 0.125 / (0.125 * 0.125 + 1e-4);
        let expected = 0.01 - gain * 0.1 * 0.125;
        assert!((filter.belief().covariance().dense().x - expected).abs() < 1e-8);

        // The second state's deviation of 0.01 is lost in 1e6, but not its correlation with the first.
        let prior = Matrix2::new(1.0_f32, 0.008, 0.008, 1e-4);
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0_f32, 0.0), Matrix1::new(0.25)).unwrap();
        let mean = Vector2::new(0.0_f32, 1e6);
        let mut unscented = Ukf::new(mean, Dense::new(prior).unwrap()).unwrap();
        let mut kalman = Kf::new(mean, Dense::new(prior).unwrap()).unwrap();
        unscented.update(&sensor, &Vector1::new(0.5)).unwrap();
        kalman.update(&sensor, &Vector1::new(0.5)).unwrap();
        let difference = unscented.belief().covariance().dense() - kalman.belief().covariance().dense();
        assert!(difference.m11.abs() < 1e-6);
        assert!(difference.m12.abs() < 1e-7);
        assert!(difference.m22.abs() < 1e-8);
    }

    /// In `f32`, one rounding of a coordinate of 10⁴ is more than the mean's default tolerance, and the
    /// motion moves the sigma points off the grid that their mean is stored on.
    #[test]
    fn ukf_tracks_a_large_state_in_f32() {
        let motion = LinearProcess::new(
            Matrix2::new(1.0_f32, 0.1, 0.0, 1.0),
            Matrix2x1::zeros(),
            Matrix2::identity() * 1e-2,
        )
        .unwrap();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0_f32, 0.0), Matrix1::new(0.25)).unwrap();
        for size in [1e3_f32, 1e4, 1e5, 1e6] {
            let mut filter = Ukf::new(Vector2::new(size, 3.0), covariance(1.0)).unwrap();
            for step in 1..=100_u8 {
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                let position = size + f32::from(step) * 0.3;
                filter.update(&sensor, &Vector1::new(position)).unwrap();
                let error = filter.belief().mean().x - position;
                assert!(error.abs() < 0.2, "off by {error} at {size}");
            }
        }
    }

    /// Wide priors with every correlation, up to a deviation of several turns: the update succeeds,
    /// turns toward the measurement, and never makes the heading less certain (#121, #122).
    #[test]
    fn ukf_updates_from_wide_correlated_priors() {
        let mut normal = Normal { seed: 7 };
        let mut wrapped = 0_u32;
        for _ in 0..2000_u32 {
            let deviations = Vector3::new(6.0, 100.0, 0.1);
            let factor = Matrix3::from_fn(|row, _| normal.sample() * deviations[row]);
            let prior = factor * factor.transpose() + Matrix3::from_diagonal(&(deviations * 1e-3));
            let start = Pose {
                heading: So2::from_radians(normal.sample()),
                position: Vector2::new(5.0, -3.0),
            };
            let mut filter = Ukf::new(start.clone(), Dense::new(prior).unwrap()).unwrap();
            filter
                .update(&Compass, &start.heading.boxplus(&Vector1::new(0.5)))
                .unwrap();
            let turned = filter.belief().mean().heading.boxminus(&start.heading).x;
            assert!((-1e-9..=0.5 + 1e-9).contains(&turned), "turned {turned} from {prior}");
            let posterior = filter.belief().covariance().dense();
            for axis in 0..3 {
                assert!(posterior[(axis, axis)] <= prior[(axis, axis)] * (1.0 + 1e-9));
            }
            if (3.0 * prior.m11).sqrt() > PI {
                wrapped += 1;
            }
        }
        assert!(wrapped > 1000, "only {wrapped} wide priors");
    }

    /// Inflation grows $P$ by $(\alpha - 1) P_{xz} M^{+} P_{xz}^\top$, with the offsets the sigma
    /// points have (#122).
    #[test]
    fn ukf_inflation_uses_the_offsets_the_sigma_points_have() {
        let mut filter = Ukf::new(So2::from_radians(0.0), covariance::<f64, U1>(16.0)).unwrap();
        filter.inflate_observed(&Whole(0.1), 3.0).unwrap();
        // P_xz = M = d².
        let expected = 16.0 + 2.0 * (4.0 - 2.0 * PI).powi(2);
        assert!((filter.belief().covariance().dense().x - expected).abs() < 1e-9);
    }

    /// An increase so large that $P$ rounds to a singular matrix is an error, like any other step
    /// that would leave the filter without sigma points (#121).
    #[test]
    fn ukf_inflation_never_commits_a_singular_covariance() {
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(0.1)).unwrap();
        let mut filter = Ukf::new(Vector2::zeros(), covariance::<f64, nalgebra::U2>(1.0)).unwrap();
        let before = filter.clone();
        assert_eq!(
            filter.inflate_observed(&sensor, 1e20),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter, before);
        filter.inflate_observed(&sensor, 1e6).unwrap();
    }

    /// On $\mathbb{R}^n$, $G = I$: the UKF's reset changes nothing, even with a nonlinear sensor.
    #[test]
    fn ukf_covariance_reset_is_identity_on_euclidean() {
        let motion = planar_constant_velocity();
        let mean = nalgebra::Vector4::new(1.0, -6.0, 0.0, 1.0);
        let covariance = nalgebra::Matrix4::from_diagonal(&nalgebra::Vector4::new(1.0, 1.0, 0.25, 0.25));
        let mut plain = Ukf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let mut reset = Ukf::new(mean, Dense::new(covariance).unwrap())
            .unwrap()
            .with_covariance_reset(true);
        assert!(!plain.covariance_reset() && reset.covariance_reset());
        for measurement in [
            Vector2::new(5.1, -1.35),
            Vector2::new(4.0, -1.3),
            Vector2::new(3.2, -1.2),
        ] {
            for filter in [&mut plain, &mut reset] {
                filter.predict(&motion, &Vector1::zeros()).unwrap();
                filter.update(&RangeBearing, &measurement).unwrap();
            }
        }
        assert!((plain.belief().mean() - reset.belief().mean()).norm() < 1e-12);
        let difference = plain.belief().covariance().dense() - reset.belief().covariance().dense();
        assert!(difference.norm() < 1e-12);
    }

    /// The attitude's offset from a reference, $z = x \boxminus x_r$. Sigma points about $x_r$
    /// map to their exact offsets $\pm L_i$, and $H = I$, so at $x_r$ the UKF and the EKF make the
    /// same update and differ only in what follows it.
    struct Offset(Attitude);

    impl MeasurementModel<Attitude> for Offset {
        type Z = Vector3<f64>;
    }

    impl GaussianMeasurement<Attitude> for Offset {
        fn observe(&self, state: &Attitude) -> Vector3<f64> {
            state.boxminus(&self.0)
        }
        fn measurement_noise(&self, _state: &Attitude) -> Matrix3<f64> {
            Matrix3::identity() * 0.2_f64.powi(2)
        }
    }

    impl LinearizeMeasurement<Attitude> for Offset {}

    /// On $SO(3)$, after a correction of about 1.2 rad, the UKF's reset is the EKF's: the same
    /// update followed by the same $G P G^\top$.
    #[test]
    fn ukf_covariance_reset_matches_ekf_on_so3() {
        let prior = Attitude::from_rotation_vector(&Vector3::new(0.3, -0.2, 1.0));
        let covariance = Matrix3::new(0.25, 0.05, 0.0, 0.05, 0.2, -0.03, 0.0, -0.03, 0.3);
        let sensor = Offset(prior);
        let measurement = Vector3::new(1.0, -0.7, 0.8);
        let unscented = Ukf::new(prior, Dense::new(covariance).unwrap()).unwrap();
        let extended = Ekf::new(prior, Dense::new(covariance).unwrap()).unwrap();

        let mut plain_unscented = unscented.clone();
        let mut plain_extended = extended.clone();
        plain_unscented.update(&sensor, &measurement).unwrap();
        plain_extended.update(&sensor, &measurement).unwrap();
        let mut reset_unscented = unscented.with_covariance_reset(true);
        let mut reset_extended = extended.with_covariance_reset(true);
        reset_unscented.update(&sensor, &measurement).unwrap();
        reset_extended.update(&sensor, &measurement).unwrap();

        let mean_gap = |first: &Attitude, second: &Attitude| first.boxminus(second).norm();
        let covariance_gap = |first: &Dense<f64, nalgebra::U3>, second: &Dense<f64, nalgebra::U3>| {
            (first.dense() - second.dense()).norm()
        };
        // The same update without the reset, so any difference below is the reset's.
        assert!(mean_gap(plain_unscented.belief().mean(), plain_extended.belief().mean()) < 1e-8);
        assert!(
            covariance_gap(
                plain_unscented.belief().covariance(),
                plain_extended.belief().covariance()
            ) < 1e-8
        );
        // The reset matters here: G is far from I.
        let correction = plain_unscented.belief().mean().boxminus(&prior).norm();
        let moved = covariance_gap(
            reset_unscented.belief().covariance(),
            plain_unscented.belief().covariance(),
        ) / plain_unscented.belief().covariance().dense().norm();
        assert!(moved > 0.05, "the reset moved P by only {moved} of its norm");
        // And it is the EKF's reset.
        assert!(mean_gap(reset_unscented.belief().mean(), reset_extended.belief().mean()) < 1e-8);
        let gap = covariance_gap(
            reset_unscented.belief().covariance(),
            reset_extended.belief().covariance(),
        );
        std::println!("correction {correction} rad moved P by {moved} of its norm; UKF and EKF differ by {gap}");
        assert!(gap < 1e-8, "UKF and EKF resets differ by {gap}");
    }

    /// The reset depends only on where the update lands. On $SO(3)$ a correction past $\pi$
    /// resets $P$ as the shorter correction to the same posterior does, in the EKF and the UKF.
    /// Taken at the long correction, $G$ would be singular for a full turn and collapse $P$.
    #[test]
    fn covariance_reset_takes_the_correction_read_back_through_boxminus() {
        type Updated = Result<(Attitude, Matrix3<f64>), FilterError>;
        let prior = Attitude::from_rotation_vector(&Vector3::new(0.3, -0.2, 1.0));
        // P = R, so K = I/2 and the correction is half the measurement.
        let covariance = Matrix3::identity() * 0.2_f64.powi(2);
        let sensor = Offset(prior);
        let axis = Vector3::new(2.0, -1.0, 2.0) / 3.0;
        let extended = |measurement: &Vector3<f64>| -> Updated {
            let mut filter = Ekf::new(prior, Dense::new(covariance)?)?.with_covariance_reset(true);
            filter.update(&sensor, measurement)?;
            Ok((*filter.belief().mean(), filter.belief().covariance().dense()))
        };
        let unscented = |measurement: &Vector3<f64>| -> Updated {
            let mut filter = Ukf::new(prior, Dense::new(covariance)?)?.with_covariance_reset(true);
            filter.update(&sensor, measurement)?;
            Ok((*filter.belief().mean(), filter.belief().covariance().dense()))
        };
        // A full turn lands back on the prior, and 3π/2 lands where -π/2 does.
        for (long, short) in [(2.0 * PI, 0.0), (1.5 * PI, -0.5 * PI)] {
            let (long_measurement, short_measurement) = (axis * (2.0 * long), axis * (2.0 * short));
            let updates = [
                ("EKF", extended(&long_measurement), extended(&short_measurement)),
                ("UKF", unscented(&long_measurement), unscented(&short_measurement)),
            ];
            for (name, long_update, short_update) in updates {
                let (long_mean, long_covariance) = long_update.unwrap();
                let (short_mean, short_covariance) = short_update.unwrap();
                assert!(long_mean.boxminus(&short_mean).norm() < 1e-9);
                let gap = (long_covariance - short_covariance).norm() / short_covariance.norm();
                assert!(
                    gap < 1e-8,
                    "{name}: a correction of {long} rad reset P {gap} away from {short} rad"
                );
            }
        }
    }

    /// $\mathbb{R}^2$ with a reset Jacobian full of NaN, so that only the reset can fail.
    #[derive(Clone, Debug, PartialEq)]
    struct PoisonedReset(Vector2<f64>);

    impl Manifold for PoisonedReset {
        type Scalar = f64;
        type Dim = nalgebra::U2;
        fn boxplus(&self, delta: &Vector2<f64>) -> Self {
            Self(self.0 + delta)
        }
        fn boxminus(&self, base: &Self) -> Vector2<f64> {
            self.0 - base.0
        }
        fn reset_jacobian(&self, _correction: &Vector2<f64>) -> Option<Matrix2<f64>> {
            Some(Matrix2::from_element(f64::NAN))
        }
    }

    /// Observes a [`PoisonedReset`] state directly.
    struct PoisonedPosition;

    impl MeasurementModel<PoisonedReset> for PoisonedPosition {
        type Z = Vector2<f64>;
    }

    impl GaussianMeasurement<PoisonedReset> for PoisonedPosition {
        fn observe(&self, state: &PoisonedReset) -> Vector2<f64> {
            state.0
        }
        fn measurement_noise(&self, _state: &PoisonedReset) -> Matrix2<f64> {
            Matrix2::identity()
        }
    }

    impl LinearizeMeasurement<PoisonedReset> for PoisonedPosition {}

    /// A reset that fails makes the update an error and leaves the belief unchanged, in the UKF
    /// and the EKF alike.
    #[test]
    fn failed_covariance_reset_leaves_the_belief_unchanged() {
        let state = PoisonedReset(Vector2::new(1.0, 2.0));
        let covariance = Dense::new(Matrix2::identity()).unwrap();
        let measurement = Vector2::new(1.5, 1.5);

        // Without the reset the same updates succeed, so the errors below come from the reset.
        let mut unscented = Ukf::new(state.clone(), covariance.clone()).unwrap();
        let mut extended = Ekf::new(state, covariance).unwrap();
        assert!(unscented.clone().update(&PoisonedPosition, &measurement).is_ok());
        assert!(extended.clone().update(&PoisonedPosition, &measurement).is_ok());

        unscented = unscented.with_covariance_reset(true);
        let before = unscented.clone();
        assert_eq!(
            unscented.update(&PoisonedPosition, &measurement),
            Err(FilterError::NonFinite)
        );
        assert_eq!(unscented, before);

        extended = extended.with_covariance_reset(true);
        let before = extended.clone();
        assert_eq!(
            extended.update(&PoisonedPosition, &measurement),
            Err(FilterError::NonFinite)
        );
        assert_eq!(extended, before);
    }

    // ---- Information filter ----

    use super::{Information, InformationContribution, InformationFilter};
    use crate::filter::Estimate;

    /// Constant velocity with an acceleration input: c = B u is nonzero.
    fn pushed_constant_velocity() -> LinearProcess<f64, nalgebra::U2, nalgebra::U1> {
        let process_noise = Matrix2::new(
            TIME_STEP.powi(3) / 3.0,
            TIME_STEP.powi(2) / 2.0,
            TIME_STEP.powi(2) / 2.0,
            TIME_STEP,
        ) * 0.1;
        LinearProcess::new(
            Matrix2::new(1.0, TIME_STEP, 0.0, 1.0),
            Matrix2x1::new(TIME_STEP.powi(2) / 2.0, TIME_STEP),
            process_noise,
        )
        .unwrap()
    }

    fn assert_matches_kalman(information: &InformationFilter<f64, nalgebra::U2>, kalman: &Kf<Vector2<f64>>) {
        let mean = information.belief().mean().unwrap();
        let covariance = information.belief().covariance().unwrap();
        assert!(
            (mean - kalman.belief().mean()).norm() < 1e-10,
            "{mean} vs {}",
            kalman.belief().mean()
        );
        assert!((covariance - kalman.belief().covariance().dense()).norm() < 1e-10);
    }

    #[test]
    fn information_filter_matches_kf_with_a_proper_prior() {
        let (motion, sensor) = (pushed_constant_velocity(), position_sensor());
        let (mean, covariance) = (Vector2::new(0.0, 1.0), Matrix2::new(4.0, 0.5, 0.5, 2.0));
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let mut information =
            InformationFilter::new(Information::from_mean_and_covariance(&mean, &covariance).unwrap());
        assert_matches_kalman(&information, &kalman);
        for (acceleration, measurement) in [(0.5, 1.2), (-0.2, 2.4), (0.0, 3.1), (1.0, 4.9)] {
            kalman.predict(&motion, &Vector1::new(acceleration)).unwrap();
            information.predict(&motion, &Vector1::new(acceleration)).unwrap();
            assert_matches_kalman(&information, &kalman);
            let expected = kalman.update(&sensor, &Vector1::new(measurement)).unwrap();
            let report = information.update(&sensor, &Vector1::new(measurement)).unwrap();
            assert_matches_kalman(&information, &kalman);
            let log_likelihood = report.log_likelihood().unwrap();
            assert!((log_likelihood - expected.log_marginal_likelihood()).abs() < 1e-10);
            assert_eq!(report.log_marginal_likelihood(), log_likelihood);
        }
        assert_eq!(information.estimate().unwrap(), information.belief().mean().unwrap());
    }

    /// From Y = 0, the filter carries no mean until both directions are observed, then agrees with
    /// a KF started from that first proper belief.
    #[test]
    fn information_filter_starts_from_nothing() {
        let (motion, sensor) = (pushed_constant_velocity(), position_sensor());
        let mut information = InformationFilter::new(Information::new(Vector2::zeros(), Matrix2::zeros()).unwrap());
        // Prediction of "nothing known" is still nothing known.
        information.predict(&motion, &Vector1::new(1.0)).unwrap();
        assert_eq!(*information.belief().matrix(), Matrix2::zeros());
        assert_eq!(*information.belief().vector(), Vector2::zeros());
        let first = information.update(&sensor, &Vector1::new(1.0)).unwrap();
        assert_eq!(first.log_likelihood(), None);
        assert_eq!(first.log_marginal_likelihood(), 0.0);
        // Position known, velocity not.
        assert_eq!(information.estimate(), Err(FilterError::NotPositiveDefinite));
        assert_eq!(information.belief().covariance(), Err(FilterError::NotPositiveDefinite));
        information.predict(&motion, &Vector1::new(0.0)).unwrap();
        let second = information.update(&sensor, &Vector1::new(3.0)).unwrap();
        assert_eq!(second.log_likelihood(), None);
        // Two positions one step apart: velocity about 2.
        let mean = information.estimate().unwrap();
        assert!((mean.x - 3.0).abs() < 0.5 && (mean.y - 2.0).abs() < 1.0, "{mean}");
        let mut kalman = Kf::new(mean, Dense::new(information.belief().covariance().unwrap()).unwrap()).unwrap();
        for (acceleration, measurement) in [(0.0, 5.2), (0.3, 6.8)] {
            kalman.predict(&motion, &Vector1::new(acceleration)).unwrap();
            information.predict(&motion, &Vector1::new(acceleration)).unwrap();
            let expected = kalman.update(&sensor, &Vector1::new(measurement)).unwrap();
            let report = information.update(&sensor, &Vector1::new(measurement)).unwrap();
            assert!((report.log_likelihood().unwrap() - expected.log_marginal_likelihood()).abs() < 1e-9);
            assert_matches_kalman(&information, &kalman);
        }
    }

    /// Contributions summed in any order equal sequential updates.
    #[test]
    fn information_contributions_fuse_in_any_order() {
        let sensors = [
            LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5)).unwrap(),
            LinearMeasurement::new(Matrix1x2::new(0.0, 1.0), Matrix1::new(2.0)).unwrap(),
            LinearMeasurement::new(Matrix1x2::new(1.0, -1.0), Matrix1::new(1.0)).unwrap(),
        ];
        let measurements = [Vector1::new(1.0), Vector1::new(-2.0), Vector1::new(2.5)];
        let prior = Information::from_mean_and_covariance(&Vector2::new(0.5, 0.0), &Matrix2::identity()).unwrap();
        let mut sequential = InformationFilter::new(prior.clone());
        for (sensor, measurement) in sensors.iter().zip(&measurements) {
            sequential.update(sensor, measurement).unwrap();
        }
        let fused = InformationFilter::new(prior);
        let contributions: std::vec::Vec<_> = sensors
            .iter()
            .zip(&measurements)
            .map(|(sensor, measurement)| fused.contribution(sensor, measurement).unwrap())
            .collect();
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let mut filter = fused.clone();
            let [first, second, third] = order.map(|index| contributions.get(index).unwrap());
            filter
                .fuse(&first.combined(second).unwrap().combined(third).unwrap())
                .unwrap();
            assert!((filter.belief().vector() - sequential.belief().vector()).norm() < 1e-12);
            assert!((filter.belief().matrix() - sequential.belief().matrix()).norm() < 1e-12);
        }
    }

    /// x ↦ (x₀ + x₁, 0): F is singular, so prediction falls back to covariance form.
    #[test]
    fn information_filter_predicts_through_a_singular_transition() {
        let collapse = LinearProcess::new(
            Matrix2::new(1.0, 1.0, 0.0, 0.0),
            Matrix2x1::new(0.0, 1.0),
            Matrix2::identity() * 0.1,
        )
        .unwrap();
        let (mean, covariance) = (Vector2::new(1.0, 2.0), Matrix2::new(1.0, 0.2, 0.2, 0.5));
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let mut information =
            InformationFilter::new(Information::from_mean_and_covariance(&mean, &covariance).unwrap());
        kalman.predict(&collapse, &Vector1::new(0.5)).unwrap();
        information.predict(&collapse, &Vector1::new(0.5)).unwrap();
        assert_matches_kalman(&information, &kalman);
        // With no prior as well, there is nothing to predict from.
        let mut nothing = InformationFilter::new(Information::new(Vector2::zeros(), Matrix2::zeros()).unwrap());
        let before = nothing.clone();
        assert_eq!(
            nothing.predict(&collapse, &Vector1::new(0.5)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(nothing, before);
    }

    /// Linearized at the same prior mean, the extended information filter is the EKF.
    #[test]
    fn extended_information_filter_matches_ekf() {
        let motion = planar_constant_velocity();
        let mean = nalgebra::Vector4::new(1.0, -3.0, 0.0, 1.0);
        let covariance = nalgebra::Matrix4::from_diagonal(&nalgebra::Vector4::new(1.0, 1.0, 0.25, 0.25));
        let mut extended = Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let mut information =
            InformationFilter::new(Information::from_mean_and_covariance(&mean, &covariance).unwrap());
        for measurement in [Vector2::new(2.1, -1.1), Vector2::new(1.5, -0.8), Vector2::new(1.1, 0.1)] {
            extended.predict(&motion, &Vector1::zeros()).unwrap();
            information.predict(&motion, &Vector1::zeros()).unwrap();
            let expected = extended.update(&RangeBearing, &measurement).unwrap();
            let report = information.update(&RangeBearing, &measurement).unwrap();
            assert!((information.estimate().unwrap() - extended.belief().mean()).norm() < 1e-9);
            assert!(
                (information.belief().covariance().unwrap() - extended.belief().covariance().dense()).norm() < 1e-9
            );
            assert!((report.log_likelihood().unwrap() - expected.log_marginal_likelihood()).abs() < 1e-9);
        }
    }

    impl LinearizeProcess<Vector1<f64>> for Broken {}
    impl LinearizeMeasurement<Vector1<f64>> for Constant {}

    #[test]
    fn information_filter_failures_leave_the_belief_unchanged() {
        let mut filter = InformationFilter::new(
            Information::from_mean_and_covariance(&Vector1::new(2.0), &Matrix1::new(1.0)).unwrap(),
        );
        let before = filter.clone();
        // √(1 − x) is NaN at the mean.
        assert_eq!(filter.predict(&Broken, &()), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
        // R = 0 has no Cholesky factor.
        assert_eq!(
            filter.update(&Constant, &Vector1::new(1.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(filter, before);
        // Construction rejects bad input.
        assert_eq!(
            Information::new(Vector1::new(f64::NAN), Matrix1::new(1.0)),
            Err(FilterError::NonFinite)
        );
        assert_eq!(
            Information::from_mean_and_covariance(&Vector1::new(0.0), &Matrix1::new(-1.0)),
            Err(FilterError::NotPositiveDefinite)
        );
        let huge = InformationContribution::from_measurement(
            &LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0)).unwrap(),
            &Vector1::new(f64::MAX),
            &Vector1::zeros(),
        )
        .unwrap();
        assert_eq!(huge.combined(&huge), Err(FilterError::NonFinite));
        filter.fuse(&huge).unwrap();
        let before = filter.clone();
        assert_eq!(filter.fuse(&huge), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
    }

    // ---- Information filter: rounding, units and overflow (#119, #120) ----

    /// $x \leftarrow F x + w$ with no input.
    fn drift<T: nalgebra::RealField, const N: usize>(
        transition: SMatrix<T, N, N>,
        process_noise: SMatrix<T, N, N>,
    ) -> LinearProcess<T, nalgebra::Const<N>, nalgebra::U0> {
        LinearProcess::new(transition, SMatrix::zeros(), process_noise).unwrap()
    }

    /// The scalar belief $Y = y =$ `information` (so $x = 1$) after $x \leftarrow F x + w$.
    fn predicted_scalar<T: nalgebra::RealField + Copy>(information: T, transition: T, process_noise: T) -> (T, T) {
        let belief = Information::new(Vector1::new(information), Matrix1::new(information)).unwrap();
        let mut filter = InformationFilter::new(belief);
        filter
            .predict(
                &drift(Matrix1::new(transition), Matrix1::new(process_noise)),
                &SVector::zeros(),
            )
            .unwrap();
        (filter.belief().matrix().x, filter.belief().vector().x)
    }

    /// Y⁻ = 1/(F²/Y + Q) and y⁻ = Y⁻ F, however much larger F⁻ᵀ Y F⁻¹ is than Q⁻¹.
    #[test]
    fn information_prediction_does_not_cancel() {
        for exponent in -30_i32..=300 {
            let information = 10.0_f64.powi(exponent);
            let expected = 1.0 / (1.0 / information + 1.0);
            let (matrix, vector) = predicted_scalar(information, 1.0, 1.0);
            assert!((matrix / expected - 1.0).abs() < 1e-15, "Y = {information}: {matrix}");
            assert!((vector / expected - 1.0).abs() < 1e-15, "Y = {information}: {vector}");
        }
        for exponent in -30_i32..=37 {
            let information = 10.0_f32.powi(exponent);
            let expected = 1.0 / (1.0 / information + 1.0);
            let (matrix, vector) = predicted_scalar(information, 1.0, 1.0);
            assert!((matrix / expected - 1.0).abs() < 1e-6, "Y = {information}: {matrix}");
            assert!((vector / expected - 1.0).abs() < 1e-6, "Y = {information}: {vector}");
        }
        // The same M from a damped mode.
        for transition in [1e-3_f64, 1e-8, 1e-9, 1e-30, 1e-150] {
            let (matrix, vector) = predicted_scalar(1.0, transition, 1.0);
            assert!((matrix - 1.0 / (1.0 + transition * transition)).abs() < 1e-15);
            assert!((vector / (matrix * transition) - 1.0).abs() < 1e-15);
        }
    }

    /// F⁻¹ overflows, or nalgebra's determinant does, but the predicted belief is ordinary.
    #[test]
    fn information_prediction_survives_an_inverse_that_overflows() {
        let (matrix, vector) = predicted_scalar(1.0_f64, 1e-310, 1.0);
        assert_eq!(matrix, 1.0);
        assert!(vector.abs() < 1e-300);
        // F⁻¹ is finite but F⁻ᵀ √Y is not.
        let (matrix, _) = predicted_scalar(1e20_f64, 1e-305, 1.0);
        assert_eq!(matrix, 1.0);
        // det F = 1e40 is infinite in f32, and cofactors over it are 0: Y⁻ = 0 instead of 1/2.
        let belief = Information::new(nalgebra::Vector4::zeros(), nalgebra::Matrix4::identity() * 1e20_f32).unwrap();
        let mut filter = InformationFilter::new(belief);
        let growth = drift(nalgebra::Matrix4::identity() * 1e10, nalgebra::Matrix4::identity());
        filter.predict(&growth, &SVector::zeros()).unwrap();
        assert!((filter.belief().matrix() - nalgebra::Matrix4::identity() * 0.5).norm() < 1e-6);
    }

    /// F is singular but rounding gives it a determinant, so its "inverse" is noise.
    #[test]
    fn information_filter_predicts_through_a_numerically_singular_transition() {
        let transition = Matrix2::new(0.1, 0.3, 0.7, 2.1);
        assert!(
            transition.try_inverse().is_some(),
            "the inverse must exist to be useless"
        );
        let collapse = drift(transition, Matrix2::identity() * 0.1);
        let (mean, covariance) = (Vector2::new(1.0, 2.0), Matrix2::new(1.0, 0.2, 0.2, 0.5));
        let mut kalman = Kf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let mut information =
            InformationFilter::new(Information::from_mean_and_covariance(&mean, &covariance).unwrap());
        kalman.predict(&collapse, &SVector::zeros()).unwrap();
        information.predict(&collapse, &SVector::zeros()).unwrap();
        assert_matches_kalman(&information, &kalman);
    }

    /// Dimension zero has nothing to know, and every step on it succeeds.
    #[test]
    fn information_filter_accepts_an_empty_state() {
        let mut filter = InformationFilter::new(
            Information::new(SVector::<f64, 0>::zeros(), SMatrix::<f64, 0, 0>::zeros()).unwrap(),
        );
        filter
            .predict(&drift(SMatrix::zeros(), SMatrix::zeros()), &SVector::zeros())
            .unwrap();
        assert_eq!(filter.estimate(), Ok(SVector::zeros()));
    }

    /// An indefinite Y is not a belief, whatever its units, and rounding below zero is not indefinite.
    #[test]
    fn information_rejects_an_indefinite_matrix() {
        for matrix in [
            Matrix2::new(1.0, 0.0, 0.0, -1.0),
            Matrix2::new(1e12, 0.0, 0.0, -1e-12),
            Matrix2::new(0.0, 1.0, 1.0, 0.0),
            Matrix2::new(1.0, 2.0, 2.0, 1.0),
        ] {
            let mut filter = InformationFilter::new(Information::new(Vector2::zeros(), matrix).unwrap());
            let before = filter.clone();
            assert_eq!(filter.belief().mean(), Err(FilterError::NotPositiveDefinite));
            assert_eq!(
                filter.predict(
                    &drift(Matrix2::identity(), Matrix2::identity() * 0.1),
                    &SVector::zeros()
                ),
                Err(FilterError::NotPositiveDefinite)
            );
            assert_eq!(filter, before);
        }
        let rounded = Matrix2::new(1.0, 1.0, 1.0, 1.0 - 1e-15);
        let mut filter = InformationFilter::new(Information::new(Vector2::zeros(), rounded).unwrap());
        assert_eq!(filter.belief().mean(), Err(FilterError::NotPositiveDefinite));
        filter
            .predict(&drift(Matrix2::identity(), Matrix2::identity()), &SVector::zeros())
            .unwrap();
        assert!((filter.belief().matrix() - Matrix2::from_element(1.0 / 3.0)).norm() < 1e-12);
    }

    #[test]
    fn information_from_a_non_finite_moment_is_an_error() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                Information::from_mean_and_covariance(&Vector1::new(1.0), &Matrix1::new(bad)),
                Err(FilterError::NonFinite)
            );
            assert_eq!(
                Information::from_mean_and_covariance(&Vector1::new(bad), &Matrix1::new(1.0)),
                Err(FilterError::NonFinite)
            );
            assert_eq!(
                Information::from_mean_and_covariance(&Vector2::zeros(), &Matrix2::new(1.0, 0.0, 0.0, bad)),
                Err(FilterError::NonFinite)
            );
        }
        // P is finite, but P⁻¹ is not.
        assert_eq!(
            Information::from_mean_and_covariance(&Vector1::new(0.0), &Matrix1::new(1e-310)),
            Err(FilterError::NonFinite)
        );
    }

    /// F P Fᵀ overflows, which must not turn into "nothing known" about the first component.
    #[test]
    fn information_filter_reports_an_overflow_through_a_singular_transition() {
        let mut filter = InformationFilter::new(Information::new(Vector2::new(1.0, 1.0), Matrix2::identity()).unwrap());
        let before = filter.clone();
        let blow_up = drift(Matrix2::new(1e200, 1e200, 0.0, 0.0), Matrix2::identity());
        assert_eq!(filter.predict(&blow_up, &SVector::zeros()), Err(FilterError::NonFinite));
        assert_eq!(filter, before);
    }

    #[test]
    fn information_moments_that_overflow_are_errors() {
        let faint = Information::new(Vector1::new(1e200_f64), Matrix1::new(1e-200)).unwrap();
        assert_eq!(faint.mean(), Err(FilterError::NonFinite));
        assert_eq!(InformationFilter::new(faint).estimate(), Err(FilterError::NonFinite));
        let subnormal = Information::new(
            Vector2::new(1.0_f64, -1.0),
            Matrix2::new(1e-309, 0.5e-309, 0.5e-309, 1e-309),
        )
        .unwrap();
        assert_eq!(subnormal.mean(), Err(FilterError::NonFinite));
        assert_eq!(subnormal.covariance(), Err(FilterError::NonFinite));
    }

    /// With linear models the filter doesn't need the mean, so a mean that overflows stops nothing.
    #[test]
    fn information_filter_runs_on_when_the_mean_overflows() {
        let belief = Information::new(Vector1::new(1e200_f64), Matrix1::new(1e-200)).unwrap();
        let mut filter = InformationFilter::new(belief);
        filter
            .predict(&drift(Matrix1::new(2.0), Matrix1::new(1.0)), &SVector::zeros())
            .unwrap();
        // x ← 2x: Y⁻ = Y/4 and y⁻ = y/2.
        assert!((filter.belief().matrix().x / 0.25e-200 - 1.0).abs() < 1e-14);
        assert!((filter.belief().vector().x / 0.5e200 - 1.0).abs() < 1e-14);
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0)).unwrap();
        let report = filter.update(&sensor, &Vector1::new(3.0)).unwrap();
        // The innovation z − H x̄ overflows too, so there is no evidence to report.
        assert_eq!(report.log_likelihood(), None);
        assert_eq!(filter.belief().matrix().x, 1.0);
    }

    /// Full rank is a matter of correlation, not of units.
    #[test]
    fn information_in_mixed_units_has_a_mean() {
        let diagonal = nalgebra::Vector6::new(1e4_f32, 1e4, 1e4, 0.1, 0.1, 0.1);
        let mixed = Information::new(nalgebra::Vector6::zeros(), nalgebra::Matrix6::from_diagonal(&diagonal)).unwrap();
        assert_eq!(mixed.mean(), Ok(nalgebra::Vector6::zeros()));
        let expected = nalgebra::Matrix6::from_diagonal(&diagonal.map(f32::recip));
        assert!((mixed.covariance().unwrap() - expected).norm() < 1e-5);
        let extreme = Information::new(Vector2::new(1e30, 1e-30), Matrix2::new(1e30, 0.0, 0.0, 1e-30)).unwrap();
        assert!((extreme.mean().unwrap() - Vector2::new(1.0, 1.0)).norm() < 1e-14);
    }

    /// Five coupled velocities are measured, and the position they drive never is. With six states
    /// nalgebra inverts F by LU, whose row swaps leave rounding where F⁻¹ is zero.
    #[test]
    fn rounding_in_the_inverse_never_observes_a_component() {
        let mut transition = SMatrix::<f64, 6, 6>::identity() * 0.9;
        for (index, entry) in transition.fixed_view_mut::<5, 5>(0, 0).iter_mut().enumerate() {
            *entry += 0.3 / f64::from(u8::try_from(index + 3).unwrap());
        }
        transition
            .fixed_view_mut::<1, 5>(5, 0)
            .copy_from(&nalgebra::RowVector5::new(2.3, 3.1, 1.7, 2.9, 3.7));
        let noise_in_the_inverse = transition.try_inverse().unwrap().fixed_view::<5, 1>(0, 5).norm();
        assert!(noise_in_the_inverse > 0.0, "nothing to test");
        let motion = drift(transition, SMatrix::identity());
        let sensor = LinearMeasurement::new(SMatrix::<f64, 5, 6>::identity(), SMatrix::identity()).unwrap();
        let mut filter = InformationFilter::new(Information::new(SVector::zeros(), SMatrix::zeros()).unwrap());
        for _ in 0..50 {
            filter.predict(&motion, &SVector::zeros()).unwrap();
            filter.update(&sensor, &SVector::repeat(1.0)).unwrap();
            assert_eq!(filter.belief().matrix().column(5).norm(), 0.0);
            assert_eq!(filter.estimate(), Err(FilterError::NotPositiveDefinite));
        }
    }

    /// Units for three state components: $D = \operatorname{diag}(10^{e_i})$ with
    /// $\lvert e_i \rvert$ below `largest_exponent`.
    fn units(largest_exponent: f64) -> impl Strategy<Value = Matrix3<f64>> {
        prop::array::uniform3(-largest_exponent..largest_exponent).prop_map(|exponents| {
            Matrix3::from_diagonal(&Vector3::from(exponents.map(|exponent| 10.0_f64.powf(exponent))))
        })
    }

    fn entries<const R: usize, const C: usize>(bound: f64) -> impl Strategy<Value = SMatrix<f64, R, C>> {
        prop::array::uniform::<_, R>(prop::array::uniform::<_, C>(-bound..bound))
            .prop_map(|rows| SMatrix::from_fn(|row, column| rows[row][column]))
    }

    /// $I + E$ with $\lVert E \rVert_\infty < 1$, so never singular.
    fn invertible() -> impl Strategy<Value = Matrix3<f64>> {
        entries::<3, 3>(0.3).prop_map(|perturbation| Matrix3::identity() + perturbation)
    }

    proptest! {
        /// The filter and the KF agree on random linear-Gaussian problems, in any units: Q of rank
        /// 0 to 3, F singular or not, and an input.
        #[test]
        fn information_filter_matches_kf_in_mixed_units(
            units in units(8.0),
            initial_factor in invertible(),
            initial_mean in entries::<3, 1>(3.0),
            singular_transition in any::<bool>(),
            process_noise_rank in 0..=3_usize,
            steps in prop::collection::vec(
                (invertible(), entries::<3, 1>(2.0), invertible(), entries::<1, 3>(2.0), -5.0..5.0_f64),
                1..8,
            ),
        ) {
            let inverse_units = units.map_diagonal(f64::recip);
            let inverse_units = Matrix3::from_diagonal(&inverse_units);
            let covariance = units * initial_factor * initial_factor.transpose() * units;
            let mean = units * initial_mean;
            let mut kalman = Kf::new(mean, Dense::new(covariance)?)?;
            let mut information = InformationFilter::new(Information::from_mean_and_covariance(&mean, &covariance)?);
            for (mut transition, input, mut noise_factor, observation, measurement) in steps {
                if singular_transition {
                    // Drops the last component, which then needs process noise to stay uncertain.
                    transition.column_mut(2).fill(0.0);
                    transition.row_mut(2).fill(0.0);
                    noise_factor = Matrix3::identity() * 0.5;
                } else {
                    noise_factor.column_iter_mut().skip(process_noise_rank).for_each(|mut column| column.fill(0.0));
                }
                let motion = LinearProcess::new(
                    units * transition * inverse_units,
                    units,
                    units * noise_factor * noise_factor.transpose() * units,
                )?;
                kalman.predict(&motion, &input)?;
                information.predict(&motion, &input)?;
                let sensor = LinearMeasurement::new(observation * inverse_units, Matrix1::new(0.5))?;
                let expected = kalman.update(&sensor, &Vector1::new(measurement))?;
                let report = information.update(&sensor, &Vector1::new(measurement))?;
                // Compared without units.
                let mean_error = inverse_units * (information.estimate()? - kalman.belief().mean());
                let covariance_error = inverse_units
                    * (information.belief().covariance()? - kalman.belief().covariance().dense())
                    * inverse_units;
                prop_assert!(mean_error.norm() < 1e-7, "mean off by {mean_error}");
                prop_assert!(covariance_error.norm() < 1e-7, "covariance off by {covariance_error}");
                let log_likelihood = report.log_likelihood().unwrap();
                prop_assert!((log_likelihood - expected.log_marginal_likelihood()).abs() < 1e-6);
            }
        }

        /// Y⁻ and y⁻ against (F Y⁻¹ Fᵀ + Q)⁻¹ worked out in f64, for an f32 filter whose Y is up to
        /// 10⁸ times Q⁻¹ (ten times 1/ε) or as much smaller, with Q of any rank.
        #[test]
        fn information_prediction_is_accurate_at_every_scale(
            units in units(3.0),
            factor in invertible(),
            transition in invertible(),
            noise_factor in invertible(),
            process_noise_rank in 0..=3_usize,
            information_exponent in -8.0..8.0_f64,
            mean in entries::<3, 1>(3.0),
        ) {
            let inverse_units = Matrix3::from_diagonal(&units.map_diagonal(f64::recip));
            let mut noise_factor = noise_factor;
            noise_factor.column_iter_mut().skip(process_noise_rank).for_each(|mut column| column.fill(0.0));
            let matrix = inverse_units * factor * factor.transpose() * inverse_units * 10.0_f64.powf(information_exponent);
            let transition = units * transition * inverse_units;
            let process_noise = units * noise_factor * noise_factor.transpose() * units;
            let mean = units * mean;

            let belief = Information::new((matrix * mean).cast::<f32>(), matrix.cast::<f32>())?;
            let mut filter = InformationFilter::new(belief);
            filter.predict(&drift(transition.cast::<f32>(), process_noise.cast::<f32>()), &SVector::zeros())?;

            let covariance = transition * matrix.try_inverse().unwrap() * transition.transpose() + process_noise;
            // Unit diagonal first, so that the reference's own inverse is accurate.
            let scale = Matrix3::from_diagonal(&covariance.map_diagonal(|variance| variance.sqrt().recip()));
            let expected = scale * (scale * covariance * scale).cholesky().unwrap().inverse() * scale;
            let deviation = Matrix3::from_diagonal(&expected.map_diagonal(|information| information.sqrt().recip()));
            let matrix_error = deviation * (filter.belief().matrix().cast::<f64>() - expected) * deviation;
            prop_assert!(matrix_error.norm() < 1e-3, "matrix off by {matrix_error}");
            // y⁻ᵢ is a sum of Y⁻ᵢⱼ x⁻ⱼ, so rounding is relative to the size of those terms.
            let predicted_mean = transition * mean;
            let vector_error = deviation * (filter.belief().vector().cast::<f64>() - expected * predicted_mean);
            let terms = (deviation * expected.abs() * predicted_mean.abs()).norm();
            prop_assert!(vector_error.norm() <= 1e-3 * terms, "vector off by {vector_error} of {terms}");
        }

        /// A direction that is never observed never gets a mean, whatever units and coordinates
        /// hide it, and the filter keeps running. Once it is observed, the mean appears.
        ///
        /// Everything is a small multiple of a power of two, so F and H hold no rounding error that
        /// would observe the direction for real. ξ₃ doesn't decay, as F⁻¹ would then magnify the
        /// rounding in which direction is the unobserved one.
        #[test]
        fn rounding_never_observes_a_direction(
            unit_exponents in prop::array::uniform3(-8..=8_i32),
            coordinates in prop::array::uniform3(-2..=2_i32),
            decay in prop::array::uniform2(1..=5_i32),
            unobserved_growth in 4..=5_i32,
            coupling in -4..=4_i32,
            noise_scale in -8.0..2.0_f64,
            measurements in prop::collection::vec((prop::array::uniform2(-16..=16_i32), -5.0..5.0_f64), 3..30),
        ) {
            // x = D C ξ, where ξ₃ is unobserved, evolves on its own and is not mixed into ξ₁ and ξ₂.
            let units = Matrix3::from_diagonal(&Vector3::from(unit_exponents.map(|exponent| 2.0_f64.powi(exponent))));
            let [first, second, third] = coordinates.map(|entry| f64::from(entry) / 2.0);
            let basis = units
                * Matrix3::new(1.0, 0.0, 0.0, first, 1.0, 0.0, second, third, 1.0)
                * Matrix3::new(1.0, third, second, 0.0, 1.0, first, 0.0, 0.0, 1.0);
            let inverse_basis = basis.try_inverse().unwrap();
            prop_assert_eq!(basis * inverse_basis, Matrix3::identity());
            let [first, second] = decay.map(|entry| f64::from(entry) / 4.0);
            let third = f64::from(unobserved_growth) / 4.0;
            let coupling = f64::from(coupling) / 8.0;
            let transition = Matrix3::new(first, coupling, 0.0, 0.0, second, 0.0, coupling, 0.0, third);
            let motion = drift(
                basis * transition * inverse_basis,
                basis * basis.transpose() * 10.0_f64.powf(noise_scale),
            );
            let mut filter = InformationFilter::new(Information::new(Vector3::zeros(), Matrix3::zeros())?);
            for (observed, measurement) in measurements {
                filter.predict(&motion, &SVector::zeros())?;
                let [first, second] = observed.map(|entry| f64::from(entry) / 8.0);
                let observation = nalgebra::Matrix1x3::new(first, second, 0.0) * inverse_basis;
                let report = filter.update(
                    &LinearMeasurement::new(observation, Matrix1::new(1.0))?,
                    &Vector1::new(measurement),
                )?;
                prop_assert_eq!(report.log_likelihood(), None);
                prop_assert_eq!(filter.estimate(), Err(FilterError::NotPositiveDefinite));
                prop_assert_eq!(filter.belief().covariance(), Err(FilterError::NotPositiveDefinite));
            }
            for observed in [Vector3::<f64>::x(), Vector3::y(), Vector3::z()] {
                let observation = observed.transpose() * inverse_basis;
                filter.update(&LinearMeasurement::new(observation, Matrix1::new(1.0))?, &Vector1::new(1.0))?;
            }
            prop_assert!(filter.estimate().is_ok());
        }

        /// A third component that the first two don't depend on, and that is never observed, leaves
        /// them as a filter without it has them, although only that filter ever has a mean.
        #[test]
        fn an_unobserved_component_does_not_change_the_others(
            transition in invertible(),
            noise_factor in invertible(),
            noise_exponent in -3.0..3.0_f64,
            steps in prop::collection::vec((entries::<3, 1>(2.0), entries::<1, 2>(2.0), -5.0..5.0_f64), 3..15),
        ) {
            let mut transition = transition;
            transition.fixed_view_mut::<2, 1>(0, 2).fill(0.0);
            let process_noise = noise_factor * noise_factor.transpose() * 10.0_f64.powf(noise_exponent);
            let motion = LinearProcess::new(transition, Matrix3::identity(), process_noise)?;
            let smaller_motion = LinearProcess::new(
                transition.fixed_view::<2, 2>(0, 0).into_owned(),
                Matrix2::identity(),
                process_noise.fixed_view::<2, 2>(0, 0).into_owned(),
            )?;
            let mut filter = InformationFilter::new(Information::new(Vector3::zeros(), Matrix3::zeros())?);
            let mut smaller = InformationFilter::new(Information::new(Vector2::zeros(), Matrix2::zeros())?);
            for (input, observation, measurement) in steps {
                filter.predict(&motion, &input)?;
                smaller.predict(&smaller_motion, &input.xy())?;
                let (matrix, vector) = (filter.belief().matrix(), filter.belief().vector());
                let (expected_matrix, expected_vector) = (smaller.belief().matrix(), smaller.belief().vector());
                let matrix_error = matrix.fixed_view::<2, 2>(0, 0) - expected_matrix;
                let vector_error = vector.fixed_rows::<2>(0) - expected_vector;
                prop_assert!(matrix_error.norm() <= 1e-9 * expected_matrix.norm(), "Y off by {matrix_error}");
                // A mean of up to about 30 from inputs, measurements and weak observations.
                prop_assert!(vector_error.norm() <= 1e-7 * expected_matrix.norm(), "y off by {vector_error}");
                prop_assert!(matrix.column(2).norm() == 0.0);
                prop_assert!(vector.z == 0.0);
                let measurement = Vector1::new(measurement);
                let wide = nalgebra::Matrix1x3::new(observation.x, observation.y, 0.0);
                filter.update(&LinearMeasurement::new(wide, Matrix1::new(0.1))?, &measurement)?;
                smaller.update(&LinearMeasurement::new(observation, Matrix1::new(0.1))?, &measurement)?;
            }
            prop_assert!(filter.estimate().is_err());
        }

        /// Whether Y has full rank doesn't depend on the units.
        #[test]
        fn information_rank_does_not_depend_on_units(units in units(8.0), factor in invertible()) {
            let inverse_units = Matrix3::from_diagonal(&units.map_diagonal(f64::recip));
            let full = inverse_units * factor * factor.transpose() * inverse_units;
            let mean = units * Vector3::new(1.0, -2.0, 3.0);
            let belief = Information::new(full * mean, full)?;
            prop_assert!((inverse_units * (belief.mean()? - mean)).norm() < 1e-9);
            let observed = inverse_units * factor.fixed_columns::<2>(0);
            let partial = Information::new(Vector3::zeros(), observed * observed.transpose())?;
            prop_assert_eq!(partial.mean(), Err(FilterError::NotPositiveDefinite));
        }
    }
}

#[cfg(test)]
mod intersection_tests {
    use nalgebra::{Matrix1, Matrix2, Matrix3, SMatrix, SVector, SymmetricEigen, Vector1, Vector2, Vector3};
    use proptest::prelude::*;
    use rand_core::Rng;
    use rand_pcg::Pcg64Mcg;

    use super::{Ekf, Gaussian, Kf, Ukf};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::Filter;
    use crate::manifold::Manifold;
    use crate::manifold::so3::{Right, So3};

    type Belief<const N: usize> = Gaussian<SVector<f64, N>, Dense<f64, nalgebra::Const<N>>>;

    fn belief<const N: usize>(mean: SVector<f64, N>, covariance: SMatrix<f64, N, N>) -> Belief<N> {
        Gaussian::new(mean, Dense::new(covariance).unwrap()).unwrap()
    }

    /// A standard normal vector (Box–Muller).
    fn normal<const N: usize>(rng: &mut Pcg64Mcg) -> SVector<f64, N> {
        let mut uniform = || (f64::from(rng.next_u32()) + 1.0) / 4_294_967_296.0;
        SVector::from_fn(|_, _| (-2.0 * uniform().ln()).sqrt() * (2.0 * core::f64::consts::PI * uniform()).cos())
    }

    fn lower<const N: usize>(covariance: &SMatrix<f64, N, N>) -> SMatrix<f64, N, N> {
        covariance.cholesky().unwrap().l()
    }

    /// The largest ratio of actual to claimed variance over all directions: above 1 is overconfident.
    fn overconfidence<const N: usize>(actual: &SMatrix<f64, N, N>, claimed: &SMatrix<f64, N, N>) -> f64 {
        // |A - λ B| = 0, by power iteration on B⁻¹A, whose eigenvalues are real and not negative.
        let ratio = claimed.cholesky().unwrap().solve(actual);
        let mut direction = SVector::<f64, N>::from_fn(|row, _| 1.0 + 0.3 * f64::from(u8::try_from(row).unwrap()));
        let mut value = 0.0;
        for _ in 0..500 {
            let next = ratio * direction;
            value = next.norm() / direction.norm();
            if next.norm() == 0.0 {
                return 0.0;
            }
            direction = next.normalize();
        }
        value
    }

    fn covariance3() -> impl Strategy<Value = Matrix3<f64>> {
        prop::array::uniform9(-2.0..2.0_f64).prop_map(|entries| {
            let root = Matrix3::from_column_slice(&entries);
            root * root.transpose() + Matrix3::identity() * 1e-2
        })
    }

    /// $K$ with $\lVert K \rVert_2 \le 1$: every correlation two errors can have.
    fn contraction() -> impl Strategy<Value = Matrix3<f64>> {
        (
            prop::array::uniform3(-3.0..3.0_f64),
            prop::array::uniform3(-3.0..3.0_f64),
            prop::array::uniform3(-1.0..=1.0_f64),
        )
            .prop_map(|(left, right, singular_values)| {
                let rotation = |angles: [f64; 3]| *nalgebra::Rotation3::new(Vector3::from(angles)).matrix();
                rotation(left) * Matrix3::from_diagonal(&Vector3::from(singular_values)) * rotation(right)
            })
    }

    proptest! {
        /// The exact covariance of the fused error is never above the claimed one, whatever the
        /// correlation. The fusion is linear in the two means, so its gain is read off unit means.
        #[test]
        fn never_overconfident_for_any_correlation(
            first in covariance3(), second in covariance3(), correlation in contraction(),
        ) {
            let origin = belief(Vector3::zeros(), first);
            let gain = Matrix3::from_columns(&[Vector3::x(), Vector3::y(), Vector3::z()].map(|axis| {
                *origin.intersect(&belief(axis, second)).unwrap().mean()
            }));
            let claimed = origin.intersect(&belief(Vector3::zeros(), second)).unwrap().covariance().dense();
            let cross = lower(&first) * correlation * lower(&second).transpose();
            let rest = Matrix3::identity() - gain;
            let actual = rest * first * rest.transpose() + gain * second * gain.transpose()
                + rest * cross * gain.transpose() + gain * cross.transpose() * rest.transpose();
            let slack = SymmetricEigen::new(claimed - actual).eigenvalues.min();
            prop_assert!(slack > -1e-9 * claimed.norm(), "slack {slack}");
        }

        #[test]
        fn fusing_with_itself_changes_nothing(covariance in covariance3(), mean in prop::array::uniform3(-1e3..1e3_f64)) {
            let own = belief(Vector3::from(mean), covariance);
            let fused = own.intersect(&own).unwrap();
            prop_assert_eq!(fused.mean(), own.mean());
            prop_assert!((fused.covariance().dense() - covariance).norm() < 1e-9 * covariance.norm());
        }

        #[test]
        fn order_does_not_matter(
            first in covariance3(), second in covariance3(), offset in prop::array::uniform3(-5.0..5.0_f64),
        ) {
            let (one, other) = (belief(Vector3::zeros(), first), belief(Vector3::from(offset), second));
            let (forward, backward) = (one.intersect(&other).unwrap(), other.intersect(&one).unwrap());
            prop_assert!((forward.mean() - backward.mean()).norm() < 1e-2);
            let (forward, backward) = (forward.covariance().dense(), backward.covariance().dense());
            prop_assert!((forward - backward).norm() < 1e-2 * forward.norm());
        }

        /// The result's determinant is the smallest that any weight gives, to within 0.1%, and so it
        /// is never above that of either input.
        #[test]
        fn weight_is_the_best_one(first in covariance3(), second in covariance3()) {
            let fused = belief(Vector3::zeros(), first).intersect(&belief(Vector3::zeros(), second)).unwrap();
            let information = |covariance: &Matrix3<f64>| covariance.cholesky().unwrap().inverse();
            let (first, second) = (information(&first), information(&second));
            let best = (0..=1000_u32)
                .map(|step| f64::from(step) / 1000.0)
                .map(|weight| (first * weight + second * (1.0 - weight)).determinant().recip())
                .fold(f64::INFINITY, f64::min);
            let determinant = fused.covariance().dense().determinant();
            prop_assert!(determinant <= best * 1.001, "{determinant} above {best}");
        }

        /// Metres or millimetres, radians or degrees: the same fusion.
        #[test]
        fn units_do_not_matter(first in covariance3(), second in covariance3()) {
            let units = Matrix3::from_diagonal(&Vector3::new(1e3, 1.0, 1e-4));
            let offset = Vector3::new(1.0, -2.0, 0.5);
            let fused = belief(Vector3::zeros(), first).intersect(&belief(offset, second)).unwrap();
            let scaled = belief(Vector3::zeros(), units * first * units)
                .intersect(&belief(units * offset, units * second * units))
                .unwrap();
            let back = units.try_inverse().unwrap();
            prop_assert!((back * scaled.mean() - fused.mean()).norm() < 1e-6);
            let covariance = back * scaled.covariance().dense() * back;
            prop_assert!((covariance - fused.covariance().dense()).norm() < 1e-6 * covariance.norm());
        }
    }

    /// Two estimates that each know one axis: the textbook case, where $\omega = 1/2$ doubles the
    /// smaller variance of each axis (all but the share $1/(1 + 10^{-4})$).
    #[test]
    fn complementary_estimates_keep_the_best_of_each() {
        let east = belief(Vector2::new(1.0, 50.0), Matrix2::from_diagonal(&Vector2::new(1.0, 1e4)));
        let north = belief(Vector2::new(80.0, 2.0), Matrix2::from_diagonal(&Vector2::new(1e4, 1.0)));
        let fused = east.intersect(&north).unwrap();
        let expected = 2.0 / (1.0 + 1e-4);
        let covariance = fused.covariance().dense();
        assert!(
            (covariance - Matrix2::identity() * expected).norm() < 1e-3,
            "{covariance}"
        );
        assert!((fused.mean() - Vector2::new(1.0, 2.0)).norm() < 0.02);
    }

    /// The other estimate has nothing to add in any direction, so the better one comes back as it was.
    #[test]
    fn a_better_estimate_is_returned_exactly() {
        let good = belief(Vector2::new(1.0, 2.0), Matrix2::new(1.0, 0.3, 0.3, 2.0));
        let poor = belief(Vector2::new(5.0, -3.0), Matrix2::new(4.0, 0.1, 0.1, 9.0));
        assert_eq!(good.intersect(&poor).unwrap(), good);
        assert_eq!(poor.intersect(&good).unwrap(), good);
    }

    /// Variances whose ratio no `f64` can hold. The better estimate still comes back, in either order.
    #[test]
    fn a_far_better_estimate_is_returned_in_either_order() {
        let tight = belief(Vector1::new(1.0), Matrix1::new(1e-200));
        let wide = belief(Vector1::new(2.0), Matrix1::new(1e200));
        assert_eq!(wide.intersect(&tight).unwrap(), tight);
        assert_eq!(tight.intersect(&wide).unwrap(), tight);

        let shape = Matrix2::new(1.0, 0.9, 0.9, 1.0);
        let tight = belief(Vector2::new(1.0, 2.0), shape * 1e-200);
        let wide = belief(Vector2::new(-3.0, 4.0), shape.try_inverse().unwrap() * 1e200);
        assert_eq!(wide.intersect(&tight).unwrap(), tight);
        assert_eq!(tight.intersect(&wide).unwrap(), tight);
    }

    /// Each knows one axis, with variances whose ratio no `f64` can hold: the weight is $1/2$.
    #[test]
    fn far_apart_variances_on_different_axes_are_shared() {
        let east = belief(
            Vector2::new(1.0, 0.0),
            Matrix2::from_diagonal(&Vector2::new(1e-200, 1e200)),
        );
        let north = belief(
            Vector2::new(0.0, 2.0),
            Matrix2::from_diagonal(&Vector2::new(1e200, 1e-200)),
        );
        for fused in [east.intersect(&north).unwrap(), north.intersect(&east).unwrap()] {
            assert!((fused.mean() - Vector2::new(1.0, 2.0)).norm() < 1e-9);
            assert!((fused.covariance().dense() * 1e200 - Matrix2::identity() * 2.0).norm() < 1e-9);
        }
    }

    /// Variances at both ends of single precision, a subnormal one included.
    #[test]
    fn extreme_single_precision_variances() {
        let belief = |mean: f32, variance: f32| {
            Gaussian::new(Vector1::new(mean), Dense::new(Matrix1::new(variance)).unwrap()).unwrap()
        };
        for (small, large) in [(1e-30, 1e30), (f32::MIN_POSITIVE, f32::MAX), (1e-40, f32::MAX)] {
            let (tight, wide) = (belief(1.0, small), belief(2.0, large));
            assert_eq!(wide.intersect(&tight).unwrap(), tight, "{small} and {large}");
            assert_eq!(tight.intersect(&wide).unwrap(), tight, "{small} and {large}");
        }
    }

    /// 20 000 pairs of estimates per correlation: covariance intersection stays honest, and fusing as
    /// if they were independent does not.
    #[test]
    fn monte_carlo_is_honest_for_every_correlation() {
        let first = Matrix2::new(1.0, 0.4, 0.4, 2.0);
        let second = Matrix2::new(3.0, -0.5, -0.5, 0.8);
        let (first_root, second_root) = (lower(&first), lower(&second));
        let mut rng = Pcg64Mcg::new(150);
        let mut independent_worst = 0.0_f64;
        for correlation in [-1.0, -0.6, 0.0, 0.6, 0.95, 1.0_f64] {
            let (mut sum, mut independent_sum) = (Matrix2::zeros(), Matrix2::zeros());
            let (mut claimed, mut independent_claimed) = (Matrix2::zeros(), Matrix2::zeros());
            let samples = 20_000_u32;
            for _ in 0..samples {
                let (shared, own): (Vector2<f64>, Vector2<f64>) = (normal(&mut rng), normal(&mut rng));
                let first_error = first_root * shared;
                let mixed = shared * correlation + own * (1.0 - correlation * correlation).sqrt();
                let second_error = second_root * mixed;
                let fused = belief(first_error, first)
                    .intersect(&belief(second_error, second))
                    .unwrap();
                claimed = fused.covariance().dense();
                sum += fused.mean() * fused.mean().transpose();
                let gain = first * (first + second).try_inverse().unwrap();
                let independent = first_error + gain * (second_error - first_error);
                independent_claimed = first - gain * first;
                independent_sum += independent * independent.transpose();
            }
            let ratio = overconfidence(&(sum / f64::from(samples)), &claimed);
            assert!(
                ratio < 1.03,
                "correlation {correlation}: variance {ratio} times the claimed one"
            );
            independent_worst = independent_worst.max(overconfidence(
                &(independent_sum / f64::from(samples)),
                &independent_claimed,
            ));
        }
        assert!(
            independent_worst > 1.5,
            "fusing as independent looked honest: {independent_worst}"
        );
    }

    /// On $SO(3)$, with a fully shared, an opposite and an independent error, 0.1 to 0.3 rad large.
    #[test]
    fn monte_carlo_is_honest_on_rotations() {
        let first = Matrix3::from_diagonal(&Vector3::new(0.01, 0.09, 0.02));
        let second = Matrix3::from_diagonal(&Vector3::new(0.08, 0.01, 0.03));
        let truth = So3::<f64, Right>::identity().boxplus(&Vector3::new(1.0, -2.0, 0.5));
        let mut rng = Pcg64Mcg::new(151);
        for correlation in [-1.0, 0.0, 1.0_f64] {
            let mut sum = Matrix3::zeros();
            let samples = 10_000_u32;
            for _ in 0..samples {
                let (shared, own): (Vector3<f64>, Vector3<f64>) = (normal(&mut rng), normal(&mut rng));
                let mixed = shared * correlation + own * (1.0 - correlation * correlation).sqrt();
                let one = Gaussian::new(truth.boxplus(&(lower(&first) * shared)), Dense::new(first).unwrap()).unwrap();
                let other =
                    Gaussian::new(truth.boxplus(&(lower(&second) * mixed)), Dense::new(second).unwrap()).unwrap();
                let fused = one.intersect(&other).unwrap();
                let whitened = lower(&fused.covariance().dense())
                    .solve_lower_triangular(&truth.boxminus(fused.mean()))
                    .unwrap();
                sum += whitened * whitened.transpose();
            }
            let ratio = overconfidence(&(sum / f64::from(samples)), &Matrix3::identity());
            assert!(
                ratio < 1.05,
                "correlation {correlation}: variance {ratio} times the claimed one"
            );
        }
    }

    /// The other covariance is stated at the other mean. Here that is half a radian away, about z, and
    /// the fused mean is nearly there. A covariance that was not moved would come out with its long axis
    /// a quarter of a radian off, a difference of 25%. Moving it is first order: the two orders linearize
    /// at different ends of the arc, which leaves 4%.
    #[test]
    fn other_covariance_is_moved_to_this_tangent_space() {
        let one = Gaussian::new(
            So3::<f64, Right>::identity(),
            Dense::new(Matrix3::identity() * 4.0).unwrap(),
        )
        .unwrap();
        let turn = Vector3::new(0.0, 0.0, 0.5);
        let turned = So3::<f64, Right>::identity().boxplus(&turn);
        let at_other = Matrix3::from_diagonal(&Vector3::new(1.0, 1e-4, 1e-4));
        let other = Gaussian::new(turned, Dense::new(at_other).unwrap()).unwrap();
        // It wins outright, and comes back untouched: moved there and back would not be exact.
        assert_eq!(one.intersect(&other).unwrap(), other);
        let at_other = Matrix3::from_diagonal(&Vector3::new(40.0, 1e-6, 1e-6));
        let other = Gaussian::new(turned, Dense::new(at_other).unwrap()).unwrap();
        let (forward, backward) = (one.intersect(&other).unwrap(), other.intersect(&one).unwrap());
        assert!(forward.mean().boxminus(backward.mean()).norm() < 0.02);
        let (forward, backward) = (forward.covariance().dense(), backward.covariance().dense());
        assert!(
            (forward - backward).norm() < 0.05 * forward.norm(),
            "{forward}{backward}"
        );
    }

    #[test]
    fn single_precision_and_large_coordinates() {
        let one = Gaussian::new(
            Vector2::new(1e6_f32, 0.0),
            Dense::new(Matrix2::new(1.0, 0.0, 0.0, 1e4)).unwrap(),
        )
        .unwrap();
        let other = Gaussian::new(
            Vector2::new(1e6_f32, 4.0),
            Dense::new(Matrix2::new(1e4, 0.0, 0.0, 1.0)).unwrap(),
        )
        .unwrap();
        let fused = one.intersect(&other).unwrap();
        assert_eq!(fused.mean().x, 1e6);
        assert!((fused.mean().y - 4.0).abs() < 0.01);
        assert!((fused.covariance().dense() - Matrix2::identity() * 2.0).norm() < 0.01);
    }

    #[test]
    fn filters_take_the_fused_belief() {
        let other = belief(Vector2::new(0.0, 4.0), Matrix2::new(9.0, 0.0, 0.0, 1.0));
        let covariance = Dense::new(Matrix2::new(1.0, 0.0, 0.0, 9.0)).unwrap();
        let mut kalman = Ekf::new(Vector2::zeros(), covariance.clone())
            .unwrap()
            .with_covariance_reset(true);
        let mut unscented = Ukf::new(Vector2::zeros(), covariance).unwrap();
        let expected = kalman.belief().intersect(&other).unwrap();
        kalman.intersect(&other).unwrap();
        unscented.intersect(&other).unwrap();
        assert_eq!(kalman.belief(), &expected);
        assert!(kalman.covariance_reset());
        assert_eq!(unscented.belief(), &expected);
    }

    #[test]
    fn bad_inputs_are_errors_and_change_nothing() {
        assert_eq!(
            Gaussian::new(Vector2::new(f64::NAN, 0.0), Dense::new(Matrix2::identity()).unwrap()).unwrap_err(),
            FilterError::NonFinite
        );
        let good = belief(Vector2::zeros(), Matrix2::identity());
        let indefinite = belief(Vector2::zeros(), Matrix2::new(1.0, 0.0, 0.0, -1e-3));
        let mut filter = Kf::new(Vector2::zeros(), Dense::new(Matrix2::identity()).unwrap()).unwrap();
        let before = filter.clone();
        assert_eq!(filter.intersect(&indefinite), Err(FilterError::NotPositiveDefinite));
        assert_eq!(
            indefinite.intersect(&good).unwrap_err(),
            FilterError::NotPositiveDefinite
        );
        let far = belief(Vector2::new(f64::MAX, 0.0), Matrix2::new(2.0, 0.0, 0.0, 0.1));
        let opposite = belief(Vector2::new(-f64::MAX, 0.0), Matrix2::identity());
        assert_eq!(far.intersect(&opposite).unwrap_err(), FilterError::NonFinite);
        assert_eq!(filter, before);
    }
}
