//! Covariance representations for Gaussian filters.
//!
//! A Gaussian filter never touches the covariance $P$ directly. It asks a [`Covariance`]
//! representation to do the three things a Kalman-type filter does with $P$:
//!
//! ```math
//! \begin{aligned}
//! \text{propagate:}\quad & P \leftarrow F P F^\top + Q \\
//! \text{gain:}\quad & S = H P H^\top + R, \qquad K = P H^\top S^{-1} \\
//! \text{update:}\quad & P \leftarrow (I - K H)\, P\, (I - K H)^\top + K R K^\top
//! \end{aligned}
//! ```
//!
//! Sigma-point filters, which have no $H$, also use [`square_root`](Covariance::square_root),
//! [`from_dense`](Covariance::from_dense) and
//! [`update_from_gain`](Covariance::update_from_gain) ($P \leftarrow P - K S K^\top$).
//!
//! Decision 4 in `docs/design.md`: square-root and UD forms are a covariance-representation type
//! parameter on Gaussian filters, not separate filters. Each implements these three steps on its own
//! factors, so `Kf<X, Dense<..>>` and a later `Kf<X, SquareRoot<..>>` share all filter code.
//!
//! - [`Covariance`] — the trait
//! - [`Dense`] — $P$ stored as a full matrix, updated in Joseph form
//! - [`Gain`] — $K$ and $S$ from one measurement, with the Cholesky factor of $S$ for the
//!   log-likelihood
//!
//! # Examples
//!
//! One scalar measurement of a scalar state: with $P = 1$, $H = 1$, $R = 1$, the gain is $1/2$
//! and the posterior variance is $1/2$.
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::{Covariance, Dense};
//! use estimate::nalgebra::Matrix1;
//!
//! let mut covariance = Dense::new(Matrix1::new(1.0))?;
//! let (observation_jacobian, measurement_noise) = (Matrix1::new(1.0), Matrix1::new(1.0));
//! let gain = covariance.gain(&observation_jacobian, &measurement_noise)?;
//! assert!((gain.kalman_gain().x - 0.5_f64).abs() < 1e-15);
//! covariance.update(&gain, &observation_jacobian, &measurement_noise)?;
//! assert!((covariance.dense().x - 0.5_f64).abs() < 1e-15);
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, Dim, Matrix, OMatrix, OVector, RealField, Storage};

use crate::FilterError;

/// A covariance representation: how a Gaussian filter stores and updates $P$.
///
/// ```math
/// \begin{aligned}
/// \text{propagate:}\quad & P \leftarrow F P F^\top + Q \\
/// \text{gain:}\quad & S = H P H^\top + R, \qquad K = P H^\top S^{-1} \\
/// \text{update:}\quad & P \leftarrow (I - K H)\, P\, (I - K H)^\top + K R K^\top
/// \end{aligned}
/// ```
///
/// `T` is the scalar and `N` the state's tangent dimension ($n$). `N` is `Const<n>` for a
/// stack-allocated filter or `Dyn` (with `alloc`) for one sized at runtime.
///
/// # Contract
///
/// - Every method that returns `Err` leaves `self` unchanged (the [`FilterError`] invariant).
/// - Shapes are checked: a `Dyn` matrix of the wrong size is
///   [`FilterError::DimensionMismatch`], never a panic.
/// - A NaN or $\pm\infty$ in an input or a result is [`FilterError::NonFinite`].
///
/// # For implementors
///
/// A square-root form (store $L$ with $P = L L^\top$) and a UD form ($P = U D U^\top$) both fit:
/// propagate re-triangularizes the block matrix $[F L \quad Q^{1/2}]$, the gain needs only $H L$, and the update
/// is a rank-$m$ downdate of the factor. Nothing here requires forming $P$, except
/// [`dense`](Covariance::dense), which is for reports and diagnostics.
///
/// The UKF's update, $P \leftarrow P - K S K^\top$, comes from sigma-point statistics, not from
/// $H$, so it is a second update method on this trait,
/// [`update_from_gain`](Covariance::update_from_gain), which square-root forms can implement as a
/// downdate.
///
/// # Examples
///
/// A filter step generic over the representation:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::nalgebra::{Matrix1, Matrix2, Matrix1x2, U2};
///
/// fn step<C: Covariance<f64, U2>>(covariance: &mut C) -> Result<(), FilterError> {
///     // Constant velocity, dt = 1; measure position.
///     let transition_jacobian = Matrix2::new(1.0, 1.0, 0.0, 1.0);
///     covariance.propagate(&transition_jacobian, &Matrix2::identity())?;
///     let (observation_jacobian, measurement_noise) = (Matrix1x2::new(1.0, 0.0), Matrix1::new(0.5));
///     let gain = covariance.gain(&observation_jacobian, &measurement_noise)?;
///     covariance.update(&gain, &observation_jacobian, &measurement_noise)
/// }
///
/// let mut covariance = Dense::new(Matrix2::identity())?;
/// step(&mut covariance)?;
/// assert!(covariance.dense()[(0, 0)] < 0.5);
/// # Ok::<(), FilterError>(())
/// ```
pub trait Covariance<T: RealField, N: Dim>: Clone
where
    DefaultAllocator: Allocator<N, N>,
{
    /// Propagates $P$ through the linearized dynamics.
    ///
    /// ```math
    /// P \leftarrow F P F^\top + Q
    /// ```
    ///
    /// # Arguments
    ///
    /// * `transition_jacobian` - The state transition Jacobian $F$, $n \times n$.
    /// * `process_noise` - The process noise covariance $Q$, $n \times n$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once $P$ holds the predicted covariance.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $F$ or $Q$ is not $n \times n$, and
    /// [`FilterError::NonFinite`] if $F$, $Q$ or the result holds a NaN or $\pm\infty$. On
    /// error $P$ is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let mut covariance = Dense::new(Matrix1::new(1.0))?;
    /// // Random walk: P ← 1·P·1 + 0.25.
    /// covariance.propagate(&Matrix1::new(1.0), &Matrix1::new(0.25))?;
    /// assert_eq!(covariance.dense(), Matrix1::new(1.25));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn propagate(
        &mut self,
        transition_jacobian: &OMatrix<T, N, N>,
        process_noise: &OMatrix<T, N, N>,
    ) -> Result<(), FilterError>;

    /// Computes the innovation covariance $S$ and the Kalman gain $K$ for one measurement.
    ///
    /// ```math
    /// S = H P H^\top + R, \qquad K = P H^\top S^{-1}
    /// ```
    ///
    /// $S^{-1}$ is never formed: $K$ comes from a Cholesky solve, and the factor is kept in the
    /// [`Gain`] for the log-likelihood.
    ///
    /// # Arguments
    ///
    /// * `observation_jacobian` - The measurement Jacobian $H$, $m \times n$.
    /// * `measurement_noise` - The measurement noise covariance $R$, $m \times m$.
    ///
    /// # Returns
    ///
    /// The [`Gain`] holding $K$, $S$ and the Cholesky factor of $S$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $H$ is not $m \times n$ or $R$ is not $m \times m$,
    /// [`FilterError::NonFinite`] if $H$, $R$ or the result holds a NaN or $\pm\infty$, and
    /// [`FilterError::NotPositiveDefinite`] if $S$ cannot be Cholesky-factored.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let covariance = Dense::new(Matrix1::new(3.0))?;
    /// let gain = covariance.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// // S = 3 + 1, K = 3 / 4.
    /// assert_eq!(gain.innovation_covariance(), &Matrix1::new(4.0));
    /// assert_eq!(gain.kalman_gain(), &Matrix1::new(0.75));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn gain<M: Dim>(
        &self,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<Gain<T, N, M>, FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>;

    /// Applies a measurement update to $P$.
    ///
    /// The form used must keep $P$ symmetric positive semi-definite for any gain; [`Dense`] uses
    /// the Joseph form.
    ///
    /// ```math
    /// P \leftarrow (I - K H)\, P\, (I - K H)^\top + K R K^\top
    /// ```
    ///
    /// # Arguments
    ///
    /// * `gain` - The [`Gain`] from [`gain`](Covariance::gain) with the same $H$ and $R$.
    /// * `observation_jacobian` - The measurement Jacobian $H$, $m \times n$.
    /// * `measurement_noise` - The measurement noise covariance $R$, $m \times m$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once $P$ holds the posterior covariance.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if a shape does not match $n$ and $m$, and
    /// [`FilterError::NonFinite`] if an input or the result holds a NaN or $\pm\infty$. On error
    /// $P$ is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let mut covariance = Dense::new(Matrix1::new(3.0))?;
    /// let (observation_jacobian, measurement_noise) = (Matrix1::new(1.0), Matrix1::new(1.0));
    /// let gain = covariance.gain(&observation_jacobian, &measurement_noise)?;
    /// covariance.update(&gain, &observation_jacobian, &measurement_noise)?;
    /// // (1 − 3/4)² · 3 + (3/4)² · 1 = 3/4.
    /// assert!((covariance.dense()[(0, 0)] - 0.75_f64).abs() < 1e-15);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn update<M: Dim>(
        &mut self,
        gain: &Gain<T, N, M>,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>;

    /// The covariance $P$ as a dense matrix.
    ///
    /// For reports and diagnostics (NEES, plotting). A factored representation forms $P$ here, so
    /// filters should not call this in their predict/update path.
    ///
    /// # Returns
    ///
    /// $P$, $n \times n$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix2;
    ///
    /// let covariance = Matrix2::new(2.0, 0.5, 0.5, 1.0);
    /// assert_eq!(Dense::new(covariance)?.dense(), covariance);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn dense(&self) -> OMatrix<T, N, N>;

    /// A representation of a dense covariance $P$.
    ///
    /// Filters that form $P$ from samples, such as the unscented Kalman filter's
    /// $P^- = \sum_i w_i^c (\mathcal{Y}_i \boxminus x^-)(\cdot)^\top + Q$, convert it with this.
    ///
    /// # Arguments
    ///
    /// * `covariance` - $P$, $n \times n$, symmetric.
    ///
    /// # Returns
    ///
    /// The representation of $P$, symmetrized.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] for a NaN or infinite entry and
    /// [`FilterError::DimensionMismatch`] if a `Dyn` $P$ is not square. A factored representation
    /// may also return [`FilterError::NotPositiveDefinite`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix2;
    ///
    /// let covariance = Dense::from_dense(Matrix2::new(2.0, 0.5, 0.5, 1.0))?;
    /// assert_eq!(covariance.dense(), Matrix2::new(2.0, 0.5, 0.5, 1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn from_dense(covariance: OMatrix<T, N, N>) -> Result<Self, FilterError>
    where
        Self: Sized;

    /// A matrix square root $L$ with $L L^\top = P$: the lower Cholesky factor.
    ///
    /// The unscented transform spreads its sigma points along the columns of $L$. A square-root
    /// representation returns its stored factor without forming $P$.
    ///
    /// # Returns
    ///
    /// $L$, $n \times n$, lower triangular.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if $P$ has no Cholesky factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix2;
    ///
    /// let covariance = Matrix2::new(4.0, 2.0, 2.0, 5.0);
    /// let factor = Dense::new(covariance)?.square_root()?;
    /// assert!((factor * factor.transpose() - covariance).norm() < 1e-12);
    /// assert_eq!(factor[(0, 1)], 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn square_root(&self) -> Result<OMatrix<T, N, N>, FilterError>;

    /// The covariance update from a gain alone, for filters without an observation Jacobian.
    ///
    /// ```math
    /// P \leftarrow P - K S K^\top
    /// ```
    ///
    /// The unscented Kalman filter has $K = P_{xz} S^{-1}$ but no $H$, so it cannot use the
    /// Joseph form of [`update`](Covariance::update). This short form is exact at the optimal
    /// gain but can lose definiteness through rounding; the result is symmetrized.
    ///
    /// # Arguments
    ///
    /// * `gain` - $K$ and $S$ for this measurement.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the representation holds the updated $P$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $K$ does not have $n$ rows, and
    /// [`FilterError::NonFinite`] if the result has a NaN or infinite entry. On `Err` the
    /// covariance is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense, Gain};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// // P = 1, S = 2, K = P_xz S⁻¹ = 1/2: P ← 1 − (1/2)(2)(1/2) = 1/2.
    /// let mut covariance = Dense::new(Matrix1::new(1.0))?;
    /// let gain = Gain::from_cross_covariance(&Matrix1::new(1.0), Matrix1::new(2.0))?;
    /// covariance.update_from_gain(&gain)?;
    /// assert!((covariance.dense().x - 0.5_f64).abs() < 1e-15);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn update_from_gain<M: Dim>(&mut self, gain: &Gain<T, N, M>) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>;
}

/// The Kalman gain $K$ and innovation covariance $S$ for one measurement.
///
/// ```math
/// S = H P H^\top + R, \qquad K = P H^\top S^{-1}
/// ```
///
/// Made by [`Covariance::gain`] and consumed by [`Covariance::update`]. It also carries the
/// Cholesky factor $S = L L^\top$, so the filter gets the NIS and the measurement log-likelihood
/// without factoring $S$ again.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let covariance = Dense::new(Matrix1::new(3.0))?;
/// let gain = covariance.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
/// // Innovation 2 with S = 4: NIS = 2²/4.
/// assert_eq!(gain.nis(&Vector1::new(2.0))?, 1.0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Gain<T: RealField, N: Dim, M: Dim>
where
    DefaultAllocator: Allocator<N, M> + Allocator<M, M>,
{
    /// $K$, $n \times m$.
    matrix: OMatrix<T, N, M>,
    /// $S$, $m \times m$.
    innovation_covariance: OMatrix<T, M, M>,
    /// $S = L L^\top$.
    cholesky: Cholesky<T, M>,
}

impl<T: RealField, N: Dim, M: Dim> Gain<T, N, M>
where
    DefaultAllocator: Allocator<N, M> + Allocator<M, M> + Allocator<M>,
{
    /// Builds a gain from its parts, for covariance representations other than [`Dense`].
    ///
    /// `innovation_covariance` is symmetrized and factored here, so NIS and the log-likelihood
    /// work the same whichever representation computed the gain.
    ///
    /// # Arguments
    ///
    /// * `kalman_gain` - $K$, $n \times m$.
    /// * `innovation_covariance` - $S$, $m \times m$, symmetric positive definite.
    ///
    /// # Returns
    ///
    /// The gain, with $S = L L^\top$ factored.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $K$ does not have $m$ columns or $S$ is not square,
    /// [`FilterError::NonFinite`] if either has a NaN or infinite entry, and
    /// [`FilterError::NotPositiveDefinite`] if $S$ has no Cholesky factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Gain;
    /// use estimate::nalgebra::{Matrix1, Matrix2x1, Vector1};
    ///
    /// let gain = Gain::new(Matrix2x1::new(0.5, 0.25), Matrix1::new(2.0))?;
    /// assert!((gain.nis(&Vector1::new(2.0))? - 2.0_f64).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(kalman_gain: OMatrix<T, N, M>, innovation_covariance: OMatrix<T, M, M>) -> Result<Self, FilterError> {
        let measurement_dim = innovation_covariance.nrows();
        check_shape(&innovation_covariance, measurement_dim, measurement_dim)?;
        check_shape(&kalman_gain, kalman_gain.nrows(), measurement_dim)?;
        let kalman_gain = all_finite(kalman_gain)?;
        let innovation_covariance = symmetrize(&all_finite(innovation_covariance)?);
        let cholesky = Cholesky::new(innovation_covariance.clone()).ok_or(FilterError::NotPositiveDefinite)?;
        Ok(Self {
            matrix: kalman_gain,
            innovation_covariance,
            cholesky,
        })
    }

    /// Builds a gain from the state–measurement cross-covariance, for filters without $H$.
    ///
    /// ```math
    /// K = P_{xz} S^{-1}
    /// ```
    ///
    /// The unscented Kalman filter estimates $P_{xz}$ and $S$ from sigma points. $K$ is computed by
    /// a Cholesky solve, never by forming $S^{-1}$.
    ///
    /// # Arguments
    ///
    /// * `cross_covariance` - $P_{xz}$, $n \times m$.
    /// * `innovation_covariance` - $S$, $m \times m$, symmetric positive definite.
    ///
    /// # Returns
    ///
    /// The gain, with $S = L L^\top$ factored.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $P_{xz}$ does not have $m$ columns or $S$ is not
    /// square, [`FilterError::NonFinite`] for a NaN or infinite entry, and
    /// [`FilterError::NotPositiveDefinite`] if $S$ has no Cholesky factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Gain;
    /// use estimate::nalgebra::{Matrix1, Matrix2x1};
    ///
    /// let gain = Gain::from_cross_covariance(&Matrix2x1::new(1.0, 0.5), Matrix1::new(2.0))?;
    /// assert!((gain.kalman_gain() - Matrix2x1::new(0.5, 0.25)).norm() < 1e-15);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn from_cross_covariance(
        cross_covariance: &OMatrix<T, N, M>,
        innovation_covariance: OMatrix<T, M, M>,
    ) -> Result<Self, FilterError>
    where
        DefaultAllocator: Allocator<M, N>,
    {
        let measurement_dim = innovation_covariance.nrows();
        check_shape(&innovation_covariance, measurement_dim, measurement_dim)?;
        check_shape(cross_covariance, cross_covariance.nrows(), measurement_dim)?;
        let innovation_covariance = symmetrize(&all_finite(innovation_covariance)?);
        let cholesky = Cholesky::new(innovation_covariance.clone()).ok_or(FilterError::NotPositiveDefinite)?;
        // K = P_xz S⁻¹ = (S⁻¹ P_xzᵀ)ᵀ, since S is symmetric.
        let kalman_gain = all_finite(cholesky.solve(&cross_covariance.transpose()).transpose())?;
        Ok(Self {
            matrix: kalman_gain,
            innovation_covariance,
            cholesky,
        })
    }

    /// The Kalman gain $K = P H^\top S^{-1}$.
    ///
    /// # Returns
    ///
    /// $K$, $n \times m$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let gain = Dense::new(Matrix1::new(1.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// assert!((gain.kalman_gain().x - 0.5_f64).abs() < 1e-15);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn kalman_gain(&self) -> &OMatrix<T, N, M> {
        &self.matrix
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
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let gain = Dense::new(Matrix1::new(1.0))?.gain(&Matrix1::new(2.0), &Matrix1::new(1.0))?;
    /// assert_eq!(gain.innovation_covariance(), &Matrix1::new(5.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn innovation_covariance(&self) -> &OMatrix<T, M, M> {
        &self.innovation_covariance
    }

    /// The normalized innovation squared (NIS) of an innovation $y$.
    ///
    /// ```math
    /// \epsilon_\nu = y^\top S^{-1} y
    /// ```
    ///
    /// For a consistent filter it is $\chi^2_m$-distributed, which makes it the usual gating
    /// statistic.
    ///
    /// # Arguments
    ///
    /// * `innovation` - The innovation $y = z \boxminus h(x)$, with $m$ rows.
    ///
    /// # Returns
    ///
    /// $y^\top S^{-1} y \ge 0$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $y$ does not have $m$ rows, and
    /// [`FilterError::NonFinite`] if the result is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let gain = Dense::new(Matrix1::new(3.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// assert_eq!(gain.nis(&Vector1::new(2.0))?, 1.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn nis(&self, innovation: &OVector<T, M>) -> Result<T, FilterError> {
        check_shape(innovation, self.innovation_covariance.nrows(), 1)?;
        let weighted_innovation = self.cholesky.solve(innovation);
        finite(innovation.dot(&weighted_innovation))
    }

    /// The log-likelihood of an innovation $y$ under $\mathcal{N}(0, S)$.
    ///
    /// ```math
    /// \log p(z_k \mid z_{1:k-1})
    ///   = -\tfrac{1}{2} \left( y^\top S^{-1} y + \log\lvert S \rvert + m \log 2\pi \right)
    /// ```
    ///
    /// $\log\lvert S \rvert = 2 \sum_i \log L_{ii}$ comes from the stored Cholesky factor.
    ///
    /// # Arguments
    ///
    /// * `innovation` - The innovation $y = z \boxminus h(x)$, with $m$ rows.
    ///
    /// # Returns
    ///
    /// The measurement log-likelihood $\log p(z_k \mid z_{1:k-1})$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $y$ does not have $m$ rows, and
    /// [`FilterError::NonFinite`] if the result is a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::f64::consts::PI;
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// // S = 1: the standard normal log-density at an innovation of 0.
    /// let gain = Dense::new(Matrix1::new(0.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// let expected = -0.5 * (2.0 * PI).ln();
    /// assert!((gain.log_likelihood(&Vector1::new(0.0))? - expected).abs() < 1e-15);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn log_likelihood(&self, innovation: &OVector<T, M>) -> Result<T, FilterError> {
        let nis = self.nis(innovation)?;
        let log_2pi = T::two_pi().ln();
        // m log 2π, summed rather than multiplied so that m (a usize) needs no cast.
        let m_log_2pi = (0..self.innovation_covariance.nrows()).fold(T::zero(), |sum, _| sum + log_2pi.clone());
        let half: T = nalgebra::convert(0.5);
        finite(-half * (nis + self.cholesky.ln_determinant() + m_log_2pi))
    }
}

/// $P$ stored as a full $n \times n$ matrix, updated in Joseph form.
///
/// ```math
/// P \leftarrow (I - K H)\, P\, (I - K H)^\top + K R K^\top, \qquad
/// P \leftarrow \tfrac{1}{2} (P + P^\top)
/// ```
///
/// The textbook update $P \leftarrow (I - K H) P$ is cheaper but loses symmetry and positive
/// definiteness in finite precision, the usual way a long-running filter fails, and worst in
/// `f32`. The Joseph form is a sum of two symmetric positive semi-definite terms for any $K$, so
/// it stays valid even with a suboptimal gain. Every step also re-symmetrizes $P$, which removes
/// the rounding asymmetry of the matrix products.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::nalgebra::Matrix2;
///
/// let covariance = Dense::new(Matrix2::new(4.0, 1.0, 1.0, 2.0))?;
/// assert_eq!(covariance.dense()[(0, 1)], 1.0);
/// // A NaN is rejected up front.
/// assert_eq!(Dense::new(Matrix2::new(f64::NAN, 0.0, 0.0, 1.0)), Err(FilterError::NonFinite));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dense<T: RealField, N: Dim>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// $P$, symmetric.
    covariance: OMatrix<T, N, N>,
}

impl<T: RealField, N: Dim> Dense<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// Wraps a covariance matrix $P$, symmetrizing it.
    ///
    /// ```math
    /// P \leftarrow \tfrac{1}{2} (P + P^\top)
    /// ```
    ///
    /// Positive semi-definiteness is not checked here: an indefinite $P$ shows up as
    /// [`FilterError::NotPositiveDefinite`] at the first [`gain`](Covariance::gain).
    ///
    /// # Arguments
    ///
    /// * `covariance` - The covariance $P$, $n \times n$.
    ///
    /// # Returns
    ///
    /// The representation of $P$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if $P$ is not square, and [`FilterError::NonFinite`] if
    /// it holds a NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix2;
    ///
    /// let covariance = Dense::new(Matrix2::new(1.0, 0.25, 0.75, 1.0))?;
    /// assert_eq!(covariance.dense(), Matrix2::new(1.0, 0.5, 0.5, 1.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(covariance: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        check_shape(&covariance, covariance.nrows(), covariance.nrows())?;
        Ok(Self {
            covariance: symmetrize(&all_finite(covariance)?),
        })
    }
}

impl<T: RealField, N: Dim> Covariance<T, N> for Dense<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// $P \leftarrow \tfrac{1}{2} (F P F^\top + Q + (F P F^\top + Q)^\top)$.
    fn propagate(
        &mut self,
        transition_jacobian: &OMatrix<T, N, N>,
        process_noise: &OMatrix<T, N, N>,
    ) -> Result<(), FilterError> {
        let state_dim = self.covariance.nrows();
        check_shape(transition_jacobian, state_dim, state_dim)?;
        check_shape(process_noise, state_dim, state_dim)?;
        let updated =
            all_finite(transition_jacobian * &self.covariance * transition_jacobian.transpose() + process_noise)?;
        self.covariance = symmetrize(&updated);
        Ok(())
    }

    /// $S = H P H^\top + R$, $K = (S^{-1} H P)^\top$ by Cholesky solve.
    fn gain<M: Dim>(
        &self,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<Gain<T, N, M>, FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        let state_dim = self.covariance.nrows();
        let measurement_dim = observation_jacobian.nrows();
        check_shape(observation_jacobian, measurement_dim, state_dim)?;
        check_shape(measurement_noise, measurement_dim, measurement_dim)?;
        let projected = all_finite(observation_jacobian * &self.covariance)?;
        let innovation_covariance = symmetrize(&all_finite(
            &projected * observation_jacobian.transpose() + measurement_noise,
        )?);
        let cholesky = Cholesky::new(innovation_covariance.clone()).ok_or(FilterError::NotPositiveDefinite)?;
        // K = P Hᵀ S⁻¹ = (S⁻¹ H P)ᵀ, since P and S are symmetric.
        let kalman_gain = all_finite(cholesky.solve(&projected).transpose())?;
        Ok(Gain {
            matrix: kalman_gain,
            innovation_covariance,
            cholesky,
        })
    }

    /// $P \leftarrow (I - K H) P (I - K H)^\top + K R K^\top$, then symmetrized.
    fn update<M: Dim>(
        &mut self,
        gain: &Gain<T, N, M>,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        let state_dim = self.covariance.nrows();
        let measurement_dim = observation_jacobian.nrows();
        check_shape(observation_jacobian, measurement_dim, state_dim)?;
        check_shape(measurement_noise, measurement_dim, measurement_dim)?;
        check_shape(&gain.matrix, state_dim, measurement_dim)?;
        let (rows, cols) = self.covariance.shape_generic();
        let joseph_factor = OMatrix::<T, N, N>::identity_generic(rows, cols) - &gain.matrix * observation_jacobian;
        let updated = all_finite(
            &joseph_factor * &self.covariance * joseph_factor.transpose()
                + &gain.matrix * measurement_noise * gain.matrix.transpose(),
        )?;
        self.covariance = symmetrize(&updated);
        Ok(())
    }

    fn dense(&self) -> OMatrix<T, N, N> {
        self.covariance.clone()
    }

    fn from_dense(covariance: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        Self::new(covariance)
    }

    fn square_root(&self) -> Result<OMatrix<T, N, N>, FilterError> {
        Cholesky::new(self.covariance.clone())
            .map(Cholesky::unpack)
            .ok_or(FilterError::NotPositiveDefinite)
    }

    /// P ← P − K S Kᵀ.
    fn update_from_gain<M: Dim>(&mut self, gain: &Gain<T, N, M>) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        let state_dim = self.covariance.nrows();
        check_shape(&gain.matrix, state_dim, gain.innovation_covariance.nrows())?;
        let updated =
            all_finite(&self.covariance - &gain.matrix * &gain.innovation_covariance * gain.matrix.transpose())?;
        self.covariance = symmetrize(&updated);
        Ok(())
    }
}

/// Checks that a matrix is `rows` $\times$ `cols`.
///
/// Only a `Dyn` dimension can mismatch; for `Const` dimensions this always passes.
fn check_shape<T: nalgebra::Scalar, R: Dim, C: Dim, S: Storage<T, R, C>>(
    matrix: &Matrix<T, R, C, S>,
    rows: usize,
    cols: usize,
) -> Result<(), FilterError> {
    let (measurement_noise, c) = matrix.shape();
    if measurement_noise != rows {
        Err(FilterError::DimensionMismatch {
            expected: rows,
            found: measurement_noise,
        })
    } else if c != cols {
        Err(FilterError::DimensionMismatch {
            expected: cols,
            found: c,
        })
    } else {
        Ok(())
    }
}

/// Passes a matrix through if every entry is finite.
fn all_finite<T: RealField, R: Dim, C: Dim>(matrix: OMatrix<T, R, C>) -> Result<OMatrix<T, R, C>, FilterError>
where
    DefaultAllocator: Allocator<R, C>,
{
    if matrix.iter().all(T::is_finite) {
        Ok(matrix)
    } else {
        Err(FilterError::NonFinite)
    }
}

/// Passes a scalar through if it is finite.
fn finite<T: RealField>(value: T) -> Result<T, FilterError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(FilterError::NonFinite)
    }
}

/// $\tfrac{1}{2} (P + P^\top)$.
fn symmetrize<T: RealField, N: Dim>(covariance: &OMatrix<T, N, N>) -> OMatrix<T, N, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    // Halve before adding, so the average of finite entries cannot overflow.
    let half: T = nalgebra::convert(0.5);
    covariance * half.clone() + covariance.transpose() * half
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, Matrix2x3, Matrix3, Matrix3x2, SMatrix, SVector, SymmetricEigen, Vector2};
    use proptest::prelude::*;

    use super::{Covariance, Dense, FilterError, Gain};

    /// A random symmetric positive definite $N \times N$ matrix $A A^\top + \lambda I$.
    fn spd<const N: usize>(min_eigenvalue: f64) -> impl Strategy<Value = SMatrix<f64, N, N>> {
        prop::array::uniform::<_, N>(prop::array::uniform::<_, N>(-2.0..2.0_f64)).prop_map(move |rows| {
            let factor = SMatrix::<f64, N, N>::from_fn(|i, j| rows[i][j]);
            factor * factor.transpose() + SMatrix::identity() * min_eigenvalue
        })
    }

    fn matrix<const R: usize, const C: usize>() -> impl Strategy<Value = SMatrix<f64, R, C>> {
        prop::array::uniform::<_, R>(prop::array::uniform::<_, C>(-2.0..2.0_f64))
            .prop_map(|rows| SMatrix::<f64, R, C>::from_fn(|i, j| rows[i][j]))
    }

    fn min_eigenvalue<const N: usize>(covariance: &SMatrix<f64, N, N>) -> f64 {
        SymmetricEigen::new(nalgebra::DMatrix::from_column_slice(N, N, covariance.as_slice()))
            .eigenvalues
            .min()
    }

    proptest! {
        /// $P$ is exactly symmetric after every step of a long random sequence, and stays positive
        /// semi-definite.
        #[test]
        fn symmetric_after_many_updates(
            p0 in spd::<3>(0.1),
            steps in prop::collection::vec((matrix::<3, 3>(), spd::<3>(0.01), matrix::<2, 3>(), spd::<2>(0.01)), 1..100),
        ) {
            let mut representation = Dense::new(p0)?;
            for (transition_jacobian, process_noise, observation_jacobian, measurement_noise) in steps {
                // Keep F a contraction-ish map so P stays bounded over 100 steps.
                representation.propagate(&(transition_jacobian * 0.5), &process_noise)?;
                let gain = representation.gain(&observation_jacobian, &measurement_noise)?;
                representation.update(&gain, &observation_jacobian, &measurement_noise)?;
                let covariance = representation.dense();
                prop_assert_eq!(covariance, covariance.transpose());
                prop_assert!(min_eigenvalue(&covariance) > -1e-9 * covariance.norm());
            }
        }

        /// The gain matches the textbook $K = P H^\top S^{-1}$ with an explicit inverse.
        #[test]
        fn gain_matches_explicit_inverse(covariance in spd::<3>(0.1), observation_jacobian in matrix::<2, 3>(), measurement_noise in spd::<2>(0.1)) {
            let gain = Dense::new(covariance)?.gain(&observation_jacobian, &measurement_noise)?;
            let innovation_covariance = observation_jacobian * covariance * observation_jacobian.transpose() + measurement_noise;
            let expected_gain = covariance * observation_jacobian.transpose() * innovation_covariance.try_inverse().unwrap();
            prop_assert!((gain.kalman_gain() - expected_gain).norm() < 1e-9 * (1.0 + expected_gain.norm()));
        }

        /// With the optimal gain, Joseph equals the short form $(I - K H) P$.
        #[test]
        fn joseph_matches_short_form_at_optimal_gain(covariance in spd::<3>(0.1), observation_jacobian in matrix::<2, 3>(), measurement_noise in spd::<2>(0.1)) {
            let mut representation = Dense::new(covariance)?;
            let gain = representation.gain(&observation_jacobian, &measurement_noise)?;
            let short = (Matrix3::identity() - gain.kalman_gain() * observation_jacobian) * covariance;
            representation.update(&gain, &observation_jacobian, &measurement_noise)?;
            prop_assert!((representation.dense() - short).norm() < 1e-9 * (1.0 + covariance.norm()));
        }

        /// The log-likelihood matches the Gaussian density written out.
        #[test]
        fn log_likelihood_matches_density(covariance in spd::<3>(0.1), observation_jacobian in matrix::<2, 3>(), measurement_noise in spd::<2>(0.1), innovation in matrix::<2, 1>()) {
            let gain = Dense::new(covariance)?.gain(&observation_jacobian, &measurement_noise)?;
            let innovation_covariance = gain.innovation_covariance();
            let expected = -0.5 * ((innovation.transpose() * innovation_covariance.try_inverse().unwrap() * innovation).x
                + innovation_covariance.determinant().ln()
                + 2.0 * (2.0 * core::f64::consts::PI).ln());
            prop_assert!((gain.log_likelihood(&innovation)? - expected).abs() < 1e-9);
        }
    }

    /// A deliberately bad gain ($3K$): Joseph stays positive semi-definite where the short form
    /// $(I - K H) P$ does not.
    #[test]
    fn joseph_survives_suboptimal_gain() {
        let covariance = Matrix2::new(4.0, 1.0, 1.0, 2.0);
        let (observation_jacobian, measurement_noise) = (nalgebra::Matrix1x2::new(1.0, 0.0), Matrix1::new(0.1));
        let mut representation = Dense::new(covariance).unwrap();
        let optimal = representation.gain(&observation_jacobian, &measurement_noise).unwrap();
        let bad = Gain {
            matrix: optimal.matrix * 3.0,
            ..optimal
        };
        let short = (Matrix2::identity() - bad.matrix * observation_jacobian) * covariance;
        assert!(min_eigenvalue(&short) < 0.0 || short != short.transpose());
        representation
            .update(&bad, &observation_jacobian, &measurement_noise)
            .unwrap();
        let joseph = representation.dense();
        assert_eq!(joseph, joseph.transpose());
        assert!(min_eigenvalue(&joseph) >= 0.0);
    }

    /// $S$ not positive definite: an error, and $P$ is unchanged.
    #[test]
    fn indefinite_s_is_an_error() {
        let covariance = Matrix2::new(1.0, 0.0, 0.0, 1.0);
        let representation = Dense::new(covariance).unwrap();
        let observation_jacobian = nalgebra::Matrix1x2::new(1.0, 0.0);
        assert_eq!(
            representation
                .gain(&observation_jacobian, &Matrix1::new(-5.0))
                .unwrap_err(),
            FilterError::NotPositiveDefinite
        );
        assert_eq!(representation.dense(), covariance);
    }

    /// NaN in any input: [`FilterError::NonFinite`], and $P$ is unchanged.
    #[test]
    fn non_finite_inputs_are_errors() {
        let covariance = Matrix2::new(2.0, 0.5, 0.5, 1.0);
        let mut representation = Dense::new(covariance).unwrap();
        let nan = Matrix2::new(1.0, f64::NAN, 0.0, 1.0);
        let observation_jacobian = nalgebra::Matrix1x2::new(1.0, 0.0);
        let measurement_noise = Matrix1::new(1.0);
        assert_eq!(
            representation.propagate(&nan, &Matrix2::identity()),
            Err(FilterError::NonFinite)
        );
        assert_eq!(
            representation.propagate(&Matrix2::identity(), &nan),
            Err(FilterError::NonFinite)
        );
        assert_eq!(representation.dense(), covariance);
        assert_eq!(
            representation
                .gain(&nalgebra::Matrix1x2::new(f64::NAN, 0.0), &measurement_noise)
                .unwrap_err(),
            FilterError::NonFinite
        );
        assert_eq!(
            representation
                .gain(&observation_jacobian, &Matrix1::new(f64::INFINITY))
                .unwrap_err(),
            FilterError::NonFinite
        );
        let gain = representation.gain(&observation_jacobian, &measurement_noise).unwrap();
        assert_eq!(
            representation.update(&gain, &observation_jacobian, &Matrix1::new(f64::NAN)),
            Err(FilterError::NonFinite)
        );
        assert_eq!(representation.dense(), covariance);
        assert_eq!(gain.nis(&SVector::<f64, 1>::new(f64::NAN)), Err(FilterError::NonFinite));
    }

    /// A non-trivial measurement of a 3-state with $m = 2$ compiles with `Const` dims and gives
    /// the right shapes.
    #[test]
    fn const_shapes() {
        let mut representation = Dense::new(Matrix3::identity()).unwrap();
        let observation_jacobian = Matrix2x3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let gain = representation
            .gain(&observation_jacobian, &Matrix2::identity())
            .unwrap();
        let _: &Matrix3x2<f64> = gain.kalman_gain();
        representation
            .update(&gain, &observation_jacobian, &Matrix2::identity())
            .unwrap();
        assert!(
            (representation.dense() - Matrix3::from_diagonal(&nalgebra::Vector3::new(0.5, 0.5, 1.0))).norm() < 1e-15
        );
        assert!((gain.nis(&Vector2::new(2.0, 0.0)).unwrap() - 2.0).abs() < 1e-15);
    }

    #[cfg(feature = "alloc")]
    mod dynamic {
        use nalgebra::{DMatrix, DVector};

        use super::super::{Covariance, Dense, FilterError};

        #[test]
        fn dyn_update_matches_const() {
            let mut representation = Dense::new(DMatrix::identity(3, 3)).unwrap();
            let observation_jacobian = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
            let measurement_noise = DMatrix::identity(2, 2);
            let gain = representation.gain(&observation_jacobian, &measurement_noise).unwrap();
            representation
                .update(&gain, &observation_jacobian, &measurement_noise)
                .unwrap();
            let expected = DMatrix::from_diagonal(&DVector::from_vec(vec![0.5, 0.5, 1.0]));
            assert!((representation.dense() - expected).norm() < 1e-15);
        }

        /// Wrong `Dyn` shapes are errors, not panics, and leave $P$ unchanged.
        #[test]
        fn dyn_shape_mismatch_is_an_error() {
            let covariance = DMatrix::<f64>::identity(3, 3);
            let mut representation = Dense::new(covariance.clone()).unwrap();
            assert_eq!(
                Dense::new(DMatrix::<f64>::zeros(2, 3)).unwrap_err(),
                FilterError::DimensionMismatch { expected: 2, found: 3 }
            );
            assert_eq!(
                representation.propagate(&DMatrix::identity(2, 2), &DMatrix::identity(3, 3)),
                Err(FilterError::DimensionMismatch { expected: 3, found: 2 })
            );
            let observation_jacobian = DMatrix::<f64>::zeros(1, 2);
            assert_eq!(
                representation
                    .gain(&observation_jacobian, &DMatrix::identity(1, 1))
                    .unwrap_err(),
                FilterError::DimensionMismatch { expected: 3, found: 2 }
            );
            let observation_jacobian = DMatrix::<f64>::from_row_slice(1, 3, &[1.0, 0.0, 0.0]);
            assert_eq!(
                representation
                    .gain(&observation_jacobian, &DMatrix::identity(2, 2))
                    .unwrap_err(),
                FilterError::DimensionMismatch { expected: 1, found: 2 }
            );
            let gain = representation
                .gain(&observation_jacobian, &DMatrix::identity(1, 1))
                .unwrap();
            assert_eq!(
                gain.nis(&DVector::zeros(2)),
                Err(FilterError::DimensionMismatch { expected: 1, found: 2 })
            );
            assert_eq!(representation.dense(), covariance);
        }
    }

    /// Symmetrizing halves before adding, so a finite covariance near the largest float stays finite.
    #[test]
    fn huge_finite_covariance_stays_finite() {
        let representation = Dense::new(Matrix1::new(1e308_f64)).unwrap();
        assert_eq!(representation.dense(), Matrix1::new(1e308));
    }

    #[test]
    fn gain_new_checks_its_parts() {
        let gain = Gain::new(Matrix2::new(0.5, 0.0, 0.0, 0.5), Matrix2::new(2.0, 1.0, 1.0, 2.0)).unwrap();
        assert_eq!(gain.innovation_covariance(), &Matrix2::new(2.0, 1.0, 1.0, 2.0));
        assert_eq!(
            Gain::new(Matrix2::identity(), Matrix2::new(1.0, 2.0, 2.0, 1.0)).map(|_| ()),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(
            Gain::new(Matrix2::identity(), Matrix2::new(f64::NAN, 0.0, 0.0, 1.0)).map(|_| ()),
            Err(FilterError::NonFinite)
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn gain_new_rejects_mismatched_dynamic_shapes() {
        use nalgebra::DMatrix;
        assert_eq!(
            Gain::new(DMatrix::<f64>::identity(2, 3), DMatrix::identity(2, 2)).map(|_| ()),
            Err(FilterError::DimensionMismatch { expected: 2, found: 3 })
        );
    }
}
