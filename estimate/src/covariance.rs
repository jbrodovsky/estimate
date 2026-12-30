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
//! - [`Considered`] — states that count in the gain and aren't estimated (Schmidt-Kalman), around any other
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
use nalgebra::{Cholesky, DefaultAllocator, DimName, OMatrix, OVector, RealField};

use crate::FilterError;
use crate::model::{check_eliminated, correlation_matrix, correlation_tolerance, eliminate_largest_pivot};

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
/// `T` is the scalar and `N` the state's tangent dimension ($n$). Both it and
/// the measurement dimension $m$ are part of the types, so matrices of the wrong shape do not compile.
///
/// # Contract
///
/// - Every method that returns `Err` leaves `self` unchanged (the [`FilterError`] invariant).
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
pub trait Covariance<T: RealField, N: DimName>: Clone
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
    fn gain<M: DimName>(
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
    fn update<M: DimName>(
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
    /// [`FilterError::NonFinite`] for a NaN or infinite entry. A factored representation may also
    /// return [`FilterError::NotPositiveDefinite`].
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
    fn update_from_gain<M: DimName>(&mut self, gain: &Gain<T, N, M>) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>;

    /// The gain that corrects the state, for a gain computed as optimal.
    ///
    /// It is $K$ itself, unless the representation leaves some states out of the estimate, as [`Considered`]
    /// does. A filter moves its state by this gain times the innovation, and passes the optimal gain to
    /// [`update`](Covariance::update) or [`update_from_gain`](Covariance::update_from_gain).
    ///
    /// # Arguments
    ///
    /// * `gain` - The optimal gain for this measurement.
    ///
    /// # Returns
    ///
    /// The gain to apply, $n \times m$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let covariance = Dense::new(Matrix1::new(1.0))?;
    /// let gain = covariance.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// assert_eq!(covariance.applied_gain(&gain), *gain.kalman_gain());
    /// # Ok::<(), FilterError>(())
    /// ```
    fn applied_gain<M: DimName>(&self, gain: &Gain<T, N, M>) -> OMatrix<T, N, M>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        gain.matrix.clone()
    }

    /// Another covariance in this representation, with the settings of this one.
    ///
    /// Filters that replace $P$ as a whole use it. The default is [`from_dense`](Covariance::from_dense), which
    /// is right for a representation that has no settings.
    ///
    /// # Arguments
    ///
    /// * `covariance` - The new $P$, $n \times n$, symmetric.
    ///
    /// # Returns
    ///
    /// The representation of the new $P$.
    ///
    /// # Errors
    ///
    /// As [`from_dense`](Covariance::from_dense).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let covariance = Dense::new(Matrix1::new(1.0))?.with_dense(Matrix1::new(2.0))?;
    /// assert_eq!(covariance.dense().x, 2.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn with_dense(&self, covariance: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        Self::from_dense(covariance)
    }

    /// Adds to $P$ because the filter has been too sure: $P \leftarrow P + \Delta$.
    ///
    /// [`InflateObserved`](crate::filter::InflateObserved) uses it. A representation leaves out the states whose
    /// variance no measurement could take down again.
    ///
    /// # Arguments
    ///
    /// * `increase` - The increase $\Delta$, $n \times n$, positive semi-definite.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the representation holds the larger $P$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the result has a NaN or infinite entry. On `Err` the covariance is
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::nalgebra::Matrix1;
    ///
    /// let mut covariance = Dense::new(Matrix1::new(1.0))?;
    /// covariance.inflate(&Matrix1::new(0.5))?;
    /// assert_eq!(covariance.dense().x, 1.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn inflate(&mut self, increase: &OMatrix<T, N, N>) -> Result<(), FilterError> {
        self.propagate(&OMatrix::<T, N, N>::identity(), increase)
    }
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
pub struct Gain<T: RealField, N: DimName, M: DimName>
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

impl<T: RealField, N: DimName, M: DimName> Gain<T, N, M>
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
    /// [`FilterError::NonFinite`] for a NaN or infinite entry, and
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
    /// For a linear Gaussian filter with the right model it is $\chi^2_m$-distributed, and for others
    /// approximately, which makes it the usual gating statistic.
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
    /// [`FilterError::NonFinite`] if the result is a NaN or $\pm\infty$: $y$ holds one, or
    /// $y^\top S^{-1} y$ is too large for the scalar.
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
        squared_mahalanobis(innovation, &self.cholesky).ok_or(FilterError::NonFinite)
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
    /// [`FilterError::NonFinite`] if the result is a NaN or $\pm\infty$: $y$ holds one, or
    /// $y^\top S^{-1} y$ is too large for the scalar.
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
        let m_log_2pi = (0..M::DIM).fold(T::zero(), |sum, _| sum + log_2pi.clone());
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
pub struct Dense<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// $P$, symmetric.
    covariance: OMatrix<T, N, N>,
}

impl<T: RealField, N: DimName> Dense<T, N>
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
    /// [`FilterError::NonFinite`] if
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
        Ok(Self {
            covariance: symmetrize(&all_finite(covariance)?),
        })
    }
}

impl<T: RealField, N: DimName> Covariance<T, N> for Dense<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// $P \leftarrow \tfrac{1}{2} (F P F^\top + Q + (F P F^\top + Q)^\top)$.
    fn propagate(
        &mut self,
        transition_jacobian: &OMatrix<T, N, N>,
        process_noise: &OMatrix<T, N, N>,
    ) -> Result<(), FilterError> {
        let mut scratch = OMatrix::<T, N, N>::zeros();
        let mut updated = OMatrix::<T, N, N>::zeros();
        conjugate_into(&mut updated, &mut scratch, transition_jacobian, &self.covariance);
        updated += process_noise;
        self.replace_with(&mut updated)
    }

    /// $S = H P H^\top + R$, $K = (S^{-1} H P)^\top$ by Cholesky solve.
    fn gain<M: DimName>(
        &self,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<Gain<T, N, M>, FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        // H P = (P Hᵀ)ᵀ, since P is symmetric.
        let projected = all_finite(multiply_by_transpose(&self.covariance, observation_jacobian))?.transpose();
        let innovation_covariance = symmetrize(&all_finite(
            multiply_by_transpose(&projected, observation_jacobian) + measurement_noise,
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
    ///
    /// $I - K H$ is the identity but for the columns of the states that $H$ observes, so most of the products are skipped.
    /// Multiplied out to $P - K H P - P H^\top K^\top + K S K^\top$ it would be cheaper with a full $H$, but then a
    /// rounding error as large as that of the prior $P$ stays. A precise measurement of an uncertain state would give a
    /// negative variance in `f32`.
    fn update<M: DimName>(
        &mut self,
        gain: &Gain<T, N, M>,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        // Three matrices of the size of P are all that this needs: each is used again once it is free.
        let kalman_gain = &gain.matrix;
        let mut joseph_factor = OMatrix::<T, N, N>::zeros();
        multiply_by_transpose_into(&mut joseph_factor, kalman_gain, &observation_jacobian.transpose());
        subtract_from_identity(&mut joseph_factor);
        let mut scratch = OMatrix::<T, N, N>::zeros();
        let mut updated = OMatrix::<T, N, N>::zeros();
        conjugate_into(&mut updated, &mut scratch, &joseph_factor, &self.covariance);
        let measured = &mut scratch;
        multiply_by_transpose_into(measured, &(kalman_gain * measurement_noise), kalman_gain);
        updated += &*measured;
        self.replace_with(&mut updated)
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
    fn update_from_gain<M: DimName>(&mut self, gain: &Gain<T, N, M>) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        let mut updated = &gain.matrix * &gain.innovation_covariance * gain.matrix.transpose();
        // Over the slices: nalgebra's own iterators cost several times as much.
        for (subtracted, prior) in updated.as_mut_slice().iter_mut().zip(self.covariance.as_slice()) {
            *subtracted = prior.clone() - subtracted.clone();
        }
        self.replace_with(&mut updated)
    }

    /// $P \leftarrow P + \Delta$, then symmetrized.
    fn inflate(&mut self, increase: &OMatrix<T, N, N>) -> Result<(), FilterError> {
        // The sum starts at zero, as a prediction with F = I starts it: the same bits come out, a zero's sign included.
        let mut updated = increase.clone();
        for (sum, prior) in updated.as_mut_slice().iter_mut().zip(self.covariance.as_slice()) {
            *sum = (T::zero() + prior.clone()) + sum.clone();
        }
        self.replace_with(&mut updated)
    }
}

impl<T: RealField, N: DimName> Dense<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// Takes a new covariance, symmetrized, if all of it is finite. Otherwise $P$ stays as it is.
    fn replace_with(&mut self, updated: &mut OMatrix<T, N, N>) -> Result<(), FilterError> {
        if !updated.as_slice().iter().all(T::is_finite) {
            return Err(FilterError::NonFinite);
        }
        symmetrize_mut(updated);
        self.covariance.as_mut_slice().clone_from_slice(updated.as_slice());
        Ok(())
    }
}

/// A covariance some of whose states are considered and not estimated: the Schmidt-Kalman filter.
///
/// Some errors are known to be there and can't be found from the measurements, such as a lever arm that was
/// measured with a ruler. Estimating them makes a filter slow and can make it wrong. Leaving them out makes it too
/// sure of itself. A considered state is the third way: its uncertainty enters the gain of the others, and an update
/// leaves its estimate and its own covariance as they are.
///
/// With $o$ for the estimated states and $c$ for the considered ones, the gain that is applied is the optimal one
/// without the rows of $c$:
///
/// ```math
/// \begin{aligned}
/// \begin{bmatrix} K_o \\ K_c \end{bmatrix} &= P H^\top S^{-1}, \qquad
///   x \leftarrow x \boxplus \begin{bmatrix} K_o \\ 0 \end{bmatrix} y \\
/// P_{oo} &\leftarrow P_{oo} - K_o S K_o^\top, \qquad
///   P_{oc} \leftarrow P_{oc} - K_o S K_c^\top, \qquad
///   P_{cc} \leftarrow P_{cc}
/// \end{aligned}
/// ```
///
/// (Schmidt, 1966). It wraps any other representation `C`, so the [`KalmanFilter`](crate::gaussian::KalmanFilter) and
/// the [`UnscentedKalmanFilter`](crate::gaussian::UnscentedKalmanFilter) take it as they are. Which states are
/// considered is a setting, so it can differ between two runs of one program. With none, the results are those of `C`, bit for bit.
///
/// # What still moves a considered state
///
/// A prediction does, as its process model says, so a Gauss-Markov state still returns to zero. So do
/// [`Gaussian::intersect`](crate::gaussian::Gaussian::intersect) and
/// [`Gaussian::smooth`](crate::gaussian::Gaussian::smooth), which don't correct with a measurement. With the filter's
/// covariance reset switched on, the covariance of a considered rotation can change in its last digits.
///
/// # Examples
///
/// A position is measured by a sensor whose bias is known to 0.5 m and can't be told from the position. However many
/// measurements there are, the position is not known better than the bias:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Considered, Covariance, Dense};
/// use estimate::filter::{Filter, Update};
/// use estimate::gaussian::KalmanFilter;
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector1, Vector2};
///
/// // The state is the position and the bias of the sensor.
/// let prior = Dense::new(Matrix2::new(100.0, 0.0, 0.0, 0.25))?;
/// let covariance = Considered::new(prior).considering(&Vector2::new(false, true));
/// let mut filter = KalmanFilter::new(Vector2::zeros(), covariance)?;
///
/// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(1.0))?;
/// for _ in 0..1000 {
///     filter.update(&sensor, &Vector1::new(3.0))?;
/// }
/// assert_eq!(filter.belief().mean().y, 0.0);
/// let covariance = filter.belief().covariance().dense();
/// assert_eq!(covariance[(1, 1)], 0.25);
/// assert!((covariance[(0, 0)] - 0.25_f64).abs() < 0.01);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Considered<C, N: DimName>
where
    DefaultAllocator: Allocator<N>,
{
    covariance: C,
    considered: OVector<bool, N>,
}

impl<C, N: DimName> Considered<C, N>
where
    DefaultAllocator: Allocator<N>,
{
    /// A covariance whose states are all estimated, until some are marked as considered.
    ///
    /// # Arguments
    ///
    /// * `covariance` - The representation of $P$.
    ///
    /// # Returns
    ///
    /// The covariance.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Considered, Dense};
    /// use estimate::nalgebra::{Matrix2, U2, Vector2};
    ///
    /// let covariance: Considered<_, U2> = Considered::new(Dense::new(Matrix2::<f64>::identity())?);
    /// assert_eq!(*covariance.considered(), Vector2::new(false, false));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(covariance: C) -> Self {
        Self {
            covariance,
            considered: OVector::from_element(false),
        }
    }

    /// Marks states as considered, beside those that are already.
    ///
    /// # Arguments
    ///
    /// * `rows` - `true` for each row of the error vector to mark. For a block of a state, this is
    ///   [`Contains::rows`](crate::blocks::Contains::rows).
    ///
    /// # Returns
    ///
    /// The covariance, with the setting changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Considered, Dense};
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let covariance = Considered::new(Dense::new(Matrix2::<f64>::identity())?).considering(&Vector2::new(true, false));
    /// assert_eq!(*covariance.considered(), Vector2::new(true, false));
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn considering(self, rows: &OVector<bool, N>) -> Self {
        self.mark(rows, true)
    }

    /// Marks states as estimated again, such as a lever arm once the vehicle has begun to turn.
    ///
    /// Their covariance is what it was, and the next update corrects them.
    ///
    /// # Arguments
    ///
    /// * `rows` - `true` for each row of the error vector to mark.
    ///
    /// # Returns
    ///
    /// The covariance, with the setting changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Considered, Dense};
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let covariance = Considered::new(Dense::new(Matrix2::<f64>::identity())?)
    ///     .considering(&Vector2::new(true, true))
    ///     .estimating(&Vector2::new(true, false));
    /// assert_eq!(*covariance.considered(), Vector2::new(false, true));
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn estimating(self, rows: &OVector<bool, N>) -> Self {
        self.mark(rows, false)
    }

    fn mark(mut self, rows: &OVector<bool, N>, considered: bool) -> Self {
        for (state, marked) in self.considered.iter_mut().zip(rows.iter()) {
            if *marked {
                *state = considered;
            }
        }
        self
    }

    /// Which states are considered.
    ///
    /// # Returns
    ///
    /// `true` for each row of the error vector that is.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Considered, Dense};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let covariance = Considered::new(Dense::new(Matrix1::new(1.0))?).considering(&Vector1::new(true));
    /// assert!(covariance.considered().x);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn considered(&self) -> &OVector<bool, N> {
        &self.considered
    }

    /// The gain without the rows of the considered states.
    fn without_considered<T: RealField, M: DimName>(&self, gain: &OMatrix<T, N, M>) -> OMatrix<T, N, M>
    where
        DefaultAllocator: Allocator<N, M>,
    {
        let mut applied = gain.clone();
        for mut column in applied.column_iter_mut() {
            for (entry, considered) in column.iter_mut().zip(self.considered.iter()) {
                if *considered {
                    *entry = T::zero();
                }
            }
        }
        applied
    }

    /// `matrix`, with the entries between two considered states taken from `kept`.
    fn keep_considered<T: RealField>(&self, matrix: &mut OMatrix<T, N, N>, kept: &OMatrix<T, N, N>)
    where
        DefaultAllocator: Allocator<N, N>,
    {
        let columns = matrix.column_iter_mut().zip(kept.column_iter());
        for ((mut column, kept), _) in columns
            .zip(self.considered.iter())
            .filter(|(_, considered)| **considered)
        {
            for ((entry, kept), considered) in column.iter_mut().zip(kept.iter()).zip(self.considered.iter()) {
                if *considered {
                    *entry = kept.clone();
                }
            }
        }
    }
}

impl<T, N, C> Covariance<T, N> for Considered<C, N>
where
    T: RealField,
    N: DimName,
    C: Covariance<T, N>,
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    fn propagate(
        &mut self,
        transition_jacobian: &OMatrix<T, N, N>,
        process_noise: &OMatrix<T, N, N>,
    ) -> Result<(), FilterError> {
        self.covariance.propagate(transition_jacobian, process_noise)
    }

    /// The optimal gain, whose $S$ has the uncertainty of the considered states in it.
    fn gain<M: DimName>(
        &self,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<Gain<T, N, M>, FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        self.covariance.gain(observation_jacobian, measurement_noise)
    }

    /// $(I - K H) P (I - K H)^\top + K R K^\top$, which holds for any gain, at the gain that is applied. The rows of
    /// $I - K H$ for the considered states are those of $I$, so $P_{cc}$ stays as it is.
    fn update<M: DimName>(
        &mut self,
        gain: &Gain<T, N, M>,
        observation_jacobian: &OMatrix<T, M, N>,
        measurement_noise: &OMatrix<T, M, M>,
    ) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        let applied = Gain {
            matrix: self.without_considered(&gain.matrix),
            innovation_covariance: gain.innovation_covariance.clone(),
            cholesky: gain.cholesky.clone(),
        };
        self.covariance
            .update(&applied, observation_jacobian, measurement_noise)
    }

    fn dense(&self) -> OMatrix<T, N, N> {
        self.covariance.dense()
    }

    /// Every state is estimated in the result. [`with_dense`](Covariance::with_dense) keeps the setting.
    fn from_dense(covariance: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        Ok(Self::new(C::from_dense(covariance)?))
    }

    fn square_root(&self) -> Result<OMatrix<T, N, N>, FilterError> {
        self.covariance.square_root()
    }

    /// $P - K S K^\top$ with the optimal gain, whose entries for $oo$ and $oc$ are right. $P_{cc}$ is put back.
    fn update_from_gain<M: DimName>(&mut self, gain: &Gain<T, N, M>) -> Result<(), FilterError>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        let mut covariance = self.covariance.clone();
        covariance.update_from_gain(gain)?;
        if self.considered.iter().any(|considered| *considered) {
            let mut updated = covariance.dense();
            self.keep_considered(&mut updated, &self.covariance.dense());
            covariance = covariance.with_dense(updated)?;
        }
        self.covariance = covariance;
        Ok(())
    }

    fn applied_gain<M: DimName>(&self, gain: &Gain<T, N, M>) -> OMatrix<T, N, M>
    where
        DefaultAllocator: Allocator<M, N> + Allocator<N, M> + Allocator<M, M>,
    {
        self.without_considered(&self.covariance.applied_gain(gain))
    }

    fn with_dense(&self, covariance: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        Ok(Self {
            covariance: self.covariance.with_dense(covariance)?,
            considered: self.considered.clone(),
        })
    }

    /// Only the estimated states get less sure: no measurement takes the variance of a considered one down again.
    fn inflate(&mut self, increase: &OMatrix<T, N, N>) -> Result<(), FilterError> {
        // Δ without the rows of the considered states, and then without their columns.
        let rows = self.without_considered(increase).transpose();
        self.covariance.inflate(&self.without_considered(&rows))
    }
}

/// The directions a measurement observes, from the covariance $M$ of its prediction.
///
/// $M$ may be singular, so its inverse is replaced by a whitening $W$, one row per observed direction
/// and zero otherwise:
///
/// ```math
/// (W A)^\top (W A) = A^\top M^{+} A \quad \text{for } A \text{ in the range of } M
/// ```
///
/// Directions are taken from the correlation matrix, the one with the most variance left first, so
/// that which of them count as observed does not depend on the measurement's units.
pub(crate) struct ObservedDirections<T: RealField, M: DimName>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    /// $D = \operatorname{diag}\left(\sqrt{M_{ii}}\right)$, with one for a component without variance.
    deviations: OVector<T, M>,
    /// $D W^\top$: the whitening of the correlation matrix, transposed.
    whitening_transpose: OMatrix<T, M, M>,
}

impl<T: RealField, M: DimName> ObservedDirections<T, M>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    /// Whitens $M$.
    ///
    /// A direction is unobserved if the others explain all but a rounding error of its variance.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] for a NaN or infinite entry, and
    /// [`FilterError::NotPositiveDefinite`] if $M$ is indefinite, which the unscented transform can
    /// produce when its centre weight is negative.
    pub(crate) fn new(predicted_covariance: &OMatrix<T, M, M>) -> Result<Self, FilterError> {
        let deviations = predicted_covariance.diagonal().map(|variance| {
            if variance > T::zero() {
                variance.sqrt()
            } else {
                T::one()
            }
        });
        let mut residual = correlation_matrix(&symmetrize(predicted_covariance))?;
        let mut factor = OMatrix::<T, M, M>::zeros();
        // Eᵀ, where the rows of E take a measurement to what the directions so far leave unexplained.
        let mut unexplained = OMatrix::<T, M, M>::identity();
        let mut whitening_transpose = OMatrix::<T, M, M>::zeros();
        let null_below = correlation_tolerance::<T, M>();
        for _ in 0..M::DIM {
            let Some(index) = eliminate_largest_pivot(&mut residual, &mut factor, &null_below) else {
                break;
            };
            let (Some(loading), Some(source), Some(mut direction)) = (
                factor.column_iter().nth(index),
                unexplained.column_iter().nth(index),
                whitening_transpose.column_iter_mut().nth(index),
            ) else {
                break;
            };
            // w = Eᵀ eₚ / √Sₚₚ, E ← E − b wᵀ
            direction.copy_from(&source);
            if let Some(root) = loading.get(index) {
                direction.unscale_mut(root.clone());
            }
            unexplained.ger(-T::one(), &direction, &loading, T::one());
        }
        // H P Hᵀ loses digits when the filter knows H x far better than x itself, so a singular M can
        // come out further below zero than its own size explains. ε^¼ allows for three quarters of
        // the digits; an M beyond that is indefinite.
        check_eliminated(&residual, &T::default_epsilon().sqrt().sqrt())?;
        Ok(Self {
            deviations,
            whitening_transpose,
        })
    }

    /// $W A$. What the columns of $A$ hold outside the range of $M$ is dropped.
    pub(crate) fn whiten<K: DimName>(&self, mut columns: OMatrix<T, M, K>) -> Result<OMatrix<T, M, K>, FilterError>
    where
        DefaultAllocator: Allocator<M, K>,
    {
        divide_rows(&mut columns, &self.deviations);
        all_finite(self.whitening_transpose.tr_mul(&columns))
    }
}

/// Divides each row by its entry of `divisors`.
fn divide_rows<T: RealField, M: DimName, K: DimName>(matrix: &mut OMatrix<T, M, K>, divisors: &OVector<T, M>)
where
    DefaultAllocator: Allocator<M> + Allocator<M, K>,
{
    for mut column in matrix.column_iter_mut() {
        column.component_div_assign(divisors);
    }
}

/// An inflation factor must be finite and at least one.
pub(crate) fn check_inflation<T: RealField>(factor: &T) -> Result<(), FilterError> {
    if factor.is_finite() && *factor >= T::one() {
        Ok(())
    } else {
        Err(FilterError::InvalidArgument)
    }
}

/// Grows a covariance in the directions a measurement observes.
///
/// ```math
/// P \leftarrow P + (\alpha - 1)\, G M^{+} G^\top
/// ```
///
/// `cross_covariance` is $G^\top$, $m \times n$, and `predicted_covariance` is $M$, without the
/// measurement noise. Each observed direction adds at most $(\alpha - 1) P_{ii}$ to a variance. On error
/// $P$ is unchanged.
pub(crate) fn inflate_covariance<T, N, M, C>(
    covariance: &mut C,
    cross_covariance: OMatrix<T, M, N>,
    predicted_covariance: &OMatrix<T, M, M>,
    factor: T,
) -> Result<(), FilterError>
where
    T: RealField,
    N: DimName,
    M: DimName,
    C: Covariance<T, N>,
    DefaultAllocator: Allocator<N, N> + Allocator<M> + Allocator<M, M> + Allocator<M, N>,
{
    check_inflation(&factor)?;
    let mut whitened = ObservedDirections::new(predicted_covariance)?.whiten(cross_covariance)?;
    let prior = covariance.dense();
    for mut direction in whitened.row_iter_mut() {
        // |W Gᵀ|ₖᵢ ≤ √Pᵢᵢ: a direction explains at most all of a state's variance. More than that means
        // rounding made its own variance too small, so take the smallest one that is possible.
        let excess = direction
            .iter()
            .enumerate()
            .filter_map(|(index, covariance)| {
                let variance = prior.get((index, index)).filter(|variance| **variance > T::zero())?;
                Some(covariance.clone().abs() / variance.clone().sqrt())
            })
            .fold(T::one(), T::max);
        direction.unscale_mut(excess);
    }
    let increase = whitened.tr_mul(&whitened) * (factor - T::one());
    covariance.inflate(&increase)
}

/// Passes a matrix through if every entry is finite.
pub(crate) fn all_finite<T: RealField, R: DimName, C: DimName>(
    matrix: OMatrix<T, R, C>,
) -> Result<OMatrix<T, R, C>, FilterError>
where
    DefaultAllocator: Allocator<R, C>,
{
    if matrix.as_slice().iter().all(T::is_finite) {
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

/// The squared Mahalanobis distance $e^\top \Sigma^{-1} e$, from the Cholesky factor of $\Sigma$.
///
/// ```math
/// e^\top \Sigma^{-1} e = \lVert L^{-1} e \rVert^2, \qquad \Sigma = L L^\top
/// ```
///
/// A sum of squares: it is never negative, and no step of it overflows unless the distance itself
/// does. Forming $\Sigma^{-1} e$ first can overflow when the distance is finite, and loses digits to
/// cancellation when $\Sigma$ is ill-conditioned.
///
/// `None` if the distance is not finite: $e$ holds a NaN or $\pm\infty$, or it is finite but too far
/// away for the scalar.
pub(crate) fn squared_mahalanobis<T: RealField, M: DimName>(
    error: &OVector<T, M>,
    cholesky: &Cholesky<T, M>,
) -> Option<T>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    // Only the lower triangle is read, which is all that is valid in a "dirty" factor.
    let whitened = cholesky.l_dirty().solve_lower_triangular(error)?;
    // An overflow in one row makes the later ones ±∞ or, through ∞ − ∞ and 0 · ∞, NaN.
    Some(whitened.norm_squared()).filter(T::is_finite)
}

/// $F P F^\top$ for a symmetric $P$.
pub(crate) fn conjugate<T: RealField, N: DimName>(
    jacobian: &OMatrix<T, N, N>,
    covariance: &OMatrix<T, N, N>,
) -> OMatrix<T, N, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    let mut scratch = OMatrix::<T, N, N>::zeros();
    let mut product = OMatrix::<T, N, N>::zeros();
    conjugate_into(&mut product, &mut scratch, jacobian, covariance);
    product
}

/// $F P F^\top$ for a symmetric $P$, written into `product`. `scratch` is overwritten.
///
/// The callers bring the two matrices, so that no more of this size are on the stack than they need.
fn conjugate_into<T: RealField, N: DimName>(
    product: &mut OMatrix<T, N, N>,
    scratch: &mut OMatrix<T, N, N>,
    jacobian: &OMatrix<T, N, N>,
    covariance: &OMatrix<T, N, N>,
) where
    DefaultAllocator: Allocator<N, N>,
{
    // P Fᵀ, and turned over it is F P, since P is symmetric.
    multiply_by_transpose_into(scratch, covariance, jacobian);
    scratch.transpose_mut();
    multiply_by_transpose_into(product, scratch, jacobian);
}

/// $I - A$, in place.
fn subtract_from_identity<T: RealField, N: DimName>(matrix: &mut OMatrix<T, N, N>)
where
    DefaultAllocator: Allocator<N, N>,
{
    // A chunk is a column. Its length may not be zero, which nalgebra's dimensions can be.
    let columns = matrix.as_mut_slice().chunks_exact_mut(N::dim().max(1));
    for (column_index, column) in columns.enumerate() {
        for (row_index, entry) in column.iter_mut().enumerate() {
            let identity = if row_index == column_index { T::one() } else { T::zero() };
            *entry = identity - entry.clone();
        }
    }
}

/// $A B^\top$, where $B$ may have many zeros.
///
/// The zeros are skipped. The Jacobians of a state with many parts are mostly zeros, so this is what makes them cheap.
fn multiply_by_transpose<T: RealField, R: DimName, C: DimName, K: DimName>(
    left: &OMatrix<T, R, K>,
    right: &OMatrix<T, C, K>,
) -> OMatrix<T, R, C>
where
    DefaultAllocator: Allocator<R, K> + Allocator<C, K> + Allocator<R, C>,
{
    let mut product = OMatrix::<T, R, C>::zeros();
    multiply_by_transpose_into(&mut product, left, right);
    product
}

/// [`multiply_by_transpose`] into a matrix that the caller brings. What it held is overwritten.
fn multiply_by_transpose_into<T: RealField, R: DimName, C: DimName, K: DimName>(
    product: &mut OMatrix<T, R, C>,
    left: &OMatrix<T, R, K>,
    right: &OMatrix<T, C, K>,
) where
    DefaultAllocator: Allocator<R, K> + Allocator<C, K> + Allocator<R, C>,
{
    // A chunk is a column. Its length may not be zero, which nalgebra's dimensions can be.
    let rows = R::dim().max(1);
    let columns = C::dim().max(1);
    product.as_mut_slice().fill(T::zero());
    for (left_column, factors) in left
        .as_slice()
        .chunks_exact(rows)
        .zip(right.as_slice().chunks_exact(columns))
    {
        for (sums, factor) in product.as_mut_slice().chunks_exact_mut(rows).zip(factors) {
            if !factor.is_zero() {
                add_scaled(sums, left_column, factor);
            }
        }
    }
}

/// Adds `factor` times each value to its sum.
fn add_scaled<T: RealField>(sums: &mut [T], values: &[T], factor: &T) {
    for (sum, value) in sums.iter_mut().zip(values) {
        *sum += value.clone() * factor.clone();
    }
}

/// $\tfrac{1}{2} (P + P^\top)$.
pub(crate) fn symmetrize<T: RealField, N: DimName>(covariance: &OMatrix<T, N, N>) -> OMatrix<T, N, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    let mut symmetric = covariance.clone();
    symmetrize_mut(&mut symmetric);
    symmetric
}

/// $\tfrac{1}{2} (P + P^\top)$, in place.
pub(crate) fn symmetrize_mut<T: RealField, N: DimName>(covariance: &mut OMatrix<T, N, N>)
where
    DefaultAllocator: Allocator<N, N>,
{
    // Halve before adding, so the average of finite entries cannot overflow.
    let half: T = nalgebra::convert(0.5);
    let size = N::dim();
    for column in 0..size {
        for row in column..size {
            let (Some(entry), Some(mirrored)) = (covariance.get((row, column)), covariance.get((column, row))) else {
                continue;
            };
            let (below, above) = (
                entry.clone() * half.clone() + mirrored.clone() * half.clone(),
                mirrored.clone() * half.clone() + entry.clone() * half.clone(),
            );
            if let Some(entry) = covariance.get_mut((row, column)) {
                *entry = below;
            }
            if let Some(mirrored) = covariance.get_mut((column, row)) {
                *mirrored = above;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{
        Matrix1, Matrix2, Matrix2x3, Matrix3, Matrix3x2, RealField, RowVector3, SMatrix, SVector, SymmetricEigen,
        Vector1, Vector2, Vector3,
    };
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::{
        Covariance, Dense, FilterError, Gain, ObservedDirections, inflate_covariance, multiply_by_transpose, symmetrize,
    };
    use crate::ensemble::EnsembleKalmanFilter;
    use crate::filter::InflateObserved;
    use crate::model::{LinearMeasurement, standard_normal};

    /// A random symmetric positive definite $N \times N$ matrix $A A^\top + \lambda I$.
    fn spd<const N: usize>(min_eigenvalue: f64) -> impl Strategy<Value = SMatrix<f64, N, N>> {
        prop::array::uniform::<_, N>(prop::array::uniform::<_, N>(-2.0..2.0_f64)).prop_map(move |rows| {
            let factor = SMatrix::<f64, N, N>::from_fn(|i, j| rows[i][j]);
            factor * factor.transpose() + SMatrix::identity() * min_eigenvalue
        })
    }

    /// $\tfrac{1}{2} (P + P^\top)$ as it was before it worked in place.
    fn symmetrized_from_copies<const N: usize>(covariance: &SMatrix<f64, N, N>) -> SMatrix<f64, N, N> {
        covariance.zip_map(&covariance.transpose(), |entry, mirrored| entry * 0.5 + mirrored * 0.5)
    }

    /// $F P F^\top$ as it was before it worked in place.
    fn conjugated_from_copies<const N: usize>(
        jacobian: &SMatrix<f64, N, N>,
        covariance: &SMatrix<f64, N, N>,
    ) -> SMatrix<f64, N, N> {
        let half = multiply_by_transpose(covariance, jacobian);
        multiply_by_transpose(&half.transpose(), jacobian)
    }

    /// Every bit of a matrix: `==` takes $-0$ for $0$.
    fn bits<const R: usize, const C: usize>(matrix: &SMatrix<f64, R, C>) -> SMatrix<u64, R, C> {
        matrix.map(f64::to_bits)
    }

    proptest! {
        /// Working in place took nothing from the results: not a bit of a prediction differs.
        #[test]
        fn propagating_in_place_gives_the_same_bits(
            prior in spd::<4>(0.1),
            transition in matrix::<4, 4>(),
            noise in spd::<4>(0.0),
        ) {
            let mut covariance = Dense::new(prior).unwrap();
            let expected = symmetrized_from_copies(&(conjugated_from_copies(&transition, &covariance.dense()) + noise));
            covariance.propagate(&transition, &noise).unwrap();
            prop_assert_eq!(bits(&covariance.dense()), bits(&expected));
        }

        /// Nor does a bit of an update, in the Joseph form or in the short one.
        #[test]
        fn updating_in_place_gives_the_same_bits(
            prior in spd::<4>(0.1),
            observation in matrix::<2, 4>(),
            noise in spd::<2>(0.1),
        ) {
            let covariance = Dense::new(prior).unwrap();
            let gain = covariance.gain(&observation, &noise).unwrap();
            let kalman_gain = &gain.matrix;
            let joseph_factor =
                SMatrix::<f64, 4, 4>::identity() - multiply_by_transpose(kalman_gain, &observation.transpose());
            let measured = multiply_by_transpose(&(kalman_gain * noise), kalman_gain);
            let joseph = symmetrized_from_copies(&(conjugated_from_copies(&joseph_factor, &covariance.dense()) + measured));
            let mut updated = covariance.clone();
            updated.update(&gain, &observation, &noise).unwrap();
            prop_assert_eq!(bits(&updated.dense()), bits(&joseph));

            let short = symmetrized_from_copies(
                &(covariance.dense() - kalman_gain * gain.innovation_covariance() * kalman_gain.transpose()),
            );
            let mut updated = covariance;
            updated.update_from_gain(&gain).unwrap();
            prop_assert_eq!(bits(&updated.dense()), bits(&short));
        }

        /// Inflating is a prediction with $F = I$, without its products.
        #[test]
        fn inflating_gives_the_bits_of_a_prediction(prior in spd::<4>(0.1), increase in spd::<4>(0.0)) {
            let mut inflated = Dense::new(prior).unwrap();
            let mut predicted = inflated.clone();
            inflated.inflate(&increase).unwrap();
            predicted.propagate(&SMatrix::identity(), &increase).unwrap();
            prop_assert_eq!(bits(&inflated.dense()), bits(&predicted.dense()));
        }

        #[test]
        fn symmetrizing_in_place_gives_the_same_bits(square in matrix::<5, 5>()) {
            prop_assert_eq!(bits(&symmetrize(&square)), bits(&symmetrized_from_copies(&square)));
        }
    }

    /// Zeros with a sign come out as they did before, too.
    #[test]
    fn signed_zeros_keep_their_bits() {
        let prior = Matrix2::new(1.0, -0.0, -0.0, 0.0);
        let transition = Matrix2::new(-0.0, 1.0, 0.0, -1.0);
        for noise in [Matrix2::zeros(), Matrix2::new(-0.0, -0.0, -0.0, -0.0)] {
            let mut covariance = Dense::new(prior).unwrap();
            let expected = symmetrized_from_copies(&(conjugated_from_copies(&transition, &covariance.dense()) + noise));
            covariance.propagate(&transition, &noise).unwrap();
            assert_eq!(bits(&covariance.dense()), bits(&expected));

            let mut inflated = Dense::new(prior).unwrap();
            let mut predicted = inflated.clone();
            inflated.inflate(&noise).unwrap();
            predicted.propagate(&Matrix2::identity(), &noise).unwrap();
            assert_eq!(bits(&inflated.dense()), bits(&predicted.dense()));
        }
        let skewed = Matrix2::new(-0.0, 0.0, -0.0, -0.0);
        assert_eq!(bits(&symmetrize(&skewed)), bits(&symmetrized_from_copies(&skewed)));
    }

    /// With no copy of $P$ to fall back on, a result that overflows must still leave $P$ alone.
    #[test]
    fn an_overflow_leaves_the_covariance_unchanged() {
        let before = Dense::new(Matrix2::new(2.0, 0.5, 0.5, 1.0)).unwrap();
        let mut covariance = before.clone();
        assert_eq!(
            covariance.propagate(&(Matrix2::identity() * 1e200), &Matrix2::identity()),
            Err(FilterError::NonFinite)
        );
        assert_eq!(covariance, before);

        let gain = Gain::new(Vector2::new(1e200, 0.0), Matrix1::new(1.0)).unwrap();
        let observation = nalgebra::RowVector2::new(1.0, 0.0);
        assert_eq!(
            covariance.update(&gain, &observation, &Matrix1::new(1.0)),
            Err(FilterError::NonFinite)
        );
        assert_eq!(covariance, before);
        assert_eq!(covariance.update_from_gain(&gain), Err(FilterError::NonFinite));
        assert_eq!(covariance, before);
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

        /// With any gain, and with zeros in $H$, the update is the Joseph form written out.
        #[test]
        fn update_matches_joseph_written_out(
            covariance in spd::<3>(0.1),
            mut observation_jacobian in matrix::<2, 3>(),
            measurement_noise in spd::<2>(0.1),
            scale in 0.0..3.0_f64,
            zero in 0..6_usize,
        ) {
            observation_jacobian[zero] = 0.0;
            let mut representation = Dense::new(covariance)?;
            let optimal = representation.gain(&observation_jacobian, &measurement_noise)?;
            let gain = Gain { matrix: optimal.matrix * scale, ..optimal };
            let factor = Matrix3::identity() - gain.matrix * observation_jacobian;
            let expected = factor * covariance * factor.transpose() + gain.matrix * measurement_noise * gain.matrix.transpose();
            representation.update(&gain, &observation_jacobian, &measurement_noise)?;
            prop_assert!((representation.dense() - expected).norm() < 1e-9 * (1.0 + expected.norm()));
        }

        /// Skipping the zeros of $F$ changes nothing.
        #[test]
        fn propagate_matches_the_product_written_out(
            covariance in spd::<3>(0.1),
            mut transition_jacobian in matrix::<3, 3>(),
            process_noise in spd::<3>(0.1),
            zeros in prop::array::uniform::<_, 4>(0..9_usize),
        ) {
            for zero in zeros {
                transition_jacobian[zero] = 0.0;
            }
            let mut representation = Dense::new(covariance)?;
            representation.propagate(&transition_jacobian, &process_noise)?;
            let expected = transition_jacobian * covariance * transition_jacobian.transpose() + process_noise;
            prop_assert!((representation.dense() - expected).norm() < 1e-9 * (1.0 + expected.norm()));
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

    /// The covariance of a position and velocity after some fixes that are good to 1 cm.
    fn after_precise_fixes<T: RealField + Copy>(prior: &SMatrix<f64, 6, 6>, fixes: usize) -> SMatrix<f64, 6, 6> {
        let transition_jacobian = SMatrix::<f64, 6, 6>::from_fn(|row, column| match column.checked_sub(row) {
            Some(0) => 1.0,
            Some(3) => 0.2,
            _ => 0.0,
        });
        let (transition_jacobian, process_noise): (SMatrix<T, 6, 6>, SMatrix<T, 6, 6>) = (
            nalgebra::convert(transition_jacobian),
            nalgebra::convert(SMatrix::<f64, 6, 6>::identity() * 1e-6),
        );
        let observation_jacobian = SMatrix::<T, 3, 6>::identity();
        let measurement_noise: SMatrix<T, 3, 3> = nalgebra::convert(Matrix3::<f64>::identity() * 1e-4);
        let mut representation = Dense::<T, _>::new(nalgebra::convert(*prior)).unwrap();
        for _ in 0..fixes {
            let gain = representation.gain(&observation_jacobian, &measurement_noise).unwrap();
            representation
                .update(&gain, &observation_jacobian, &measurement_noise)
                .unwrap();
            representation.propagate(&transition_jacobian, &process_noise).unwrap();
        }
        representation
            .dense()
            .map(|entry| nalgebra::try_convert(entry).unwrap())
    }

    /// In `f32`, precise fixes of a position known to 100 m give the variances of `f64` within 1%.
    #[test]
    fn precise_fixes_agree_in_single_precision() {
        let spread = SMatrix::<f64, 6, 6>::from_fn(|row, column| {
            let along = if row == column { 1.0 } else { 0.3 };
            if row < 3 { 100.0 * along } else { 5.0 * along }
        });
        let prior = spread * spread.transpose();
        for fixes in [1, 2, 5, 100] {
            let single = after_precise_fixes::<f32>(&prior, fixes);
            let double = after_precise_fixes::<f64>(&prior, fixes);
            for (single, double) in single.diagonal().iter().zip(double.diagonal().iter()) {
                assert!(
                    (single / double - 1.0).abs() < 0.01,
                    "{single} instead of {double} after {fixes} fixes"
                );
            }
        }
    }

    /// In `f32`, no variance gets negative, even if one direction is known to 1 km and the rest to 1 m. An update that
    /// is multiplied out fails here.
    #[test]
    fn precise_fixes_keep_variances_positive_in_single_precision() {
        let direction = SVector::<f64, 6>::from([600.0, -500.0, 700.0, 3.0, 5.0, -4.0]);
        let prior = direction * direction.transpose() + SMatrix::identity();
        for fixes in 1..100 {
            assert!(after_precise_fixes::<f32>(&prior, fixes).diagonal().min() > 0.0);
        }
    }

    /// A NaN in $F$ or $H$ is an error, also next to zeros, and $P$ is unchanged.
    #[test]
    fn a_nan_among_zeros_is_an_error() {
        let covariance = Matrix2::new(4.0, 1.0, 1.0, 2.0);
        let mut representation = Dense::new(covariance).unwrap();
        let transition_jacobian = Matrix2::new(0.0, 0.0, f64::NAN, 0.0);
        assert_eq!(
            representation.propagate(&transition_jacobian, &Matrix2::identity()),
            Err(FilterError::NonFinite)
        );
        let (observation_jacobian, measurement_noise) = (nalgebra::Matrix1x2::new(1.0, 0.0), Matrix1::new(0.1));
        let gain = representation.gain(&observation_jacobian, &measurement_noise).unwrap();
        assert_eq!(
            representation.update(&gain, &nalgebra::Matrix1x2::new(0.0, f64::NAN), &measurement_noise),
            Err(FilterError::NonFinite)
        );
        assert_eq!(representation.dense(), covariance);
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

    /// $S^{-1} y$ overflows here, but the NIS does not: it is $y^2 / S$, near the largest float.
    #[test]
    fn nis_is_finite_where_the_weighted_innovation_overflows() {
        let double = Gain::new(Matrix1::new(0.0), Matrix1::new(1e-315_f64)).unwrap();
        let nis = double.nis(&Vector1::new(1e-4)).unwrap();
        assert!((nis / 1e307 - 1.0).abs() < 1e-6, "{nis}");
        let log_likelihood = double.log_likelihood(&Vector1::new(1e-4)).unwrap();
        assert!((log_likelihood / -0.5e307 - 1.0).abs() < 1e-6, "{log_likelihood}");

        let single = Gain::new(Matrix1::new(0.0), Matrix1::new(1e-42_f32)).unwrap();
        let nis = single.nis(&Vector1::new(0.01)).unwrap();
        assert!((nis / 1e38 - 1.0).abs() < 1e-2, "{nis}");
        assert!(single.log_likelihood(&Vector1::new(0.01)).unwrap().is_finite());
    }

    /// $S = L L^\top$, where the rows of $L$ are $(1, 0)$ and $(1, 2^{-26})$, and $y = L v$, all exact
    /// in `f64`, so the NIS is $\lVert v \rVert^2$. The terms of $y^\top (S^{-1} y)$ are $2^{26}$ times
    /// larger, so their sum loses digits to cancellation.
    #[test]
    fn nis_keeps_its_digits_when_s_is_ill_conditioned() {
        let small = 2.0_f64.powi(-26);
        let gain = Gain::new(Matrix2::zeros(), Matrix2::new(1.0, 1.0, 1.0, 1.0 + small * small)).unwrap();
        let whitened = Vector2::new(699_051.0 * 2.0_f64.powi(-20), 9_586_981.0 * 2.0_f64.powi(-26));
        let innovation = Vector2::new(whitened.x, whitened.x + small * whitened.y);
        let nis = gain.nis(&innovation).unwrap();
        assert!((nis / whitened.norm_squared() - 1.0).abs() < 1e-15, "{nis}");
    }

    /// A NIS past the largest float is an error, and so is an innovation that is not finite.
    #[test]
    fn nis_that_is_not_finite_is_an_error() {
        // The first row of L⁻¹ y overflows, and the second row then computes ∞ − ∞.
        let gain = Gain::new(Matrix2::zeros(), Matrix2::new(1e-300, 1e-151, 1e-151, 1.0)).unwrap();
        for innovation in [
            Vector2::new(1e200, 1e200),
            Vector2::new(1e10, 0.0),
            Vector2::new(f64::INFINITY, 0.0),
            Vector2::new(0.0, f64::NEG_INFINITY),
            Vector2::new(0.0, f64::NAN),
        ] {
            assert_eq!(gain.nis(&innovation), Err(FilterError::NonFinite), "{innovation}");
            assert_eq!(
                gain.log_likelihood(&innovation),
                Err(FilterError::NonFinite),
                "{innovation}"
            );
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

    /// Two readings that nearly agree still see both states (#118).
    #[test]
    fn inflation_reaches_nearly_dependent_rows() {
        let mut inflated = Dense::new(Matrix2::<f32>::identity()).unwrap();
        let jacobian = Matrix2::new(1.0_f32, 0.0, 1.0, 0.01);
        inflate_covariance(&mut inflated, jacobian, &(jacobian * jacobian.transpose()), 4.0).unwrap();
        assert!(
            (inflated.dense() - Matrix2::identity() * 4.0).amax() < 0.02,
            "{}",
            inflated.dense()
        );

        let mut inflated = Dense::new(Matrix2::<f64>::identity()).unwrap();
        let jacobian = Matrix2::new(1.0, 0.0, 1.0, 1e-5);
        inflate_covariance(&mut inflated, jacobian, &(jacobian * jacobian.transpose()), 4.0).unwrap();
        assert!(
            (inflated.dense() - Matrix2::identity() * 4.0).amax() < 1e-4,
            "{}",
            inflated.dense()
        );
    }

    /// A negative variance, or a correlation above one, belongs to no measurement (#118).
    #[test]
    fn inflation_rejects_an_indefinite_prediction() {
        for scale in [1.0, 1000.0] {
            let mut covariance = Dense::new(Matrix1::new(1.0)).unwrap();
            let before = covariance.clone();
            assert_eq!(
                inflate_covariance(
                    &mut covariance,
                    Matrix1::new(scale),
                    &Matrix1::new(-9.0 * scale * scale),
                    2.0
                ),
                Err(FilterError::NotPositiveDefinite)
            );
            assert_eq!(covariance, before);
        }
        assert_eq!(
            ObservedDirections::new(&Matrix2::new(1.0, 2.0, 2.0, 1.0)).map(|_| ()),
            Err(FilterError::NotPositiveDefinite)
        );
        assert_eq!(
            ObservedDirections::new(&Matrix2::new(1.0, 1.0, 1.0, 0.0)).map(|_| ()),
            Err(FilterError::NotPositiveDefinite)
        );
    }

    /// What lies outside the range of $M$ is dropped, not passed through (#118).
    #[test]
    fn whitening_projects_out_the_null_space() {
        let singular = Matrix2::new(1.0_f64, 1.0, 1.0, 1.0);
        let observed = ObservedDirections::new(&singular).unwrap();
        let whitened = observed.whiten(Matrix2::new(1.0, 0.0, 1.0, 1e-3)).unwrap();
        assert!(
            (whitened.tr_mul(&whitened) - Matrix2::new(1.0, 0.0, 0.0, 0.0)).amax() < 1e-12,
            "{whitened}"
        );
        // A component with no variance has nothing to say, whatever its row holds.
        let observed = ObservedDirections::new(&Matrix2::new(4.0_f64, 0.0, 0.0, 0.0)).unwrap();
        let whitened = observed.whiten(Vector2::new(2.0, 5.0)).unwrap();
        assert!((whitened.norm() - 1.0).abs() < 1e-15, "{whitened}");
    }

    /// A reading repeated in other units says nothing new, so it changes nothing.
    fn check_repeated_reading<T: RealField>(root: &Matrix3<f64>, row: &RowVector3<f64>, unit: f64, tolerance: f64) {
        let convert = |entry: f64| nalgebra::convert::<f64, T>(entry);
        let prior = Dense::new((root * root.transpose()).map(convert)).unwrap();
        let row = row.map(convert);
        let inflate = |jacobian: SMatrix<T, 1, 3>| {
            let mut inflated = prior.clone();
            let cross = &jacobian * prior.dense();
            inflate_covariance(
                &mut inflated,
                cross.clone(),
                &(cross * jacobian.transpose()),
                convert(4.0),
            )
            .unwrap();
            inflated.dense()
        };
        let once = inflate(row.clone());
        let mut inflated = prior.clone();
        let jacobian = SMatrix::<T, 3, 3>::from_rows(&[row.clone(), &row * convert(unit), &row * convert(-0.3)]);
        let cross = &jacobian * prior.dense();
        inflate_covariance(
            &mut inflated,
            cross.clone(),
            &(cross * jacobian.transpose()),
            convert(4.0),
        )
        .unwrap();
        let deviations = prior.dense().diagonal().map(T::sqrt);
        let difference = (inflated.dense() - once).component_div(&(&deviations * deviations.transpose()));
        assert!(difference.amax() < convert(tolerance), "{difference}");
    }

    proptest! {
        /// Truly dependent rows are inflated once, in either scalar, for a filter that knows its
        /// states to very different accuracies (#118).
        #[test]
        fn inflation_counts_a_repeated_reading_once(
            root in matrix::<3, 3>(),
            row in matrix::<1, 3>(),
            settled in -2..=0_i32,
            unit in prop::sample::select(std::vec![3.1, 1e4, 7e-5]),
        ) {
            let scales = Matrix3::from_diagonal(&Vector3::new(1.0, 10.0_f64.powi(settled), 1.0));
            let root = root * scales + Matrix3::identity() * 1e-2;
            prop_assume!(row.norm() > 0.1);
            check_repeated_reading::<f64>(&root, &row, unit, 1e-9);
            check_repeated_reading::<f32>(&root, &row, unit, 1e-2);
        }

        /// The inflated covariance is the prior's $\alpha$ times over in every observed direction,
        /// however nearly dependent the readings are, and no variance grows by more than that.
        #[test]
        fn inflation_reaches_every_observed_direction(
            jacobian in matrix::<3, 3>(),
            closeness in -5..=0_i32,
            units in prop::array::uniform3(-6..=6_i32),
        ) {
            let mut jacobian = jacobian + Matrix3::identity() * 5.0;
            let near = jacobian.row(0) + jacobian.row(2) * 10.0_f64.powi(closeness);
            jacobian.set_row(2, &near);
            let units = Matrix3::from_diagonal(&Vector3::from(units.map(|unit| 10.0_f64.powi(unit))));
            let jacobian = units * jacobian;
            let mut inflated = Dense::new(Matrix3::identity())?;
            inflate_covariance(&mut inflated, jacobian, &(jacobian * jacobian.transpose()), 4.0)?;
            // ε / closeness² is what rounding does to the last pivot.
            let tolerance = 1e-13 * 0.01_f64.powi(closeness);
            prop_assert!((inflated.dense() - Matrix3::identity() * 4.0).amax() < tolerance, "{}", inflated.dense());
        }
    }

    /// Rounding can leave a pivot of $M$ too small. What the direction adds is then bounded by the
    /// variance there is to explain, not by the error (#118).
    #[test]
    fn inflation_is_bounded_when_rounding_shrinks_a_pivot() {
        let jacobian = Matrix2::new(1.0, 0.0, 1.0, 1e-3);
        let mut predicted = jacobian * jacobian.transpose();
        // The second pivot is 1e-6; leave a tenth of it.
        predicted.m22 -= 9e-7;
        let mut inflated = Dense::new(Matrix2::<f64>::identity()).unwrap();
        inflate_covariance(&mut inflated, jacobian, &predicted, 4.0).unwrap();
        assert!(
            (inflated.dense() - Matrix2::identity() * 4.0).amax() < 1e-2,
            "{}",
            inflated.dense()
        );
    }

    /// Four members span three directions, whatever the number of sensors. All of the ensemble's
    /// spread is observed, so its whole sample covariance grows by the factor.
    #[test]
    fn inflation_of_an_ensemble_smaller_than_the_measurement() {
        fn check<T: RealField>(tolerance: f64) {
            let convert = |entry: f64| nalgebra::convert::<f64, T>(entry);
            let mut rng = Pcg64Mcg::new(7);
            for _ in 0..200 {
                let units = [1.0, 10.0, 1e-3, 1.0, 0.1, 1e-2];
                let jacobian =
                    SMatrix::<T, 6, 6>::from_fn(|row, _| standard_normal::<T, _>(&mut rng) * convert(units[row]));
                let sensor = LinearMeasurement::new(jacobian, SMatrix::<T, 6, 6>::identity()).unwrap();
                let members: [SVector<T, 6>; 4] =
                    core::array::from_fn(|_| SVector::from_fn(|_, _| standard_normal::<T, _>(&mut rng)));
                let mut ensemble = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(0)).unwrap();
                let prior = ensemble.covariance().unwrap();
                ensemble.inflate_observed(&sensor, convert(4.0)).unwrap();
                let difference = ensemble.covariance().unwrap() - &prior * convert(4.0);
                assert!(difference.amax() < prior.amax() * convert(tolerance), "{difference}");
            }
        }
        check::<f64>(1e-10);
        check::<f32>(1e-2);
    }
}

#[cfg(test)]
mod considered_tests {
    use nalgebra::{Matrix1, Matrix1x2, Matrix1x3, Matrix2, Matrix3, SMatrix, U3, Vector1, Vector2, Vector3};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::{Considered, Covariance, Dense};
    use crate::FilterError;
    use crate::consistency::{RunningMean, chi_squared_bounds, projected_nees};
    use crate::filter::{Filter, InflateObserved, Predict, Update};
    use crate::gaussian::{Gaussian, KalmanFilter, UnscentedKalmanFilter};
    use crate::model::{
        GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearProcess, LinearizeMeasurement, LinearizeProcess,
        MeasurementModel, ProcessModel, standard_normal,
    };
    use crate::test_models::scalar;

    type Wrapped<T> = Considered<Dense<T, U3>, U3>;

    fn spd() -> impl Strategy<Value = Matrix3<f64>> {
        prop::array::uniform9(-2.0..2.0_f64).prop_map(|entries| {
            let factor = Matrix3::from_column_slice(&entries);
            factor * factor.transpose() + Matrix3::identity() * 0.1
        })
    }

    /// Nonlinear in every state, so that rounding has a chance.
    struct Swing;
    impl<T: nalgebra::RealField + Copy> ProcessModel<Vector3<T>> for Swing {
        type Input = T;
    }
    impl<T: nalgebra::RealField + Copy> GaussianProcess<Vector3<T>> for Swing {
        fn transition(&self, state: &Vector3<T>, step: &T) -> Vector3<T> {
            let rate = state.y - state.x.sin() * *step + state.z * *step;
            Vector3::new(state.x + rate * *step, rate, state.z)
        }
        fn process_noise(&self, _state: &Vector3<T>, step: &T) -> Matrix3<T> {
            Matrix3::from_diagonal(&Vector3::new(scalar(1e-6), scalar(1e-3), T::zero())) * *step
        }
    }
    impl<T: nalgebra::RealField + Copy> LinearizeProcess<Vector3<T>> for Swing {}

    struct Shadow;
    impl<T: nalgebra::RealField + Copy> MeasurementModel<Vector3<T>> for Shadow {
        type Z = Vector1<T>;
    }
    impl<T: nalgebra::RealField + Copy> GaussianMeasurement<Vector3<T>> for Shadow {
        fn observe(&self, state: &Vector3<T>) -> Vector1<T> {
            Vector1::new(state.x.sin() + state.z)
        }
        fn measurement_noise(&self, _state: &Vector3<T>) -> Matrix1<T> {
            Matrix1::new(scalar(0.01))
        }
    }
    impl<T: nalgebra::RealField + Copy> LinearizeMeasurement<Vector3<T>> for Shadow {}

    /// The better estimate may win outright, and still which states are considered is this filter's own setting.
    #[test]
    fn an_intersection_keeps_what_is_considered() {
        let bias = Vector3::new(false, false, true);
        let own = Considered::new(Dense::new(Matrix3::identity() * 4.0).unwrap()).considering(&bias);
        let own = Gaussian::new(Vector3::zeros(), own).unwrap();
        for variance in [1.0_f64, 4.0, 9.0] {
            let received = Considered::new(Dense::new(Matrix3::identity() * variance).unwrap());
            let received = Gaussian::new(Vector3::repeat(1.0), received).unwrap();
            let fused = own.intersect(&received).unwrap();
            assert_eq!(fused.covariance().considered(), &bias, "{variance}");
            assert_eq!(fused.covariance().dense(), Matrix3::identity() * variance.min(4.0));
        }
    }

    macro_rules! nothing_considered_changes_nothing {
        ($name:ident, $filter:ident, $scalar:ty) => {
            #[test]
            fn $name() {
                let prior = Dense::new(Matrix3::<$scalar>::identity() * 0.3).unwrap();
                let mut plain = $filter::new(Vector3::zeros(), prior.clone()).unwrap();
                let mut wrapped = $filter::new(Vector3::zeros(), Considered::new(prior)).unwrap();
                let mut rng = Pcg64Mcg::new(3);
                for step in 0..300_u16 {
                    plain.predict(&Swing, &0.05).unwrap();
                    wrapped.predict(&Swing, &0.05).unwrap();
                    let seen = Vector1::new(standard_normal::<$scalar, _>(&mut rng));
                    plain.update(&Shadow, &seen).unwrap();
                    wrapped.update(&Shadow, &seen).unwrap();
                    if step % 50 == 0 {
                        plain.inflate_observed(&Shadow, 1.5).unwrap();
                        wrapped.inflate_observed(&Shadow, 1.5).unwrap();
                    }
                    assert_eq!(plain.belief().mean(), wrapped.belief().mean());
                    assert_eq!(
                        plain.belief().covariance().dense(),
                        wrapped.belief().covariance().dense()
                    );
                }
            }
        };
    }
    nothing_considered_changes_nothing!(ekf_with_nothing_considered_has_the_same_bits, KalmanFilter, f64);
    nothing_considered_changes_nothing!(ekf_with_nothing_considered_has_the_same_bits_in_f32, KalmanFilter, f32);
    nothing_considered_changes_nothing!(
        ukf_with_nothing_considered_has_the_same_bits,
        UnscentedKalmanFilter,
        f64
    );
    nothing_considered_changes_nothing!(
        ukf_with_nothing_considered_has_the_same_bits_in_f32,
        UnscentedKalmanFilter,
        f32
    );

    macro_rules! considered_state_stays {
        ($name:ident, $filter:ident) => {
            #[test]
            fn $name() {
                let prior = Matrix3::new(0.3, 0.1, 0.05, 0.1, 0.4, -0.02, 0.05, -0.02, 0.2);
                let covariance =
                    Considered::new(Dense::new(prior).unwrap()).considering(&Vector3::new(false, false, true));
                let mut filter = $filter::new(Vector3::new(0.1, 0.0, 0.7), covariance).unwrap();
                for _ in 0..200 {
                    filter.predict(&Swing, &0.05).unwrap();
                    let before = filter.belief().covariance().dense();
                    filter.update(&Shadow, &Vector1::new(0.4)).unwrap();
                    filter.inflate_observed(&Shadow, 1.1).unwrap();
                    assert_eq!(filter.belief().covariance().dense()[(2, 2)], before[(2, 2)]);
                    // The setting survives a step that replaces the covariance as a whole.
                    assert!(filter.belief().covariance().considered().z);
                }
                let covariance = filter.belief().covariance().dense();
                assert!((filter.belief().mean().z - 0.7_f64).abs() < 1e-12);
                // The predictions of the EKF move it by the rounding of their numerical Jacobian.
                assert!((covariance[(2, 2)] - 0.2_f64).abs() < 1e-7);
                assert!(covariance.cholesky().is_some());
            }
        };
    }
    considered_state_stays!(ekf_keeps_a_considered_state, KalmanFilter);
    considered_state_stays!(ukf_keeps_a_considered_state, UnscentedKalmanFilter);

    #[test]
    fn a_state_can_be_estimated_again() {
        let covariance = Considered::new(Dense::new(Matrix3::identity()).unwrap()).considering(&Vector3::repeat(true));
        let sensor = LinearMeasurement::new(Matrix1x3::new(1.0, 1.0, 1.0), Matrix1::new(1.0)).unwrap();
        let mut filter = KalmanFilter::new(Vector3::zeros(), covariance).unwrap();
        filter.update(&sensor, &Vector1::new(4.0)).unwrap();
        assert_eq!(*filter.belief().mean(), Vector3::zeros());
        let covariance = filter
            .belief()
            .covariance()
            .clone()
            .estimating(&Vector3::new(false, true, false));
        let mut filter = KalmanFilter::new(*filter.belief().mean(), covariance).unwrap();
        filter.update(&sensor, &Vector1::new(4.0)).unwrap();
        assert_eq!(*filter.belief().mean(), Vector3::new(0.0, 1.0, 0.0));
    }

    #[test]
    fn a_failed_update_changes_nothing() {
        let covariance = Considered::new(Dense::new(Matrix3::identity()).unwrap()).considering(&Vector3::repeat(true));
        let mut updated: Wrapped<f64> = covariance.clone();
        let gain = super::Gain::new(Vector3::repeat(1e200), Matrix1::new(1e200)).unwrap();
        assert_eq!(updated.update_from_gain(&gain), Err(FilterError::NonFinite));
        assert_eq!(updated, covariance);
    }

    /// How consistent a filter's position is over many runs, when the sensor has a bias that nothing tells apart.
    fn position_nees(biased: bool) -> (f64, (f64, f64)) {
        const RUNS: u32 = 400;
        let walk = LinearProcess::new(
            Matrix2::identity(),
            SMatrix::<f64, 2, 0>::zeros(),
            Matrix2::from_diagonal(&Vector2::new(0.04, 0.0)),
        )
        .unwrap();
        let input = SMatrix::<f64, 0, 1>::zeros();
        // The filter that doesn't know of the bias is told that there is none.
        let bias_variance = if biased { 0.25 } else { 1e-12 };
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(1.0)).unwrap();
        let mut mean = RunningMean::new();
        for run in 0..RUNS {
            let mut rng = Pcg64Mcg::new(u128::from(run));
            let mut normal = || standard_normal::<f64, _>(&mut rng);
            let bias = 0.5 * normal();
            let mut position = normal();
            let prior = Dense::new(Matrix2::from_diagonal(&Vector2::new(1.0, bias_variance))).unwrap();
            let covariance = Considered::new(prior).considering(&Vector2::new(false, true));
            let mut filter = KalmanFilter::new(Vector2::zeros(), covariance).unwrap();
            for _ in 0..50 {
                position += 0.2 * normal();
                filter.predict(&walk, &input).unwrap();
                filter
                    .update(&sensor, &Vector1::new(position + bias + normal()))
                    .unwrap();
            }
            let truth = Vector2::new(position, bias);
            let belief = filter.belief();
            let nees = projected_nees(
                &Matrix1x2::new(1.0, 0.0),
                belief.mean(),
                &belief.covariance().dense(),
                &truth,
            );
            mean.update(nees.unwrap()).unwrap();
        }
        (mean.mean().unwrap(), chi_squared_bounds(RUNS, 1, 0.95).unwrap())
    }

    #[test]
    fn it_is_consistent_where_leaving_the_bias_out_is_not() {
        let (nees, (low, high)) = position_nees(true);
        assert!(low < nees && nees < high, "{nees}");
        let (nees, (_, high)) = position_nees(false);
        assert!(nees > 1.5 * high, "{nees}");
    }

    proptest! {
        /// On a linear model, P is the covariance of the error for the gain that was applied, by either update.
        #[test]
        fn both_updates_agree_with_the_error_of_the_applied_gain(
            prior in spd(),
            row in prop::array::uniform3(-2.0..2.0_f64),
            marked in prop::array::uniform3(any::<bool>()),
        ) {
            let row = Matrix1x3::from(row);
            let noise = Matrix1::new(0.5);
            let before = Considered::new(Dense::new(prior)?).considering(&Vector3::from(marked));
            let gain = before.gain(&row, &noise)?;
            let applied = before.applied_gain(&gain);
            let kept = Matrix3::identity() - applied * row;
            let expected = kept * prior * kept.transpose() + applied * noise * applied.transpose();
            let (mut joseph, mut short) = (before.clone(), before);
            joseph.update(&gain, &row, &noise)?;
            short.update_from_gain(&gain)?;
            prop_assert!((joseph.dense() - expected).norm() < 1e-9 * prior.norm());
            prop_assert!((short.dense() - expected).norm() < 1e-9 * prior.norm());
        }
    }
}
