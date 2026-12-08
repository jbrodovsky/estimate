//! Gaussian filters: mean on the manifold, covariance in its tangent space.
//!
//! Roadmap: KF and EKF/ESKF (v0.1); UKF and information filter (v0.2); EnKF (v0.3).
//!
//! - [`GaussianReport`] — what a Gaussian update reports: innovation, its covariance, NIS and
//!   $\log p(z_k \mid z_{1:k-1})$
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
use nalgebra::{DefaultAllocator, Dim, OMatrix, OVector, RealField};

use crate::FilterError;
use crate::covariance::Gain;
use crate::filter::UpdateReport;

/// The report of a Gaussian measurement update.
///
/// ```math
/// y = z \boxminus h(x), \qquad S = H P H^\top + R, \qquad
/// \epsilon_\nu = y^\top S^{-1} y, \qquad
/// \log p(z_k \mid z_{1:k-1}) = -\tfrac{1}{2} \left( \epsilon_\nu + \log\lvert 2\pi S \rvert \right)
/// ```
///
/// The innovation $y$ and its covariance $S$ are what a Gaussian filter knows beyond the
/// log-likelihood. The NIS $\epsilon_\nu$ is $\chi^2_m$-distributed for a consistent filter, so
/// it is the usual statistic for gating and for consistency tests.
///
/// # Examples
///
/// Gating on the NIS at the 99% point of $\chi^2_1$:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::gaussian::GaussianReport;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let gain = Dense::new(Matrix1::new(0.5))?.gain(&Matrix1::new(1.0), &Matrix1::new(0.5))?;
/// let outlier = GaussianReport::new(&gain, Vector1::new(10.0))?;
/// assert!(outlier.nis() > 6.63);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaussianReport<T: RealField, M: Dim>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    /// $y = z \boxminus h(x)$.
    innovation: OVector<T, M>,
    /// $S$.
    s: OMatrix<T, M, M>,
    /// $y^\top S^{-1} y$.
    nis: T,
    /// $\log p(z_k \mid z_{1:k-1})$.
    log_likelihood: T,
}

impl<T: RealField, M: Dim> GaussianReport<T, M>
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
    /// [`FilterError::DimensionMismatch`] if $y$ does not have $m$ rows, and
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
    pub fn new<N: Dim>(gain: &Gain<T, N, M>, innovation: OVector<T, M>) -> Result<Self, FilterError>
    where
        DefaultAllocator: Allocator<N, M>,
    {
        let nis = gain.nis(&innovation)?;
        let log_likelihood = gain.log_likelihood(&innovation)?;
        Ok(Self {
            innovation,
            s: gain.s().clone(),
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
    /// assert_eq!(report.s(), &Matrix1::new(4.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn s(&self) -> &OMatrix<T, M, M> {
        &self.s
    }

    /// The normalized innovation squared $\epsilon_\nu = y^\top S^{-1} y$.
    ///
    /// # Returns
    ///
    /// $\epsilon_\nu \ge 0$; $\chi^2_m$-distributed for a consistent filter.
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

impl<T: RealField, M: Dim> UpdateReport for GaussianReport<T, M>
where
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    type Scalar = T;
    fn log_marginal_likelihood(&self) -> T {
        self.log_likelihood.clone()
    }
}
