//! Errors returned by filters.
//!
//! The core never panics; every failure (non-positive-definite innovation covariance, non-finite
//! values, particle degeneracy, gated measurements) comes back as a [`FilterError`].
//!
//! # Invariant
//!
//! A filter that returns `Err` leaves its belief unchanged: after a failed `predict` or `update`,
//! the belief is exactly what it was before the call, so the caller can skip the step and carry on.
//!
//! # For implementors
//!
//! Compute every intermediate ($x^-$, $P^-$, $S$, $K$, weights, …) into temporaries and assign to
//! `self` only after the last fallible step. Never write a partial result into the belief.
//!
//! `error` sits outside the layer list in the crate docs: every layer may return it.
//!
//! # Examples
//!
//! A scalar Kalman gain $k = p / s$ needs $s > 0$; a fallible step returns the reason it failed:
//!
//! ```
//! use estimate::FilterError;
//!
//! /// k = p / s
//! fn gain(prior_variance: f64, innovation_variance: f64) -> Result<f64, FilterError> {
//!     if innovation_variance > 0.0 {
//!         Ok(prior_variance / innovation_variance)
//!     } else {
//!         Err(FilterError::NotPositiveDefinite)
//!     }
//! }
//!
//! assert_eq!(gain(1.0, 4.0), Ok(0.25));
//! assert_eq!(gain(1.0, 0.0), Err(FilterError::NotPositiveDefinite));
//! ```

use crate::manifold::MeanError;

/// Why a predict or update step failed.
///
/// A filter that returns `Err` leaves its belief unchanged (see the [module docs](self)).
/// [`Gated`](Self::Gated) is an ordinary, recoverable outcome rather than a fault; the other
/// variants usually indicate a modelling or numerical problem.
///
/// The enum is `#[non_exhaustive]`: new failure modes (for example a manifold mean that fails to
/// converge) are added by the filters that need them, without a breaking change.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
///
/// let mismatch = FilterError::DimensionMismatch { expected: 3, found: 4 };
/// assert_eq!(mismatch.to_string(), "dimension mismatch: expected 3, found 4");
///
/// // Gating is an ordinary outcome: skip the measurement and carry on.
/// let is_recoverable = |error: FilterError| matches!(error, FilterError::Gated);
/// assert!(is_recoverable(FilterError::Gated));
/// assert!(!is_recoverable(mismatch));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FilterError {
    /// A covariance the filter must factor is not positive definite.
    ///
    /// Its Cholesky factorization failed. Usually the innovation covariance $S = H P H^\top + R$.
    NotPositiveDefinite,
    /// A NaN or ±∞ appeared in the state, covariance, weights or a model output.
    NonFinite,
    /// Every weight is zero or non-finite, so the weights cannot be normalized.
    ///
    /// With every $\log w^i = -\infty$ (or NaN), normalization and
    /// $N_{\text{eff}} = 1 / \sum_i (w^i)^2$ are undefined. Also covers a histogram whose posterior
    /// mass is zero.
    Degenerate,
    /// The measurement failed the validation gate and was rejected.
    ///
    /// For a caller's own [`Models`](crate::fusion::Models) or filter. A [`Gate`](crate::gate::Gate)
    /// does not return it: it reports a rejection as a value,
    /// [`GateOutcome::Rejected`](crate::gate::GateOutcome::Rejected), which keeps the statistic.
    Gated,
    /// An index or a buffer length does not match the expected size.
    ///
    /// Vector and matrix shapes are checked by the compiler; this reports the sizes that are only
    /// known at run time, such as a histogram's cell index or bin count.
    DimensionMismatch {
        /// The dimension the filter expected (usually the state's tangent dimension).
        expected: usize,
        /// The dimension it was given.
        found: usize,
    },
    /// An iteration did not converge within its bound.
    ///
    /// Converted from [`MeanError::NotConverged`], raised by
    /// [`weighted_mean`](crate::manifold::weighted_mean) (the UKF's sigma-point mean,
    /// the particle filter's point estimate) when the tangent step is still above the tolerance, and
    /// above its rounding error, after the maximum number of iterations, usually because the points
    /// are spread too widely on a curved manifold.
    NotConverged,
    /// A measurement is older than the stored history, so it cannot be fused.
    ///
    /// Raised by [`Rollback`](crate::fusion::Rollback) when the measurement's time is before its
    /// horizon, the oldest state it can still restore.
    OutsideHorizon,
    /// A time does not match a step the filter took.
    ///
    /// Raised by [`Rollback`](crate::fusion::Rollback) for a measurement stamped between stored
    /// step times or after the latest one, and for a predict to a time before the latest. A
    /// measurement between step times is accepted if the model can split the step
    /// ([`SplitInput`](crate::fusion::SplitInput)).
    UnalignedTime,
    /// A fixed-capacity buffer has no free slot.
    ///
    /// Raised by [`DelayedHorizon::measure`](crate::fusion::DelayedHorizon::measure) when all
    /// its measurement slots hold measurements the delayed filter has not reached yet.
    BufferFull,
    /// An argument is outside the values the function is defined for.
    ///
    /// Raised by [`consistency`](crate::consistency) for a probability outside $(0, 1)$, or zero
    /// samples or degrees of freedom, by [`gate`](crate::gate) for a bad probability or recovery, and
    /// by the methods that set a filter's options, such as a resampling threshold of NaN. The fault is in
    /// the call, not in the filter.
    InvalidArgument,
}

impl core::fmt::Display for FilterError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotPositiveDefinite => write!(f, "covariance is not positive definite"),
            Self::NonFinite => write!(f, "non-finite value encountered"),
            Self::Degenerate => write!(f, "weights are degenerate"),
            Self::Gated => write!(f, "measurement was gated out"),
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Self::NotConverged => write!(f, "iteration did not converge"),
            Self::OutsideHorizon => write!(f, "time is older than the stored history"),
            Self::UnalignedTime => write!(f, "time does not match a step the filter took"),
            Self::BufferFull => write!(f, "buffer is full"),
            Self::InvalidArgument => write!(f, "argument is outside its valid range"),
        }
    }
}

impl core::error::Error for FilterError {}

impl From<MeanError> for FilterError {
    fn from(error: MeanError) -> Self {
        match error {
            MeanError::NotConverged => Self::NotConverged,
            MeanError::NonFinite => Self::NonFinite,
            MeanError::InvalidArgument => Self::InvalidArgument,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FilterError;
    use core::error::Error;
    use std::string::ToString;

    const ALL: [FilterError; 10] = [
        FilterError::NotPositiveDefinite,
        FilterError::NonFinite,
        FilterError::Degenerate,
        FilterError::Gated,
        FilterError::DimensionMismatch { expected: 3, found: 4 },
        FilterError::NotConverged,
        FilterError::OutsideHorizon,
        FilterError::UnalignedTime,
        FilterError::BufferFull,
        FilterError::InvalidArgument,
    ];

    #[test]
    fn display() {
        assert_eq!(
            FilterError::NotPositiveDefinite.to_string(),
            "covariance is not positive definite"
        );
        assert_eq!(FilterError::NonFinite.to_string(), "non-finite value encountered");
        assert_eq!(FilterError::Degenerate.to_string(), "weights are degenerate");
        assert_eq!(FilterError::Gated.to_string(), "measurement was gated out");
        assert_eq!(
            FilterError::DimensionMismatch { expected: 3, found: 4 }.to_string(),
            "dimension mismatch: expected 3, found 4"
        );
        assert_eq!(FilterError::NotConverged.to_string(), "iteration did not converge");
        assert_eq!(
            FilterError::OutsideHorizon.to_string(),
            "time is older than the stored history"
        );
        assert_eq!(
            FilterError::UnalignedTime.to_string(),
            "time does not match a step the filter took"
        );
        assert_eq!(FilterError::BufferFull.to_string(), "buffer is full");
        assert_eq!(
            FilterError::InvalidArgument.to_string(),
            "argument is outside its valid range"
        );
    }

    #[test]
    fn messages_are_distinct() {
        for (i, a) in ALL.iter().enumerate() {
            for b in &ALL[i + 1..] {
                assert_ne!(a.to_string(), b.to_string());
            }
        }
    }

    #[test]
    fn is_an_error_without_source() {
        for e in &ALL {
            let e: &dyn Error = e;
            assert!(e.source().is_none());
        }
    }

    /// Filters move errors across threads and into `Box<dyn Error>`; keep it cheap and portable.
    #[test]
    fn is_copy_send_sync_static() {
        const fn assert_bounds<T: Copy + Send + Sync + 'static + Error>() {}
        assert_bounds::<FilterError>();
    }
}
