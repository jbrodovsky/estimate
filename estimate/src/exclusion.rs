//! Finding the faulty one among several estimates of the same state, and leaving it out.
//!
//! A [gate](crate::gate) rejects a measurement that doesn't fit the filter. Against a fault that grows slowly it is no use:
//! the filter follows the fault, and every reading fits. Several estimates that don't share their sensors, such as the
//! local filters of a [federated filter](crate::federated), can be compared with each other instead, and a fault in one
//! of them shows as a disagreement however slowly it grew.
//!
//! - [`FaultDetector`] — the test, for a false-alarm rate and a missed-detection rate that the caller states
//! - [`Check`] and [`Verdict`] — what it found in one comparison
//! - [`Protection`] — how large a fault it finds at those rates, and what a smaller one can do
//!
//! # The test
//!
//! With the estimates $x_i$, their covariances $P_i$ and the fused estimate $x_A$ of a set $A$ of them, the sum of the
//! squared distances
//!
//! ```math
//! T_A = \sum_{i \in A} (x_i \boxminus x_A)^\top P_i^{-1} (x_i \boxminus x_A)
//! ```
//!
//! has a $\chi^2$ distribution with $(|A| - 1) n$ degrees of freedom if the errors are independent, Gaussian and as large
//! as the covariances say. A fault is **detected** when $T$ of all estimates is above the quantile for the false-alarm rate.
//! Then each estimate is left out in turn, and the rest is tested in the same way. If exactly one rest passes, the
//! estimate that it leaves out is **excluded**: so there must be three estimates at least. With two, if no rest passes,
//! or if several do (a fault that is still too small to place), there is a fault and nobody can say where. A fault that
//! grows is placed a little later.
//!
//! This is a test for **one** fault. With more than one, no rest may pass, but nothing promises that: faulty estimates
//! that agree with each other pass as the rest, and then a sound one is excluded.
//!
//! # What the rates mean
//!
//! - The **false-alarm rate** is per comparison, and holds if the estimates are independent with honest covariances.
//!   The local filters of a federated filter without sharing claim more than their share of the common error, so they
//!   give fewer false alarms than stated. Estimates that share errors and don't say so give more.
//! - Comparisons at successive steps are of nearly the same errors, so the alarms over a run are fewer than the rate
//!   times the number of steps, and come in runs.
//! - The **missed-detection rate** is for one comparison with a fault of the size that [`Protection`] gives, in one
//!   estimate. It is the rate of not detecting it. Saying which estimate it is in takes a larger fault, or a little more
//!   time with one that grows. Two faults at once are not covered.
//!
//! # Examples
//!
//! Three estimates of a position, the third of which is 9 m off:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::exclusion::{FaultDetector, Verdict};
//! use estimate::gaussian::Gaussian;
//! use estimate::nalgebra::{Matrix2, Vector2};
//!
//! let detector = FaultDetector::<Vector2<f64>, 3>::new(1e-3, 1e-2)?;
//! let metre = Dense::new(Matrix2::identity())?;
//! let estimates = [
//!     Gaussian::new(Vector2::new(0.3, -0.2), metre.clone())?,
//!     Gaussian::new(Vector2::new(-0.4, 0.5), metre.clone())?,
//!     Gaussian::new(Vector2::new(9.0, 0.1), metre)?,
//! ];
//! let check = detector.check(&estimates.each_ref().map(Some))?;
//! assert_eq!(check.verdict(), Verdict::Excluded(2));
//!
//! // Without the third, nothing can be told apart any more, but a disagreement still shows.
//! let [first, second, _] = estimates.each_ref();
//! assert_eq!(detector.check(&[Some(first), Some(second), None])?.verdict(), Verdict::NoFault);
//! # Ok::<(), FilterError>(())
//! ```

use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, DimName, RealField};

use crate::FilterError;
use crate::consistency::{chi_squared_upper_quantile, noncentral_lower_tail};
use crate::covariance::{Covariance, symmetrize};
use crate::gaussian::{Gaussian, transport_covariance};
use crate::manifold::{Manifold, Tangent};
use crate::model::StateMatrix;

/// What a comparison of the estimates found.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::exclusion::{FaultDetector, Verdict};
/// use estimate::gaussian::Gaussian;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let detector = FaultDetector::<Vector1<f64>, 2>::new(0.01, 0.01)?;
/// let near = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let far = Gaussian::new(Vector1::new(8.0), Dense::new(Matrix1::new(1.0))?)?;
/// let verdict = detector.check(&[Some(&near), Some(&far)])?.verdict();
/// assert!(matches!(verdict, Verdict::Unidentified));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Verdict {
    /// The estimates agree as well as chance allows.
    NoFault,
    /// The estimates disagree, and those that are left agree once the one with this index is left out.
    Excluded(usize),
    /// The estimates disagree, and it can't be said which is wrong.
    ///
    /// There are only two, or no single estimate explains it, or more than one could.
    Unidentified,
    /// There is one estimate only, and nothing to compare it with.
    Unchecked,
}

/// The result of [`FaultDetector::check`].
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::exclusion::{FaultDetector, Verdict};
/// use estimate::gaussian::Gaussian;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let detector = FaultDetector::<Vector1<f64>, 2>::new(0.01, 0.01)?;
/// let near = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let far = Gaussian::new(Vector1::new(8.0), Dense::new(Matrix1::new(1.0))?)?;
/// let check = detector.check(&[Some(&near), Some(&far)])?;
/// // Two estimates that are 8 apart with a variance of 1 each: 8² / 2.
/// assert!((check.statistic() - 32.0).abs() < 1e-12);
/// assert!(check.statistic() > check.threshold());
/// assert_eq!(check.verdict(), Verdict::Unidentified);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check<T> {
    /// What was found.
    verdict: Verdict,
    /// $T$ of all estimates.
    statistic: T,
    /// What it was compared with.
    threshold: T,
}

impl<T: Clone> Check<T> {
    /// What the comparison found.
    ///
    /// # Returns
    ///
    /// The verdict.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::{FaultDetector, Verdict};
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 2>::new(0.01, 0.01)?;
    /// let near = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let far = Gaussian::new(Vector1::new(8.0), Dense::new(Matrix1::new(1.0))?)?;
    /// assert_eq!(detector.check(&[Some(&near), Some(&near)])?.verdict(), Verdict::NoFault);
    /// assert_eq!(detector.check(&[Some(&near), Some(&far)])?.verdict(), Verdict::Unidentified);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn verdict(&self) -> Verdict {
        self.verdict
    }

    /// The disagreement $T$ of all estimates that were given. It has no units.
    ///
    /// # Returns
    ///
    /// $T$, or zero if there was one estimate only.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::{FaultDetector, Verdict};
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 2>::new(0.01, 0.01)?;
    /// let near = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let far = Gaussian::new(Vector1::new(8.0), Dense::new(Matrix1::new(1.0))?)?;
    /// // 8 apart, with a variance of 1 each: 8² / 2.
    /// assert!((detector.check(&[Some(&near), Some(&far)])?.statistic() - 32.0).abs() < 1e-12);
    /// assert_eq!(detector.check(&[Some(&near), None])?.statistic(), 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn statistic(&self) -> T {
        self.statistic.clone()
    }

    /// The value above which $T$ counts as a fault: the $\chi^2$ quantile for the false-alarm rate.
    ///
    /// # Returns
    ///
    /// The threshold, or zero if there was one estimate only.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::{FaultDetector, Verdict};
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 2>::new(0.01, 0.01)?;
    /// let near = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let far = Gaussian::new(Vector1::new(8.0), Dense::new(Matrix1::new(1.0))?)?;
    /// // The 99% quantile of a chi-squared with one degree of freedom.
    /// assert!((detector.check(&[Some(&near), Some(&far)])?.threshold() - 6.635).abs() < 1e-3);
    /// assert_eq!(detector.check(&[Some(&near), None])?.verdict(), Verdict::Unchecked);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn threshold(&self) -> T {
        self.threshold.clone()
    }
}

/// How large a fault the test finds, from [`FaultDetector::protection`].
///
/// Both are per component of the error state, in its units, in the tangent space of the first estimate. They are for a
/// constant offset in one estimate, and say nothing of the noise, which comes on top.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::Dense;
/// use estimate::exclusion::FaultDetector;
/// use estimate::gaussian::Gaussian;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let detector = FaultDetector::<Vector1<f64>, 3>::new(1e-3, 1e-2)?;
/// let metre = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
/// let coarse = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(9.0))?)?;
/// let protection = detector.protection(&[Some(&metre), Some(&metre), Some(&coarse)])?;
/// // The coarse estimate counts for little, so its fault has to be larger to show.
/// let offsets = [0, 2].map(|source| protection.detectable(source).map(|offset| offset.x));
/// assert!(offsets[0] < offsets[1]);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Protection<X: Manifold, const SOURCES: usize>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// For each estimate, the smallest detectable offset along each component.
    detectable: [Option<Tangent<X>>; SOURCES],
    /// The largest error of the fused estimate that an undetected offset can cause, per component.
    undetected_error: Tangent<X>,
}

impl<X: Manifold, const SOURCES: usize> Protection<X, SOURCES>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// The smallest offset of one estimate that is detected at the stated rates.
    ///
    /// Component $k$ is the size of an offset along that component alone that the test misses no more often than the
    /// missed-detection rate. A smaller one can go unnoticed for good.
    ///
    /// # Arguments
    ///
    /// * `source` - Which estimate, from 0.
    ///
    /// # Returns
    ///
    /// The offsets, or `None` if that estimate was not given.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::FaultDetector;
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 3>::new(1e-3, 1e-2)?;
    /// let metre = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let coarse = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(9.0))?)?;
    /// let protection = detector.protection(&[Some(&metre), Some(&metre), Some(&coarse)])?;
    /// let fine = protection.detectable(0).map(|offset| offset.x);
    /// let poor = protection.detectable(2).map(|offset| offset.x);
    /// assert!(fine.is_some_and(|fine| poor.is_some_and(|poor| fine < poor)));
    /// assert!(protection.detectable(3).is_none());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn detectable(&self, source: usize) -> Option<&Tangent<X>> {
        self.detectable.get(source).and_then(Option::as_ref)
    }

    /// How far an offset that is not yet detectable can move the fused estimate.
    ///
    /// Component $k$ is the largest error along it that an offset in any one estimate, in any direction, can cause in
    /// the fusion of all while it is detected less often than the missed-detection rate allows. With the noise of the
    /// fused estimate on top, it is a protection level.
    ///
    /// # Returns
    ///
    /// The errors, per component.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::FaultDetector;
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 3>::new(1e-3, 1e-2)?;
    /// let metre = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let coarse = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(9.0))?)?;
    /// let protection = detector.protection(&[Some(&metre), Some(&metre), Some(&coarse)])?;
    /// // No more than the detectable offset of the estimate that counts most.
    /// let detectable = protection.detectable(0).map(|offset| offset.x);
    /// assert!(detectable.is_some_and(|offset| protection.undetected_error().x < offset));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn undetected_error(&self) -> &Tangent<X> {
        &self.undetected_error
    }
}

/// Compares up to `SOURCES` estimates of a state `X`, and says whether one of them is at fault and which.
///
/// See the [module docs](self) for the test and for what the rates mean. Making one costs a few $\chi^2$ quantiles, so
/// make it once. A [`check`](FaultDetector::check) costs a Cholesky factorization per estimate, and about as many again
/// for each estimate once a fault is detected.
///
/// # Examples
///
/// See the [module docs](self).
///
/// ```
/// use estimate::FilterError;
/// use estimate::exclusion::FaultDetector;
/// use estimate::nalgebra::Vector3;
///
/// let detector = FaultDetector::<Vector3<f64>, 4>::new(1e-4, 1e-3)?;
/// assert_eq!(detector.false_alarm_rate(), 1e-4);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FaultDetector<X: Manifold, const SOURCES: usize>
where
    DefaultAllocator: Allocator<X::Dim>,
{
    /// The rate of false alarms per comparison.
    false_alarm_rate: X::Scalar,
    /// The rate at which a fault of the protected size is missed.
    missed_detection_rate: X::Scalar,
    /// For each number of estimates from 1, the threshold of $T$. Zero for one estimate.
    thresholds: [X::Scalar; SOURCES],
    /// For each number of estimates from 1, the noncentrality $\lambda$ that is missed at the stated rate.
    noncentralities: [X::Scalar; SOURCES],
    /// The state that the estimates are of.
    state: PhantomData<X>,
}

/// An estimate in the tangent space of the first one that takes part.
struct Source<X: Manifold>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// $x_i \boxminus x_1$.
    offset: Tangent<X>,
    /// $P_i^{-1}$.
    information: StateMatrix<X>,
}

impl<T, X, const SOURCES: usize> FaultDetector<X, SOURCES>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// A detector for the two rates.
    ///
    /// # Arguments
    ///
    /// * `false_alarm_rate` - The probability that a comparison of sound estimates reports a fault, in $(0, 1)$.
    /// * `missed_detection_rate` - The probability that a comparison misses a fault of the size that
    ///   [`protection`](FaultDetector::protection) gives, in $(0, 1)$.
    ///
    /// # Returns
    ///
    /// The detector.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if a rate is outside $(0, 1)$, if the missed-detection rate is below 100 rounding
    /// errors of the scalar ($2 \cdot 10^{-14}$ in `f64`, $10^{-5}$ in `f32`), which the sum can't resolve, or if `SOURCES`
    /// times the dimension of the error state overflows. [`FilterError::NotConverged`] if the two rates together need a
    /// noncentrality above 1024.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::exclusion::FaultDetector;
    /// use estimate::nalgebra::Vector2;
    ///
    /// let detector = FaultDetector::<Vector2<f64>, 3>::new(1e-3, 1e-2)?;
    /// assert_eq!(detector.missed_detection_rate(), 1e-2);
    /// let too_sure = FaultDetector::<Vector2<f64>, 3>::new(0.0, 1e-2);
    /// assert_eq!(too_sure.map(|_| ()), Err(FilterError::InvalidArgument));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(false_alarm_rate: T, missed_detection_rate: T) -> Result<Self, FilterError> {
        let inside = |rate: &T| T::zero() < *rate && *rate < T::one();
        let least: T = T::default_epsilon() * nalgebra::convert(100.0);
        if !inside(&false_alarm_rate) || !inside(&missed_detection_rate) || missed_detection_rate < least {
            return Err(FilterError::InvalidArgument);
        }
        let dimension = u32::try_from(X::Dim::dim()).map_err(|_| FilterError::InvalidArgument)?;
        let mut thresholds: [T; SOURCES] = core::array::from_fn(|_| T::zero());
        let mut noncentralities = thresholds.clone();
        for ((threshold, noncentrality), others) in thresholds.iter_mut().zip(&mut noncentralities).zip(0_u32..) {
            let dof = others.checked_mul(dimension).ok_or(FilterError::InvalidArgument)?;
            let (value, lambda) = if dof == 0 {
                (T::zero(), T::zero())
            } else {
                let value = chi_squared_upper_quantile(&false_alarm_rate, dof)?;
                let lambda = missed_noncentrality(&value, dof, &missed_detection_rate)?;
                (value, lambda)
            };
            (*threshold, *noncentrality) = (value, lambda);
        }
        Ok(Self {
            false_alarm_rate,
            missed_detection_rate,
            thresholds,
            noncentralities,
            state: PhantomData,
        })
    }

    /// The false-alarm rate that the detector was made for.
    ///
    /// # Returns
    ///
    /// The probability, per comparison.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::exclusion::FaultDetector;
    /// use estimate::nalgebra::Vector3;
    ///
    /// let detector = FaultDetector::<Vector3<f64>, 4>::new(1e-4, 1e-3)?;
    /// assert_eq!(detector.false_alarm_rate(), 1e-4);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn false_alarm_rate(&self) -> T {
        self.false_alarm_rate.clone()
    }

    /// The missed-detection rate that the detector was made for.
    ///
    /// # Returns
    ///
    /// The probability, per comparison.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::exclusion::FaultDetector;
    /// use estimate::nalgebra::Vector3;
    ///
    /// let detector = FaultDetector::<Vector3<f64>, 4>::new(1e-4, 1e-3)?;
    /// assert_eq!(detector.missed_detection_rate(), 1e-3);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn missed_detection_rate(&self) -> T {
        self.missed_detection_rate.clone()
    }

    /// Compares the estimates.
    ///
    /// # Arguments
    ///
    /// * `estimates` - The estimates, with `None` for one that isn't there, such as one that was excluded before. The
    ///   index in the verdict is the place in this array.
    ///
    /// # Returns
    ///
    /// The verdict, with the disagreement and its threshold.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if no estimate is given, [`FilterError::NotPositiveDefinite`] if a covariance has
    /// no Cholesky factor, and [`FilterError::NonFinite`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::{FaultDetector, Verdict};
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 3>::new(1e-3, 1e-2)?;
    /// let at = |place: f64| Gaussian::new(Vector1::new(place), Dense::new(Matrix1::new(1.0))?);
    /// let (first, second, third) = (at(0.2)?, at(12.0)?, at(-0.5)?);
    /// assert_eq!(detector.check(&[Some(&first), Some(&second), Some(&third)])?.verdict(), Verdict::Excluded(1));
    /// assert_eq!(detector.check(&[Some(&first), None, Some(&third)])?.verdict(), Verdict::NoFault);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn check<C>(&self, estimates: &[Option<&Gaussian<X, C>>; SOURCES]) -> Result<Check<T>, FilterError>
    where
        C: Covariance<T, X::Dim>,
    {
        let sources = sources(estimates, None)?;
        let count = sources.iter().flatten().count();
        let threshold = self.threshold(count)?;
        if count < 2 {
            return Ok(Check {
                verdict: Verdict::Unchecked,
                statistic: T::zero(),
                threshold,
            });
        }
        let statistic = disagreement(&sources)?;
        let verdict = if statistic <= threshold {
            Verdict::NoFault
        } else {
            self.exclude(estimates, count)?
        };
        Ok(Check {
            verdict,
            statistic,
            threshold,
        })
    }

    /// The threshold for a number of estimates.
    fn threshold(&self, count: usize) -> Result<T, FilterError> {
        let index = count.checked_sub(1).ok_or(FilterError::InvalidArgument)?;
        self.thresholds.get(index).cloned().ok_or(FilterError::InvalidArgument)
    }

    /// The one estimate without which the rest agrees, if there is exactly one.
    fn exclude<C>(&self, estimates: &[Option<&Gaussian<X, C>>; SOURCES], count: usize) -> Result<Verdict, FilterError>
    where
        C: Covariance<T, X::Dim>,
    {
        if count < 3 {
            return Ok(Verdict::Unidentified);
        }
        let threshold = self.threshold(count.saturating_sub(1))?;
        let (mut explains, mut candidates) = (None, 0_u32);
        for (index, _) in estimates.iter().enumerate().filter(|(_, estimate)| estimate.is_some()) {
            // The rest is compared at one of its own estimates. At the one left out, which may be the faulty one, two
            // headings that agree across ±180° would look a whole turn apart.
            if disagreement(&sources(estimates, Some(index))?)? <= threshold {
                explains = Some(index);
                candidates = candidates.saturating_add(1);
            }
        }
        Ok(match explains {
            Some(index) if candidates == 1 => Verdict::Excluded(index),
            _ => Verdict::Unidentified,
        })
    }

    /// How large a fault the test finds among these estimates, at the stated rates.
    ///
    /// For an offset $b$ in the estimate $i$, with $P_{-i}$ the covariance of the fusion of the others and $P_A$ that of
    /// all, $T$ is noncentral with $\lambda = b^\top (P_i + P_{-i})^{-1} b$. The test misses it at the stated rate when
    /// $\lambda = \lambda^*$, which depends on the two rates and the number of estimates. So along component $k$
    ///
    /// ```math
    /// b_k = \sqrt{\frac{\lambda^*}{\left[ (P_i + P_{-i})^{-1} \right]_{kk}}}, \qquad
    /// e_k = \max_i \sqrt{\lambda^* \left[ P_{-i} - P_A \right]_{kk}}
    /// ```
    ///
    /// are the smallest detectable offset, and the largest error that a less detectable one causes in the fused estimate.
    /// Both depend on the covariances only, so they can be had before any fault.
    ///
    /// # Arguments
    ///
    /// * `estimates` - The estimates, as for [`check`](FaultDetector::check). Only their covariances count.
    ///
    /// # Returns
    ///
    /// The detectable offsets for each estimate, and the error that an undetected one can cause.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if fewer than two estimates are given: one estimate is protected against
    /// nothing. [`FilterError::NotPositiveDefinite`] and [`FilterError::NonFinite`] as for
    /// [`check`](FaultDetector::check).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::FaultDetector;
    /// use estimate::gaussian::Gaussian;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let detector = FaultDetector::<Vector1<f64>, 3>::new(1e-3, 1e-2)?;
    /// let metre = Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    /// let protection = detector.protection(&[Some(&metre), Some(&metre), Some(&metre)])?;
    /// // Three estimates to 1 m each: an offset of 7.3 m in one of them is found 99 times in 100.
    /// let detectable = protection.detectable(0).map(|offset| offset.x);
    /// assert!(detectable.is_some_and(|offset| (offset - 7.27).abs() < 0.01));
    /// // Until then it has moved the mean of the three by a third of that.
    /// assert!((protection.undetected_error().x - 7.27 / 3.0).abs() < 0.01);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn protection<C>(
        &self,
        estimates: &[Option<&Gaussian<X, C>>; SOURCES],
    ) -> Result<Protection<X, SOURCES>, FilterError>
    where
        C: Covariance<T, X::Dim>,
    {
        let sources = sources(estimates, None)?;
        let count = sources.iter().flatten().count();
        if count < 2 {
            return Err(FilterError::InvalidArgument);
        }
        let lambda = count
            .checked_sub(1)
            .and_then(|index| self.noncentralities.get(index))
            .ok_or(FilterError::InvalidArgument)?;
        let total = sources
            .iter()
            .flatten()
            .fold(StateMatrix::<X>::zeros(), |sum, source| sum + &source.information);
        let fused = inverse(&total)?;
        let mut detectable = [const { None }; SOURCES];
        let mut undetected_error = Tangent::<X>::zeros();
        for (index, (source, slot)) in sources.iter().zip(&mut detectable).enumerate() {
            let Some(source) = source else { continue };
            // Summed, not the total less this one: next to a far more precise source, the others would round away.
            let others = sources.iter().enumerate().filter(|(other, _)| *other != index);
            let rest_information = others
                .filter_map(|(_, other)| other.as_ref())
                .fold(StateMatrix::<X>::zeros(), |sum, other| sum + &other.information);
            let rest = inverse(&rest_information)?;
            let separation = inverse(&(inverse(&source.information)? + &rest))?;
            *slot = Some(
                separation
                    .diagonal()
                    .map(|information| (lambda.clone() / information).sqrt()),
            );
            let error = (rest - &fused)
                .diagonal()
                .map(|variance| (lambda.clone() * variance.max(T::zero())).sqrt());
            undetected_error = undetected_error.sup(&error);
        }
        Ok(Protection {
            detectable,
            undetected_error,
        })
    }
}

/// The estimates as offsets from the first one and informations, all in its tangent space.
fn sources<T, X, C, const SOURCES: usize>(
    estimates: &[Option<&Gaussian<X, C>>; SOURCES],
    left_out: Option<usize>,
) -> Result<[Option<Source<X>>; SOURCES], FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let taking_part = || {
        let kept = estimates
            .iter()
            .enumerate()
            .filter(move |(index, _)| Some(*index) != left_out);
        kept.filter_map(|(index, estimate)| Some((index, (*estimate)?)))
    };
    let (_, reference) = taking_part().next().ok_or(FilterError::InvalidArgument)?;
    let mut sources = [const { None }; SOURCES];
    for (index, estimate) in taking_part() {
        let Some(slot) = sources.get_mut(index) else { continue };
        let offset = estimate.mean().boxminus(reference.mean());
        let covariance = transport_covariance(reference, estimate, &offset)?;
        *slot = Some(Source {
            information: inverse(&covariance)?,
            offset,
        });
    }
    Ok(sources)
}

/// The inverse of a symmetric positive definite matrix.
fn inverse<T: RealField, N: DimName>(
    matrix: &nalgebra::OMatrix<T, N, N>,
) -> Result<nalgebra::OMatrix<T, N, N>, FilterError>
where
    DefaultAllocator: Allocator<N, N>,
{
    if matrix.iter().any(|entry| !entry.is_finite()) {
        return Err(FilterError::NonFinite);
    }
    Cholesky::new(symmetrize(matrix))
        .map(|factor| factor.inverse())
        .ok_or(FilterError::NotPositiveDefinite)
}

/// $T$ of the estimates, without the one to leave out.
fn disagreement<T, X, const SOURCES: usize>(sources: &[Option<Source<X>>; SOURCES]) -> Result<T, FilterError>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let taking_part = || sources.iter().flatten();
    let mut total = StateMatrix::<X>::zeros();
    let mut weighted = Tangent::<X>::zeros();
    for source in taking_part() {
        total += &source.information;
        weighted += &source.information * &source.offset;
    }
    let factor = Cholesky::new(symmetrize(&total)).ok_or(FilterError::NotPositiveDefinite)?;
    let fused = factor.solve(&weighted);
    let statistic = taking_part().fold(T::zero(), |sum, source| {
        let distance = &source.offset - &fused;
        sum + (&source.information * &distance).dot(&distance)
    });
    if statistic.is_finite() {
        Ok(statistic)
    } else {
        Err(FilterError::NonFinite)
    }
}

/// The noncentrality $\lambda^*$ at which a noncentral $\chi^2$ is below the threshold with the given probability.
///
/// The probability falls as $\lambda$ grows, so it is bracketed by doubling and then halved [`HALVINGS`] times.
fn missed_noncentrality<T: RealField>(threshold: &T, dof: u32, missed_detection_rate: &T) -> Result<T, FilterError> {
    let two: T = nalgebra::convert(2.0);
    let (mut lower, mut upper) = (T::zero(), T::one());
    let mut bracketed = false;
    for _ in 0..DOUBLINGS {
        if noncentral_lower_tail(threshold, dof, &upper)? <= *missed_detection_rate {
            bracketed = true;
            break;
        }
        (lower, upper) = (upper.clone(), upper * two.clone());
    }
    if !bracketed {
        return Err(FilterError::NotConverged);
    }
    for _ in 0..HALVINGS {
        let middle = (lower.clone() + upper.clone()) / two.clone();
        if noncentral_lower_tail(threshold, dof, &middle)? <= *missed_detection_rate {
            upper = middle;
        } else {
            lower = middle;
        }
    }
    Ok(upper)
}

/// Doublings of the bracket in [`missed_noncentrality`]: up to $\lambda = 1024$, where $e^{-\lambda/2}$ is still a number.
const DOUBLINGS: u32 = 11;
/// Halvings of the bracket in [`missed_noncentrality`]: more than a `f64` has digits.
const HALVINGS: u32 = 60;

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix3, SMatrix, SVector, U2, Vector1, Vector2, Vector3};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::{FaultDetector, Verdict, missed_noncentrality};
    use crate::FilterError;
    use crate::consistency::{RunningMean, chi_squared_bounds, chi_squared_quantile, nees};
    use crate::covariance::{Covariance, Dense};
    use crate::federated::Federated;
    use crate::gaussian::Gaussian;
    use crate::manifold::Manifold;
    use crate::manifold::so2::So2;
    use crate::model::{LinearMeasurement, LinearProcess, standard_normal};
    use crate::test_models::Attitude;

    type Estimate = Gaussian<Vector2<f64>, Dense<f64, U2>>;

    /// Against mpmath, 30 digits.
    #[test]
    fn the_missed_noncentrality_matches_references() {
        for (false_alarm, missed, dof, expected) in [
            (1e-3, 1e-2, 4, 40.144_683_266_608_57),
            (1e-5, 1e-3, 2, 60.956_844_173_352_22),
            (1e-3, 1e-2, 2, 35.247_253_320_479_57),
        ] {
            let threshold: f64 = chi_squared_quantile(1.0 - false_alarm, dof).unwrap();
            let lambda = missed_noncentrality(&threshold, dof, &missed).unwrap();
            assert!((lambda - expected).abs() < 1e-7 * expected, "{dof}: {lambda}");
        }
    }

    fn covariances() -> [Matrix2<f64>; 3] {
        [
            Matrix2::new(1.0, 0.3, 0.3, 2.0),
            Matrix2::new(4.0, -1.0, -1.0, 1.0),
            Matrix2::new(0.5, 0.0, 0.0, 3.0),
        ]
    }

    /// Independent estimates of the origin with the given covariances, the first with an offset.
    fn draw(rng: &mut Pcg64Mcg, offset: Vector2<f64>) -> [Estimate; 3] {
        let mut offset = Some(offset);
        covariances().map(|covariance| {
            let noise = Vector2::new(standard_normal::<f64, _>(rng), standard_normal::<f64, _>(rng));
            let root = covariance.cholesky().unwrap().l();
            let mean = root * noise + offset.take().unwrap_or_else(Vector2::zeros);
            Gaussian::new(mean, Dense::new(covariance).unwrap()).unwrap()
        })
    }

    /// The share of comparisons with each verdict: no fault, the first excluded, anything else.
    fn shares(detector: &FaultDetector<Vector2<f64>, 3>, offset: Vector2<f64>, seed: u128) -> [f64; 3] {
        let mut rng = Pcg64Mcg::new(seed);
        let mut counts = [0.0_f64; 3];
        let trials = 20_000;
        for _ in 0..trials {
            let estimates = draw(&mut rng, offset);
            let verdict = detector.check(&estimates.each_ref().map(Some)).unwrap().verdict();
            let [sound, found, other] = &mut counts;
            *match verdict {
                Verdict::NoFault => sound,
                Verdict::Excluded(0) => found,
                _ => other,
            } += 1.0;
        }
        counts.map(|count| count / f64::from(trials))
    }

    #[test]
    fn sound_estimates_raise_alarms_at_the_stated_rate() {
        let detector = FaultDetector::new(0.05, 0.1).unwrap();
        let [sound, _, _] = shares(&detector, Vector2::zeros(), 1);
        // 20 000 trials: three standard deviations are 0.0046.
        assert!((1.0 - sound - 0.05).abs() < 0.005, "{}", 1.0 - sound);
    }

    #[test]
    fn a_fault_of_the_detectable_size_is_missed_at_the_stated_rate() {
        let detector = FaultDetector::new(0.05, 0.1).unwrap();
        let estimates = draw(&mut Pcg64Mcg::new(2), Vector2::zeros());
        let protection = detector.protection(&estimates.each_ref().map(Some)).unwrap();
        let detectable = *protection.detectable(0).unwrap();
        for offset in [Vector2::new(detectable.x, 0.0), Vector2::new(0.0, -detectable.y)] {
            let [missed, found, _] = shares(&detector, offset, 3);
            // 20 000 trials: three standard deviations are 0.0064.
            assert!((missed - 0.1).abs() < 0.007, "missed {missed}");
            // Detected is not yet placed: at this size, more than one estimate can often explain it.
            assert!(found > 0.3, "found {found}");
        }
        // Half of it is missed far more often, and ten times as much never. Then it is the first that is left out.
        let [missed, _, _] = shares(&detector, Vector2::new(detectable.x / 2.0, 0.0), 4);
        assert!(missed > 0.5, "{missed}");
        let [missed, found, _] = shares(&detector, Vector2::new(detectable.x * 10.0, 0.0), 5);
        assert!(missed == 0.0 && found > 0.94, "{missed} {found}");
    }

    proptest! {
        /// An offset at the edge of what is detectable, in any direction, moves the fused estimate by no more than
        /// the protection says, and one along the worst direction by as much.
        #[test]
        fn an_undetectable_offset_moves_the_fusion_within_the_protection(angle in 0.0..core::f64::consts::TAU) {
            let detector = FaultDetector::<Vector2<f64>, 3>::new(1e-3, 1e-2)?;
            let estimates = draw(&mut Pcg64Mcg::new(6), Vector2::zeros());
            let protection = detector.protection(&estimates.each_ref().map(Some))?;
            let threshold: f64 = chi_squared_quantile(1.0 - 1e-3, 4)?;
            let lambda = missed_noncentrality(&threshold, 4, &1e-2)?;
            let informations = covariances().map(|covariance| covariance.try_inverse().unwrap());
            let fused = informations.iter().sum::<Matrix2<f64>>().try_inverse().unwrap();
            for (index, information) in informations.iter().enumerate() {
                let rest = (fused.try_inverse().unwrap() - information).try_inverse().unwrap();
                let separation = (covariances()[index] + rest).try_inverse().unwrap();
                let direction = Vector2::new(angle.cos(), angle.sin());
                let offset = direction * (lambda / (separation * direction).dot(&direction)).sqrt();
                let moved = fused * information * offset;
                let bound = protection.undetected_error();
                prop_assert!(moved.x.abs() <= bound.x * (1.0 + 1e-9) && moved.y.abs() <= bound.y * (1.0 + 1e-9));
            }
        }

        /// The disagreement of all is that of the rest plus the distance of the one from the rest.
        #[test]
        fn leaving_one_out_takes_its_separation_away(means in prop::array::uniform3(prop::array::uniform2(-3.0..3.0_f64))) {
            let mut means = means.into_iter().map(Vector2::from);
            let estimates = covariances()
                .map(|covariance| Gaussian::new(means.next().unwrap(), Dense::new(covariance).unwrap()).unwrap());
            let all = super::disagreement(&super::sources(&estimates.each_ref().map(Some), None)?)?;
            let [first, second, third] = &estimates;
            let rest = super::disagreement(&super::sources(&estimates.each_ref().map(Some), Some(0))?)?;
            let rest_information = covariances()[1].try_inverse().unwrap() + covariances()[2].try_inverse().unwrap();
            let rest_covariance = rest_information.try_inverse().unwrap();
            let rest_mean = rest_covariance
                * (covariances()[1].try_inverse().unwrap() * second.mean()
                    + covariances()[2].try_inverse().unwrap() * third.mean());
            let distance = first.mean() - rest_mean;
            let separation = ((covariances()[0] + rest_covariance).try_inverse().unwrap() * distance).dot(&distance);
            prop_assert!((all - rest - separation).abs() < 1e-9 * (1.0 + all));
        }
    }

    #[test]
    fn too_few_to_tell() {
        let detector = FaultDetector::<Vector2<f64>, 3>::new(1e-3, 1e-2).unwrap();
        let unit = Dense::new(Matrix2::identity()).unwrap();
        let near = Gaussian::new(Vector2::zeros(), unit.clone()).unwrap();
        let far = Gaussian::new(Vector2::new(30.0, 0.0), unit).unwrap();

        let two = detector.check(&[Some(&near), None, Some(&far)]).unwrap();
        assert_eq!(two.verdict(), Verdict::Unidentified);
        assert!(two.statistic() > two.threshold());
        let one = detector.check(&[None, Some(&far), None]).unwrap();
        assert_eq!((one.verdict(), one.statistic()), (Verdict::Unchecked, 0.0));
        assert_eq!(
            detector.check::<Dense<f64, U2>>(&[None, None, None]).unwrap_err(),
            FilterError::InvalidArgument
        );
        assert_eq!(
            detector.protection(&[None, Some(&far), None]).unwrap_err(),
            FilterError::InvalidArgument
        );
        // The place in the array is the index, whatever is missing before it.
        let third = detector.check(&[Some(&near), Some(&near), Some(&far)]).unwrap();
        assert_eq!(third.verdict(), Verdict::Excluded(2));
        let protection = detector.protection(&[Some(&near), None, Some(&far)]).unwrap();
        assert!(protection.detectable(1).is_none() && protection.detectable(2).is_some());
        assert!(protection.detectable(3).is_none());
    }

    #[test]
    fn two_faults_are_not_told_apart() {
        let detector = FaultDetector::<Vector1<f64>, 4>::new(1e-3, 1e-2).unwrap();
        let unit = Dense::new(Matrix1::new(1.0)).unwrap();
        let estimates = [0.0, 0.5, 40.0, -40.0].map(|mean| Gaussian::new(Vector1::new(mean), unit.clone()).unwrap());
        let check = detector.check(&estimates.each_ref().map(Some)).unwrap();
        assert_eq!(check.verdict(), Verdict::Unidentified);
    }

    /// The test is for one fault. Two faulty estimates that agree pass as the sound ones.
    #[test]
    fn two_faults_that_agree_have_the_sound_one_left_out() {
        let detector = FaultDetector::<Vector1<f64>, 3>::new(1e-3, 1e-2).unwrap();
        let unit = Dense::new(Matrix1::new(1.0)).unwrap();
        let estimates = [0.0, 20.0, 20.0].map(|mean| Gaussian::new(Vector1::new(mean), unit.clone()).unwrap());
        let check = detector.check(&estimates.each_ref().map(Some)).unwrap();
        assert_eq!(check.verdict(), Verdict::Excluded(0));
    }

    /// Two headings on either side of ±180° are 2° apart, wherever the faulty third one stands in the list.
    #[test]
    fn the_rest_is_compared_at_one_of_its_own() {
        let detector = FaultDetector::<So2<f64>, 3>::new(1e-3, 1e-2).unwrap();
        let degree = core::f64::consts::PI / 180.0;
        let heading = |degrees: f64| {
            let variance = Dense::new(Matrix1::new(degree * degree)).unwrap();
            Gaussian::new(So2::from_radians(degrees * degree), variance).unwrap()
        };
        let (faulty, sound) = (heading(0.0), [heading(179.0), heading(-179.0)]);
        for place in 0..3 {
            let mut estimates = [None; 3];
            estimates[place] = Some(&faulty);
            estimates[(place + 1) % 3] = Some(&sound[0]);
            estimates[(place + 2) % 3] = Some(&sound[1]);
            assert_eq!(detector.check(&estimates).unwrap().verdict(), Verdict::Excluded(place));
        }
    }

    /// Next to a source that is 10^8 times as precise, the other one must not round away.
    #[test]
    fn protection_with_sources_of_very_different_precision() {
        let detector = FaultDetector::<Vector1<f32>, 2>::new(1e-3, 1e-2).unwrap();
        let estimates = [1e-8_f32, 1.0]
            .map(|variance| Gaussian::new(Vector1::new(0.0), Dense::new(Matrix1::new(variance)).unwrap()).unwrap());
        let estimates = estimates.each_ref().map(Some);
        assert_eq!(detector.check(&estimates).unwrap().verdict(), Verdict::NoFault);
        let protection = detector.protection(&estimates).unwrap();
        // Either is told from the other by their difference, whose variance is 1.
        let expected = missed_noncentrality(&chi_squared_quantile(1.0 - 1e-3_f32, 1).unwrap(), 1, &1e-2)
            .unwrap()
            .sqrt();
        for source in 0..2 {
            let detectable = protection.detectable(source).unwrap().x;
            assert!(
                (detectable - expected).abs() < 1e-3 * expected,
                "{detectable} {expected}"
            );
        }
    }

    /// In `f32`, the first Poisson weight of this noncentrality is zero. The reference is from mpmath.
    #[test]
    fn protection_in_single_precision_at_a_tiny_false_alarm_rate() {
        let detector = FaultDetector::<Vector1<f32>, 2>::new(1e-38, 0.01).unwrap();
        let unit = Dense::new(Matrix1::new(1.0_f32)).unwrap();
        let estimates = [0.0, 0.0].map(|mean| Gaussian::new(Vector1::new(mean), unit.clone()).unwrap());
        let protection = detector.protection(&estimates.each_ref().map(Some)).unwrap();
        let detectable = protection.detectable(0).unwrap().x;
        assert!((detectable - 21.697).abs() < 0.05, "{detectable}");
    }

    #[test]
    fn rates_out_of_range_are_refused() {
        for (false_alarm, missed) in [(0.0, 0.1), (1.0, 0.1), (0.1, 0.0), (0.1, 1.0), (f64::NAN, 0.1)] {
            let detector = FaultDetector::<Vector2<f64>, 3>::new(false_alarm, missed);
            assert_eq!(detector.unwrap_err(), FilterError::InvalidArgument);
        }
        let detector = FaultDetector::<Vector2<f64>, 3>::new(0.1, 1e-15);
        assert_eq!(detector.unwrap_err(), FilterError::InvalidArgument);
        // A false alarm in 10^30 comparisons can be asked for.
        assert!(FaultDetector::<Vector2<f64>, 3>::new(1e-30, 0.1).is_ok());
    }

    #[test]
    fn on_a_manifold() {
        let detector = FaultDetector::<Attitude<f64>, 3>::new(1e-3, 1e-2).unwrap();
        let level = Attitude::<f64>::identity().boxplus(&Vector3::new(0.5, -0.4, 2.0));
        let small = Dense::new(Matrix3::identity() * 1e-4).unwrap();
        let near = |tilt: f64| Gaussian::new(level.boxplus(&Vector3::new(tilt, 0.0, 0.0)), small.clone()).unwrap();
        let estimates = [near(0.005), near(0.2), near(-0.004)];
        assert_eq!(
            detector.check(&estimates.each_ref().map(Some)).unwrap().verdict(),
            Verdict::Excluded(1)
        );
        let agreeing = [near(0.005), near(0.0), near(-0.004)];
        assert_eq!(
            detector.check(&agreeing.each_ref().map(Some)).unwrap().verdict(),
            Verdict::NoFault
        );
    }

    /// What a run of the slow fault gave.
    struct Run {
        /// The local filter that was left out, and in which round.
        excluded: Option<(usize, u32)>,
        /// Comparisons that reported a fault before there was one.
        false_alarms: u32,
        /// The NEES of the master at the end.
        nees: f64,
        /// The largest error of the master's position during the run.
        worst_error: f64,
    }

    /// Three local filters with a position sensor each, on a target with a constant velocity. From round 30 on, the
    /// second sensor drifts by 0.3 a round, which no gate on its own filter would see. The detector looks at the local
    /// filters after every round.
    fn slow_fault(seed: u128, drift: f64) -> Run {
        let motion: LinearProcess<f64, U2, nalgebra::U0> = LinearProcess::new(
            Matrix2::new(1.0, 1.0, 0.0, 1.0),
            SMatrix::zeros(),
            Matrix2::new(0.25, 0.5, 0.5, 1.0) * 0.01,
        )
        .unwrap();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(1.0)).unwrap();
        let detector = FaultDetector::<Vector2<f64>, 3>::new(1e-4, 1e-2).unwrap();
        let mut rng = Pcg64Mcg::new(seed);
        let mut normal = move || standard_normal::<f64, _>(&mut rng);
        let prior = Dense::new(Matrix2::identity() * 4.0).unwrap();
        let mut truth = Vector2::new(2.0 * normal(), 2.0 * normal());
        let mut federated = Federated::<_, _, 3>::new(Vector2::zeros(), &prior).unwrap();
        let mut run = Run {
            excluded: None,
            false_alarms: 0,
            nees: 0.0,
            worst_error: 0.0,
        };
        for round in 1..=120_u32 {
            truth = motion.transition_matrix() * truth + Vector2::new(0.5, 1.0) * (0.1 * normal());
            federated.predict(&motion, &SVector::zeros()).unwrap();
            for index in 0..3 {
                if !federated.takes_part(index) {
                    continue;
                }
                let fault = if index == 1 {
                    drift * f64::from(round.saturating_sub(30))
                } else {
                    0.0
                };
                let reading = Vector1::new(truth.x + normal() + fault);
                federated.update(index, &sensor, &reading).unwrap();
            }
            match detector.check(&federated.sources()).unwrap().verdict() {
                Verdict::Excluded(index) => {
                    federated.take_out(index).unwrap();
                    run.excluded.get_or_insert((index, round));
                    if round <= 30 {
                        run.false_alarms = run.false_alarms.saturating_add(1);
                    }
                }
                Verdict::Unidentified if round <= 30 => run.false_alarms = run.false_alarms.saturating_add(1),
                _ => {}
            }
            let master = federated.fuse().unwrap();
            run.worst_error = run.worst_error.max((master.mean().x - truth.x).abs());
            run.nees = nees(master.mean(), &master.covariance().dense(), &truth).unwrap();
        }
        run
    }

    #[test]
    fn a_slow_fault_in_one_of_three_is_found_and_left_out() {
        let runs = 200_u32;
        let mut mean_nees = RunningMean::new();
        let (mut found, mut false_alarms, mut worst_error) = (0, 0, 0.0_f64);
        for seed in 0..runs {
            let run = slow_fault(u128::from(seed) * 2 + 169, 0.3);
            if matches!(run.excluded, Some((1, round)) if round > 30) {
                found += 1;
            }
            false_alarms += run.false_alarms;
            worst_error = worst_error.max(run.worst_error);
            mean_nees.update(run.nees).unwrap();
        }
        assert_eq!(found, runs, "found in {found} of {runs} runs");
        // 6000 comparisons of sound filters at a rate of 1e-4, of filters that claim more than their share.
        assert!(false_alarms <= 2, "{false_alarms} false alarms");
        // The estimate stays consistent: no more sure of itself than it may be, at the end and on the way.
        let (_, upper) = chi_squared_bounds(runs, 2, 0.999).unwrap();
        assert!(mean_nees.mean().unwrap() < upper, "NEES {}", mean_nees.mean().unwrap());
        assert!(worst_error < 3.0, "worst error {worst_error}");
    }

    #[test]
    fn without_a_fault_nothing_is_left_out() {
        let excluded = (0..200_u32)
            .filter(|seed| slow_fault(u128::from(*seed) * 2 + 1691, 0.0).excluded.is_some())
            .count();
        // 24 000 comparisons at a rate of 1e-4 or less.
        assert!(excluded <= 3, "{excluded}");
    }
}
