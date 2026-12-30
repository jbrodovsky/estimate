//! A federated filter: several local filters with sensors of their own, and a master that combines them.
//!
//! One filter that gets every sensor is the best there is, as long as every sensor is sound. Once one of them goes wrong, its
//! measurements are in the estimate, and can't be taken out again. A federated filter (Carlson, 1990) gives each sensor, or
//! group of sensors, a local filter of its own. The master combines what the locals know. A local filter that goes wrong is left
//! out, and the others have never seen its measurements.
//!
//! [`Federated`] holds the local filters. See there for the ways of sharing information and for what each one costs.
//!
//! # Examples
//!
//! Two thermometers in one room. With full sharing, the master is the filter that has both:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::{Covariance, Dense};
//! use estimate::federated::Federated;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, Vector1};
//!
//! let room = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.5))?;
//! let coarse = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(4.0))?;
//! let fine = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.25))?;
//! let no_input = Vector1::zeros();
//!
//! let start = Dense::new(Matrix1::new(9.0))?;
//! let mut central = Kf::new(Vector1::new(20.0_f64), start.clone())?;
//! let mut federated = Federated::<_, _, 2>::new(Vector1::new(20.0_f64), &start)?;
//! for (first, second) in [(21.5, 20.4), (19.0, 20.8), (22.1, 21.0)] {
//!     central.predict(&room, &no_input)?;
//!     central.update(&coarse, &Vector1::new(first))?;
//!     central.update(&fine, &Vector1::new(second))?;
//!
//!     federated.predict(&room, &no_input)?;
//!     federated.update(0, &coarse, &Vector1::new(first))?;
//!     federated.update(1, &fine, &Vector1::new(second))?;
//!     let master = federated.share()?;
//!
//!     assert!((master.mean() - central.belief().mean()).norm() < 1e-12);
//!     assert!((master.covariance().dense() - central.belief().covariance().dense()).norm() < 1e-12);
//! }
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, OMatrix, RealField};

use crate::FilterError;
use crate::covariance::{Covariance, all_finite, symmetrize};
use crate::filter::{Filter, Predict, Update};
use crate::gaussian::{Gaussian, GaussianReport, KalmanFilter, reset_covariance, transport_covariance};
use crate::manifold::{Manifold, Tangent};
use crate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, ProcessModel, StateMatrix,
};

/// `LOCALS` Kalman filters of the same state, each with sensors of its own, and the master that combines them.
///
/// All local filters predict with the same process model, so their errors are correlated, and adding up what they know would
/// count the common part once for each. Carlson's remedy is to split it: of $n$ local filters, each gets $1/n$ of the information
/// at the start and of that in the process, which is $n$ times the covariance. Then the parts add up to the whole,
/// and the master is a sum of informations:
///
/// ```math
/// P_i(0) = n P_0, \qquad Q_i = n Q, \qquad
/// P_m^{-1} = \sum_i P_i^{-1}, \qquad P_m^{-1} x_m = \sum_i P_i^{-1} x_i
/// ```
///
/// # Ways of sharing
///
/// [`fuse`](Federated::fuse) computes the master and changes nothing. [`share`](Federated::share) also gives its result back to
/// the local filters: each restarts from $x_m$ with $n P_m$. How often to share is the choice that the literature names:
///
/// | Sharing | Call | The master | A fault in one local filter |
/// |---|---|---|---|
/// | none ("no reset") | [`fuse`](Federated::fuse) only | too cautious, never too sure: each local filter knows only its own sensors | stays in that one, and is gone when it is [taken out](Federated::take_out) |
/// | at a reset | [`share`](Federated::share) now and then | between the two | has reached the others if it began before the last sharing |
/// | always ("fusion reset") | [`share`](Federated::share) after each round of updates | for a linear model, the central filter within rounding | reaches all at the next sharing, so it has to be found before |
///
/// So sharing buys accuracy with fault tolerance. Before sharing, look at the local filters, and take out one that disagrees.
///
/// # A round
///
/// [`predict`](Federated::predict) all, [`update`](Federated::update) each local filter with its own sensors, in any order and any
/// number of times, then `fuse` or `share`. A sensor must go to one local filter only, or its measurement counts more than once.
///
/// # On a manifold
///
/// The covariances of the local filters live in tangent spaces at their own means. They are moved to that of the first, and the
/// result to that of the master's mean, to first order as in an EKF.
///
/// # What it doesn't do
///
/// - Find the faulty local filter. That is for the caller, by comparing them.
/// - Other shares than equal ones.
/// - Leave [considered](crate::covariance::Considered) states alone. The local filters do, and keep their marks through a
///   sharing. But the sum of the master treats every state as estimated, so it can move a considered one.
/// - Local filters with fewer states than the master, or of another kind than [`KalmanFilter`].
///
/// # Examples
///
/// See the [module docs](self).
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::federated::Federated;
/// use estimate::nalgebra::{Matrix1, Vector1};
///
/// let federated = Federated::<_, _, 4>::new(Vector1::new(1.0_f64), &Dense::new(Matrix1::new(2.0))?)?;
/// // Each local filter starts with a quarter of what is known.
/// let first = federated.local(0).map(|local| local.covariance().dense().x);
/// assert_eq!(first, Some(8.0));
/// assert!((federated.fuse()?.covariance().dense().x - 2.0).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Federated<X, C, const LOCALS: usize> {
    /// The local filters. One that was taken out keeps its last belief.
    locals: [KalmanFilter<X, C>; LOCALS],
    /// Which of them take part.
    active: [bool; LOCALS],
}

impl<T, X, C, const LOCALS: usize> Federated<X, C, LOCALS>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    C: Covariance<T, X::Dim>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// Local filters that all start from the prior $\mathcal{N}(x_0, P_0)$, each with its share of it.
    ///
    /// # Arguments
    ///
    /// * `mean` - The prior mean $x_0$.
    /// * `covariance` - The prior covariance $P_0$ of the whole. Each local filter gets `LOCALS` times as much.
    ///
    /// # Returns
    ///
    /// The federated filter, with all local filters taking part and the covariance reset off.
    ///
    /// # Errors
    ///
    /// Those of [`KalmanFilter::new`] and [`Covariance::with_dense`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let federated = Federated::<_, _, 3>::new(Vector2::new(0.0_f64, 1.0), &Dense::new(Matrix2::identity())?)?;
    /// assert_eq!(federated.taking_part(), 3);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mean: X, covariance: &C) -> Result<Self, FilterError> {
        let active = [true; LOCALS];
        let local = Self::local_with_share(mean, covariance, count(&active), false)?;
        Ok(Self {
            locals: core::array::from_fn(|_| local.clone()),
            active,
        })
    }

    /// A local filter at `mean` with its share of `covariance`: `sharers` times as much.
    fn local_with_share(
        mean: X,
        covariance: &C,
        sharers: T,
        covariance_reset: bool,
    ) -> Result<KalmanFilter<X, C>, FilterError> {
        let share = covariance.with_dense(covariance.dense() * sharers)?;
        Ok(KalmanFilter::new(mean, share)?.with_covariance_reset(covariance_reset))
    }

    /// Turns the [covariance reset](KalmanFilter::with_covariance_reset) of all local filters on or off.
    ///
    /// # Arguments
    ///
    /// * `enabled` - Whether the local filters reset their covariance after each update.
    ///
    /// # Returns
    ///
    /// The federated filter, with the setting applied.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::manifold::so3::{Right, So3};
    /// use estimate::nalgebra::Matrix3;
    ///
    /// let level: So3<f64, Right> = So3::identity();
    /// let federated = Federated::<_, _, 2>::new(level, &Dense::new(Matrix3::identity())?)?.with_covariance_reset(true);
    /// assert!(federated.covariance_reset());
    /// # Ok::<(), FilterError>(())
    /// ```
    #[must_use]
    pub fn with_covariance_reset(mut self, enabled: bool) -> Self {
        self.locals = self.locals.map(|local| local.with_covariance_reset(enabled));
        self
    }

    /// Whether the covariance reset of the local filters is on.
    ///
    /// # Returns
    ///
    /// `true` if their updates apply $P \leftarrow G P G^\top$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let federated = Federated::<_, _, 2>::new(Vector1::new(3.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// assert!(!federated.covariance_reset());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn covariance_reset(&self) -> bool {
        self.locals.first().is_some_and(KalmanFilter::covariance_reset)
    }

    /// One of the local filters.
    ///
    /// # Arguments
    ///
    /// * `index` - Which one, from 0.
    ///
    /// # Returns
    ///
    /// Its belief, or `None` if there are not so many. One that was taken out has the belief it had then.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let federated = Federated::<_, _, 2>::new(Vector1::new(3.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// assert_eq!(federated.local(1).map(|local| local.mean().x), Some(3.0));
    /// assert!(federated.local(2).is_none());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn local(&self, index: usize) -> Option<&Gaussian<X, C>> {
        self.locals.get(index).map(Filter::belief)
    }

    /// Whether a local filter takes part.
    ///
    /// # Arguments
    ///
    /// * `index` - Which one, from 0.
    ///
    /// # Returns
    ///
    /// `false` if it was taken out, or if there are not so many.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let mut federated = Federated::<_, _, 2>::new(Vector1::new(3.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// federated.take_out(0)?;
    /// assert!(!federated.takes_part(0) && federated.takes_part(1) && !federated.takes_part(2));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn takes_part(&self, index: usize) -> bool {
        self.active.get(index).is_some_and(|active| *active)
    }

    /// How many local filters take part.
    ///
    /// # Returns
    ///
    /// Their number $n$, at most `LOCALS`.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let mut federated = Federated::<_, _, 3>::new(Vector1::new(3.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// federated.take_out(1)?;
    /// assert_eq!(federated.taking_part(), 2);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn taking_part(&self) -> usize {
        self.active.iter().filter(|active| **active).count()
    }

    /// The beliefs of the local filters that take part, each in its place.
    ///
    /// It is what a [`FaultDetector`](crate::exclusion::FaultDetector) compares.
    ///
    /// # Returns
    ///
    /// For each local filter its belief, or `None` if it was taken out.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::exclusion::{FaultDetector, Verdict};
    /// use estimate::federated::Federated;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01))?;
    /// let mut federated = Federated::<_, _, 3>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// let detector = FaultDetector::new(1e-3, 1e-2)?;
    /// federated.update(0, &sensor, &Vector1::new(0.1))?;
    /// federated.update(1, &sensor, &Vector1::new(-0.1))?;
    /// federated.update(2, &sensor, &Vector1::new(5.0))?;
    /// let verdict = detector.check(&federated.sources())?.verdict();
    /// assert_eq!(verdict, Verdict::Excluded(2));
    /// federated.take_out(2)?;
    /// assert!(federated.sources().iter().filter(|source| source.is_some()).count() == 2);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn sources(&self) -> [Option<&Gaussian<X, C>>; LOCALS] {
        let mut sharers = self.locals.iter().zip(&self.active);
        core::array::from_fn(|_| {
            sharers
                .next()
                .and_then(|(local, active)| active.then_some(local.belief()))
        })
    }

    /// The local filters that take part.
    fn sharers(&self) -> impl Iterator<Item = &KalmanFilter<X, C>> {
        self.locals
            .iter()
            .zip(&self.active)
            .filter_map(|(local, active)| active.then_some(local))
    }

    /// Predicts with every local filter that takes part.
    ///
    /// Each gets its share of the process noise, $Q_i = n Q$.
    ///
    /// # Arguments
    ///
    /// * `model` - The process model of the whole, with the whole $Q$.
    /// * `input` - Its input.
    ///
    /// # Returns
    ///
    /// `Ok(())` once all have predicted.
    ///
    /// # Errors
    ///
    /// Those of [`KalmanFilter`]'s `predict`. Then no local filter has changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::federated::Federated;
    /// use estimate::model::LinearProcess;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let walk = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(1.0), Matrix1::new(0.5))?;
    /// let mut federated = Federated::<_, _, 2>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// federated.predict(&walk, &Vector1::new(3.0))?;
    /// // Twice the prior and twice the noise in each, and the master has the whole.
    /// assert_eq!(federated.local(0).map(|local| local.covariance().dense().x), Some(3.0));
    /// let master = federated.fuse()?;
    /// assert!((master.mean().x - 3.0).abs() < 1e-12 && (master.covariance().dense().x - 1.5).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn predict<P>(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError>
    where
        P: GaussianProcess<X> + LinearizeProcess<X>,
    {
        let shared = Shared {
            model,
            sharers: count::<T, LOCALS>(&self.active),
        };
        let mut locals = self.locals.clone();
        for (local, active) in locals.iter_mut().zip(&self.active) {
            if *active {
                local.predict(&shared, input)?;
            }
        }
        self.locals = locals;
        Ok(())
    }

    /// Updates one local filter with a measurement of one of its sensors.
    ///
    /// # Arguments
    ///
    /// * `index` - Which local filter, from 0.
    /// * `sensor` - The measurement model.
    /// * `measurement` - The measurement.
    ///
    /// # Returns
    ///
    /// The report of that filter's update. Its innovation is against the local filter, which knows less than the master.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if there is no such local filter or it was taken out, and those of [`KalmanFilter`]'s
    /// `update`. Then nothing has changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(2.0))?;
    /// let mut federated = Federated::<_, _, 2>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// let report = federated.update(1, &sensor, &Vector1::new(1.0))?;
    /// assert_eq!(report.innovation().x, 1.0);
    /// // Only that local filter has moved.
    /// assert_eq!(federated.local(0).map(|local| local.mean().x), Some(0.0));
    /// assert_eq!(federated.local(1).map(|local| local.mean().x), Some(0.5));
    /// assert_eq!(federated.update(2, &sensor, &Vector1::new(1.0)), Err(FilterError::InvalidArgument));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update<H>(
        &mut self,
        index: usize,
        sensor: &H,
        measurement: &H::Z,
    ) -> Result<GaussianReport<T, <H::Z as Manifold>::Dim>, FilterError>
    where
        H: GaussianMeasurement<X> + LinearizeMeasurement<X>,
        DefaultAllocator: Allocator<<H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, X::Dim>
            + Allocator<X::Dim, <H::Z as Manifold>::Dim>,
    {
        if !self.takes_part(index) {
            return Err(FilterError::InvalidArgument);
        }
        let local = self.locals.get_mut(index).ok_or(FilterError::InvalidArgument)?;
        local.update(sensor, measurement)
    }

    /// The master: what the local filters that take part know together.
    ///
    /// ```math
    /// P_m^{-1} = \sum_i P_i^{-1}, \qquad
    /// x_m = x_1 \boxplus P_m \sum_i P_i^{-1} \left( x_i \boxminus x_1 \right)
    /// ```
    ///
    /// Nothing changes. It costs a Cholesky factorization and an inverse per local filter.
    ///
    /// # Returns
    ///
    /// The belief $\mathcal{N}(x_m, P_m)$ of the master.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if no local filter takes part, [`FilterError::NotPositiveDefinite`] if a covariance
    /// has no Cholesky factor, as when part of the state is known exactly, and [`FilterError::NonFinite`] if the sum of
    /// the inverse covariances isn't finite, as with variances so small that their inverses add up to more than the
    /// largest number.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::federated::Federated;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(2.0))?;
    /// let mut federated = Federated::<_, _, 2>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// federated.update(1, &sensor, &Vector1::new(1.0))?;
    /// let master = federated.fuse()?;
    /// // What one filter would make of that reading: a gain of 1/3.
    /// assert!((master.mean().x - 1.0 / 3.0).abs() < 1e-12);
    /// assert!((master.covariance().dense().x - 2.0 / 3.0).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn fuse(&self) -> Result<Gaussian<X, C>, FilterError> {
        let reference = self.sharers().next().ok_or(FilterError::InvalidArgument)?.belief();
        let mut information = StateMatrix::<X>::zeros();
        let mut weighted_offsets = Tangent::<X>::zeros();
        for local in self.sharers().map(Filter::belief) {
            let offset = local.mean().boxminus(reference.mean());
            let covariance = symmetrize(&transport_covariance(reference, local, &offset)?);
            let factor = Cholesky::new(covariance).ok_or(FilterError::NotPositiveDefinite)?;
            information += factor.inverse();
            weighted_offsets += factor.solve(&offset);
        }
        // Each term can be finite and their sum not, as with variances near the smallest number.
        let information = all_finite(information)?;
        let weighted_offsets = all_finite(weighted_offsets)?;
        let factor = Cholesky::new(symmetrize(&information)).ok_or(FilterError::NotPositiveDefinite)?;
        let mean = reference.mean().boxplus(&factor.solve(&weighted_offsets));
        let mut covariance = reference.covariance().with_dense(factor.inverse())?;
        reset_covariance(reference.mean(), &mean, &mut covariance)?;
        Gaussian::new(mean, covariance)
    }

    /// Computes the master and gives its belief back to the local filters.
    ///
    /// Each local filter that takes part restarts from $x_m$ with its share $n P_m$. So they all know what any of them
    /// knew, a fault included.
    ///
    /// # Returns
    ///
    /// The belief of the master, as from [`fuse`](Federated::fuse).
    ///
    /// # Errors
    ///
    /// Those of [`fuse`](Federated::fuse). Then nothing has changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::federated::Federated;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(2.0))?;
    /// let mut federated = Federated::<_, _, 2>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// federated.update(1, &sensor, &Vector1::new(1.0))?;
    /// let master = federated.share()?;
    /// // The filter that had no reading now has half of what the master knows.
    /// assert_eq!(federated.local(0).map(|local| local.mean()), Some(master.mean()));
    /// let share = federated.local(0).map(|local| local.covariance().dense().x);
    /// assert_eq!(share, Some(2.0 * master.covariance().dense().x));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn share(&mut self) -> Result<Gaussian<X, C>, FilterError> {
        let master = self.fuse()?;
        let sharers = count::<T, LOCALS>(&self.active);
        for (local, active) in self.locals.iter_mut().zip(&self.active) {
            if *active {
                let reset = local.covariance_reset();
                *local = Self::local_with_share(master.mean().clone(), master.covariance(), sharers.clone(), reset)?;
            }
        }
        Ok(master)
    }

    /// Takes a local filter out, such as one whose sensor has failed.
    ///
    /// From now on it doesn't predict, can't be updated and has no part in the master. What it knew is lost to the master: its own
    /// measurements since the last sharing, which is the point, and its share of what all knew before, which is the price. The
    /// others go on as they are, so the master is a little too cautious until the next sharing.
    ///
    /// # Arguments
    ///
    /// * `index` - Which local filter, from 0.
    ///
    /// # Returns
    ///
    /// `Ok(())` once it is out, also if it was out before.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if there is no such local filter.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::Dense;
    /// use estimate::federated::Federated;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01))?;
    /// let mut federated = Federated::<_, _, 3>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// // A reading that is far off.
    /// federated.update(2, &sensor, &Vector1::new(500.0))?;
    /// assert!(federated.fuse()?.mean().x > 400.0);
    /// federated.take_out(2)?;
    /// assert_eq!(federated.fuse()?.mean().x, 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn take_out(&mut self, index: usize) -> Result<(), FilterError> {
        let active = self.active.get_mut(index).ok_or(FilterError::InvalidArgument)?;
        *active = false;
        Ok(())
    }

    /// Puts a local filter back, such as one whose sensor has recovered.
    ///
    /// It has nothing of its own to bring, so it gets a share of what the others know: the master is computed from those that
    /// take part, and shared among them and this one, as by [`share`](Federated::share). That is a sharing, also for a
    /// federated filter that shares nothing otherwise. It doesn't change what the master knows.
    ///
    /// # Arguments
    ///
    /// * `index` - Which local filter, from 0.
    ///
    /// # Returns
    ///
    /// The belief of the master.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if there is no such local filter, or no other one takes part, and those of
    /// [`fuse`](Federated::fuse). Then nothing has changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::federated::Federated;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let mut federated = Federated::<_, _, 3>::new(Vector1::new(0.0_f64), &Dense::new(Matrix1::new(1.0))?)?;
    /// federated.take_out(2)?;
    /// let before = federated.fuse()?.covariance().dense().x;
    /// let master = federated.put_back(2)?;
    /// assert!(federated.takes_part(2));
    /// assert!((master.covariance().dense().x - before).abs() < 1e-12);
    /// assert!((federated.fuse()?.covariance().dense().x - before).abs() < 1e-12);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn put_back(&mut self, index: usize) -> Result<Gaussian<X, C>, FilterError> {
        if index >= LOCALS {
            return Err(FilterError::InvalidArgument);
        }
        let master = self.fuse()?;
        let mut active = self.active;
        if let Some(active) = active.get_mut(index) {
            *active = true;
        }
        let sharers = count::<T, LOCALS>(&active);
        let mut locals = self.locals.clone();
        for (local, active) in locals.iter_mut().zip(&active) {
            if *active {
                let reset = local.covariance_reset();
                *local = Self::local_with_share(master.mean().clone(), master.covariance(), sharers.clone(), reset)?;
            }
        }
        self.locals = locals;
        self.active = active;
        Ok(master)
    }
}

/// How many local filters take part, as a scalar.
fn count<T: RealField, const LOCALS: usize>(active: &[bool; LOCALS]) -> T {
    active
        .iter()
        .filter(|active| **active)
        .fold(T::zero(), |sum, _| sum + T::one())
}

/// A process model for one of the local filters: the model of the whole with $Q_i = n Q$.
struct Shared<'a, P, T> {
    /// The model of the whole.
    model: &'a P,
    /// $n$.
    sharers: T,
}

impl<X, P: ProcessModel<X>, T> ProcessModel<X> for Shared<'_, P, T> {
    type Input = P::Input;
}

impl<T, X, P> GaussianProcess<X> for Shared<'_, P, T>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    P: GaussianProcess<X>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn transition(&self, state: &X, input: &P::Input) -> X {
        self.model.transition(state, input)
    }

    fn process_noise(&self, state: &X, input: &P::Input) -> StateMatrix<X> {
        self.model.process_noise(state, input) * self.sharers.clone()
    }
}

impl<T, X, P> LinearizeProcess<X> for Shared<'_, P, T>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    P: LinearizeProcess<X>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn transition_jacobian(&self, state: &X, input: &P::Input) -> Result<OMatrix<T, X::Dim, X::Dim>, FilterError> {
        self.model.transition_jacobian(state, input)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix3, SMatrix, SVector, U0, U1, U2, Vector1, Vector2, Vector3};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::Federated;
    use crate::FilterError;
    use crate::consistency::{RunningMean, chi_squared_bounds, nees};
    use crate::covariance::{Considered, Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gaussian::{Gaussian, Kf};
    use crate::manifold::Manifold;
    use crate::model::{LinearMeasurement, LinearProcess, standard_normal};
    use crate::test_models::{Attitude, Drift, Whole, covariance, perturb};

    type Motion = LinearProcess<f64, U2, U0>;
    type Sensor = LinearMeasurement<f64, U1, U2>;
    /// A round: $F$, $Q$, and for each of three sensors its row $H$, its $R$ and its reading.
    type Round = (Matrix2<f64>, Matrix2<f64>, [(Matrix1x2<f64>, f64, f64); 3]);

    fn spd() -> impl Strategy<Value = Matrix2<f64>> {
        prop::array::uniform4(-1.5..1.5_f64).prop_map(|entries| {
            let root = Matrix2::from_column_slice(&entries);
            root * root.transpose() + Matrix2::identity() * 0.05
        })
    }

    fn round() -> impl Strategy<Value = Round> {
        let sensor = (prop::array::uniform2(-2.0..2.0_f64), 0.05..2.0_f64, -5.0..5.0_f64)
            .prop_map(|(row, variance, reading)| (Matrix1x2::new(row[0], row[1]), variance, reading));
        (
            prop::array::uniform4(-1.2..1.2_f64).prop_map(|entries| Matrix2::from_column_slice(&entries)),
            spd(),
            prop::array::uniform3(sensor),
        )
    }

    fn models(round: &Round) -> (Motion, [Sensor; 3]) {
        let motion = LinearProcess::new(round.0, SMatrix::zeros(), round.1).unwrap();
        let sensors = round
            .2
            .map(|(row, variance, _)| LinearMeasurement::new(row, Matrix1::new(variance)).unwrap());
        (motion, sensors)
    }

    /// How far a belief is from that of a filter, relative to its size.
    fn distance(belief: &Gaussian<Vector2<f64>, Dense<f64, U2>>, filter: &Kf<Vector2<f64>>) -> f64 {
        let expected = filter.belief();
        let mean = (belief.mean() - expected.mean()).norm() / (1.0 + expected.mean().norm());
        let covariance = (belief.covariance().dense() - expected.covariance().dense()).norm();
        mean.max(covariance / expected.covariance().dense().norm())
    }

    proptest! {
        /// With sharing after every round, the master is the central filter.
        #[test]
        fn full_sharing_is_the_central_filter(
            mean in prop::array::uniform2(-3.0..3.0_f64),
            prior in spd(),
            rounds in prop::collection::vec(round(), 1..8),
        ) {
            let mean = Vector2::from(mean);
            let prior = Dense::new(prior)?;
            let mut central = Kf::new(mean, prior.clone())?;
            let mut federated = Federated::<_, _, 3>::new(mean, &prior)?;
            for round in &rounds {
                let (motion, sensors) = models(round);
                central.predict(&motion, &SVector::zeros())?;
                federated.predict(&motion, &SVector::zeros())?;
                for (index, (sensor, (_, _, reading))) in sensors.iter().zip(&round.2).enumerate() {
                    central.update(sensor, &Vector1::new(*reading))?;
                    federated.update(index, sensor, &Vector1::new(*reading))?;
                }
                let master = federated.share()?;
                prop_assert!(distance(&master, &central) < 1e-8, "{}", distance(&master, &central));
            }
        }

        /// After one is taken out and after it is put back, with sharing, the master is the central filter that
        /// starts from the master's belief and has the sensors that take part.
        #[test]
        fn follows_the_central_filter_of_those_that_take_part(
            prior in spd(),
            rounds in prop::collection::vec(round(), 6),
        ) {
            let prior = Dense::new(prior)?;
            let mut federated = Federated::<_, _, 3>::new(Vector2::zeros(), &prior)?;
            let mut central = Kf::new(Vector2::zeros(), prior)?;
            for (number, round) in rounds.iter().enumerate() {
                if number == 2 {
                    federated.take_out(1)?;
                    let master = federated.share()?;
                    central = Kf::new(*master.mean(), master.covariance().clone())?;
                }
                if number == 4 {
                    let master = federated.put_back(1)?;
                    prop_assert!(distance(&master, &central) < 1e-8, "putting back changed the master");
                }
                let (motion, sensors) = models(round);
                central.predict(&motion, &SVector::zeros())?;
                federated.predict(&motion, &SVector::zeros())?;
                for (index, (sensor, (_, _, reading))) in sensors.iter().zip(&round.2).enumerate() {
                    if federated.takes_part(index) {
                        central.update(sensor, &Vector1::new(*reading))?;
                        federated.update(index, sensor, &Vector1::new(*reading))?;
                    }
                }
                let master = federated.share()?;
                prop_assert!(distance(&master, &central) < 1e-8, "round {number}: {}", distance(&master, &central));
            }
        }

        /// Without sharing, the master claims no less than the central filter has, which is the least that can be had.
        #[test]
        fn without_sharing_the_master_is_cautious(prior in spd(), rounds in prop::collection::vec(round(), 1..8)) {
            let prior = Dense::new(prior)?;
            let mut central = Kf::new(Vector2::zeros(), prior.clone())?;
            let mut federated = Federated::<_, _, 3>::new(Vector2::zeros(), &prior)?;
            for round in &rounds {
                let (motion, sensors) = models(round);
                central.predict(&motion, &SVector::zeros())?;
                federated.predict(&motion, &SVector::zeros())?;
                for (index, (sensor, (_, _, reading))) in sensors.iter().zip(&round.2).enumerate() {
                    central.update(sensor, &Vector1::new(*reading))?;
                    federated.update(index, sensor, &Vector1::new(*reading))?;
                }
                let claimed = federated.fuse()?.covariance().dense();
                let least = central.belief().covariance().dense();
                let slack = (claimed - least).symmetric_eigenvalues().min();
                prop_assert!(slack > -1e-9 * claimed.norm(), "{claimed} against {least}");
            }
        }
    }

    /// The NEES of the master over many runs, with the sharing done every `period` rounds, or never for 0.
    fn master_nees(period: usize) -> f64 {
        let motion: Motion = LinearProcess::new(
            Matrix2::new(1.0, 1.0, 0.0, 1.0),
            SMatrix::zeros(),
            Matrix2::new(0.25, 0.5, 0.5, 1.0) * 0.1,
        )
        .unwrap();
        let sensors = [(1.0, 0.0, 0.5), (0.0, 1.0, 0.2), (1.0, 1.0, 1.0)]
            .map(|(position, velocity, variance)| (Matrix1x2::new(position, velocity), variance));
        let prior = Dense::new(Matrix2::identity() * 4.0).unwrap();
        let mut rng = Pcg64Mcg::new(168);
        let mut normal = move || standard_normal::<f64, _>(&mut rng);
        let mut mean_nees = RunningMean::new();
        for _ in 0..400 {
            let mut truth = Vector2::new(2.0 * normal(), 2.0 * normal());
            let mut federated = Federated::<_, _, 3>::new(Vector2::zeros(), &prior).unwrap();
            for round in 1..=20_usize {
                // The noise of the motion has rank one: an acceleration.
                truth = motion.transition_matrix() * truth + Vector2::new(0.5, 1.0) * (0.1_f64.sqrt() * normal());
                federated.predict(&motion, &SVector::zeros()).unwrap();
                for (index, (row, variance)) in sensors.iter().enumerate() {
                    let sensor = LinearMeasurement::new(*row, Matrix1::new(*variance)).unwrap();
                    let reading = row * truth + Vector1::new(variance.sqrt() * normal());
                    federated.update(index, &sensor, &reading).unwrap();
                }
                if round.checked_rem(period) == Some(0) {
                    federated.share().unwrap();
                }
            }
            let master = federated.fuse().unwrap();
            mean_nees
                .update(nees(master.mean(), &master.covariance().dense(), &truth).unwrap())
                .unwrap();
        }
        mean_nees.mean().unwrap()
    }

    /// Exact with full sharing, and never too sure with less of it.
    #[test]
    fn the_master_is_consistent_however_often_it_shares() {
        let (lower, upper) = chi_squared_bounds(400, 2, 0.999).unwrap();
        let always = master_nees(1);
        assert!((lower..=upper).contains(&always), "always: {always}");
        for period in [0, 5] {
            let nees = master_nees(period);
            assert!(nees < upper, "every {period}: {nees}");
        }
    }

    /// Local filters that agree, on a manifold: the master is where they are, with all they know together.
    #[test]
    fn agreeing_local_filters_on_a_manifold() {
        let attitude = Attitude::<f64>::identity().boxplus(&Vector3::new(0.4, -1.0, 2.0));
        let prior: Dense<f64, nalgebra::U3> =
            Dense::new(Matrix3::new(0.3, 0.1, 0.0, 0.1, 0.2, 0.0, 0.0, 0.0, 0.1)).unwrap();
        let federated = Federated::<_, _, 3>::new(attitude, &prior).unwrap();
        let master = federated.fuse().unwrap();
        assert!(master.mean().boxminus(&attitude).norm() < 1e-12);
        assert!((master.covariance().dense() - prior.dense()).norm() < 1e-9);
    }

    /// On a manifold with small errors, full sharing is close to the central filter.
    #[test]
    fn close_to_the_central_filter_on_a_manifold() {
        let start = Attitude::<f64>::identity();
        let prior = covariance::<f64, nalgebra::U3>(0.01);
        let mut central = crate::gaussian::Ekf::new(start, prior.clone())
            .unwrap()
            .with_covariance_reset(true);
        let mut federated = Federated::<_, _, 2>::new(start, &prior)
            .unwrap()
            .with_covariance_reset(true);
        let mut rng = Pcg64Mcg::new(7);
        for _ in 0..10 {
            central.predict(&Drift(1e-4), &()).unwrap();
            federated.predict(&Drift(1e-4), &()).unwrap();
            for (index, variance) in [1e-3, 4e-3].into_iter().enumerate() {
                let reading = perturb(&start, &variance, &mut rng);
                central.update(&Whole(variance), &reading).unwrap();
                federated.update(index, &Whole(variance), &reading).unwrap();
            }
            let master = federated.share().unwrap();
            let expected = central.belief();
            assert!(master.mean().boxminus(expected.mean()).norm() < 1e-5);
            let difference = (master.covariance().dense() - expected.covariance().dense()).norm();
            assert!(
                difference < 1e-3 * expected.covariance().dense().norm(),
                "{difference:e}"
            );
        }
    }

    #[test]
    fn a_considered_state_stays_considered() {
        let bias = Vector2::new(false, true);
        let prior = Considered::new(Dense::new(Matrix2::identity()).unwrap()).considering(&bias);
        let mut federated = Federated::<_, _, 2>::new(Vector2::zeros(), &prior).unwrap();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(0.1)).unwrap();
        federated.update(0, &sensor, &Vector1::new(1.0)).unwrap();
        let master = federated.share().unwrap();
        assert_eq!(master.covariance().considered(), &bias);
        assert_eq!(federated.local(1).unwrap().covariance().considered(), &bias);
        assert_eq!(federated.local(0).unwrap().mean(), master.mean());
    }

    /// Two inverses of 2.5e38 are finite in `f32`, and their sum isn't. The master must not come out with no variance.
    #[test]
    fn an_information_sum_that_overflows_is_an_error() {
        let prior = Dense::new(Matrix1::new(2e-39_f32)).unwrap();
        let mut federated = Federated::<_, _, 2>::new(Vector1::new(0.0_f32), &prior).unwrap();
        let before = federated.clone();
        assert_eq!(federated.fuse().unwrap_err(), FilterError::NonFinite);
        assert_eq!(federated.share().unwrap_err(), FilterError::NonFinite);
        assert_eq!(federated, before);
    }

    #[test]
    fn errors_change_nothing() {
        let prior = Dense::new(Matrix2::identity()).unwrap();
        let mut federated = Federated::<_, _, 2>::new(Vector2::zeros(), &prior).unwrap();
        let unchanged = federated.clone();
        let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(1.0)).unwrap();

        assert_eq!(federated.take_out(2), Err(FilterError::InvalidArgument));
        assert_eq!(federated.put_back(2).unwrap_err(), FilterError::InvalidArgument);
        assert_eq!(federated, unchanged);
        let broken: Motion =
            LinearProcess::new(Matrix2::identity() * 1e100, SMatrix::zeros(), Matrix2::identity()).unwrap();
        federated.predict(&broken, &SVector::zeros()).unwrap();
        let unchanged = federated.clone();
        assert_eq!(
            federated.predict(&broken, &SVector::zeros()),
            Err(FilterError::NonFinite)
        );
        assert_eq!(federated, unchanged);

        federated.take_out(0).unwrap();
        federated.take_out(0).unwrap();
        assert_eq!(
            federated.update(0, &sensor, &Vector1::new(1.0)).unwrap_err(),
            FilterError::InvalidArgument
        );
        federated.take_out(1).unwrap();
        assert_eq!(federated.fuse().unwrap_err(), FilterError::InvalidArgument);
        assert_eq!(federated.share().unwrap_err(), FilterError::InvalidArgument);
        assert_eq!(federated.put_back(0).unwrap_err(), FilterError::InvalidArgument);
        assert_eq!(federated.taking_part(), 0);
    }

    #[test]
    fn a_local_filter_that_is_out_stands_still() {
        let prior = Dense::new(Matrix2::identity()).unwrap();
        let mut federated = Federated::<_, _, 2>::new(Vector2::new(1.0, 1.0), &prior).unwrap();
        federated.take_out(1).unwrap();
        let motion: Motion =
            LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), SMatrix::zeros(), Matrix2::identity()).unwrap();
        federated.predict(&motion, &SVector::zeros()).unwrap();
        assert_eq!(federated.local(1).unwrap().mean(), &Vector2::new(1.0, 1.0));
        // The one that is left has all of the process noise.
        let alone = federated.local(0).unwrap().covariance().dense();
        assert_eq!(alone, Matrix2::new(4.0, 2.0, 2.0, 2.0) + Matrix2::identity());
    }
}
