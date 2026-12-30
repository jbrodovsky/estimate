//! Error budgets: where a Gaussian filter's uncertainty comes from.
//!
//! The covariance of a filter says how large its error is, and nothing of where that comes from. To a
//! linearized filter each source of error adds a part of its own: what was not known at the start, each noise
//! in the motion, each noise in a sensor. [`ErrorBudget`] carries those parts along beside the filter. Their sum is the filter's
//! covariance, so no Monte Carlo run is needed.
//!
//! # Examples
//!
//! A cart that is known to 2 m, moves with an odometer, and is seen once by a coarse sensor:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::budget::ErrorBudget;
//! use estimate::covariance::{Covariance, Dense};
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, U1, Vector1};
//!
//! let odometer = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(1.0), Matrix1::new(0.5))?;
//! let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(4.0))?;
//! let start = Matrix1::new(4.0);
//!
//! let mut filter = Kf::new(Vector1::new(0.0_f64), Dense::new(start)?)?;
//! let mut budget = ErrorBudget::<f64, U1, 4>::new([("start", start)])?;
//!
//! // The odometer's noise has two sources, which the filter only knows as their sum.
//! let input = Vector1::new(1.0);
//! let noises = [("wheel slip", Matrix1::new(0.4)), ("encoder", Matrix1::new(0.1))];
//! budget.predict(&filter, &odometer, &input, noises)?;
//! filter.predict(&odometer, &input)?;
//!
//! let before = filter.clone();
//! filter.update(&sensor, &Vector1::new(1.5))?;
//! budget.update(&before, &filter, &sensor, [("sensor", Matrix1::new(4.0))])?;
//!
//! let covariance = filter.belief().covariance().dense();
//! assert!((budget.total() - covariance).norm() < 1e-12);
//! // Most of what is left uncertain is due to the sensor.
//! let largest = budget.shares().max_by(|a, b| a.1.x.total_cmp(&b.1.x));
//! assert_eq!(largest.map(|(source, _)| source), Some("sensor"));
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, OMatrix, RealField};

use crate::FilterError;
use crate::covariance::{Covariance, all_finite, conjugate, symmetrize};
use crate::filter::Filter;
use crate::gaussian::{KalmanFilter, reset_jacobian};
use crate::manifold::Manifold;
use crate::model::{GaussianMeasurement, LinearizeMeasurement, LinearizeProcess};

/// The share of each source of error in the covariance of a [`KalmanFilter`].
///
/// An error passes through a linearized filter as it would alone, whatever the others do. So the
/// covariance splits into one share $P_i$ per source, and all of them go through the same steps:
///
/// ```math
/// \begin{aligned}
/// P_i &\leftarrow F P_i F^\top + Q_i & &\text{in a prediction} \\
/// P_i &\leftarrow (I - K H)\, P_i\, (I - K H)^\top + K R_i K^\top & &\text{in an update}
/// \end{aligned}
/// ```
///
/// $Q_i$ is the source's part of the process noise and $R_i$ its part of the measurement noise, zero for most.
/// $F$, $H$ and the gain $K$ are the filter's own. If the $Q_i$ add up to $Q$, the $R_i$ to $R$ and the shares at the
/// start to $P_0$, then the shares add up to $P$, within rounding.
///
/// # Beside the filter
///
/// The filter knows nothing of its budget. Call [`predict`](ErrorBudget::predict) and
/// [`update`](ErrorBudget::update) beside those of the filter, and give them the filter as it is or was. They linearize
/// the model again where the filter did. After a measurement that a gate has rejected, there is nothing to call. What else
/// changes the covariance, such as an inflation, is a source of its own: [`add`](ErrorBudget::add) it.
///
/// # Sources
///
/// A source is a name that the caller chooses, and takes a place when it is first used. The budget has room for
/// `SOURCES` of them. Noises with the same name go into the same share, so the three axes of a gyroscope can be one
/// source or three. To give each block of a state its own source, see
/// [`BlockPlace::part_of`](crate::blocks::BlockPlace::part_of).
///
/// Always compare [`total`](ErrorBudget::total) with the filter's covariance. If a noise was forgotten, it is too
/// small.
///
/// # Cost
///
/// One $n \times n$ matrix per source in memory. In time, about one covariance prediction or update per source,
/// and the Jacobians and the gain once more. That is for design and analysis on a desktop computer. A vehicle can do it
/// if it has the time.
///
/// # Which filters
///
/// Those that linearize: KF, EKF and ESKF, with any [`Covariance`], [`Considered`](crate::covariance::Considered)
/// included. A sigma-point filter has no $F$ and $H$ to carry a share with.
///
/// # Examples
///
/// A budget beside a filter is in the [module docs](self). Without a filter it is a list of named covariances:
///
/// ```
/// use estimate::FilterError;
/// use estimate::budget::ErrorBudget;
/// use estimate::nalgebra::{Matrix1, U1};
///
/// let budget = ErrorBudget::<f64, U1, 2>::new([("tilt", Matrix1::new(1.0)), ("drift", Matrix1::new(3.0))])?;
/// assert_eq!(budget.share("drift"), Some(&(budget.total() * 0.75)));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorBudget<T: RealField, N: DimName, const SOURCES: usize>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// The sources so far, in the order in which they came. Those that are taken come first.
    shares: [Option<Share<T, N>>; SOURCES],
}

/// One source and its part of the covariance.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Share<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// The name that the caller gave.
    source: &'static str,
    /// $P_i$.
    covariance: OMatrix<T, N, N>,
}

impl<T: RealField, N: DimName, const SOURCES: usize> ErrorBudget<T, N, SOURCES>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// A budget for a filter that has just been started.
    ///
    /// # Arguments
    ///
    /// * `start` - The sources of the uncertainty at the start, each with its part of $P_0$.
    ///
    /// # Returns
    ///
    /// The budget, with those sources.
    ///
    /// # Errors
    ///
    /// As [`add`](ErrorBudget::add).
    ///
    /// # Examples
    ///
    /// Each block of a state as a source of its own:
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::{Block, Component, Joined, Label, Layout};
    /// use estimate::budget::ErrorBudget;
    /// use estimate::nalgebra::{Matrix2, U2, Vector1, Vector2};
    ///
    /// struct Position;
    /// impl Label for Position {
    ///     const NAME: &'static str = "position";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("along the rail", "m")];
    /// }
    /// struct Offset;
    /// impl Label for Offset {
    ///     const NAME: &'static str = "sensor offset";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("along the rail", "m")];
    /// }
    /// type State = Joined<Block<Position, Vector1<f64>>, Block<Offset, Vector1<f64>>>;
    ///
    /// let covariance = Matrix2::from_diagonal(&Vector2::new(4.0, 0.01));
    /// let by_block = State::blocks().map(|block| (block.name, block.part_of(&covariance)));
    /// let budget = ErrorBudget::<f64, U2, 3>::new(by_block)?;
    /// assert_eq!(budget.share("sensor offset"), Some(&Matrix2::new(0.0, 0.0, 0.0, 0.01)));
    /// assert_eq!(budget.total(), covariance);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(start: impl IntoIterator<Item = (&'static str, OMatrix<T, N, N>)>) -> Result<Self, FilterError> {
        let mut budget = Self {
            shares: core::array::from_fn(|_| None),
        };
        budget.add_all(start)?;
        Ok(budget)
    }

    /// Adds uncertainty that came neither from a prediction nor from an update.
    ///
    /// Such as an inflation of the covariance: the difference it made is what the source has added.
    ///
    /// # Arguments
    ///
    /// * `source` - The name of the source. It takes a new place if the budget doesn't have it yet.
    /// * `covariance` - What it adds, $n \times n$, in the tangent space at the filter's mean.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the share holds it.
    ///
    /// # Errors
    ///
    /// [`FilterError::BufferFull`] if a new source finds all `SOURCES` places taken, and
    /// [`FilterError::NonFinite`] if the share isn't finite. On error the budget is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::budget::ErrorBudget;
    /// use estimate::nalgebra::{Matrix1, U1};
    ///
    /// let mut budget = ErrorBudget::<f64, U1, 2>::new([("start", Matrix1::new(1.0))])?;
    /// budget.add("inflation", &Matrix1::new(0.5))?;
    /// budget.add("inflation", &Matrix1::new(0.25))?;
    /// assert_eq!(budget.share("inflation"), Some(&Matrix1::new(0.75)));
    /// // Both places are taken.
    /// assert_eq!(budget.add("shock", &Matrix1::new(1.0)), Err(FilterError::BufferFull));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn add(&mut self, source: &'static str, covariance: &OMatrix<T, N, N>) -> Result<(), FilterError> {
        // Taken places come first, so the first that is free or has the name is the right one.
        let place = self
            .shares
            .iter_mut()
            .find(|place| place.as_ref().is_none_or(|share| share.source == source))
            .ok_or(FilterError::BufferFull)?;
        let sum = match place {
            Some(share) => &share.covariance + covariance,
            None => covariance.clone(),
        };
        *place = Some(Share {
            source,
            covariance: symmetrize(&all_finite(sum)?),
        });
        Ok(())
    }

    /// Adds several sources. On error, some of them may have been added.
    fn add_all(
        &mut self,
        parts: impl IntoIterator<Item = (&'static str, OMatrix<T, N, N>)>,
    ) -> Result<(), FilterError> {
        parts
            .into_iter()
            .try_for_each(|(source, covariance)| self.add(source, &covariance))
    }

    /// Every share after an error $e$ has become $A e$: $P_i \leftarrow A P_i A^\top$.
    fn carried(&self, factor: &OMatrix<T, N, N>) -> Result<Self, FilterError> {
        let mut carried = self.clone();
        for share in carried.shares.iter_mut().flatten() {
            share.covariance = symmetrize(&all_finite(conjugate(factor, &share.covariance))?);
        }
        Ok(carried)
    }

    /// Carries the shares through a prediction of the filter.
    ///
    /// # Arguments
    ///
    /// * `before` - The filter before the prediction, whose mean is where it linearizes.
    /// * `model` - The model that the filter predicts with.
    /// * `input` - The input of that prediction.
    /// * `noises` - The sources of the process noise, each with its part $Q_i$. Together they should be the model's $Q$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the shares are those after the prediction.
    ///
    /// # Errors
    ///
    /// Those of the model's Jacobian and of [`add`](ErrorBudget::add). On error the budget is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::budget::ErrorBudget;
    /// use estimate::covariance::Dense;
    /// use estimate::gaussian::Kf;
    /// use estimate::model::LinearProcess;
    /// use estimate::nalgebra::{Matrix1, U1, Vector1};
    ///
    /// let doubling = LinearProcess::new(Matrix1::new(2.0), Matrix1::new(0.0), Matrix1::new(1.0))?;
    /// let start = Matrix1::new(1.0);
    /// let filter = Kf::new(Vector1::new(0.0_f64), Dense::new(start)?)?;
    /// let mut budget = ErrorBudget::<f64, U1, 2>::new([("start", start)])?;
    /// budget.predict(&filter, &doubling, &Vector1::zeros(), [("noise", Matrix1::new(1.0))])?;
    /// assert_eq!(budget.share("start"), Some(&Matrix1::new(4.0)));
    /// assert_eq!(budget.share("noise"), Some(&Matrix1::new(1.0)));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn predict<X, C, P>(
        &mut self,
        before: &KalmanFilter<X, C>,
        model: &P,
        input: &P::Input,
        noises: impl IntoIterator<Item = (&'static str, OMatrix<T, N, N>)>,
    ) -> Result<(), FilterError>
    where
        X: Manifold<Scalar = T, Dim = N>,
        P: LinearizeProcess<X>,
        DefaultAllocator: Allocator<N>,
    {
        let mut predicted = self.carried(&model.transition_jacobian(before.belief().mean(), input)?)?;
        predicted.add_all(noises)?;
        *self = predicted;
        Ok(())
    }

    /// Carries the shares through an update of the filter.
    ///
    /// # Arguments
    ///
    /// * `before` - A copy of the filter from before the update, which sets the gain.
    /// * `after` - The filter after it. With the [covariance reset](KalmanFilter::with_covariance_reset), the shares move to
    ///   the tangent space at its mean, as the covariance does.
    /// * `sensor` - The measurement model that the filter updated with.
    /// * `noises` - The sources of the measurement noise, each with its part $R_i$. Together they should be the
    ///   sensor's $R$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the shares are those after the update.
    ///
    /// # Errors
    ///
    /// Those of the sensor's Jacobian, of [`Covariance::gain`] and of [`add`](ErrorBudget::add). On error the budget is
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::budget::ErrorBudget;
    /// use estimate::covariance::Dense;
    /// use estimate::filter::{Filter, Update};
    /// use estimate::gaussian::Kf;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, U1, Vector1};
    ///
    /// let noise = Matrix1::new(1.0);
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), noise)?;
    /// let start = Matrix1::new(3.0);
    /// let mut filter = Kf::new(Vector1::new(0.0_f64), Dense::new(start)?)?;
    /// let mut budget = ErrorBudget::<f64, U1, 2>::new([("start", start)])?;
    ///
    /// let before = filter.clone();
    /// filter.update(&sensor, &Vector1::new(1.0))?;
    /// budget.update(&before, &filter, &sensor, [("sensor", noise)])?;
    /// // The gain is 3/4: (1 − 3/4)² · 3 and (3/4)² · 1.
    /// assert_eq!(budget.share("start"), Some(&Matrix1::new(0.1875)));
    /// assert_eq!(budget.share("sensor"), Some(&Matrix1::new(0.5625)));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update<X, C, H, M>(
        &mut self,
        before: &KalmanFilter<X, C>,
        after: &KalmanFilter<X, C>,
        sensor: &H,
        noises: impl IntoIterator<Item = (&'static str, OMatrix<T, M, M>)>,
    ) -> Result<(), FilterError>
    where
        X: Manifold<Scalar = T, Dim = N>,
        C: Covariance<T, N>,
        M: DimName,
        H: GaussianMeasurement<X> + LinearizeMeasurement<X>,
        H::Z: Manifold<Dim = M>,
        DefaultAllocator: Allocator<N> + Allocator<M> + Allocator<M, M> + Allocator<M, N> + Allocator<N, M>,
    {
        let (mean, covariance) = (before.belief().mean(), before.belief().covariance());
        let observation_jacobian = sensor.observation_jacobian(mean)?;
        let optimal = covariance.gain(&observation_jacobian, &sensor.measurement_noise(mean))?;
        let gain = covariance.applied_gain(&optimal);
        let kept = OMatrix::<T, N, N>::identity() - &gain * observation_jacobian;
        // An error e becomes (I − K H) e + K v, and G times that with the reset.
        let (kept, noise_gain) = if before.covariance_reset() {
            let reset = reset_jacobian(mean, after.belief().mean())?;
            (&reset * kept, reset * gain)
        } else {
            (kept, gain)
        };
        let mut updated = self.carried(&kept)?;
        updated.add_all(
            noises
                .into_iter()
                .map(|(source, noise)| (source, &noise_gain * noise * noise_gain.transpose())),
        )?;
        *self = updated;
        Ok(())
    }

    /// The sources and their shares.
    ///
    /// # Returns
    ///
    /// An iterator over the name and $P_i$ of each source, in the order in which they were first named.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::budget::ErrorBudget;
    /// use estimate::nalgebra::{Matrix1, U1};
    ///
    /// let budget = ErrorBudget::<f64, U1, 5>::new([("tilt", Matrix1::new(1.0)), ("drift", Matrix1::new(3.0))])?;
    /// let total = budget.total().x;
    /// let mut percentages = budget.shares().map(|(source, share)| (source, 100.0 * share.x / total));
    /// assert_eq!(percentages.next(), Some(("tilt", 25.0)));
    /// assert_eq!(percentages.next(), Some(("drift", 75.0)));
    /// assert_eq!(percentages.next(), None);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn shares(&self) -> impl Iterator<Item = (&'static str, &OMatrix<T, N, N>)> {
        self.shares
            .iter()
            .flatten()
            .map(|share| (share.source, &share.covariance))
    }

    /// The share of one source.
    ///
    /// # Arguments
    ///
    /// * `source` - The name of the source.
    ///
    /// # Returns
    ///
    /// Its $P_i$, or `None` if the budget has no such source.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::budget::ErrorBudget;
    /// use estimate::nalgebra::{Matrix1, U1};
    ///
    /// let budget = ErrorBudget::<f64, U1, 1>::new([("start", Matrix1::new(1.0))])?;
    /// assert_eq!(budget.share("start"), Some(&Matrix1::new(1.0)));
    /// assert_eq!(budget.share("sensor"), None);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn share(&self, source: &str) -> Option<&OMatrix<T, N, N>> {
        self.shares()
            .find_map(|(name, covariance)| (name == source).then_some(covariance))
    }

    /// The sum of all shares.
    ///
    /// # Returns
    ///
    /// $\sum_i P_i$: the filter's covariance within rounding, if no source was forgotten.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::budget::ErrorBudget;
    /// use estimate::nalgebra::{Matrix1, U1};
    ///
    /// let budget = ErrorBudget::<f64, U1, 2>::new([("tilt", Matrix1::new(1.0)), ("drift", Matrix1::new(3.0))])?;
    /// assert_eq!(budget.total().x, 4.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn total(&self) -> OMatrix<T, N, N> {
        self.shares()
            .fold(OMatrix::<T, N, N>::zeros(), |sum, (_, covariance)| sum + covariance)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, Matrix3, RealField, U1, U3, Vector1, Vector2, Vector3};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::ErrorBudget;
    use crate::FilterError;
    use crate::covariance::{Considered, Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gaussian::KalmanFilter;
    use crate::manifold::Manifold;
    use crate::manifold::so2::So2;
    use crate::model::{
        GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
    };
    use crate::test_models::{Attitude, Pose, Whole, perturb, scalar};

    /// Drives ahead with a turn, in 0.1 s.
    #[derive(Clone, Copy)]
    struct Ahead;
    impl<T: RealField> ProcessModel<Pose<T>> for Ahead {
        type Input = ();
    }
    impl<T: RealField> GaussianProcess<Pose<T>> for Ahead {
        fn transition(&self, state: &Pose<T>, _input: &()) -> Pose<T> {
            let (sine, cosine) = state.heading.radians().sin_cos();
            Pose {
                heading: state.heading.boxplus(&Vector1::new(scalar(0.1))),
                position: &state.position + Vector2::new(cosine, sine) * scalar::<T>(0.5),
            }
        }
        fn process_noise(&self, _state: &Pose<T>, _input: &()) -> Matrix3<T> {
            turning::<T>() + slipping()
        }
    }
    impl<T: RealField> LinearizeProcess<Pose<T>> for Ahead {}

    /// The two parts of the noise of [`Ahead`].
    fn turning<T: RealField>() -> Matrix3<T> {
        Matrix3::from_diagonal(&Vector3::new(scalar(1e-4), T::zero(), T::zero()))
    }
    fn slipping<T: RealField>() -> Matrix3<T> {
        Matrix3::from_diagonal(&Vector3::new(T::zero(), scalar(2e-3), scalar(1e-3)))
    }

    /// The bearing of the origin and the distance to it, squared: far from linear.
    #[derive(Clone, Copy)]
    struct Beacon;
    impl<T: RealField> MeasurementModel<Pose<T>> for Beacon {
        type Z = Vector2<T>;
    }
    impl<T: RealField> GaussianMeasurement<Pose<T>> for Beacon {
        fn observe(&self, state: &Pose<T>) -> Vector2<T> {
            let (sine, cosine) = state.heading.radians().sin_cos();
            Vector2::new(
                state.position.norm_squared(),
                state.position.x.clone() * sine - state.position.y.clone() * cosine,
            )
        }
        fn measurement_noise(&self, _state: &Pose<T>) -> Matrix2<T> {
            ranging::<T>() + aiming()
        }
    }
    impl<T: RealField> LinearizeMeasurement<Pose<T>> for Beacon {}

    /// The two parts of the noise of [`Beacon`], the first of them correlated.
    fn ranging<T: RealField>() -> Matrix2<T> {
        Matrix2::new(scalar(0.04), scalar(0.01), scalar(0.01), scalar(0.01))
    }
    fn aiming<T: RealField>() -> Matrix2<T> {
        Matrix2::new(T::zero(), T::zero(), T::zero(), scalar(0.02))
    }

    fn start<T: RealField>() -> Pose<T> {
        Pose {
            heading: So2::from_radians(scalar(3.0)),
            position: Vector2::new(scalar(4.0), scalar(-2.0)),
        }
    }

    /// Runs a filter with its budget, and returns the largest difference of the sum from the filter's covariance,
    /// relative to it.
    fn largest_difference<T, C>(covariance: C, steps: usize) -> f64
    where
        T: RealField + Copy + Into<f64>,
        C: Covariance<T, U3>,
    {
        let mut budget = ErrorBudget::<T, U3, 5>::new([("start", covariance.dense())]).unwrap();
        let mut filter = KalmanFilter::new(start::<T>(), covariance).unwrap();
        let mut truth = start::<T>();
        let mut rng = Pcg64Mcg::new(165);
        let mut largest = 0.0_f64;
        for _ in 0..steps {
            let noises = [("turning", turning()), ("slipping", slipping())];
            budget.predict(&filter, &Ahead, &(), noises).unwrap();
            filter.predict(&Ahead, &()).unwrap();
            truth = Ahead.transition(&truth, &());

            let reading = perturb(&Beacon.observe(&truth), &scalar(0.02), &mut rng);
            let before = filter.clone();
            filter.update(&Beacon, &reading).unwrap();
            let noises = [("ranging", ranging()), ("aiming", aiming())];
            budget.update(&before, &filter, &Beacon, noises).unwrap();

            let expected = filter.belief().covariance().dense();
            let difference: f64 = ((budget.total() - expected).norm() / expected.norm()).into();
            largest = largest.max(difference);
        }
        assert_eq!(budget.shares().count(), 5);
        largest
    }

    fn prior<T: RealField>() -> Dense<T, U3> {
        Dense::new(Matrix3::new(0.02, 0.01, 0.0, 0.01, 0.5, 0.1, 0.0, 0.1, 0.4).map(scalar)).unwrap()
    }

    #[test]
    fn the_shares_add_up_to_the_filters_covariance() {
        let difference = largest_difference::<f64, _>(prior(), 200);
        assert!(difference < 1e-12, "{difference:e}");
    }

    #[test]
    fn the_shares_add_up_in_single_precision() {
        let difference = largest_difference::<f32, _>(prior(), 200);
        assert!(difference < 1e-3, "{difference:e}");
    }

    /// The budget has to use the gain that the filter applies, which is not the optimal one.
    #[test]
    fn the_shares_add_up_with_a_considered_state() {
        let considered = Considered::new(prior::<f64>()).considering(&Vector3::new(false, true, false));
        let difference = largest_difference::<f64, _>(considered, 200);
        assert!(difference < 1e-12, "{difference:e}");
    }

    /// Large corrections of an attitude: the shares have to move to the new tangent space as the covariance does.
    #[test]
    fn the_shares_follow_the_reset() {
        let mut filter = KalmanFilter::new(Attitude::<f64>::identity(), prior())
            .unwrap()
            .with_covariance_reset(true);
        let mut budget = ErrorBudget::<f64, U3, 2>::new([("start", prior().dense())]).unwrap();
        let before = filter.clone();
        let reading = Attitude::<f64>::identity().boxplus(&Vector3::new(1.0, -1.5, 0.5));
        filter.update(&Whole(0.1), &reading).unwrap();
        let noise = Matrix3::identity() * 0.1;
        budget
            .update(&before, &filter, &Whole(0.1), [("sensor", noise)])
            .unwrap();
        let expected = filter.belief().covariance().dense();
        let difference = (budget.total() - expected).norm() / expected.norm();
        assert!(difference < 1e-14, "{difference:e}");
    }

    proptest! {
        /// Each share of a scalar filter is the sum that it is defined by, whatever the gains are.
        #[test]
        fn each_share_is_that_of_its_source_alone(
            steps in prop::collection::vec((0.2..1.5_f64, 0.01..1.0_f64, 0.05..2.0_f64), 1..8),
        ) {
            use crate::model::{LinearMeasurement, LinearProcess};
            let mut filter = KalmanFilter::new(Vector1::new(0.0), Dense::new(Matrix1::new(2.0))?)?;
            let mut budget = ErrorBudget::<f64, U1, 3>::new([("start", Matrix1::new(2.0))])?;
            // How the standard deviation of each single error has been scaled since it came in.
            let mut errors = std::vec![("start", 2.0_f64.sqrt())];
            for (transition, process, sensor) in steps {
                let motion = LinearProcess::new(Matrix1::new(transition), Matrix1::new(0.0), Matrix1::new(process))?;
                budget.predict(&filter, &motion, &Vector1::zeros(), [("motion", Matrix1::new(process))])?;
                filter.predict(&motion, &Vector1::zeros())?;
                for error in &mut errors { error.1 *= transition; }
                errors.push(("motion", process.sqrt()));

                let predicted = filter.belief().covariance().dense().x;
                let gain = predicted / (predicted + sensor);
                let model = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(sensor))?;
                let before = filter.clone();
                filter.update(&model, &Vector1::new(0.3))?;
                budget.update(&before, &filter, &model, [("sensor", Matrix1::new(sensor))])?;
                for error in &mut errors { error.1 *= 1.0 - gain; }
                errors.push(("sensor", gain * sensor.sqrt()));
            }
            for source in ["start", "motion", "sensor"] {
                let expected: f64 = errors.iter().filter(|error| error.0 == source).map(|error| error.1.powi(2)).sum();
                let share = budget.share(source).unwrap().x;
                prop_assert!((share - expected).abs() < 1e-12 * (1.0 + expected), "{source}: {share} vs {expected}");
            }
        }
    }

    #[test]
    fn an_error_leaves_the_budget_as_it_was() {
        let filter = KalmanFilter::new(start::<f64>(), prior()).unwrap();
        let mut budget = ErrorBudget::<f64, U3, 2>::new([("start", prior().dense())]).unwrap();
        let unchanged = budget.clone();

        let too_many = [("turning", turning()), ("slipping", slipping())];
        let result = budget.predict(&filter, &Ahead, &(), too_many);
        assert_eq!(result, Err(FilterError::BufferFull));
        assert_eq!(budget, unchanged);

        let broken = [("ranging", ranging() * f64::NAN)];
        let result = budget.update(&filter, &filter, &Beacon, broken);
        assert_eq!(result, Err(FilterError::NonFinite));
        assert_eq!(budget, unchanged);

        let result = budget.add("start", &(turning() * f64::INFINITY));
        assert_eq!(result, Err(FilterError::NonFinite));
        assert_eq!(budget, unchanged);
    }

    #[test]
    fn a_budget_without_room_takes_nothing() {
        let none: [(&'static str, Matrix1<f64>); 0] = [];
        let mut budget = ErrorBudget::<f64, U1, 0>::new(none).unwrap();
        assert_eq!(budget.total().x, 0.0);
        assert_eq!(budget.add("start", &Matrix1::new(1.0)), Err(FilterError::BufferFull));
    }
}
