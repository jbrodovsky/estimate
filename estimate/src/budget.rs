//! Error budgets: where a Gaussian filter's uncertainty comes from.
//!
//! The covariance of a filter says how large its error is, and nothing of where that comes from. To a
//! linearized filter each source of error adds a part of its own: what was not known at the start, each noise
//! in the motion, each noise in a sensor. [`ErrorBudget`] carries those parts along beside the filter. Their sum is the filter's
//! covariance, so no Monte Carlo run is needed.
//!
//! - [`ErrorBudget`] — the shares in what the filter believes
//! - [`TrueCovariance`] — the error that a filter with a wrong model really makes, by the same means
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
use crate::blocks::{BlockPlace, Layout};
use crate::covariance::{Covariance, all_finite, conjugate, symmetrize};
use crate::filter::Filter;
use crate::gaussian::{KalmanFilter, reset_jacobian};
use crate::manifold::Manifold;
use crate::model::{GaussianMeasurement, LinearizeMeasurement, LinearizeProcess, StateMatrix};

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
        let correction = Correction::of(before, after, sensor)?;
        *self = self.corrected(&correction, noises)?;
        Ok(())
    }

    /// The shares after an update: an error $e$ becomes $G \left( (I - K H)\, e + K v \right)$.
    fn corrected<M: DimName>(
        &self,
        correction: &Correction<T, N, M>,
        noises: impl IntoIterator<Item = (&'static str, OMatrix<T, M, M>)>,
    ) -> Result<Self, FilterError>
    where
        DefaultAllocator: Allocator<M, M> + Allocator<M, N> + Allocator<N, M>,
    {
        let Correction {
            gain,
            observation_jacobian,
            reset,
        } = correction;
        let kept = OMatrix::<T, N, N>::identity() - gain * observation_jacobian;
        let (kept, noise_gain) = match reset {
            Some(reset) => (reset * kept, reset * gain),
            None => (kept, gain.clone()),
        };
        let mut updated = self.carried(&kept)?;
        updated.add_all(
            noises
                .into_iter()
                .map(|(source, noise)| (source, &noise_gain * noise * noise_gain.transpose())),
        )?;
        Ok(updated)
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

/// What an update does to an error of the state.
struct Correction<T: RealField, N: DimName, M: DimName>
where
    DefaultAllocator: Allocator<N, N> + Allocator<M, N> + Allocator<N, M>,
{
    /// The gain $K$ that the filter applied.
    gain: OMatrix<T, N, M>,
    /// $H$.
    observation_jacobian: OMatrix<T, M, N>,
    /// The covariance reset $G$, if it is on.
    reset: Option<OMatrix<T, N, N>>,
}

impl<T: RealField, N: DimName, M: DimName> Correction<T, N, M>
where
    DefaultAllocator:
        Allocator<N> + Allocator<M> + Allocator<N, N> + Allocator<M, M> + Allocator<M, N> + Allocator<N, M>,
{
    /// The correction that a filter made, worked out again as the filter did.
    fn of<X, C, H>(before: &KalmanFilter<X, C>, after: &KalmanFilter<X, C>, sensor: &H) -> Result<Self, FilterError>
    where
        X: Manifold<Scalar = T, Dim = N>,
        C: Covariance<T, N>,
        H: GaussianMeasurement<X> + LinearizeMeasurement<X>,
        H::Z: Manifold<Dim = M>,
    {
        let (mean, covariance) = (before.belief().mean(), before.belief().covariance());
        let observation_jacobian = sensor.observation_jacobian(mean)?;
        let optimal = covariance.gain(&observation_jacobian, &sensor.measurement_noise(mean))?;
        let reset = if before.covariance_reset() {
            Some(reset_jacobian(mean, after.belief().mean())?)
        } else {
            None
        };
        Ok(Self {
            gain: covariance.applied_gain(&optimal),
            observation_jacobian,
            reset,
        })
    }
}

/// The covariance of the error that a [`KalmanFilter`] really makes, when its model is not the true one.
///
/// A filter that is told less noise than there is, or that lacks a state that the truth has, reports less error than it
/// makes. How much it makes follows from the true model and from the filter's gains, without a Monte Carlo run:
///
/// ```math
/// \begin{aligned}
/// P &\leftarrow F P F^\top + Q & &\text{in a prediction} \\
/// P &\leftarrow (I - S K H)\, P\, (I - S K H)^\top + S K R K^\top S^\top & &\text{in an update}
/// \end{aligned}
/// ```
///
/// Here $F$, $H$, $Q$ and $R$ are those of the truth, whose state `X` may have more blocks than the filter's state
/// `F`. $K$ is the gain of the filter, which its own wrong model has set. $S$ puts the filter's states in their places in
/// the true state. The states that the filter lacks have no gain: they are never corrected, and disturb the others.
///
/// It is an [`ErrorBudget`] of the true state, so it also says how much each missing state and each noise costs. Compare
/// [`covariance`](TrueCovariance::covariance) with the one that the filter reports.
///
/// # Which blocks are which
///
/// Blocks belong together if they have the same name in both states, whatever their order. A block of the truth that the
/// filter doesn't have is [`missing`](TrueCovariance::missing). The filter must not have a block that the truth lacks. To see
/// what such a one costs, give the truth the block, with no noise and no uncertainty at the start.
///
/// # What it assumes
///
/// - **The states that both have move and are measured alike**, given the missing ones. Only the noises may differ, and the
///   number of states. With another motion, such as another time constant, the error depends on the state itself, and this
///   covariance doesn't know that.
/// - **The missing states are zero on average**, or whatever nominal value the filter's model has for them. A bias that is known
///   to be 1 is no variance.
/// - **The models are linear**, or the errors small, as in an EKF.
///
/// # If only the noises are wrong
///
/// Then no block is missing, and a plain [`ErrorBudget`] does it, on a state without blocks, too: give it the true
/// noises instead of the filter's. Its [`total`](ErrorBudget::total) is the covariance of the real error.
///
/// # Cost
///
/// That of an [`ErrorBudget`] for the true state.
///
/// # Examples
///
/// A thermometer has an offset that its filter knows nothing of. After many readings the filter claims to be
/// almost certain, and the offset is still there:
///
/// ```
/// use estimate::FilterError;
/// use estimate::blocks::{Block, Component, Joined, Label};
/// use estimate::budget::TrueCovariance;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::filter::{Filter, Update};
/// use estimate::gaussian::Ekf;
/// use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
/// use estimate::nalgebra::{Matrix1, Matrix2, Vector1};
///
/// struct Temperature;
/// impl Label for Temperature {
///     const NAME: &'static str = "temperature";
///     const COMPONENTS: &'static [Component] = &[Component::new("room", "K")];
/// }
/// struct Offset;
/// impl Label for Offset {
///     const NAME: &'static str = "thermometer offset";
///     const COMPONENTS: &'static [Component] = &[Component::new("offset", "K")];
/// }
/// type Room = Block<Temperature, Vector1<f64>>;
/// type Truth = Joined<Room, Block<Offset, Vector1<f64>>>;
///
/// struct Thermometer;
/// # impl MeasurementModel<Room> for Thermometer {
/// #     type Z = Vector1<f64>;
/// # }
/// # impl MeasurementModel<Truth> for Thermometer {
/// #     type Z = Vector1<f64>;
/// # }
/// impl GaussianMeasurement<Room> for Thermometer {
///     fn observe(&self, room: &Room) -> Vector1<f64> {
///         *room.value()
///     }
///     fn measurement_noise(&self, _room: &Room) -> Matrix1<f64> {
///         Matrix1::new(0.01)
///     }
/// }
/// impl GaussianMeasurement<Truth> for Thermometer {
///     fn observe(&self, truth: &Truth) -> Vector1<f64> {
///         truth.block::<Temperature, _>() + truth.block::<Offset, _>()
///     }
///     fn measurement_noise(&self, _truth: &Truth) -> Matrix1<f64> {
///         Matrix1::new(0.01)
///     }
/// }
/// # impl LinearizeMeasurement<Room> for Thermometer {}
/// # impl LinearizeMeasurement<Truth> for Thermometer {}
///
/// let mut filter = Ekf::new(Room::new(Vector1::new(20.0)), Dense::new(Matrix1::new(4.0))?)?;
/// let truth = Truth::new(Block::new(Vector1::new(20.0)), Block::new(Vector1::new(0.0)));
/// let start = [
///     ("temperature", Matrix2::new(4.0, 0.0, 0.0, 0.0)),
///     ("offset", Matrix2::new(0.0, 0.0, 0.0, 0.25)),
/// ];
/// let mut real = TrueCovariance::<Room, Truth, 3>::new(start)?;
/// for _ in 0..100 {
///     let before = filter.clone();
///     filter.update(&Thermometer, &Vector1::new(20.0))?;
///     let noises = [("reading", Matrix1::new(0.01))];
///     real.update((&before, &filter, &Thermometer), (&truth, &Thermometer), noises)?;
/// }
/// // It claims 0.01 K, and makes an error of 0.5 K.
/// assert!((filter.belief().covariance().dense().x.sqrt() - 0.01).abs() < 1e-4);
/// assert!((real.covariance().x.sqrt() - 0.5).abs() < 1e-3);
/// let missing: Vec<&str> = TrueCovariance::<Room, Truth, 3>::missing().map(|block| block.name).collect();
/// assert_eq!(missing, ["thermometer offset"]);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrueCovariance<F, X, const SOURCES: usize>
where
    F: Manifold,
    X: Manifold<Scalar = F::Scalar>,
    DefaultAllocator: Allocator<F::Dim> + Allocator<X::Dim> + Allocator<X::Dim, X::Dim> + Allocator<X::Dim, F::Dim>,
{
    /// The shares in the error of the whole true state.
    budget: ErrorBudget<F::Scalar, X::Dim, SOURCES>,
    /// $S$: a one where a row of the true state is a row of the filter's.
    places: OMatrix<F::Scalar, X::Dim, F::Dim>,
}

impl<T, F, X, const SOURCES: usize> TrueCovariance<F, X, SOURCES>
where
    T: RealField,
    F: Layout + Manifold<Scalar = T>,
    X: Layout + Manifold<Scalar = T>,
    DefaultAllocator: Allocator<F::Dim>
        + Allocator<F::Dim, F::Dim>
        + Allocator<F::Dim, X::Dim>
        + Allocator<X::Dim>
        + Allocator<X::Dim, X::Dim>
        + Allocator<X::Dim, F::Dim>,
{
    /// The real error of a filter that has just been started.
    ///
    /// # Arguments
    ///
    /// * `start` - The sources of the real uncertainty at the start, each with its part of the covariance of the true
    ///   state. The states that the filter lacks belong in it.
    ///
    /// # Returns
    ///
    /// The covariance, with those sources.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if the filter has a block that the truth lacks, or one whose name is used twice
    /// in either state,
    /// [`FilterError::DimensionMismatch`] if a block has another size there, and those of [`ErrorBudget::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::{Block, NoBlocks, Component, Label};
    /// use estimate::budget::TrueCovariance;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// struct Height;
    /// impl Label for Height {
    ///     const NAME: &'static str = "height";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// }
    /// type State = Block<Height, Vector1<f64>>;
    ///
    /// let real = TrueCovariance::<State, State, 1>::new([("start", Matrix1::new(4.0))])?;
    /// assert_eq!(real.covariance().x, 4.0);
    ///
    /// // A truth without a height can't say how wrong a height is.
    /// let real = TrueCovariance::<State, NoBlocks<f64>, 1>::new([]);
    /// assert!(matches!(real, Err(FilterError::InvalidArgument)));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(start: impl IntoIterator<Item = (&'static str, StateMatrix<X>)>) -> Result<Self, FilterError> {
        let mut places = OMatrix::<T, X::Dim, F::Dim>::zeros();
        for block in F::blocks() {
            let named = |candidate: &BlockPlace| candidate.name == block.name;
            // Two blocks with one name would be put on the same rows.
            if F::blocks().filter(named).count() != 1 || X::blocks().filter(named).count() != 1 {
                return Err(FilterError::InvalidArgument);
            }
            let counterpart = X::blocks().find(named).ok_or(FilterError::InvalidArgument)?;
            let size = block.components.len();
            if counterpart.components.len() != size {
                return Err(FilterError::DimensionMismatch {
                    expected: size,
                    found: counterpart.components.len(),
                });
            }
            let columns = places.column_iter_mut().skip(block.start).take(size);
            for (mut column, row) in columns.zip(counterpart.start..) {
                column.iter_mut().skip(row).take(1).for_each(|entry| *entry = T::one());
            }
        }
        Ok(Self {
            budget: ErrorBudget::new(start)?,
            places,
        })
    }

    /// Carries the real error through a prediction of the filter.
    ///
    /// # Arguments
    ///
    /// * `truth` - Where to linearize the true model: the true state in a simulation, or the filter's mean with nominal
    ///   values for the states it lacks.
    /// * `model` - The true model.
    /// * `input` - Its input.
    /// * `noises` - The sources of the true process noise, each with its part $Q_i$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the covariance is that after the prediction.
    ///
    /// # Errors
    ///
    /// Those of the model's Jacobian and of [`ErrorBudget::add`]. On error nothing has changed.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::{Block, Component, Label};
    /// use estimate::budget::TrueCovariance;
    /// # use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// struct Height;
    /// impl Label for Height {
    ///     const NAME: &'static str = "height";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// }
    /// type State = Block<Height, Vector1<f64>>;
    ///
    /// struct Hover;
    /// # impl ProcessModel<State> for Hover {
    /// #     type Input = ();
    /// # }
    /// impl GaussianProcess<State> for Hover {
    ///     fn transition(&self, state: &State, _input: &()) -> State {
    ///         state.clone()
    ///     }
    ///     fn process_noise(&self, _state: &State, _input: &()) -> Matrix1<f64> {
    ///         Matrix1::new(0.5)
    ///     }
    /// }
    /// # impl LinearizeProcess<State> for Hover {}
    ///
    /// let mut real = TrueCovariance::<State, State, 2>::new([("start", Matrix1::new(4.0))])?;
    /// let height = State::new(Vector1::new(10.0));
    /// real.predict(&height, &Hover, &(), [("gusts", Matrix1::new(0.5))])?;
    /// assert!((real.covariance().x - 4.5).abs() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn predict<P: LinearizeProcess<X>>(
        &mut self,
        truth: &X,
        model: &P,
        input: &P::Input,
        noises: impl IntoIterator<Item = (&'static str, StateMatrix<X>)>,
    ) -> Result<(), FilterError> {
        let mut predicted = self.budget.carried(&model.transition_jacobian(truth, input)?)?;
        predicted.add_all(noises)?;
        self.budget = predicted;
        Ok(())
    }

    /// Carries the real error through an update of the filter.
    ///
    /// # Arguments
    ///
    /// * `filter` - A copy of the filter from before the update, the filter after it, and the measurement model that it
    ///   updated with. They give the gain.
    /// * `truth` - The state where to linearize, as for [`predict`](TrueCovariance::predict), and the true measurement model.
    /// * `noises` - The sources of the true measurement noise, each with its part $R_i$.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the covariance is that after the update.
    ///
    /// # Errors
    ///
    /// Those of the Jacobians, of [`Covariance::gain`] and of [`ErrorBudget::add`]. On error nothing has changed.
    ///
    /// # Examples
    ///
    /// See [`TrueCovariance`]. In short:
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::blocks::{Block, Component, Label};
    /// # use estimate::budget::TrueCovariance;
    /// # use estimate::covariance::Dense;
    /// # use estimate::filter::Update;
    /// # use estimate::gaussian::Ekf;
    /// # use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Height;
    /// # impl Label for Height {
    /// #     const NAME: &'static str = "height";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// # }
    /// # type State = Block<Height, Vector1<f64>>;
    /// # struct Barometer;
    /// # impl MeasurementModel<State> for Barometer {
    /// #     type Z = Vector1<f64>;
    /// # }
    /// # impl GaussianMeasurement<State> for Barometer {
    /// #     fn observe(&self, state: &State) -> Vector1<f64> {
    /// #         *state.value()
    /// #     }
    /// #     fn measurement_noise(&self, _state: &State) -> Matrix1<f64> {
    /// #         Matrix1::new(1.0)
    /// #     }
    /// # }
    /// # impl LinearizeMeasurement<State> for Barometer {}
    /// let start = Matrix1::new(1.0);
    /// let height = State::new(Vector1::new(10.0));
    /// let mut filter = Ekf::new(height.clone(), Dense::new(start)?)?;
    /// let mut real = TrueCovariance::<State, State, 2>::new([("start", start)])?;
    ///
    /// let before = filter.clone();
    /// filter.update(&Barometer, &Vector1::new(10.5))?;
    /// // The barometer has a variance of 3 m², where the filter was told 1 m².
    /// let noises = [("barometer", Matrix1::new(3.0))];
    /// real.update((&before, &filter, &Barometer), (&height, &Barometer), noises)?;
    /// // The gain is 1/2: (1/2)² · 1 + (1/2)² · 3, where the filter believes in 1/2.
    /// assert!((real.covariance().x - 1.0).abs() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update<C, H, W, M>(
        &mut self,
        filter: (&KalmanFilter<F, C>, &KalmanFilter<F, C>, &H),
        truth: (&X, &W),
        noises: impl IntoIterator<Item = (&'static str, OMatrix<T, M, M>)>,
    ) -> Result<(), FilterError>
    where
        C: Covariance<T, F::Dim>,
        M: DimName,
        H: GaussianMeasurement<F> + LinearizeMeasurement<F>,
        H::Z: Manifold<Dim = M>,
        W: LinearizeMeasurement<X>,
        W::Z: Manifold<Dim = M>,
        DefaultAllocator: Allocator<M>
            + Allocator<M, M>
            + Allocator<M, F::Dim>
            + Allocator<F::Dim, M>
            + Allocator<M, X::Dim>
            + Allocator<X::Dim, M>,
    {
        let (before, after, sensor) = filter;
        let (true_state, true_sensor) = truth;
        let filtered = Correction::of(before, after, sensor)?;
        // The states that the filter lacks are not reset.
        let reset = filtered.reset.map(|reset| {
            let change = reset - StateMatrix::<F>::identity();
            StateMatrix::<X>::identity() + &self.places * change * self.places.transpose()
        });
        let correction = Correction {
            gain: &self.places * filtered.gain,
            observation_jacobian: true_sensor.observation_jacobian(true_state)?,
            reset,
        };
        self.budget = self.budget.corrected(&correction, noises)?;
        Ok(())
    }

    /// The covariance of the filter's real error.
    ///
    /// # Returns
    ///
    /// $S^\top P S$, with the rows of the filter's state, to compare with the covariance that the filter reports.
    ///
    /// # Examples
    ///
    /// At the start it is what the sources add up to:
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::blocks::{Block, Component, Label};
    /// # use estimate::budget::TrueCovariance;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Height;
    /// # impl Label for Height {
    /// #     const NAME: &'static str = "height";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// # }
    /// # type State = Block<Height, Vector1<f64>>;
    /// let start = [("map", Matrix1::new(1.0)), ("survey", Matrix1::new(0.5))];
    /// let real = TrueCovariance::<State, State, 2>::new(start)?;
    /// assert_eq!(real.covariance().x, 1.5);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn covariance(&self) -> StateMatrix<F> {
        self.places.transpose() * self.budget.total() * &self.places
    }

    /// The error of the whole true state, by source.
    ///
    /// # Returns
    ///
    /// The budget, with the rows of the true state. The error of a state that the filter lacks is that state itself, less its
    /// nominal value.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::blocks::{Block, Component, Label};
    /// # use estimate::budget::TrueCovariance;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// # struct Height;
    /// # impl Label for Height {
    /// #     const NAME: &'static str = "height";
    /// #     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// # }
    /// # type State = Block<Height, Vector1<f64>>;
    /// let start = [("map", Matrix1::new(1.0)), ("survey", Matrix1::new(0.5))];
    /// let real = TrueCovariance::<State, State, 2>::new(start)?;
    /// assert_eq!(real.budget().share("survey"), Some(&Matrix1::new(0.5)));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn budget(&self) -> &ErrorBudget<T, X::Dim, SOURCES> {
        &self.budget
    }

    /// The blocks of the true state that the filter lacks.
    ///
    /// # Returns
    ///
    /// An iterator over them, with their places in the true state.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::blocks::{Block, Component, Label, NoBlocks};
    /// use estimate::budget::TrueCovariance;
    /// use estimate::nalgebra::Vector1;
    ///
    /// struct Height;
    /// impl Label for Height {
    ///     const NAME: &'static str = "height";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("up", "m")];
    /// }
    /// type Truth = Block<Height, Vector1<f64>>;
    ///
    /// let mut missing = TrueCovariance::<NoBlocks<f64>, Truth, 1>::missing().map(|block| block.name);
    /// assert_eq!(missing.next(), Some("height"));
    /// assert_eq!(missing.next(), None);
    /// ```
    pub fn missing() -> impl Iterator<Item = BlockPlace> {
        X::blocks().filter(|block| F::blocks().all(|known| known.name != block.name))
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::{Matrix1, Matrix2, Matrix3, Matrix4, RealField, U1, U3, Vector1, Vector2, Vector3, Vector4};
    use proptest::prelude::*;
    use rand_pcg::Pcg64Mcg;

    use super::{ErrorBudget, TrueCovariance};
    use crate::FilterError;
    use crate::blocks::{Block, Component, Joined, Label, Layout};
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

    struct Offset;
    impl Label for Offset {
        const NAME: &'static str = "offset";
        const COMPONENTS: &'static [Component] = &[Component::new("about x", "rad")];
    }
    struct Mount;
    impl Label for Mount {
        const NAME: &'static str = "mount";
        const COMPONENTS: &'static [Component] = &[
            Component::new("about x", "rad"),
            Component::new("about y", "rad"),
            Component::new("about z", "rad"),
        ];
    }
    /// Has the name of [`Offset`] and another size.
    struct WideOffset;
    impl Label for WideOffset {
        const NAME: &'static str = "offset";
        const COMPONENTS: &'static [Component] = &[Component::new("about x", "rad"), Component::new("about y", "rad")];
    }
    type Filtered = Block<Mount, Attitude<f64>>;
    /// The filter's block comes last, so that it has other rows here.
    type Truth = Joined<Block<Offset, Vector1<f64>>, Filtered>;

    /// Reads the attitude, off by the offset where the state has one.
    struct Compass;
    impl MeasurementModel<Filtered> for Compass {
        type Z = Attitude<f64>;
    }
    impl GaussianMeasurement<Filtered> for Compass {
        fn observe(&self, state: &Filtered) -> Attitude<f64> {
            *state.value()
        }
        fn measurement_noise(&self, _state: &Filtered) -> Matrix3<f64> {
            Matrix3::identity() * 0.1
        }
    }
    impl LinearizeMeasurement<Filtered> for Compass {}
    impl MeasurementModel<Truth> for Compass {
        type Z = Attitude<f64>;
    }
    impl GaussianMeasurement<Truth> for Compass {
        fn observe(&self, state: &Truth) -> Attitude<f64> {
            let offset = state.block::<Offset, _>().x;
            state.block::<Mount, _>().boxplus(&Vector3::new(offset, 0.0, 0.0))
        }
        fn measurement_noise(&self, _state: &Truth) -> Matrix3<f64> {
            Matrix3::identity() * 0.1
        }
    }
    impl LinearizeMeasurement<Truth> for Compass {}

    /// The filter's covariance after a large correction, and the real one if the offset has this variance.
    fn corrected_attitude(offset_variance: f64) -> (Matrix3<f64>, Matrix3<f64>) {
        let attitude = Attitude::<f64>::identity();
        let mut filter = KalmanFilter::new(Filtered::new(attitude), prior())
            .unwrap()
            .with_covariance_reset(true);
        let mut start = Matrix4::zeros();
        start.fixed_view_mut::<3, 3>(1, 1).copy_from(&prior::<f64>().dense());
        let offset = Matrix4::from_diagonal(&Vector4::new(offset_variance, 0.0, 0.0, 0.0));
        let mut real = TrueCovariance::<Filtered, Truth, 3>::new([("start", start), ("offset", offset)]).unwrap();
        let truth = Truth::new(Block::new(Vector1::zeros()), Block::new(attitude));

        let before = filter.clone();
        let reading = attitude.boxplus(&Vector3::new(1.0, -1.5, 0.5));
        filter.update(&Compass, &reading).unwrap();
        let noises = [("compass", Matrix3::identity() * 0.1)];
        real.update((&before, &filter, &Compass), (&truth, &Compass), noises)
            .unwrap();
        (filter.belief().covariance().dense(), real.covariance())
    }

    #[test]
    fn with_the_same_model_the_real_covariance_is_the_filters() {
        let (believed, real) = corrected_attitude(0.0);
        assert!(
            (real - believed).norm() < 1e-9 * believed.norm(),
            "{real} vs {believed}"
        );
    }

    #[test]
    fn a_missing_state_adds_to_the_error() {
        let (believed, real) = corrected_attitude(0.5);
        let added = real - believed;
        // One missing scalar adds one direction.
        let values = added.symmetric_eigenvalues();
        assert!(values.max() > 0.01, "{values}");
        assert!(values.min() > -1e-9 && added.determinant().abs() < 1e-12, "{values}");
        let missing: Vec<_> = TrueCovariance::<Filtered, Truth, 1>::missing().collect();
        assert_eq!(missing, [Truth::block_at(0).unwrap()]);
    }

    #[test]
    fn a_filter_must_not_know_more_than_the_truth() {
        let error = TrueCovariance::<Truth, Filtered, 1>::new([]).unwrap_err();
        assert_eq!(error, FilterError::InvalidArgument);
        let error = TrueCovariance::<Block<Offset, Vector1<f64>>, Block<WideOffset, Vector2<f64>>, 1>::new([]);
        assert_eq!(
            error.unwrap_err(),
            FilterError::DimensionMismatch { expected: 1, found: 2 }
        );
    }

    #[test]
    fn a_name_used_twice_is_refused() {
        type Twice = Joined<Block<Offset, Vector1<f64>>, Block<Offset, Vector1<f64>>>;
        let in_the_truth = TrueCovariance::<Block<Offset, Vector1<f64>>, Twice, 1>::new([]);
        assert_eq!(in_the_truth.unwrap_err(), FilterError::InvalidArgument);
        let in_the_filter = TrueCovariance::<Twice, Twice, 1>::new([]);
        assert_eq!(in_the_filter.unwrap_err(), FilterError::InvalidArgument);
    }

    #[test]
    fn a_budget_without_room_takes_nothing() {
        let none: [(&'static str, Matrix1<f64>); 0] = [];
        let mut budget = ErrorBudget::<f64, U1, 0>::new(none).unwrap();
        assert_eq!(budget.total().x, 0.0);
        assert_eq!(budget.add("start", &Matrix1::new(1.0)), Err(FilterError::BufferFull));
    }
}
