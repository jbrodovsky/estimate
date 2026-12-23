//! Filters: how inference is done.
//!
//! ```math
//! \begin{aligned}
//! \text{predict:}\quad & p(x_k \mid z_{1:k-1})
//!   = \int p(x_k \mid x_{k-1}, u_k)\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1} \\
//! \text{update:}\quad & p(x_k \mid z_{1:k}) \propto p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})
//! \end{aligned}
//! ```
//!
//! The recursion is the trait layer itself, not an implementation:
//!
//! - [`Filter`] — holds a belief $p(x_k \mid z_{1:k})$
//! - [`Predict<P>`](Predict) — the prediction step, for a process model `P`
//! - [`Update<H>`](Update) — the measurement update, for a measurement model `H`; returns an
//!   [`UpdateReport`]
//! - [`UpdateReport`] — exposes $\log p(z_k \mid z_{1:k-1})$, the one diagnostic every filter
//!   family can compute
//! - [`InflateObserved<H>`](InflateObserved) — growing the uncertainty in what `H` observes, for a
//!   filter that has stopped listening to its measurements
//! - [`Estimate`] — a point estimate $\hat x_k$ from any belief
//!
//! Both steps are generic over the model and dispatch statically. A filter's requirements live on
//! its `impl`, not on the trait: the EKF implements `Predict<P>` for every
//! `P: GaussianProcess<X> + LinearizeProcess<X>`, and `Update<H>` for every compatible measurement
//! model, so one filter takes GNSS, compass and range updates as different `H` types.
//!
//! # Contract
//!
//! `predict` and `update` either succeed or return a [`FilterError`] and leave the belief exactly
//! as it was. Wrappers such as delayed-measurement rollback rely on this.
//!
//! # Examples
//!
//! A scalar Gaussian filter for a random walk, written against the traits. The loop at the end
//! only names the traits, so it runs unchanged with any filter that supports the models:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::filter::{Filter, Predict, Update, UpdateReport};
//! use estimate::model::{MeasurementModel, ProcessModel};
//!
//! /// A scalar Gaussian belief N(mean, variance).
//! #[derive(Clone, Copy)]
//! struct Normal {
//!     mean: f64,
//!     variance: f64,
//! }
//!
//! /// x' = x + w, w ~ N(0, q).
//! struct RandomWalk {
//!     variance: f64,
//! }
//! impl ProcessModel<f64> for RandomWalk {
//!     type Input = ();
//! }
//!
//! /// z = x + v, v ~ N(0, r).
//! struct Direct {
//!     variance: f64,
//! }
//! impl MeasurementModel<f64> for Direct {
//!     type Z = f64;
//! }
//!
//! struct ScalarFilter {
//!     belief: Normal,
//! }
//!
//! impl Filter for ScalarFilter {
//!     type State = f64;
//!     type Belief = Normal;
//!     fn belief(&self) -> &Normal {
//!         &self.belief
//!     }
//! }
//!
//! impl Predict<RandomWalk> for ScalarFilter {
//!     /// P ← P + Q
//!     fn predict(&mut self, model: &RandomWalk, _input: &()) -> Result<(), FilterError> {
//!         self.belief.variance += model.variance;
//!         Ok(())
//!     }
//! }
//!
//! /// log p(z_k | z_{1:k-1}) for a scalar filter.
//! struct LogLikelihood(f64);
//! impl UpdateReport for LogLikelihood {
//!     type Scalar = f64;
//!     fn log_marginal_likelihood(&self) -> f64 {
//!         self.0
//!     }
//! }
//!
//! impl Update<Direct> for ScalarFilter {
//!     type Report = LogLikelihood;
//!     /// S = P + R, K = P / S, x ← x + K (z − x), P ← (1 − K) P
//!     fn update(&mut self, model: &Direct, measurement: &f64) -> Result<LogLikelihood, FilterError> {
//!         let Normal { mean, variance } = self.belief;
//!         let innovation_variance = variance + model.variance;
//!         let gain = variance / innovation_variance;
//!         let innovation = measurement - mean;
//!         self.belief = Normal { mean: mean + gain * innovation, variance: (1.0 - gain) * variance };
//!         let log_likelihood = -0.5 * (innovation * innovation / innovation_variance + (2.0 * core::f64::consts::PI * innovation_variance).ln());
//!         Ok(LogLikelihood(log_likelihood))
//!     }
//! }
//!
//! /// Any filter with these capabilities: predict, then update, summing log p(z_k | z_{1:k-1}).
//! fn run<F>(filter: &mut F, measurements: &[f64]) -> Result<f64, FilterError>
//! where
//!     F: Filter<State = f64> + Predict<RandomWalk> + Update<Direct, Report = LogLikelihood>,
//! {
//!     let (motion, sensor) = (RandomWalk { variance: 0.1 }, Direct { variance: 1.0 });
//!     let mut total = 0.0;
//!     for measurement in measurements {
//!         filter.predict(&motion, &())?;
//!         total += filter.update(&sensor, measurement)?.log_marginal_likelihood();
//!     }
//!     Ok(total)
//! }
//!
//! let mut filter = ScalarFilter { belief: Normal { mean: 0.0, variance: 1.0 } };
//! let total = run(&mut filter, &[1.0, 1.2, 0.9])?;
//! assert!(total < 0.0);
//! assert!((filter.belief().mean - 1.0).abs() < 0.2);
//! # Ok::<(), FilterError>(())
//! ```

use crate::FilterError;
use crate::model::{MeasurementModel, ProcessModel};

/// A filter: something that holds a belief about a state.
///
/// The base of every filter family. [`Predict<P>`](Predict) and [`Update<H>`](Update) build on
/// it.
///
/// # Examples
///
/// ```
/// use estimate::filter::Filter;
///
/// /// A probability vector over discrete states.
/// struct Histogram {
///     probabilities: [f64; 3],
/// }
///
/// impl Filter for Histogram {
///     type State = usize;
///     type Belief = [f64; 3];
///     fn belief(&self) -> &[f64; 3] {
///         &self.probabilities
///     }
/// }
///
/// let filter = Histogram { probabilities: [0.25, 0.5, 0.25] };
/// assert_eq!(filter.belief().iter().sum::<f64>(), 1.0);
/// ```
pub trait Filter {
    /// The type of the state $x$ being estimated.
    type State;
    /// The filter's belief about the state: (mean, covariance), particles or a probability vector.
    type Belief;
    /// The current belief $p(x_k \mid z_{1:k})$.
    ///
    /// # Returns
    ///
    /// The belief after the most recent predict or update.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::filter::Filter;
    /// # struct Constant(f64);
    /// # impl Filter for Constant {
    /// #     type State = f64;
    /// #     type Belief = f64;
    /// #     fn belief(&self) -> &f64 {
    /// #         &self.0
    /// #     }
    /// # }
    /// let filter = Constant(1.5);
    /// assert_eq!(*filter.belief(), 1.5);
    /// ```
    fn belief(&self) -> &Self::Belief;
}

/// The prediction step for process model `P`.
///
/// ```math
/// p(x_k \mid z_{1:k-1})
///   = \int p(x_k \mid x_{k-1}, u_k)\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1}
/// ```
///
/// Implemented once per filter for every model that has the capabilities the filter needs, with
/// the requirement on the `impl`:
/// `impl<X, P: GaussianProcess<X> + LinearizeProcess<X>> Predict<P> for Ekf<X>`.
///
/// # Contract
///
/// On `Err`, the belief is unchanged.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Filter, Predict};
/// use estimate::model::ProcessModel;
///
/// /// A filter whose belief is a single number, moved by a known velocity.
/// struct Position(f64);
/// impl Filter for Position {
///     type State = f64;
///     type Belief = f64;
///     fn belief(&self) -> &f64 {
///         &self.0
///     }
/// }
///
/// /// x' = x + v Δt; the input is Δt.
/// struct Velocity(f64);
/// impl ProcessModel<f64> for Velocity {
///     type Input = f64;
/// }
///
/// impl Predict<Velocity> for Position {
///     fn predict(&mut self, model: &Velocity, time_step: &f64) -> Result<(), FilterError> {
///         let next = self.0 + model.0 * time_step;
///         if !next.is_finite() {
///             return Err(FilterError::NonFinite); // belief untouched
///         }
///         self.0 = next;
///         Ok(())
///     }
/// }
///
/// let mut filter = Position(1.0);
/// filter.predict(&Velocity(2.0), &0.5)?;
/// assert_eq!(*filter.belief(), 2.0);
/// assert_eq!(filter.predict(&Velocity(f64::INFINITY), &1.0), Err(FilterError::NonFinite));
/// assert_eq!(*filter.belief(), 2.0);
/// # Ok::<(), FilterError>(())
/// ```
pub trait Predict<P: ProcessModel<Self::State>>: Filter {
    /// Advances the belief one step through the process model.
    ///
    /// ```math
    /// p(x_{k-1} \mid z_{1:k-1}) \to p(x_k \mid z_{1:k-1})
    /// ```
    ///
    /// # Arguments
    ///
    /// * `model` - The process model $p(x_k \mid x_{k-1}, u_k)$.
    /// * `input` - The input $u_k$ (controls, $\Delta t$, or `()`).
    ///
    /// # Returns
    ///
    /// `Ok(())` once the belief is the predicted one.
    ///
    /// # Errors
    ///
    /// A [`FilterError`] if the step cannot be computed, for example
    /// [`FilterError::NonFinite`] if the model returns a NaN. The belief is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::{Filter, Predict};
    /// # use estimate::model::ProcessModel;
    /// # struct Position(f64);
    /// # impl Filter for Position {
    /// #     type State = f64;
    /// #     type Belief = f64;
    /// #     fn belief(&self) -> &f64 {
    /// #         &self.0
    /// #     }
    /// # }
    /// # struct Velocity(f64);
    /// # impl ProcessModel<f64> for Velocity {
    /// #     type Input = f64;
    /// # }
    /// # impl Predict<Velocity> for Position {
    /// #     fn predict(&mut self, model: &Velocity, time_step: &f64) -> Result<(), FilterError> {
    /// #         self.0 += model.0 * time_step;
    /// #         Ok(())
    /// #     }
    /// # }
    /// let mut filter = Position(0.0);
    /// filter.predict(&Velocity(3.0), &2.0)?;
    /// assert_eq!(*filter.belief(), 6.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError>;
}

/// The measurement update for measurement model `H`.
///
/// ```math
/// p(x_k \mid z_{1:k}) \propto p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})
/// ```
///
/// A filter implements `Update<H>` for every measurement model it supports, so heterogeneous
/// sensors are just different `H` types on one filter.
///
/// # Contract
///
/// On `Err`, the belief is unchanged. That includes [`FilterError::Gated`]: a rejected
/// measurement leaves the filter as if it never arrived.
///
/// # Examples
///
/// One filter, two measurement models:
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Filter, Update, UpdateReport};
/// use estimate::model::MeasurementModel;
///
/// /// Keeps the latest value seen, from either sensor.
/// struct Latest(f64);
/// impl Filter for Latest {
///     type State = f64;
///     type Belief = f64;
///     fn belief(&self) -> &f64 {
///         &self.0
///     }
/// }
///
/// struct Report;
/// impl UpdateReport for Report {
///     type Scalar = f64;
///     fn log_marginal_likelihood(&self) -> f64 {
///         0.0
///     }
/// }
///
/// /// Measures x in metres.
/// struct Metres;
/// impl MeasurementModel<f64> for Metres {
///     type Z = f64;
/// }
/// /// Measures x in millimetres, as an integer.
/// struct Millimetres;
/// impl MeasurementModel<f64> for Millimetres {
///     type Z = i32;
/// }
///
/// impl Update<Metres> for Latest {
///     type Report = Report;
///     fn update(&mut self, _model: &Metres, measurement: &f64) -> Result<Report, FilterError> {
///         self.0 = *measurement;
///         Ok(Report)
///     }
/// }
/// impl Update<Millimetres> for Latest {
///     type Report = Report;
///     fn update(&mut self, _model: &Millimetres, measurement: &i32) -> Result<Report, FilterError> {
///         self.0 = f64::from(*measurement) / 1000.0;
///         Ok(Report)
///     }
/// }
///
/// let mut filter = Latest(0.0);
/// filter.update(&Metres, &1.5)?;
/// filter.update(&Millimetres, &2500)?;
/// assert_eq!(*filter.belief(), 2.5);
/// # Ok::<(), FilterError>(())
/// ```
pub trait Update<H: MeasurementModel<Self::State>>: Filter {
    /// What the update reports; at least $\log p(z_k \mid z_{1:k-1})$.
    type Report: UpdateReport;

    /// Conditions the belief on one measurement.
    ///
    /// ```math
    /// p(x_k \mid z_{1:k-1}) \to p(x_k \mid z_{1:k})
    /// ```
    ///
    /// # Arguments
    ///
    /// * `model` - The measurement model $p(z_k \mid x_k)$.
    /// * `measurement` - The measurement $z_k$.
    ///
    /// # Returns
    ///
    /// The [`UpdateReport`] for this measurement.
    ///
    /// # Errors
    ///
    /// A [`FilterError`] if the update cannot be computed (for example
    /// [`FilterError::NotPositiveDefinite`] for a singular innovation covariance) or the
    /// measurement is rejected ([`FilterError::Gated`]). The belief is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::{Filter, Update, UpdateReport};
    /// # use estimate::model::MeasurementModel;
    /// # struct Latest(f64);
    /// # impl Filter for Latest {
    /// #     type State = f64;
    /// #     type Belief = f64;
    /// #     fn belief(&self) -> &f64 {
    /// #         &self.0
    /// #     }
    /// # }
    /// # struct Report;
    /// # impl UpdateReport for Report {
    /// #     type Scalar = f64;
    /// #     fn log_marginal_likelihood(&self) -> f64 {
    /// #         0.0
    /// #     }
    /// # }
    /// # struct Metres;
    /// # impl MeasurementModel<f64> for Metres {
    /// #     type Z = f64;
    /// # }
    /// # impl Update<Metres> for Latest {
    /// #     type Report = Report;
    /// #     fn update(&mut self, _model: &Metres, measurement: &f64) -> Result<Report, FilterError> {
    /// #         self.0 = *measurement;
    /// #         Ok(Report)
    /// #     }
    /// # }
    /// let mut filter = Latest(0.0);
    /// let report = filter.update(&Metres, &1.5)?;
    /// assert_eq!(report.log_marginal_likelihood(), 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<Self::Report, FilterError>;
}

/// Growing the uncertainty in the directions a measurement observes.
///
/// ```math
/// P \leftarrow P + (\alpha - 1)\, G M^{+} G^\top, \qquad
/// G = P_{xz}, \qquad M = S - R
/// ```
///
/// $G$ is the covariance of the state with the predicted measurement, and $M$ the part of the
/// innovation covariance that comes from the state. For the Kalman filter $G = P H^\top$ and
/// $M = H P H^\top$. $M^{+}$ is a pseudo-inverse, because $M$ is singular when the measurement has
/// more components than the state can move, such as the three components of a direction.
///
/// The predicted measurement variance grows by exactly $\alpha$, and the uncertainty that would
/// remain if the measured quantity were known exactly does not change. Scaling all of $P$ instead
/// would also make the filter less sure of what this measurement says nothing about.
///
/// A [`Gate`](crate::gate::Gate) uses this to recover from a wrong rejection. Every filter whose
/// update reports a NIS implements it.
///
/// # Contract
///
/// On `Err`, the belief is unchanged.
///
/// # Examples
///
/// A sensor of the first of two uncorrelated states leaves the second alone:
///
/// ```
/// use estimate::FilterError;
/// use estimate::covariance::{Covariance, Dense};
/// use estimate::filter::{Filter, InflateObserved};
/// use estimate::gaussian::Kf;
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector2};
///
/// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;
/// let mut filter = Kf::new(Vector2::zeros(), Dense::new(Matrix2::identity())?)?;
/// filter.inflate_observed(&sensor, 4.0)?;
/// assert_eq!(filter.belief().covariance().dense(), Matrix2::new(4.0, 0.0, 0.0, 1.0));
/// # Ok::<(), FilterError>(())
/// ```
pub trait InflateObserved<H: MeasurementModel<Self::State>>: Update<H> {
    /// Grows the uncertainty in what a measurement observes, without a measurement.
    ///
    /// # Arguments
    ///
    /// * `model` - The measurement model whose directions grow.
    /// * `factor` - The factor $\alpha \ge 1$ on the predicted measurement variance.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the belief is the wider one. Its mean is the same.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if the factor is below one or not finite,
    /// [`FilterError::NotPositiveDefinite`] if $M$ is indefinite, and otherwise what the filter's
    /// `update` returns when it cannot predict the measurement. The belief is then unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::covariance::{Covariance, Dense};
    /// use estimate::filter::{Filter, InflateObserved};
    /// use estimate::gaussian::Kf;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(2.0), Matrix1::new(1.0))?;
    /// let mut filter = Kf::new(Vector1::new(5.0), Dense::new(Matrix1::new(1.0))?)?;
    /// filter.inflate_observed(&sensor, 3.0)?;
    /// assert_eq!(filter.belief().covariance().dense(), Matrix1::new(3.0));
    /// assert_eq!(filter.belief().mean(), &Vector1::new(5.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    fn inflate_observed(
        &mut self,
        model: &H,
        factor: <Self::Report as UpdateReport>::Scalar,
    ) -> Result<(), FilterError>;
}

/// What every filter reports after an update: the measurement log-likelihood.
///
/// ```math
/// \log p(z_k \mid z_{1:k-1})
/// ```
///
/// Every filter family can compute it, so gating, noise tuning and model comparison work the
/// same way across families: sum it over a run to compare models. Report types add what their
/// family knows, such as the innovation and its covariance for Gaussian filters.
///
/// # Examples
///
/// ```
/// use estimate::filter::UpdateReport;
///
/// struct Report {
///     log_likelihood: f64,
/// }
///
/// impl UpdateReport for Report {
///     type Scalar = f64;
///     fn log_marginal_likelihood(&self) -> f64 {
///         self.log_likelihood
///     }
/// }
///
/// let reports = [Report { log_likelihood: -1.0 }, Report { log_likelihood: -0.5 }];
/// let total: f64 = reports.iter().map(UpdateReport::log_marginal_likelihood).sum();
/// assert_eq!(total, -1.5);
/// ```
pub trait UpdateReport {
    /// The scalar type, e.g. `f32` or `f64`.
    type Scalar;

    /// The log-likelihood of the measurement given all earlier ones.
    ///
    /// ```math
    /// \log p(z_k \mid z_{1:k-1}) = \log \int p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})\, dx_k
    /// ```
    ///
    /// # Returns
    ///
    /// $\log p(z_k \mid z_{1:k-1})$, finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::filter::UpdateReport;
    ///
    /// struct Report(f64);
    /// impl UpdateReport for Report {
    ///     type Scalar = f64;
    ///     fn log_marginal_likelihood(&self) -> f64 {
    ///         self.0
    ///     }
    /// }
    ///
    /// assert_eq!(Report(-2.0).log_marginal_likelihood(), -2.0);
    /// ```
    fn log_marginal_likelihood(&self) -> Self::Scalar;
}

/// A point estimate of the state, read from the belief.
///
/// What "the estimate" is depends on the family: the mean for a Gaussian filter, the weighted
/// manifold mean for a particle filter, the most probable cell for a histogram filter. Code that
/// only needs a single state, such as an output predictor, a plot or a controller, asks for this
/// and works with any filter.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::filter::{Estimate, Filter};
///
/// /// Three equally weighted samples of a scalar.
/// struct Samples([f64; 3]);
/// impl Filter for Samples {
///     type State = f64;
///     type Belief = [f64; 3];
///     fn belief(&self) -> &[f64; 3] {
///         &self.0
///     }
/// }
///
/// impl Estimate for Samples {
///     /// x̂ = (1/N) Σ xᵢ
///     fn estimate(&self) -> Result<f64, FilterError> {
///         Ok(self.0.iter().sum::<f64>() / 3.0)
///     }
/// }
///
/// assert_eq!(Samples([1.0, 2.0, 3.0]).estimate()?, 2.0);
/// # Ok::<(), FilterError>(())
/// ```
pub trait Estimate: Filter {
    /// The point estimate $\hat x_k$ of the state.
    ///
    /// # Returns
    ///
    /// A single state summarizing the belief.
    ///
    /// # Errors
    ///
    /// A [`FilterError`] if the estimate cannot be computed, for example
    /// [`FilterError::NotConverged`] for a manifold mean of widely spread particles.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::filter::{Estimate, Filter};
    /// # struct Constant(f64);
    /// # impl Filter for Constant {
    /// #     type State = f64;
    /// #     type Belief = f64;
    /// #     fn belief(&self) -> &f64 {
    /// #         &self.0
    /// #     }
    /// # }
    /// # impl Estimate for Constant {
    /// #     fn estimate(&self) -> Result<f64, FilterError> {
    /// #         Ok(self.0)
    /// #     }
    /// # }
    /// assert_eq!(Constant(4.0).estimate()?, 4.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    fn estimate(&self) -> Result<Self::State, FilterError>;
}
