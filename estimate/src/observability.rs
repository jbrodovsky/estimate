//! Observability: what the measurements of a span of time say about the state, and what they can't.
//!
//! Whether a state can be estimated depends on the measurements and on how the system moves. A compass sees the heading
//! of a vehicle. GNSS alone does not while it stands, and does once it drives. [`Observability`] works that out for any
//! model that an EKF can use, before a filter is built.
//!
//! - [`Observability`] — collects the predictions and measurements of a span
//! - [`ObservabilityReport`] — which directions of the error the span observes, and how strongly
//! - [`Direction`] — one of them, in terms of the [blocks](crate::blocks) of the state
//!
//! # What the numbers depend on
//!
//! - **The scales.** Metres and radians can't be compared. The caller says for each component what a deviation of one is, best what
//!   was known before. All information is relative to that, and with other scales the directions are others, too. Only what is not
//!   observed at all does not depend on them.
//! - **The length of the span.** Every measurement adds information, and most systems need some motion before they show
//!   all of their state. A longer span never observes less.
//! - **Where the models are linearized.** Along another trajectory other things are observed. Use a simulated truth. At the
//!   estimates of a running filter, which jump with every update, something can look observed that is not.
//! - **No process noise.** The motion is taken to be exact, so the information is an upper bound of what a filter gets out of
//!   the span.
//!
//! # Examples
//!
//! A cart with a sensor for its position. One reading says nothing about the velocity, and two do:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::blocks::{Block, Component, Label};
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, SMatrix, SVector, Vector2};
//! use estimate::observability::Observability;
//!
//! struct Motion;
//! impl Label for Motion {
//!     const NAME: &'static str = "motion";
//!     const COMPONENTS: &'static [Component] = &[Component::new("position", "m"), Component::new("velocity", "m/s")];
//! }
//!
//! let cart = LinearProcess::new(Matrix2::new(1.0, 1.0, 0.0, 1.0), SMatrix::<f64, 2, 0>::zeros(), Matrix2::zeros())?;
//! let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.01))?;
//! let state = Vector2::new(0.0, 1.0);
//! // Before, the position was known to 5 m and the velocity to 2 m/s.
//! let scales = Vector2::new(5.0, 2.0);
//!
//! let mut span = Observability::new();
//! span.update(&state, &sensor)?;
//! let report = span.report(&scales)?;
//! for unobserved in report.directions().filter(|direction| !direction.is_observed()) {
//!     for (_, component, share) in unobserved.components::<Block<Motion, Vector2<f64>>>() {
//!         assert_eq!(share, if component.name == "velocity" { 1.0 } else { 0.0 });
//!     }
//! }
//! assert_eq!(report.remaining_deviations().y, 2.0);
//!
//! span.predict(&state, &cart, &SVector::zeros())?;
//! span.update(&state, &sensor)?;
//! assert!(span.report(&scales)?.directions().all(|direction| direction.is_observed()));
//! # Ok::<(), FilterError>(())
//! ```

use nalgebra::allocator::Allocator;
use nalgebra::{Cholesky, DefaultAllocator, DimDiff, DimName, DimSub, OMatrix, OVector, RealField, SymmetricEigen, U1};

use crate::FilterError;
use crate::blocks::{BlockPlace, Component, Layout};
use crate::covariance::{all_finite, symmetrize};
use crate::manifold::{Manifold, Tangent};
use crate::model::{
    GaussianMeasurement, LinearizeMeasurement, LinearizeProcess, StateMatrix, correlation_tolerance,
    eliminate_largest_pivot,
};

/// What a span of predictions and measurements says about the state at its start.
///
/// An error $\delta$ of the state at the start of the span becomes $\Phi_k \delta$ at step $k$, and changes the
/// measurement there by $H_k \Phi_k \delta$. Set against the noise and summed, that is the observability Gramian:
///
/// ```math
/// \Phi_{k+1} = F_k \Phi_k, \qquad
/// \mathcal{O} = \sum_k \Phi_k^\top H_k^\top R_k^{-1} H_k \Phi_k
/// ```
///
/// $\delta^\top \mathcal{O} \delta$ says how many standard deviations of the noise, squared, the error makes in all
/// measurements together. If it is zero, no measurement tells the two states apart.
///
/// Call [`predict`](Observability::predict) and [`update`](Observability::update) along a trajectory, in the order of a filter,
/// and [`report`](Observability::report) whenever you want to know. For another span, start a new one. No measurement values
/// are needed.
///
/// See the [module docs](self#what-the-numbers-depend-on) for what the numbers depend on.
///
/// # Examples
///
/// See the [module docs](self).
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::LinearMeasurement;
/// use estimate::nalgebra::{Matrix1, Vector1};
/// use estimate::observability::Observability;
///
/// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(4.0))?;
/// let mut span = Observability::new();
/// span.update(&Vector1::new(0.0_f64), &sensor)?;
/// span.update(&Vector1::new(0.0_f64), &sensor)?;
/// assert_eq!(span.gramian().x, 0.5);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Observability<X: Manifold>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// $\Phi_k$.
    transition: StateMatrix<X>,
    /// $\mathcal{O}$.
    gramian: StateMatrix<X>,
}

impl<X: Manifold> Default for Observability<X>
where
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T, X> Observability<X>
where
    T: RealField,
    X: Manifold<Scalar = T>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    /// A span that starts here, without a measurement yet.
    ///
    /// # Returns
    ///
    /// The span, whose Gramian is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::nalgebra::{Matrix2, Vector2};
    /// use estimate::observability::Observability;
    ///
    /// assert_eq!(Observability::<Vector2<f64>>::new().gramian(), &Matrix2::zeros());
    /// ```
    pub fn new() -> Self {
        Self {
            transition: StateMatrix::<X>::identity(),
            gramian: StateMatrix::<X>::zeros(),
        }
    }

    /// Moves on by one step of the process.
    ///
    /// # Arguments
    ///
    /// * `state` - The state before the step, where the model is linearized.
    /// * `model` - The process model.
    /// * `input` - Its input.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the span has the step.
    ///
    /// # Errors
    ///
    /// Those of the model's Jacobian, and [`FilterError::NonFinite`] if the product of the Jacobians overflows, as for an unstable
    /// system over a long span. On error the span is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::{LinearMeasurement, LinearProcess};
    /// use estimate::nalgebra::{Matrix1, Vector1};
    /// use estimate::observability::Observability;
    ///
    /// // What halves in a step is seen half as well after it.
    /// let decay = LinearProcess::new(Matrix1::new(0.5), Matrix1::new(0.0), Matrix1::new(0.0))?;
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let state = Vector1::new(8.0_f64);
    /// let mut span = Observability::new();
    /// span.predict(&state, &decay, &Vector1::zeros())?;
    /// span.update(&(state * 0.5), &sensor)?;
    /// assert_eq!(span.gramian().x, 0.25);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn predict<P: LinearizeProcess<X>>(
        &mut self,
        state: &X,
        model: &P,
        input: &P::Input,
    ) -> Result<(), FilterError> {
        self.transition = all_finite(model.transition_jacobian(state, input)? * &self.transition)?;
        Ok(())
    }

    /// Adds a measurement.
    ///
    /// # Arguments
    ///
    /// * `state` - The state when it is taken, where the model is linearized.
    /// * `sensor` - The measurement model.
    ///
    /// # Returns
    ///
    /// `Ok(())` once the span has the measurement.
    ///
    /// # Errors
    ///
    /// Those of the sensor's Jacobian, [`FilterError::NotPositiveDefinite`] if $R$ has no Cholesky factor, since a measurement
    /// without noise has no finite information, and [`FilterError::NonFinite`]. On error the span is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector2};
    /// use estimate::observability::Observability;
    ///
    /// // Only the sum of the two is measured.
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(0.25))?;
    /// let mut span = Observability::new();
    /// span.update(&Vector2::new(0.0_f64, 0.0), &sensor)?;
    /// assert_eq!(span.gramian(), &Matrix2::new(4.0, 4.0, 4.0, 4.0));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn update<H, M>(&mut self, state: &X, sensor: &H) -> Result<(), FilterError>
    where
        M: DimName,
        H: GaussianMeasurement<X> + LinearizeMeasurement<X>,
        H::Z: Manifold<Dim = M>,
        DefaultAllocator: Allocator<M> + Allocator<M, M> + Allocator<M, X::Dim>,
    {
        let noise = symmetrize(&all_finite(sensor.measurement_noise(state))?);
        let root = Cholesky::new(noise).ok_or(FilterError::NotPositiveDefinite)?;
        // L⁻¹ H Φ, with R = L Lᵀ.
        let whitened = root
            .l_dirty()
            .solve_lower_triangular(&(sensor.observation_jacobian(state)? * &self.transition))
            .ok_or(FilterError::NotPositiveDefinite)?;
        self.gramian = all_finite(&self.gramian + whitened.tr_mul(&whitened))?;
        Ok(())
    }

    /// The observability Gramian.
    ///
    /// # Returns
    ///
    /// $\mathcal{O}$, $n \times n$, in the tangent space at the state at the start of the span and in the units of the state.
    ///
    /// # Examples
    ///
    /// See [`Observability`].
    ///
    /// ```
    /// use estimate::nalgebra::Vector1;
    /// use estimate::observability::Observability;
    ///
    /// let span = Observability::<Vector1<f64>>::new();
    /// assert_eq!(span.gramian().x, 0.0);
    /// ```
    pub const fn gramian(&self) -> &StateMatrix<X> {
        &self.gramian
    }

    /// Which directions of the error the span observes, and how strongly.
    ///
    /// With the scales $D = \operatorname{diag}(d)$ it takes apart
    ///
    /// ```math
    /// D\, \mathcal{O}\, D = \sum_i \lambda_i\, v_i v_i^\top
    /// ```
    ///
    /// Each $v_i$ is a [`Direction`] and $\lambda_i$ its information. A $\lambda_i$ that is within rounding of zero, compared with the
    /// largest, is zero. Where several directions are not observed, any mixture of them isn't either. Those that lie along
    /// single components are chosen then, as far as there are such.
    ///
    /// # Arguments
    ///
    /// * `scales` - A deviation $d_i > 0$ for each component of the error, in its unit: how well it was known before, or
    ///   what would be a large error.
    ///
    /// # Returns
    ///
    /// The report.
    ///
    /// # Errors
    ///
    /// [`FilterError::InvalidArgument`] if a scale is not finite and positive, or the state has no component,
    /// [`FilterError::NonFinite`] if the scaled Gramian is not finite, and [`FilterError::NotConverged`] if its eigenvalues can't
    /// be found.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector2};
    /// use estimate::observability::Observability;
    ///
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(1.0))?;
    /// let mut span = Observability::new();
    /// span.update(&Vector2::new(0.0_f64, 0.0), &sensor)?;
    /// // The first component was known to 3, and is now measured to 1.
    /// let report = span.report(&Vector2::new(3.0, 3.0))?;
    /// let information: Vec<f64> = report.directions().map(|direction| direction.information()).collect();
    /// assert_eq!(information, [0.0, 9.0]);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn report(&self, scales: &Tangent<X>) -> Result<ObservabilityReport<T, X::Dim>, FilterError>
    where
        X::Dim: DimSub<U1>,
        DefaultAllocator: Allocator<DimDiff<X::Dim, U1>>,
    {
        let usable = |scale: &T| scale.is_finite() && *scale > T::zero();
        if X::Dim::DIM == 0 || !scales.iter().all(usable) {
            return Err(FilterError::InvalidArgument);
        }
        let scaling = StateMatrix::<X>::from_diagonal(scales);
        let scaled = symmetrize(&all_finite(&scaling * &self.gramian * &scaling)?);
        let eigen =
            SymmetricEigen::try_new(scaled, T::default_epsilon(), MAX_ITERATIONS).ok_or(FilterError::NotConverged)?;
        let null_below = correlation_tolerance::<T, X::Dim>() * eigen.eigenvalues.amax();
        let mut report = ObservabilityReport {
            scales: scales.clone(),
            information: all_finite(eigen.eigenvalues)?.map(|value| if value > null_below { value } else { T::zero() }),
            directions: eigen.eigenvectors,
        };
        report.sort();
        report.align_unobserved();
        Ok(report)
    }
}

/// Bound on the iterations for the eigenvalues. A few per dimension are usual.
const MAX_ITERATIONS: usize = 10_000;

/// What a span observes, one direction at a time. From [`Observability::report`].
///
/// # Examples
///
/// See the [module docs](self).
///
/// ```
/// use estimate::FilterError;
/// use estimate::nalgebra::Vector2;
/// use estimate::observability::Observability;
///
/// // Without a measurement, nothing is observed.
/// let report = Observability::<Vector2<f64>>::new().report(&Vector2::new(1.0, 1.0))?;
/// assert_eq!(report.directions().filter(|direction| direction.is_observed()).count(), 0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservabilityReport<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// $d$.
    scales: OVector<T, N>,
    /// $\lambda_i$, the smallest first.
    information: OVector<T, N>,
    /// $v_i$ in column $i$.
    directions: OMatrix<T, N, N>,
}

impl<T: RealField, N: DimName> ObservabilityReport<T, N>
where
    DefaultAllocator: Allocator<N> + Allocator<N, N>,
{
    /// Puts the direction with the least information first.
    fn sort(&mut self) {
        for _ in 0..N::DIM {
            for (left, right) in (0..N::DIM).zip(1..N::DIM) {
                if self.information.get(left) > self.information.get(right) {
                    self.information.swap_rows(left, right);
                    self.directions.swap_columns(left, right);
                }
            }
        }
    }

    /// Turns the directions without information among themselves, so that they lie along the components.
    ///
    /// The projection $\Pi$ onto them is taken apart by pivots: the component $p$ with the largest part in what is left
    /// gives the direction $\Pi e_p / \sqrt{\Pi_{pp}}$, which is the one closest to that component.
    fn align_unobserved(&mut self) {
        let unobserved = self.information.iter().filter(|value| value.is_zero()).count();
        let mut projection = OMatrix::<T, N, N>::zeros();
        for direction in self.directions.column_iter().take(unobserved) {
            projection.ger(T::one(), &direction, &direction, T::one());
        }
        // Of a projection with a rank left, the largest pivot is at least 1/n.
        let null_below = T::default_epsilon().sqrt();
        // Each elimination writes the column of its pivot, which is the only one that is read.
        let mut factor = OMatrix::<T, N, N>::zeros();
        for index in 0..unobserved {
            let Some(pivot) = eliminate_largest_pivot(&mut projection, &mut factor, &null_below) else {
                break;
            };
            if let (Some(mut direction), Some(aligned)) = (
                self.directions.column_iter_mut().nth(index),
                factor.column_iter().nth(pivot),
            ) {
                direction.copy_from(&aligned);
            }
        }
    }

    /// The directions, from the least observed to the best.
    ///
    /// # Returns
    ///
    /// An iterator over all $n$ of them. In the scaled state they are orthogonal.
    ///
    /// # Examples
    ///
    /// See the [module docs](self).
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::nalgebra::Vector2;
    /// # use estimate::observability::Observability;
    /// let report = Observability::<Vector2<f64>>::new().report(&Vector2::new(1.0, 1.0))?;
    /// assert_eq!(report.directions().count(), 2);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn directions(&self) -> impl Iterator<Item = Direction<T, N>> {
        self.information
            .iter()
            .zip(self.directions.column_iter())
            .map(|(information, direction)| Direction {
                information: information.clone(),
                scaled: direction.into_owned(),
                scales: self.scales.clone(),
            })
    }

    /// How uncertain each component still is after the span, if its scale was the deviation before.
    ///
    /// ```math
    /// \sigma_i = d_i \sqrt{\left[ (I + D\, \mathcal{O}\, D)^{-1} \right]_{ii}}
    /// ```
    ///
    /// Unlike the directions, this says what a single component gains. It can stay near $d_i$ although the component has a part in
    /// a direction that is well observed, because it has one in an unobserved direction, too.
    ///
    /// # Returns
    ///
    /// $\sigma_i \le d_i$, in the units of the state, for the state at the start of the span.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector2};
    /// use estimate::observability::Observability;
    ///
    /// // A precise sensor for the sum of two components says little about either of them.
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(1e-6))?;
    /// let mut span = Observability::new();
    /// span.update(&Vector2::new(0.0_f64, 0.0), &sensor)?;
    /// let deviations = span.report(&Vector2::new(1.0, 1.0))?.remaining_deviations();
    /// assert!((deviations.x - 0.5_f64.sqrt()).abs() < 1e-3);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn remaining_deviations(&self) -> OVector<T, N> {
        let mut variances = OVector::<T, N>::zeros();
        for (information, direction) in self.information.iter().zip(self.directions.column_iter()) {
            let remaining = (T::one() + information.clone()).recip();
            for (variance, entry) in variances.iter_mut().zip(direction.iter()) {
                *variance += entry.clone().powi(2) * remaining.clone();
            }
        }
        variances.map(T::sqrt).component_mul(&self.scales)
    }
}

/// A direction of the error, and what a span says about it. From [`ObservabilityReport::directions`].
///
/// # Examples
///
/// See the [module docs](self).
///
/// ```
/// use estimate::FilterError;
/// use estimate::nalgebra::Vector1;
/// use estimate::observability::Observability;
///
/// let report = Observability::<Vector1<f64>>::new().report(&Vector1::new(2.0))?;
/// let direction = report.directions().next();
/// let described = direction.map(|direction| (direction.information(), direction.error().x.abs()));
/// assert_eq!(described, Some((0.0, 2.0)));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Direction<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N>,
{
    /// $\lambda$.
    information: T,
    /// $v$, of length one.
    scaled: OVector<T, N>,
    /// $d$.
    scales: OVector<T, N>,
}

impl<T: RealField, N: DimName> Direction<T, N>
where
    DefaultAllocator: Allocator<N>,
{
    /// How strongly the direction is observed.
    ///
    /// # Returns
    ///
    /// $\lambda \ge 0$. If the direction was uncertain by its scale before, it is uncertain by $1 / \sqrt{1 + \lambda}$ of that after the
    /// span. So $\lambda = 1$ says as much as was known before, 100 says ten times as much, and below 1 the span
    /// is of little use here.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    /// use estimate::observability::Observability;
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01))?;
    /// let mut span = Observability::new();
    /// span.update(&Vector1::new(0.0_f64), &sensor)?;
    /// for direction in span.report(&Vector1::new(1.0))?.directions() {
    ///     assert!((direction.information() - 100.0).abs() < 1e-9);
    /// }
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn information(&self) -> T {
        self.information.clone()
    }

    /// Whether the span says anything about the direction.
    ///
    /// # Returns
    ///
    /// `false` if the information is zero, that is, if it is not above the rounding error beside that of the best observed
    /// direction. Then no measurement of the span tells apart two states that differ along it, to first order.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::nalgebra::Vector1;
    /// # use estimate::observability::Observability;
    /// let report = Observability::<Vector1<f64>>::new().report(&Vector1::new(1.0))?;
    /// assert!(report.directions().all(|direction| !direction.is_observed()));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn is_observed(&self) -> bool {
        !self.information.is_zero()
    }

    /// The error of the state that the direction stands for, of the size of the scales.
    ///
    /// # Returns
    ///
    /// $D v$, in the units of the state and in the tangent space at the start of the span. The opposite error is the same direction.
    ///
    /// # Examples
    ///
    /// A sensor for the difference of two lengths can't see that both are off by the same:
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector2};
    /// use estimate::observability::Observability;
    ///
    /// let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, -1.0), Matrix1::new(1.0))?;
    /// let mut span = Observability::new();
    /// span.update(&Vector2::new(0.0_f64, 0.0), &sensor)?;
    /// let report = span.report(&Vector2::new(2.0, 2.0))?;
    /// for unobserved in report.directions().filter(|direction| !direction.is_observed()) {
    ///     let error = unobserved.error();
    ///     assert!((error.x - error.y).abs() < 1e-9 && (error.norm() - 2.0).abs() < 1e-9);
    /// }
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn error(&self) -> OVector<T, N> {
        self.scaled.component_mul(&self.scales)
    }

    /// The direction in terms of the blocks of a state.
    ///
    /// `X` only names the rows, so it needn't be the state itself. For a state without blocks, such as an attitude, give a
    /// [`Block`](crate::blocks::Block) of it with a label that says what its components are.
    ///
    /// # Returns
    ///
    /// An iterator over the components of the state in their order, each with its block and its share in the direction, $v_i^2$. The
    /// shares add up to one. In the order of the rows, zeros included.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::blocks::{Block, Component, Label};
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Matrix1x2, Vector2};
    /// use estimate::observability::Observability;
    ///
    /// struct Scale;
    /// impl Label for Scale {
    ///     const NAME: &'static str = "scale";
    ///     const COMPONENTS: &'static [Component] = &[Component::new("load", "kg"), Component::new("tare", "kg")];
    /// }
    /// // It reads the load and its own tare together.
    /// let reading = LinearMeasurement::new(Matrix1x2::new(1.0, 1.0), Matrix1::new(1.0))?;
    /// let mut span = Observability::new();
    /// span.update(&Vector2::new(5.0_f64, 0.0), &reading)?;
    /// let report = span.report(&Vector2::new(1.0, 1.0))?;
    /// for unobserved in report.directions().filter(|direction| !direction.is_observed()) {
    ///     for (block, component, share) in unobserved.components::<Block<Scale, Vector2<f64>>>() {
    ///         assert_eq!(block.name, "scale");
    ///         assert!((share - 0.5).abs() < 1e-9, "half of it is the {}", component.name);
    ///     }
    /// }
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn components<X: Layout + Manifold<Dim = N>>(&self) -> impl Iterator<Item = (BlockPlace, Component, T)> {
        self.scaled.iter().enumerate().filter_map(|(row, entry)| {
            let (block, component) = X::component_at(row)?;
            Some((block, component, entry.clone().powi(2)))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::{Matrix1, Matrix2, Matrix2x3, Matrix3, SMatrix, SVector, Vector2, Vector3, Vector4};
    use proptest::prelude::*;

    use super::Observability;
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Filter, Predict, Update};
    use crate::gaussian::Kf;
    use crate::model::{LinearMeasurement, LinearProcess};

    /// A linear process without an input or noise.
    fn exact<const N: usize>(transition: SMatrix<f64, N, N>) -> LinearProcess<f64, nalgebra::Const<N>, nalgebra::U0> {
        LinearProcess::new(transition, SMatrix::zeros(), SMatrix::zeros()).unwrap()
    }

    proptest! {
        /// Without process noise the Gramian is the information that a Kalman filter gains.
        #[test]
        fn agrees_with_a_kalman_filter(
            transition in prop::array::uniform9(-0.4..0.4_f64),
            steps in prop::collection::vec((prop::array::uniform6(-2.0..2.0_f64), 0.1..2.0_f64), 1..6),
        ) {
            let transition = Matrix3::identity() + Matrix3::from_column_slice(&transition);
            let motion = exact(transition);
            let scales = Vector3::new(1.0, 2.0, 0.5);
            let prior = Matrix3::from_diagonal(&scales.map(|scale| scale * scale));
            let mut filter = Kf::new(Vector3::zeros(), Dense::new(prior)?)?;
            let mut span = Observability::new();
            // Takes an error at the start to the end.
            let mut whole = Matrix3::identity();
            for (entries, variance) in steps {
                let sensor = LinearMeasurement::new(Matrix2x3::from_column_slice(&entries), Matrix2::identity() * variance)?;
                span.update(filter.belief().mean(), &sensor)?;
                filter.update(&sensor, &Vector2::zeros())?;
                span.predict(filter.belief().mean(), &motion, &SVector::zeros())?;
                filter.predict(&motion, &SVector::zeros())?;
                whole = transition * whole;
            }
            let at_start = (prior.try_inverse().unwrap() + span.gramian()).try_inverse().unwrap();
            let expected = whole * at_start * whole.transpose();
            let covariance = filter.belief().covariance().dense();
            prop_assert!((covariance - expected).norm() < 1e-8 * (1.0 + expected.norm()), "{covariance} vs {expected}");

            let deviations = span.report(&scales)?.remaining_deviations();
            for (deviation, variance) in deviations.iter().zip(at_start.diagonal().iter()) {
                prop_assert!((deviation - variance.sqrt()).abs() < 1e-8);
            }
        }

        /// The directions rebuild the scaled Gramian, and the information is sorted.
        #[test]
        fn the_directions_make_up_the_gramian(entries in prop::array::uniform6(-2.0..2.0_f64)) {
            let mut span = Observability::new();
            let sensor = LinearMeasurement::new(Matrix2x3::from_column_slice(&entries), Matrix2::identity())?;
            span.update(&Vector3::zeros(), &sensor)?;
            let directions: Vec<_> = span.report(&Vector3::new(1.0, 1.0, 1.0))?.directions().collect();
            prop_assert!(!directions[0].is_observed(), "two rows can't observe three states");
            prop_assert!(directions.is_sorted_by_key(super::Direction::information));
            let sum: Matrix3<f64> = directions
                .iter()
                .map(|direction| direction.error() * direction.error().transpose() * direction.information())
                .sum();
            prop_assert!((sum - span.gramian()).norm() < 1e-10 * (1.0 + span.gramian().norm()));
        }
    }

    /// With several unobserved directions, each is a component if it can be.
    #[test]
    fn unobserved_directions_lie_along_components() {
        // Sees the second state, and a mixture of the first and the third: the fourth is free, and one mixture.
        let row = SMatrix::<f64, 2, 4>::new(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0);
        let sensor = LinearMeasurement::new(row, Matrix2::identity() * 1e-4).unwrap();
        let mut span = Observability::new();
        span.update(&Vector4::zeros(), &sensor).unwrap();
        let report = span.report(&Vector4::repeat(1.0)).unwrap();
        let unobserved: Vec<_> = report
            .directions()
            .filter(|direction| !direction.is_observed())
            .map(|direction| direction.error().map(|entry| entry * entry))
            .collect();
        assert_eq!(unobserved.len(), 2);
        assert!((unobserved[0] - Vector4::new(0.0, 0.0, 0.0, 1.0)).norm() < 1e-12);
        assert!((unobserved[1] - Vector4::new(0.5, 0.0, 0.5, 0.0)).norm() < 1e-12);
    }

    /// What isn't observed doesn't depend on the units, however far apart they are.
    #[test]
    fn units_do_not_change_what_is_observed() {
        // Position, velocity, and a constant offset of the sensor in units a million times smaller.
        for unit in [1.0, 1e-6, 1e6] {
            let motion = exact(Matrix3::new(1.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0));
            let sensor = LinearMeasurement::new(SMatrix::<f64, 1, 3>::new(1.0, 0.0, unit), Matrix1::new(0.01)).unwrap();
            let mut span = Observability::new();
            for _ in 0..50 {
                span.update(&Vector3::zeros(), &sensor).unwrap();
                span.predict(&Vector3::zeros(), &motion, &SVector::zeros()).unwrap();
            }
            let report = span.report(&Vector3::new(1.0, 1.0, 1.0 / unit)).unwrap();
            let observed: Vec<_> = report.directions().map(|direction| direction.is_observed()).collect();
            assert_eq!(observed, [false, true, true]);
            let error = report.directions().next().unwrap().error();
            assert!((error.x + error.z * unit).abs() < 1e-7, "{error}");
        }
    }

    #[test]
    fn errors_leave_the_span_as_it_was() {
        let mut span = Observability::new();
        let sensor = LinearMeasurement::new(Matrix2::identity(), Matrix2::identity()).unwrap();
        span.update(&Vector2::zeros(), &sensor).unwrap();
        let unchanged = span.clone();
        let exact_sensor = LinearMeasurement::new(Matrix2::identity(), Matrix2::zeros()).unwrap();
        assert_eq!(
            span.update(&Vector2::zeros(), &exact_sensor),
            Err(FilterError::NotPositiveDefinite)
        );
        let exploding = exact(Matrix2::identity() * 1e200);
        span.predict(&Vector2::zeros(), &exploding, &SVector::zeros()).unwrap();
        let once = span.clone();
        assert_eq!(
            span.predict(&Vector2::zeros(), &exploding, &SVector::zeros()),
            Err(FilterError::NonFinite)
        );
        assert_eq!(span, once);
        assert_eq!(span.gramian(), unchanged.gramian());
    }

    #[test]
    fn bad_scales_are_refused() {
        let span = Observability::<Vector2<f64>>::default();
        for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                span.report(&Vector2::new(1.0, scale)).unwrap_err(),
                FilterError::InvalidArgument
            );
        }
    }
}
