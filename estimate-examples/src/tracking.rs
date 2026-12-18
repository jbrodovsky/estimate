//! Models for 2-D target tracking: a constant-velocity target, a position sensor and a radar.
//!
//! The target moves at nearly constant velocity; the radar measures range and bearing. The state is $x = (p_x, p_y, v_x, v_y) \in \mathbb{R}^4$, a plain vector, so $\boxplus$ and
//! $\boxminus$ are $+$ and $-$. The models are shared by every tracking example: the KF and EKF
//! here (#23), the UKF and information filter (#27) and the maneuvering-target RBPF (#41).
//!
//! | Model | Kind | Filter that needs only it |
//! |---|---|---|
//! | [`ConstantVelocity`] | the process, written out trait by trait; $\Delta t$ is its input | KF |
//! | [`constant_velocity`] | the same process as a ready-made `LinearProcess` at a fixed $\Delta t$ | KF |
//! | [`position_sensor`] | linear measurement, $z = H x + v$ | KF |
//! | [`Radar`] | nonlinear measurement, $z = h(x) \boxplus v$ on [`RangeBearing`] | EKF |
//!
//! The same process model and the same filter type serve both the KF and the EKF; only the
//! measurement model changes.
//!
//! # Examples
//!
//! One step of each variant:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::manifold::so2::So2;
//! use estimate::nalgebra::{Matrix4, SVector, Vector2, Vector4};
//! use estimate_examples::tracking::{Radar, RangeBearing, constant_velocity, position_sensor};
//!
//! let motion = constant_velocity(1.0, 0.5)?;
//! let mean = Vector4::new(-1000.0, 0.0, 20.0, 0.0);
//! let covariance = Dense::new(Matrix4::identity() * 100.0)?;
//!
//! // KF: a Cartesian position fix.
//! let mut tracker = Kf::new(mean, covariance.clone())?;
//! tracker.predict(&motion, &SVector::zeros())?;
//! tracker.update(&position_sensor(10.0)?, &Vector2::new(-985.0, 3.0))?;
//!
//! // EKF: the same process model and filter type, with a radar at the origin.
//! let radar = Radar { position: Vector2::zeros(), range_deviation: 10.0, bearing_deviation: 0.01 };
//! let mut tracker = Kf::new(mean, covariance)?;
//! tracker.predict(&motion, &SVector::zeros())?;
//! let measured = RangeBearing { range: 985.0, bearing: So2::from_degrees(179.0) };
//! let report = tracker.update(&radar, &measured)?;
//! // The target is just above the -x axis, so h(x) is near 180°: no 2π jump in the innovation.
//! assert!(report.innovation().y.abs() < 0.1);
//! # Ok::<(), FilterError>(())
//! ```

use estimate::FilterError;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearMeasurement, LinearProcess, LinearizeMeasurement, LinearizeProcess,
    MeasurementModel, ProcessModel,
};
use nalgebra::{DMatrix, DVector, Dyn, Matrix2, Matrix2x4, Matrix4, OMatrix, SMatrix, U0, U2, U4, Vector2, Vector4};

/// The nearly-constant-velocity process: white-noise acceleration, discretized exactly.
///
/// The acceleration is white noise of power spectral density $\tilde q$ in each axis. Over a
/// step $\Delta t$:
///
/// ```math
/// x_{k+1} = F x_k + w_k, \qquad
/// F = \begin{bmatrix} I_2 & \Delta t\, I_2 \\ 0 & I_2 \end{bmatrix}, \qquad
/// Q = \tilde q \begin{bmatrix} \tfrac{\Delta t^3}{3} I_2 & \tfrac{\Delta t^2}{2} I_2 \\
///   \tfrac{\Delta t^2}{2} I_2 & \Delta t\, I_2 \end{bmatrix}
/// ```
///
/// There is no control input, so the input is the empty vector `SVector<f64, 0>`. The model is a
/// [`LinearProcess`], which supplies its exact Jacobian $F$ rather than finite differences.
///
/// # Arguments
///
/// * `time_step` - The step $\Delta t$, in seconds.
/// * `acceleration_density` - The power spectral density $\tilde q$, in m²/s³.
///
/// # Returns
///
/// The process model.
///
/// # Errors
///
/// [`FilterError::NonFinite`] if $\Delta t$ or $\tilde q$ is not finite.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianProcess;
/// use estimate::nalgebra::{SVector, Vector4};
/// use estimate_examples::tracking::constant_velocity;
///
/// let motion = constant_velocity(2.0, 0.5)?;
/// let next = motion.transition(&Vector4::new(0.0, 0.0, 20.0, -5.0), &SVector::zeros());
/// assert_eq!(next, Vector4::new(40.0, -10.0, 20.0, -5.0));
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:linear_process]
pub fn constant_velocity(time_step: f64, acceleration_density: f64) -> Result<LinearProcess<f64, U4, U0>, FilterError> {
    let identity = Matrix2::<f64>::identity();
    let mut transition_matrix = Matrix4::<f64>::identity();
    transition_matrix
        .fixed_view_mut::<2, 2>(0, 2)
        .copy_from(&(identity * time_step));
    let mut process_noise = Matrix4::<f64>::zeros();
    process_noise
        .fixed_view_mut::<2, 2>(0, 0)
        .copy_from(&(identity * (time_step.powi(3) / 3.0)));
    let cross = identity * (time_step.powi(2) / 2.0);
    process_noise.fixed_view_mut::<2, 2>(0, 2).copy_from(&cross);
    process_noise.fixed_view_mut::<2, 2>(2, 0).copy_from(&cross);
    process_noise
        .fixed_view_mut::<2, 2>(2, 2)
        .copy_from(&(identity * time_step));
    LinearProcess::new(
        transition_matrix,
        SMatrix::<f64, 4, 0>::zeros(),
        process_noise * acceleration_density,
    )
}
// --8<-- [end:linear_process]

/// The nearly-constant-velocity process, written out trait by trait.
///
/// This is the model [`constant_velocity`] builds from matrices, as you would write it for a
/// process of your own. The struct holds the model's one parameter; the time step is the input,
/// so one model serves any sample rate.
///
/// ```math
/// f(x, \Delta t) = \begin{bmatrix} p + v\, \Delta t \\ v \end{bmatrix}, \qquad
/// Q(\Delta t) = \tilde q \begin{bmatrix} \tfrac{\Delta t^3}{3} I_2 & \tfrac{\Delta t^2}{2} I_2 \\
///   \tfrac{\Delta t^2}{2} I_2 & \Delta t\, I_2 \end{bmatrix}, \qquad
/// F(\Delta t) = \begin{bmatrix} I_2 & \Delta t\, I_2 \\ 0 & I_2 \end{bmatrix}
/// ```
///
/// # Examples
///
/// ```
/// use estimate::model::{GaussianProcess, LinearizeProcess};
/// use estimate::nalgebra::{SVector, Vector4};
/// use estimate_examples::tracking::{ConstantVelocity, constant_velocity};
///
/// let motion = ConstantVelocity { acceleration_density: 0.5 };
/// let state = Vector4::new(0.0, 0.0, 20.0, -5.0);
/// assert_eq!(motion.transition(&state, &2.0), Vector4::new(40.0, -10.0, 20.0, -5.0));
///
/// // It is the same model as the ready-made linear one.
/// let linear = constant_velocity(2.0, 0.5)?;
/// assert_eq!(motion.process_noise(&state, &2.0), linear.process_noise(&state, &SVector::zeros()));
/// assert_eq!(
///     motion.transition_jacobian(&state, &2.0)?,
///     linear.transition_jacobian(&state, &SVector::zeros())?
/// );
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:constant_velocity]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantVelocity {
    /// The acceleration noise power spectral density $\tilde q$, in m²/s³.
    pub acceleration_density: f64,
}

// What the model is: a process on the state (p_x, p_y, v_x, v_y), driven by the time step Δt.
impl ProcessModel<Vector4<f64>> for ConstantVelocity {
    type Input = f64;
}

// What it can compute for a Gaussian filter: the mean f(x, Δt) and the covariance Q(Δt).
impl GaussianProcess<Vector4<f64>> for ConstantVelocity {
    /// $f(x, \Delta t) = (p + v\, \Delta t,\ v)$.
    fn transition(&self, state: &Vector4<f64>, time_step: &f64) -> Vector4<f64> {
        let (position, velocity) = (state.fixed_rows::<2>(0), state.fixed_rows::<2>(2));
        let moved = position + velocity * *time_step;
        Vector4::new(moved.x, moved.y, velocity.x, velocity.y)
    }

    /// $Q(\Delta t)$: white-noise acceleration, integrated over the step.
    fn process_noise(&self, _state: &Vector4<f64>, time_step: &f64) -> Matrix4<f64> {
        let identity = Matrix2::<f64>::identity();
        let cross = identity * (time_step.powi(2) / 2.0 * self.acceleration_density);
        let mut process_noise = Matrix4::zeros();
        // Position block, the two position-velocity blocks, then the velocity block.
        process_noise
            .fixed_view_mut::<2, 2>(0, 0)
            .copy_from(&(identity * (time_step.powi(3) / 3.0 * self.acceleration_density)));
        process_noise.fixed_view_mut::<2, 2>(0, 2).copy_from(&cross);
        process_noise.fixed_view_mut::<2, 2>(2, 0).copy_from(&cross);
        process_noise
            .fixed_view_mut::<2, 2>(2, 2)
            .copy_from(&(identity * (time_step * self.acceleration_density)));
        process_noise
    }
}

// What the EKF also needs: the Jacobian F. The model is linear, so F is exact and constant in x.
// Leaving this impl empty would compute the same matrix by central differences.
impl LinearizeProcess<Vector4<f64>> for ConstantVelocity {
    /// $F(\Delta t) = \begin{bmatrix} I_2 & \Delta t\, I_2 \\ 0 & I_2 \end{bmatrix}$.
    fn transition_jacobian(&self, _state: &Vector4<f64>, time_step: &f64) -> Result<Matrix4<f64>, FilterError> {
        let mut transition_matrix = Matrix4::identity();
        transition_matrix
            .fixed_view_mut::<2, 2>(0, 2)
            .copy_from(&(Matrix2::identity() * *time_step));
        Ok(transition_matrix)
    }
}
// --8<-- [end:constant_velocity]

// The same model on a heap-allocated state. Implementing the traits a second time, for
// `DVector<f64>`, is all it takes: the state is the traits' type parameter, so one model struct
// can serve both. This is the "Dynamic" tab on the tracking page.
// --8<-- [start:constant_velocity_dynamic]
impl ProcessModel<DVector<f64>> for ConstantVelocity {
    type Input = f64;
}

impl GaussianProcess<DVector<f64>> for ConstantVelocity {
    /// $f(x, \Delta t) = F(\Delta t)\, x$. A `DVector` has no named components, so the
    /// dynamic model is written as the matrix product.
    fn transition(&self, state: &DVector<f64>, time_step: &f64) -> DVector<f64> {
        // The compiler cannot check the length, so the model does. A NaN result makes the
        // filter report `FilterError::NonFinite`.
        if state.len() != 4 {
            return DVector::from_element(state.len(), f64::NAN);
        }
        dynamic_transition_matrix(*time_step) * state
    }

    /// $Q(\Delta t)$, as a 4-by-4 `DMatrix`.
    fn process_noise(&self, _state: &DVector<f64>, time_step: &f64) -> DMatrix<f64> {
        let position = time_step.powi(3) / 3.0 * self.acceleration_density;
        let cross = time_step.powi(2) / 2.0 * self.acceleration_density;
        let velocity = time_step * self.acceleration_density;
        #[rustfmt::skip]
        let entries = [
            position, 0.0,      cross,    0.0,
            0.0,      position, 0.0,      cross,
            cross,    0.0,      velocity, 0.0,
            0.0,      cross,    0.0,      velocity,
        ];
        DMatrix::from_row_slice(4, 4, &entries)
    }
}

impl LinearizeProcess<DVector<f64>> for ConstantVelocity {
    /// $F(\Delta t)$, as a 4-by-4 `DMatrix`.
    fn transition_jacobian(&self, state: &DVector<f64>, time_step: &f64) -> Result<DMatrix<f64>, FilterError> {
        if state.len() != 4 {
            return Err(FilterError::DimensionMismatch {
                expected: 4,
                found: state.len(),
            });
        }
        Ok(dynamic_transition_matrix(*time_step))
    }
}

/// $F(\Delta t) = \begin{bmatrix} I_2 & \Delta t\, I_2 \\ 0 & I_2 \end{bmatrix}$ as a `DMatrix`.
fn dynamic_transition_matrix(time_step: f64) -> DMatrix<f64> {
    #[rustfmt::skip]
    let entries = [
        1.0, 0.0, time_step, 0.0,
        0.0, 1.0, 0.0,       time_step,
        0.0, 0.0, 1.0,       0.0,
        0.0, 0.0, 0.0,       1.0,
    ];
    DMatrix::from_row_slice(4, 4, &entries)
}
// --8<-- [end:constant_velocity_dynamic]

/// A Cartesian position sensor: $z = H x + v$, linear and Gaussian, so the KF on it is exact.
///
/// ```math
/// H = \begin{bmatrix} I_2 & 0 \end{bmatrix}, \qquad v \sim \mathcal{N}(0, \sigma_p^2 I_2)
/// ```
///
/// # Arguments
///
/// * `standard_deviation` - The noise $\sigma_p$ on each axis, in metres.
///
/// # Returns
///
/// The measurement model.
///
/// # Errors
///
/// [`FilterError::NonFinite`] if $\sigma_p$ is not finite.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianMeasurement;
/// use estimate::nalgebra::{Vector2, Vector4};
/// use estimate_examples::tracking::position_sensor;
///
/// let sensor = position_sensor(10.0)?;
/// assert_eq!(sensor.observe(&Vector4::new(3.0, 4.0, 20.0, 0.0)), Vector2::new(3.0, 4.0));
/// # Ok::<(), estimate::FilterError>(())
/// ```
// --8<-- [start:position_sensor]
pub fn position_sensor(standard_deviation: f64) -> Result<LinearMeasurement<f64, U2, U4>, FilterError> {
    LinearMeasurement::new(
        Matrix2x4::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        Matrix2::identity() * standard_deviation.powi(2),
    )
}
// --8<-- [end:position_sensor]

/// A range and bearing, $z = (r, b) \in \mathbb{R} \times SO(2)$: the radar's measurement space.
///
/// $\boxplus$ and $\boxminus$ act componentwise, and the bearing's wraps to $(-\pi, \pi]$:
///
/// ```math
/// (r, b) \boxplus \begin{bmatrix} \delta_r \\ \delta_b \end{bmatrix} = (r + \delta_r,\ b \boxplus \delta_b),
/// \qquad
/// (r_1, b_1) \boxminus (r_2, b_2) = \begin{bmatrix} r_1 - r_2 \\ b_1 \boxminus b_2 \end{bmatrix}
/// ```
///
/// Making the measurement a manifold is what keeps the innovation $z \boxminus h(x)$ right when
/// the target crosses the $\pm\pi$ line behind the radar: a bearing of $179°$ against a predicted
/// $-179°$ is an innovation of $-2°$, where plain subtraction on a `Vector2` gives $358°$.
///
/// # Examples
///
/// ```
/// use estimate::manifold::Manifold;
/// use estimate::manifold::so2::So2;
/// use estimate_examples::tracking::RangeBearing;
///
/// let measured = RangeBearing { range: 1000.0, bearing: So2::from_degrees(179.0) };
/// let predicted = RangeBearing { range: 990.0, bearing: So2::from_degrees(-179.0) };
/// let innovation = measured.boxminus(&predicted);
/// assert!((innovation.x - 10.0).abs() < 1e-9);
/// assert!((innovation.y.to_degrees() + 2.0).abs() < 1e-9);
/// ```
// --8<-- [start:range_bearing]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeBearing {
    /// The range $r$, in metres.
    pub range: f64,
    /// The bearing $b$, anticlockwise from the $x$ axis.
    pub bearing: So2<f64>,
}

impl Manifold for RangeBearing {
    type Scalar = f64;
    type Dim = U2;

    fn tangent_dim(&self) -> usize {
        2
    }

    /// $(r, b) \boxplus \delta = (r + \delta_r,\ b \boxplus \delta_b)$.
    fn boxplus(&self, delta: &Vector2<f64>) -> Self {
        Self {
            range: self.range + delta.x,
            bearing: self.bearing.boxplus(&delta.fixed_rows::<1>(1).into_owned()),
        }
    }

    /// $(r_1, b_1) \boxminus (r_2, b_2) = (r_1 - r_2,\ b_1 \boxminus b_2)$.
    fn boxminus(&self, base: &Self) -> Vector2<f64> {
        Vector2::new(self.range - base.range, self.bearing.boxminus(&base.bearing).x)
    }
}
// --8<-- [end:range_bearing]

/// A range-bearing radar at a known position $s$.
///
/// With $\Delta = p - s$ and $r = \lVert \Delta \rVert$:
///
/// ```math
/// z = h(x) \boxplus v, \qquad
/// h(x) = \begin{bmatrix} r \\ \operatorname{atan2}(\Delta_y, \Delta_x) \end{bmatrix}
///   \in \mathbb{R} \times SO(2), \qquad
/// v \sim \mathcal{N}\!\left(0, \operatorname{diag}(\sigma_r^2, \sigma_b^2)\right)
/// ```
///
/// and the analytic Jacobian, which only the position columns touch:
///
/// ```math
/// H = \begin{bmatrix}
///   \Delta_x / r & \Delta_y / r & 0 & 0 \\
///   -\Delta_y / r^2 & \Delta_x / r^2 & 0 & 0
/// \end{bmatrix}
/// ```
///
/// The curvature of $h$ grows like $1/r$, so the EKF's first-order approximation degrades as the
/// target passes close to the radar.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianMeasurement;
/// use estimate::nalgebra::{Vector2, Vector4};
/// use estimate_examples::tracking::Radar;
///
/// let radar = Radar { position: Vector2::new(100.0, 0.0), range_deviation: 10.0, bearing_deviation: 0.02 };
/// let seen = radar.observe(&Vector4::new(100.0, 50.0, 0.0, 0.0));
/// assert!((seen.range - 50.0).abs() < 1e-9);
/// assert!((seen.bearing.degrees() - 90.0).abs() < 1e-9);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Radar {
    /// The radar's position $s$, in metres.
    pub position: Vector2<f64>,
    /// The range noise $\sigma_r$, in metres.
    pub range_deviation: f64,
    /// The bearing noise $\sigma_b$, in radians.
    pub bearing_deviation: f64,
}

impl Radar {
    /// The target's position relative to the radar, $\Delta = p - s$.
    fn offset(&self, state: &Vector4<f64>) -> Vector2<f64> {
        state.fixed_rows::<2>(0) - self.position
    }
}

// --8<-- [start:radar]
// What the model is: a sensor on the tracking state whose reading is a range and a bearing.
impl MeasurementModel<Vector4<f64>> for Radar {
    type Z = RangeBearing;
}

// What it can compute for a Gaussian filter: the expected reading h(x) and its covariance R.
impl GaussianMeasurement<Vector4<f64>> for Radar {
    /// $h(x) = (\lVert \Delta \rVert,\ \operatorname{atan2}(\Delta_y, \Delta_x))$.
    fn observe(&self, state: &Vector4<f64>) -> RangeBearing {
        let offset = self.offset(state);
        RangeBearing {
            range: offset.norm(),
            bearing: So2::from_radians(offset.y.atan2(offset.x)),
        }
    }

    /// $R = \operatorname{diag}(\sigma_r^2, \sigma_b^2)$.
    fn measurement_noise(&self, _state: &Vector4<f64>) -> Matrix2<f64> {
        Matrix2::new(self.range_deviation.powi(2), 0.0, 0.0, self.bearing_deviation.powi(2))
    }
}

// What the EKF also needs: the Jacobian H. The UKF never calls this.
impl LinearizeMeasurement<Vector4<f64>> for Radar {
    /// The analytic $H$ above. At the radar itself ($r = 0$) the bearing is undefined, which is
    /// reported as [`FilterError::NonFinite`].
    fn observation_jacobian(&self, state: &Vector4<f64>) -> Result<Matrix2x4<f64>, FilterError> {
        let offset = self.offset(state);
        let range_squared = offset.norm_squared();
        let range = range_squared.sqrt();
        if !(range > 0.0 && range.is_finite()) {
            return Err(FilterError::NonFinite);
        }
        Ok(Matrix2x4::new(
            offset.x / range,
            offset.y / range,
            0.0,
            0.0,
            -offset.y / range_squared,
            offset.x / range_squared,
            0.0,
            0.0,
        ))
    }
}
// --8<-- [end:radar]

// The radar on a heap-allocated state. The measurement stays a fixed-size `RangeBearing`: fixed
// and dynamic sizes mix, and $H$ is then 2 rows by a run-time number of columns.
// --8<-- [start:radar_dynamic]
impl Radar {
    /// The target's position relative to the radar, $\Delta = p - s$, or `None` if the state
    /// does not have four entries.
    fn dynamic_offset(&self, state: &DVector<f64>) -> Option<Vector2<f64>> {
        let &[position_x, position_y, _, _] = state.as_slice() else {
            return None;
        };
        Some(Vector2::new(position_x, position_y) - self.position)
    }
}

impl MeasurementModel<DVector<f64>> for Radar {
    type Z = RangeBearing;
}

impl GaussianMeasurement<DVector<f64>> for Radar {
    /// $h(x) = (\lVert \Delta \rVert,\ \operatorname{atan2}(\Delta_y, \Delta_x))$.
    fn observe(&self, state: &DVector<f64>) -> RangeBearing {
        // A state of the wrong length gives a NaN reading, which the filter reports as an error.
        let offset = self
            .dynamic_offset(state)
            .unwrap_or_else(|| Vector2::from_element(f64::NAN));
        RangeBearing {
            range: offset.norm(),
            bearing: So2::from_radians(offset.y.atan2(offset.x)),
        }
    }

    /// $R = \operatorname{diag}(\sigma_r^2, \sigma_b^2)$: fixed-size, like the measurement.
    fn measurement_noise(&self, _state: &DVector<f64>) -> Matrix2<f64> {
        Matrix2::new(self.range_deviation.powi(2), 0.0, 0.0, self.bearing_deviation.powi(2))
    }
}

impl LinearizeMeasurement<DVector<f64>> for Radar {
    /// The analytic $H$, 2 rows by `state.len()` columns.
    fn observation_jacobian(&self, state: &DVector<f64>) -> Result<OMatrix<f64, U2, Dyn>, FilterError> {
        let offset = self.dynamic_offset(state).ok_or(FilterError::DimensionMismatch {
            expected: 4,
            found: state.len(),
        })?;
        let range_squared = offset.norm_squared();
        let range = range_squared.sqrt();
        if !(range > 0.0 && range.is_finite()) {
            return Err(FilterError::NonFinite);
        }
        #[rustfmt::skip]
        let entries = [
            offset.x / range,          offset.y / range,         0.0, 0.0,
            -offset.y / range_squared, offset.x / range_squared, 0.0, 0.0,
        ];
        Ok(OMatrix::<f64, U2, Dyn>::from_row_slice(&entries))
    }
}
// --8<-- [end:radar_dynamic]

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use estimate::FilterError;
    use estimate::manifold::axioms;
    use estimate::manifold::so2::So2;
    use estimate::model::{
        GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel,
    };
    use nalgebra::{Matrix2, Matrix2x4, SVector, Vector2, Vector4};
    use proptest::prelude::*;

    use super::{Radar, RangeBearing, constant_velocity};

    /// A [`Radar`] whose Jacobian is the central-difference default, to check the analytic one.
    struct NumericRadar(Radar);

    impl MeasurementModel<Vector4<f64>> for NumericRadar {
        type Z = RangeBearing;
    }

    impl GaussianMeasurement<Vector4<f64>> for NumericRadar {
        fn observe(&self, state: &Vector4<f64>) -> RangeBearing {
            self.0.observe(state)
        }
        fn measurement_noise(&self, state: &Vector4<f64>) -> Matrix2<f64> {
            self.0.measurement_noise(state)
        }
    }

    impl LinearizeMeasurement<Vector4<f64>> for NumericRadar {}

    proptest! {
        #[test]
        fn range_bearing_satisfies_axioms(
            range in 1.0..1e4_f64, bearing in -PI..=PI,
            other_range in 1.0..1e4_f64, other_bearing in -PI..=PI,
            step_range in -100.0..100.0_f64, step_bearing in -3.1..3.1_f64,
        ) {
            let base = RangeBearing { range, bearing: So2::from_radians(bearing) };
            let target = RangeBearing { range: other_range, bearing: So2::from_radians(other_bearing) };
            axioms::check(&base, &target, &Vector2::new(step_range, step_bearing), 1e-9)?;
        }

        /// The analytic radar Jacobian matches central differences, including behind the radar
        /// where the bearing crosses ±π.
        #[test]
        fn radar_jacobian_matches_finite_differences(
            east in -5000.0..5000.0_f64, north in -5000.0..5000.0_f64,
        ) {
            prop_assume!(Vector2::new(east, north).norm() > 10.0);
            let radar = Radar { position: Vector2::new(50.0, -20.0), range_deviation: 10.0, bearing_deviation: 0.02 };
            let state = Vector4::new(east + 50.0, north - 20.0, 3.0, -4.0);
            let analytic = radar.observation_jacobian(&state)?;
            let numeric = NumericRadar(radar).observation_jacobian(&state)?;
            prop_assert!((analytic - numeric).norm() < 1e-6 * analytic.norm(), "{analytic} vs {numeric}");
        }
    }

    #[test]
    fn radar_jacobian_at_the_radar_is_an_error() {
        let radar = Radar {
            position: Vector2::new(1.0, 2.0),
            range_deviation: 1.0,
            bearing_deviation: 0.1,
        };
        let at_radar = Vector4::new(1.0, 2.0, 5.0, 5.0);
        assert_eq!(
            radar.observation_jacobian(&at_radar),
            Err::<Matrix2x4<f64>, _>(FilterError::NonFinite)
        );
    }

    #[test]
    fn constant_velocity_matches_the_closed_form() {
        let (time_step, density) = (0.5, 2.0);
        let motion = constant_velocity(time_step, density).unwrap();
        let state = Vector4::new(1.0, 2.0, 3.0, 4.0);
        let jacobian = motion.transition_jacobian(&state, &SVector::zeros()).unwrap();
        assert_eq!(jacobian * state, Vector4::new(2.5, 4.0, 3.0, 4.0));
        let noise = motion.process_noise(&state, &SVector::zeros());
        assert!((noise[(0, 0)] - density * time_step.powi(3) / 3.0).abs() < 1e-15);
        assert!((noise[(0, 2)] - density * time_step.powi(2) / 2.0).abs() < 1e-15);
        assert!((noise[(3, 3)] - density * time_step).abs() < 1e-15);
        assert_eq!(noise[(0, 1)], 0.0);
        assert_eq!(noise, noise.transpose());
    }
}
