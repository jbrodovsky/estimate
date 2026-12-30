//! Recursive Bayesian estimation in Rust, written the way the math is written.
//!
//! Filters only ever call the model's functions — $f(x)$, $h(x)$ and the noise models — and never
//! know what problem they are solving. States live on manifolds, so the same filter code handles
//! vectors, rotations and poses. Every dimension is part of the type (`Const<N>`), so mismatched
//! shapes do not compile, and the crate is `no_std` and never allocates.
//!
//! Layers, each depending only on the ones above it in this list:
//!
//! - [`manifold`] — geometry: $\boxplus$ and $\boxminus$
//! - [`model`] — what the problem is: capability traits
//! - [`blocks`] — states put together from parts, each with a process model of its own
//! - [`covariance`] — covariance representations for Gaussian filters
//! - [`filter`] — how inference is done: belief, predict, update
//! - [`consistency`] — whether a filter's errors match the uncertainty it reports
//! - [`gaussian`], [`particle`], [`discrete`], [`ensemble`] — filter families
//! - [`budget`] — where a Gaussian filter's uncertainty comes from
//! - [`observability`] — what the measurements of a span say about the state, and what they can't
//! - [`gate`] — rejecting outliers, and recovering from a wrong rejection
//! - [`health`] — noticing that a filter has gone wrong without returning an error
//! - [`rao_blackwell`] — composed filters: a particle filter over a Gaussian filter per particle,
//!   or over one covariance that all particles share
//! - [`exclusion`] — finding the faulty one among several estimates, and leaving it out
//! - [`federated`] — several local filters with sensors of their own, and a master that combines them
//! - [`fusion`] — time handling around any filter (delayed / out-of-sequence measurements)
//!
//! [`error`] sits outside the layers: every layer may return a [`FilterError`].
//!
//! # Examples
//!
//! The whole flow: a model says what the problem is, a filter does inference with it, and each
//! update reports how well the measurement fit. Here a constant-velocity target is tracked from
//! noisy position readings with a Kalman filter:
//!
//! ```math
//! \begin{aligned}
//! x_k &= \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix} x_{k-1} + w_k, &
//! z_k &= \begin{bmatrix} 1 & 0 \end{bmatrix} x_k + v_k
//! \end{aligned}
//! ```
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Filter, Predict, Update, UpdateReport};
//! use estimate::gaussian::Kf;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, Matrix1x2, Matrix2, SMatrix, SVector, Vector1, Vector2};
//!
//! // The model: state (position, velocity), one-second steps, no control input.
//! let time_step = 1.0;
//! let motion = LinearProcess::new(
//!     Matrix2::new(1.0, time_step, 0.0, 1.0),
//!     SMatrix::<f64, 2, 0>::zeros(),
//!     Matrix2::new(0.0025, 0.005, 0.005, 0.01),
//! )?;
//! let position_sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;
//!
//! // The filter: start at rest at the origin, unsure of both.
//! let mut filter = Kf::new(Vector2::new(0.0, 0.0), Dense::new(Matrix2::identity())?)?;
//!
//! let mut log_likelihood = 0.0;
//! for reading in [1.1, 1.9, 3.2, 3.9, 5.1, 6.0] {
//!     filter.predict(&motion, &SVector::<f64, 0>::zeros())?;
//!     let report = filter.update(&position_sensor, &Vector1::new(reading))?;
//!     log_likelihood += report.log_marginal_likelihood();
//! }
//!
//! // The target moves at about 1 m/s, and the filter has learned that from positions alone.
//! let velocity = filter.belief().mean().y;
//! assert!((velocity - 1.0).abs() < 0.2);
//! assert!(log_likelihood.is_finite());
//! # Ok::<(), FilterError>(())
//! ```
//!
//! The [`gaussian`] module explains why the same [`Kf`](gaussian::Kf) is also the EKF, and
//! [`manifold`] shows how to give a filter a state that is not a vector.
#![no_std]

// Tests assert on `to_string()` and collect into `Vec`; the library itself never links `std`.
#[cfg(test)]
extern crate std;

pub mod blocks;
pub mod budget;
pub mod consistency;
pub mod covariance;
pub mod discrete;
pub mod ensemble;
pub mod error;
pub mod exclusion;
pub mod federated;
pub mod filter;
pub mod fusion;
pub mod gate;
pub mod gaussian;
pub mod health;
pub mod manifold;
pub mod model;
pub mod observability;
pub mod particle;
pub mod rao_blackwell;
mod smoothing;
#[cfg(test)]
pub mod test_models;

/// Re-export of the linear algebra crate that appears in this crate's public API.
pub use nalgebra;

/// Re-export of the random number generator traits that sampling filters and models take.
pub use rand_core;

/// Re-export of the error types used in this crate.
pub use error::FilterError;
