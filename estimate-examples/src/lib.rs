//! The shared harness for `estimate`'s worked examples.
//!
//! It provides a seeded truth simulator, consistency metrics and CSV output.
//!
//! Every example uses the same pieces, so comparisons between filters and between examples are
//! like for like:
//!
//! - [`Options`] — `--seed`, `--runs` and `--steps` from the command line, with fixed defaults
//! - [`Simulator`] — draws the truth: $x_k = f(x_{k-1}, u_k) \boxplus w_k$ and
//!   $z_k = h(x_k) \boxplus v_k$, from a seeded generator
//! - [`MonteCarlo`] — RMSE, NEES and NIS over runs, against two-sided $\chi^2$ bounds
//! - [`Csv`] — one file per run, for analysis outside the example
//! - [`figure::Figure`] — an SVG chart of one run for the example's page, written with `--figure`
//!
//! The models of each example family live in a module of their own, so later examples reuse them:
//! [`tracking`], [`navigation`], [`attitude`], [`epidemic`], [`lorenz96`], [`machine_health`] and
//! [`battery`].
//!
//! The default `std` feature covers the harness and every module but [`battery`]. Without it the
//! crate is `no_std` and holds only the battery model and its filters, which is what the bare-metal
//! binary in `estimate-examples/firmware` compiles.
//!
//! The metrics, with the error taken through $\boxminus$ in the tangent space at the estimate
//! (where its covariance lives), so manifold states work unchanged:
//!
//! ```math
//! \begin{aligned}
//! e_k &= x_k \boxminus \hat x_k, &
//! \text{RMSE} &= \sqrt{\tfrac{1}{K} \textstyle\sum_k \lVert e_k \rVert^2} \\
//! \text{NEES}_k &= e_k^\top P_k^{-1} e_k, &
//! \text{NIS}_k &= y_k^\top S_k^{-1} y_k
//! \end{aligned}
//! ```
//!
//! For a linear Gaussian filter with the right model, the NEES averaged over $N$ runs at step $k$ is
//! $\chi^2_{Nn} / N$ distributed (and the NIS $\chi^2_{Nm} / N$); for a nonlinear one, approximately.
//! [`MonteCarlo`] checks each step against the
//! two-sided 95% bounds and reports the fraction of steps inside them, which should be close to
//! 95%.
//!
//! # Examples
//!
//! A 1-D random walk tracked by a Kalman filter, over 20 runs:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::{Covariance, Dense};
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, SMatrix, SVector, Vector1};
//! use estimate_examples::{MonteCarlo, Simulator};
//!
//! let walk = LinearProcess::new(Matrix1::new(1.0), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.1))?;
//! let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
//! let mut simulator = Simulator::new(42);
//! let mut metrics = MonteCarlo::new(20, 50);
//! for _ in 0..20 {
//!     let truth = simulator.simulate(&walk, &sensor, Vector1::new(0.0), &vec![SVector::<f64, 0>::zeros(); 50])?;
//!     let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(0.0))?)?;
//!     for (step, record) in truth.iter().enumerate() {
//!         filter.predict(&walk, &record.input)?;
//!         let report = filter.update(&sensor, &record.measurement)?;
//!         let belief = filter.belief();
//!         metrics.record(step, belief.mean(), &belief.covariance().dense(), &record.truth, &report)?;
//!     }
//! }
//! let summary = metrics.summary("random walk");
//! assert!(summary.nees.fraction_inside > 0.8);
//! # Ok::<(), FilterError>(())
//! ```

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "std")]
pub mod attitude;
pub mod battery;
#[cfg(feature = "std")]
pub mod epidemic;
#[cfg(feature = "std")]
pub mod figure;
#[cfg(feature = "std")]
pub mod harness;
#[cfg(feature = "std")]
pub mod lorenz96;
#[cfg(feature = "std")]
pub mod machine_health;
#[cfg(feature = "std")]
pub mod navigation;
#[cfg(feature = "std")]
pub mod tracking;

#[cfg(feature = "std")]
pub use harness::{Consistency, Csv, MonteCarlo, Options, Record, Simulator, Summary, Trajectory};
