# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a
minor version bump (0.x) may contain breaking changes.

## [Unreleased]

### Added

- The core `estimate` crate scaffold: the `manifold`, `model`, `covariance`, `filter`,
  `gaussian`, `particle`, `discrete` and `fusion` modules, and `FilterError`.
- The `Manifold` trait ($\boxplus$ / $\boxminus$), with `manifold::axioms::check` for testing
  implementations.
- `Manifold` for `nalgebra::OVector<T, D>`: $\mathbb{R}^n$ for both `Const<N>` (`SVector`) and
  `Dyn` (`DVector`, with `alloc`).
- `manifold::so2::So2<T>`: $SO(2)$ stored as a unit complex number, with $\boxminus$ wrapped to
  $(-\pi, \pi]$. Angles cross the API with the unit in the name: `from_radians` / `radians()`
  and `from_degrees` / `degrees()`.
- `manifold::so3::So3<T, P>`: $SO(3)$ stored as a unit quaternion, with the perturbation side
  (`Right` body frame, `Left` world frame) as a type parameter, and in-house $\operatorname{Exp}$ /
  $\operatorname{Log}$ accurate at $\theta \to 0$ and $\theta \to \pi$. Axis-angle
  constructors carry the unit: `from_axis_radians` / `from_axis_degrees`.
- `covariance::Covariance` (propagate, gain, update) and `covariance::Dense`, a full-matrix
  covariance with a Joseph-form update. `Gain` carries $K$, $S$, NIS and the measurement
  log-likelihood.
- Model traits: `ProcessModel<X>`, `MeasurementModel<X>`, `GaussianProcess`,
  `GaussianMeasurement`, and `LinearizeProcess` / `LinearizeMeasurement` with a default
  central-finite-difference Jacobian taken through $\boxplus$ / $\boxminus$.
- Filter traits `Predict<P>`, `Update<H>` and `UpdateReport` (`log_marginal_likelihood`), with
  the unchanged-on-error contract, and `gaussian::GaussianReport` (innovation, $S$, NIS).
- `Manifold::reset_jacobian`, a provided method for an exact covariance-reset Jacobian ($I$ on
  $\mathbb{R}^n$), and `covariance::Gain::new` for covariance representations other than `Dense`.
- `gaussian::KalmanFilter`: the KF, EKF and ESKF as one type, with aliases `Kf`, `Ekf` and
  `EkfDyn`, an opt-in covariance reset, and `model::LinearProcess` / `LinearMeasurement` for the
  linear case.
- The `std`, `alloc` and `libm` features. The core is `no_std` and builds for
  `thumbv7em-none-eabihf`.
- A doc-comment standard, enforced by `cargo xtask doc-lint`, with KaTeX math in rustdoc.
- The MkDocs user guide and `docs/design.md`.
- CI and a `justfile` that mirrors it (`just ci`).
- Community files: CONTRIBUTING, CITATION, CODE_OF_CONDUCT, SECURITY, and issue and pull
  request templates.
- Sampling and density capabilities: `model::SampleProcess` ($x' \sim p(\cdot \mid x, u)$),
  `model::TransitionDensity` ($\log p(x' \mid x, u)$) and `model::Likelihood`
  ($\log p(z \mid x)$), with blanket impls from `GaussianProcess` and `GaussianMeasurement`.
  Sampling takes the caller's `rand_core::Rng` (re-exported as `estimate::rand_core`).
- `particle::ParticleFilter`: a bootstrap / SIR particle filter on any manifold, with
  fixed-capacity (`ParticleArray`) or `Vec` (`ParticleVec`) storage, log weights, and
  systematic, stratified, multinomial and residual resampling (`particle::resample`).
- `manifold::weighted_mean`, the iterated weighted mean on a manifold, and
  `FilterError::NotConverged` for when it does not converge.
- `filter::Estimate`, a point estimate from any filter's belief.
- `discrete::HistogramFilter`: the exact discrete Bayes filter over cell indices, in log space,
  with dense (`TransitionMatrix`) or stencil (`Neighbourhood`) transitions, MAP, marginals and
  $\log p(z_k \mid z_{1:k-1})$.
- `gaussian::UnscentedKalmanFilter` (`Ukf`): the UKF on any manifold, with no Jacobians and no
  allocation for `Const` states, scaled by `UnscentedParameters`.
- `Covariance::from_dense`, `Covariance::square_root`, `Covariance::update_from_gain` and
  `Gain::from_cross_covariance`, for filters that have no observation Jacobian.
- `gaussian::InformationFilter`: the information filter and extended information filter on
  $\mathbb{R}^n$, starting from no prior ($Y = 0$) if need be, with `Information` beliefs and
  summable `InformationContribution`s for decentralized fusion (`contribution`, `combined`,
  `fuse`). Its `InformationReport` gives the log-likelihood only once the prior is proper.
- `fusion::Rollback`: exact fusion of late and out-of-sequence measurements around any `Clone`
  filter, with a fixed-capacity history (no `alloc`), a user time type, and a `fusion::Models`
  trait that tells it how to replay predicts and updates.
- `fusion::DelayedHorizon`: a delayed-horizon estimator (as in PX4 EKF2) that runs any filter a
  fixed number of steps behind the present, with an output predictor (`fusion::PropagateEstimate`)
  and a complementary correction, in fixed memory and constant time per step.
- `FilterError::OutsideHorizon`, `FilterError::UnalignedTime` and `FilterError::BufferFull`.
- `ensemble::EnsembleKalmanFilter`: the ensemble Kalman filter on any manifold, with the
  stochastic (perturbed-observation) and serial adjustment (EAKF) analyses, multiplicative
  inflation, and fixed-size or `Vec` member storage. It never forms an $n \times n$ covariance.
- `rao_blackwell::RaoBlackwellizedParticleFilter`: the Rao-Blackwellized (marginalized)
  particle filter, composed from particles over the nonlinear part and one Gaussian filter per
  particle over the conditionally linear part. Models implement
  `rao_blackwell::ConditionallyLinearProcess` and `rao_blackwell::ConditionallyLinearMeasurement`.
  It covers continuous nonlinear parts on any manifold and discrete modes (jump Markov linear
  systems).

### Changed

- `arithmetic_side_effects` now allows float scalars (`T`), `nalgebra::Matrix` and
  `nalgebra::Unit` (clippy.toml), so equations stay readable; it still checks integer arithmetic.

[Unreleased]: https://github.com/jbrodovsky/estimate/commits/main
