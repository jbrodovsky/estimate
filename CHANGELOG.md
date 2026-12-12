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
- `estimate-examples` (unpublished): the shared example harness, with a seeded truth simulator,
  RMSE, NEES and NIS against $\chi^2$ bounds, runtime per step and CSV output; a 1-D random-walk
  example; SVG figures drawn in Rust (`figure::Figure`, `--figure`); and an `examples` CI job.
- The `std`, `alloc` and `libm` features. The core is `no_std` and builds for
  `thumbv7em-none-eabihf`.
- A doc-comment standard, enforced by `cargo xtask doc-lint`, with KaTeX math in rustdoc.
- The MkDocs user guide and `docs/design.md`, deployed to GitHub Pages from `main`. User-guide
  code is pulled from compiled, tested sources (`pymdownx.snippets`).
- CI and a `justfile` that mirrors it (`just ci`), including a coverage gate: cargo-tarpaulin
  over the core's unit, property and integration tests, at least 90% of lines.
- Community files: CONTRIBUTING, CITATION, CODE_OF_CONDUCT, SECURITY, and issue and pull
  request templates.
- CI: a `Semver` workflow that runs cargo-semver-checks on pull requests against the latest
  crates.io release (skipped until a crate is published), and checks weekly for a
  semver-incompatible nalgebra release. Policy: a breaking nalgebra update is a breaking
  `estimate` release (minor while 0.x). See "Versioning" in CONTRIBUTING.md.

### Changed

- Descriptive names throughout: `Manifold::boxminus(&self, base)`, `axioms::check(base, target,
  delta, tolerance)` and `AxiomViolation { residual, tolerance }` (was `tol`).

- `arithmetic_side_effects` now allows float scalars (`T`), `nalgebra::Matrix` and
  `nalgebra::Unit` (clippy.toml), so equations stay readable; it still checks integer arithmetic.

[Unreleased]: https://github.com/jbrodovsky/estimate/commits/main
