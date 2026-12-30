# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a
minor version bump (0.x) may contain breaking changes.

## [Unreleased]

### Added

- `blocks::BlockPlace::new`, so that a state of your own can implement `Layout` by hand.

## [0.6.2] - 2026-12-30

Nothing breaks: code written for 0.6.0 compiles unchanged. There is no 0.6.1 on crates.io.

### Added

- `blocks`: a state put together from named blocks, each a `Manifold` with a process model of its own (#163):
  `Constant`, `RandomWalk`, `GaussMarkov` or yours. `Joined` makes one state of two, `ComposedProcess` puts the
  motion that depends on all blocks beside those that move by themselves, and `Layout` names every row of the
  error vector. The filters are unchanged, and results are those of the same state written by hand, bit for bit.
- `covariance::Considered`: states that count in the gain and aren't estimated, as in a Schmidt-Kalman filter (#164). It wraps
  the covariance of a `KalmanFilter` or an `UnscentedKalmanFilter`, and which states it considers is set at run time.
  `Contains::rows` gives the rows of a block for it.
- `budget::ErrorBudget`: how much of a `KalmanFilter`'s covariance is due to each source of error, by name and at every
  step (#165). It costs a covariance per source. `BlockPlace::part_of` gives the uncertainty of one block at the start.
- `budget::TrueCovariance`: the covariance of the error that a `KalmanFilter` really makes when the true noises are others or the
  true state has blocks that the filter lacks, without a Monte Carlo run (#166).
- `observability::Observability`: which directions of the error state a span of predictions and measurements observes, how
  strongly, and which it doesn't, in terms of the blocks of the state (#167).
- `federated::Federated`: a federated filter (#168). Each group of sensors has a local `KalmanFilter`, and the master
  sums what they know: `fuse` computes it, `share` gives it back to the local filters. With sharing after every round and
  linear models it is the one filter with all sensors, within rounding. `take_out` and `put_back` remove and return a local
  filter while the others run.
- `exclusion::FaultDetector`: finds the faulty one among several estimates of a state and says which to leave out (#169),
  for a false-alarm rate and a missed-detection rate that you state. With two estimates it says
  that there is a fault and that it can't be placed. It is a test for one fault: several faulty estimates that agree can
  have a sound one excluded. `protection` gives the smallest fault it finds at those rates, and
  what a smaller one can do. `Federated::sources` gives it the local filters.
- `consistency::chi_squared_tail`: the probability of a $\chi^2$ sample above a value, the inverse of
  `chi_squared_quantile`.
- Worked example `tracking_federated`: three sensors, one of which drifts for a minute, found by the detector.
- `Covariance` has three new methods with defaults, `applied_gain`, `with_dense` and `inflate`. An implementation of your own
  needs no change.

### Changed

- `Dense` skips the zeros of the Jacobians (#161), so a filter with many states steps and updates in a fraction of the
  time. With the 19 states of an inertial navigation system, a step that fuses a GNSS fix takes 0.93 instead of
  1.47 million instructions on a Cortex-M7. Results are the same within rounding. A filter with two states takes
  about 300 instructions more per step.
- A step of a `KalmanFilter` with a `Dense` covariance works in place (#178, #179), so it needs a third of the stack. With 19
  states in `f64` on a Cortex-M7, the deepest chain of calls of an update goes from 40.1 to 12.9 kB, of an update behind a
  `Gate` from 61.9 to 16.2 kB, and of a prediction from 20.6 to 9.0 kB. Results are the same, bit for bit. A failed step
  still leaves the belief as it was.

## [0.6.0] - 2026-12-25

### Added

- `rao_blackwell::SharedCovarianceParticleFilter`: the Rao-Blackwellized particle filter for models whose
  matrices are the same for every particle (#149). It keeps one covariance and gives the estimate of
  `RaoBlackwellizedParticleFilter`, within rounding, in a fraction of the time: a twelfth with 6 linear
  states and a thirty-third with 13, in a benchmark with 1000 particles. Its models are a
  `SharedLinearProcess` and a `SharedLinearMeasurement`, which cannot express a matrix that depends on the
  particle. `SharedStep::uncoupled` is the step of a model without coupling, such as a discrete mode.
  `PerParticle` runs the same models in `RaoBlackwellizedParticleFilter`.
- Covariance intersection (#150): `Gaussian::intersect` fuses two estimates whose correlation isn't known, such
  as those of two filters that have exchanged data, without becoming too sure. `KalmanFilter::intersect` and
  `UnscentedKalmanFilter::intersect` fuse such an estimate into a filter. `Gaussian::new` makes a belief from
  a received mean and covariance.
- Worked example `tracking_shared`: two trackers that send each other their estimates.
- Rauch–Tung–Striebel smoothing (#151): `Gaussian::smooth` improves the belief of a `KalmanFilter` (KF, EKF or
  ESKF) with what was learned after it, on any manifold. Run it back over a recording of the filter's beliefs and inputs. The filters are
  unchanged and keep nothing for it.
- Worked example `navigation_smoothed`: looking back on a drive with a gap in GNSS.
- Worked example `navigation_anomaly`: navigation on an anomaly map, and the benchmark of the two filters.

### Changed

- **Breaking:** `with_resample_threshold` of the particle filters returns a `Result` and refuses NaN with
  `InvalidArgument` (#152). Before, every update failed instead. Add a `?` to the call.
- **Breaking:** `MeanOptions` has private fields, and `MeanOptions::new(tolerance, max_iterations)?` refuses a
  tolerance that is negative or not finite, and zero iterations (#152). Write that instead of the struct
  literal, and `tolerance()` and `max_iterations()` to read them. `MeanError` has the new variant
  `InvalidArgument` for it.
- A setting out of its range is `InvalidArgument` everywhere (#152): `UnscentedParameters::new`,
  `EnsembleKalmanFilter::with_inflation` and `DelayedHorizon::with_correction_gain` returned `NonFinite` or
  `NotPositiveDefinite`.
- **Breaking:** `fusion::StepReport` is `#[non_exhaustive]` (#152). Reading its fields is unchanged; a pattern on
  it needs a `..`. Instead of a struct literal, start from `StepReport::default()` and assign the fields you need.
- `ParticleFilter` implements `PartialEq` and `Eq`, as the other filters do.
- CONTRIBUTING.md says what a release may change.

## [0.5.0] - 2026-12-23

### Added

- `fusion::Rollback` and `fusion::DelayedHorizon` pass on the report of each measurement, once and with
  its final value, so that consistency statistics and health checks count it right (#112).
  `Rollback::predict_with`, `update_with` and `update_batch_with`, and `DelayedHorizon::step_with` and
  `measure_with`, do what the methods without `_with` do and call a closure with each report and its
  measurement's time. `Rollback::flush` passes on the rest at the end of a run.
- `fusion::SplitInput`: an optional capability of a model to split a predict step in two, so that a
  measurement may be stamped between two predicts (#112). Switch it on with
  `Rollback::with_split_steps` or `DelayedHorizon::with_split_steps`; the type has a last parameter
  for it, `SplitSteps`, with the default `WholeSteps`. Without it, such a measurement is still refused
  with `UnalignedTime`.

### Changed

- **Breaking:** `fusion::Models` has an associated type `Report`, and `update` returns it instead of `()`
  (#112). To keep an implementation as it is, add `type Report = ();`. To get the reports, name the
  filter's report type instead, `type Report = GaussianReport<f64, U1>;` for example, return it from
  `update` by dropping the `.map(|_| ())`, and call the new `_with` methods. With a gate, return the
  `GateOutcome`.

### Fixed

- `manifold::weighted_mean` converges with the default options at any size of state, in `f32` and `f64`.
  It compared the step with an absolute tolerance, which one rounding of a large coordinate exceeds, and
  returned `NotConverged`: in `f32` for most states of $10^4$ and nearly all of $10^5$ and more, and in `f64`
  from about $10^9$. That failed `EnsembleKalmanFilter` updates, `UnscentedKalmanFilter` steps and the
  `estimate` of `ParticleFilter` and `RaoBlackwellizedParticleFilter`. The tolerance now applies to what
  rounding does not explain of the step. The weighted sum is compensated, so many particles, or many
  copies of one after resampling, no longer add up to a rounding error above the tolerance. Means that
  converged before are the same to rounding, and an iteration that does not settle is still
  `NotConverged`.
- `ParticleFilter::estimate` leaves out particles of weight zero, as the RBPF does. One so far away that
  its distance overflows made the estimate `NonFinite`.
- Sampling from a Gaussian process model, `InformationFilter::predict`, the EnKF's perturbed
  observations and the RBPF took a square root of the noise that dropped variances small next to the
  largest one, such as attitude beside position in `f32`, and returned `Ok` for noise that is not a
  covariance. Each variance is now judged on its own scale, indefinite noise is
  `FilterError::NotPositiveDefinite`, and an asymmetric matrix stands for its symmetric part (#117).
- `InflateObserved::inflate_observed` left out states seen only through the difference of two similar
  readings, let what lies outside the range of $M$ into the covariance, and accepted an indefinite
  $M$, which is now `FilterError::NotPositiveDefinite`. No variance grows by more than the factor per
  observed direction, whatever rounding does to $M$ (#118).
- A Gaussian measurement model's `Likelihood::log_likelihood` returns $-\infty$ when a finite residual
  is so far out that its squared distance overflows, as documented, instead of `NonFinite`. One
  distant particle no longer fails `ParticleFilter::update`: it gets weight zero. When every particle
  is that far away, the update returns `Degenerate` (#125).
- `Gain::nis`, `Gain::log_likelihood`, `nees`, `projected_nees` and the Gaussian
  `Likelihood::log_likelihood` compute $e^\top \Sigma^{-1} e$ as $\lVert L^{-1} e \rVert^2$. They no longer
  return `NonFinite` when only $\Sigma^{-1} e$ overflows, and they keep more digits when $\Sigma$ is
  ill-conditioned (#134).
- `nees`, `projected_nees` and the Gaussian `Likelihood::log_likelihood` symmetrize the covariance they
  are given, as `Dense` does, instead of reading only its lower triangle. A symmetric covariance gives
  the same result as before (#134).
- `projected_nees` returns `NonFinite` for a NaN or infinite input also when the projection has no
  rows (#134).
- `ParticleFilter`, `RaoBlackwellizedParticleFilter` and `HistogramFilter` normalize a very unlikely
  measurement correctly (#123). Once the log-likelihoods were so large that $\log N$ rounds away next
  to them, about $10^7$ in `f32` and $10^{16}$ in `f64`, every weight became one, so
  $N_{\text{eff}}$ was $1/N$ and the particle filters resampled for no reason.
- `particle::resample` never selects a particle of weight zero (#124). When the weights or the points
  rounded the wrong way, each scheme could bring one back; with 1000 particles in `f32`, systematic
  and stratified did in almost one call in 100. It now returns `Degenerate` if every weight is zero
  and `NonFinite` for a NaN or $+\infty$ log weight, instead of an arbitrary set, and it no longer
  needs normalized weights.
- `discrete::TransitionMatrix::new` normalizes a column whose sum overflows (#126). It returned a
  column of zero probabilities.
- `EnsembleKalmanFilter` (#127):
  - `Analysis::Adjustment` returns `NonFinite` when the observed variance overflows, instead of `Ok`
    with the members unmoved. It no longer divides by that variance, so a tiny one neither fails nor
    loses the update.
  - With `So2` or `So3` measurements, both analyses move the whole ensemble the way the innovation
    turns. Members more than a half turn from the measurement used to turn the other way.
  - `covariance()` returns `NonFinite` when it overflows, instead of infinite entries.
  - An asymmetric measurement noise $R$ counts as its symmetric part $\tfrac{1}{2} (R + R^\top)$, as
    in the Kalman filter. Both analyses used to factor its lower triangle alone.
- `rao_blackwell::RaoBlackwellizedParticleFilter` (#128):
  - `linear_mixture` and `estimate` leave out particles of weight zero, whose moments could turn the
    result into NaN, and return `NonFinite` when a result overflows.
  - `predict` rejects an indefinite $Q^n$ with `NotPositiveDefinite`. It could leave a particle with a
    negative linear covariance.
  - `predict` accepts an increment whose covariance is singular, such as zero coupling without noise
    or one coupled component beside an uncoupled one. It returned `NotPositiveDefinite`.
  - `update` gives weight zero to a particle so far from the measurement that the squared distance
    overflows. It failed for every particle, with `NonFinite`.
- `with_resample_threshold` of the particle filter and the RBPF: a threshold of 1 or more resamples
  after every update, as documented, also when the weights are equal. A NaN threshold makes every
  update return `InvalidArgument`; it used to turn resampling off (#128).
- `So3` accepts every finite rotation vector (#129). One whose length is above the largest scalar
  gave a NaN quaternion, in `from_rotation_vector` and in $\boxplus$; it now gives a unit
  quaternion about the right axis. Shorter vectors give the same result as before, to rounding.
- `So2::from_degrees` and `So3::from_axis_degrees` no longer overflow to NaN for angles above
  $1/\pi$ of the largest scalar, and round less for all others (#129).
- `manifold::weighted_mean` returns `MeanError::NonFinite` when its last step carries the mean to
  NaN or $\pm\infty$, instead of returning that mean. Its documentation now says that the start
  comes back when there are no points or every weight is zero (#129).
- `consistency::chi_squared_quantile` and `chi_squared_bounds` are accurate for every probability
  inside $(0, 1)$ and every number of degrees of freedom, in `f32` and `f64` (#130). They returned
  wrong values for tiny probabilities, for probabilities next to 1 and, in `f32`, for more than
  $3 \cdot 10^7$ degrees of freedom, and `chi_squared_bounds` refused the last probability before 1.
  Ordinary arguments give the same results to rounding. A quantile that underflows, such as
  $\chi^2_1(10^{-200})$, is `FilterError::NotConverged`.
- `fusion::DelayedHorizon` could be stopped for good by one bad input (#131). `step` now returns
  `NonFinite` for an input that makes the output non-finite, and changes nothing, where it stored the
  NaN and reported success. `new` refuses a filter with a non-finite estimate, and a correction that
  would overflow the output is skipped. An input that only the delayed filter refuses, `D` steps
  later, still fails every `step`, but the new `oldest_input_mut` gives access to it for repair.
- `==` on `fusion::Rollback` and `fusion::DelayedHorizon` compares the history they hold (#132). It
  compared the buffers slot by slot, so two wrappers with the same history could be unequal after
  measurements arrived in another order. The order among waiting measurements with the same time still
  counts, because they are fused in it.
- `health::NisMonitor`: two monitors with the same NIS values in the window are equal wherever the
  values sit in the ring, and a reset monitor equals a new one (#133). The average is summed oldest
  first, so it can differ from before in the last digit.
- `health::UncertaintyLimits::exceeded` returns a component with a negative or $-\infty$ variance, as it
  does one with a NaN, instead of taking the variance for zero (#133). A negative variance that is zero
  to rounding, relative to the component's limit, is still within it.
- `UnscentedKalmanFilter` no longer keeps a covariance it cannot take another step from (#121). A
  predict, update or inflation that would make $P$ indefinite or singular returns
  `FilterError::NotPositiveDefinite` and leaves the belief unchanged; it used to return `Ok`, and every
  later step failed. Unscented weights that overflow, or underflow to zero, and sigma points that
  overflow are `FilterError::NonFinite`; they used to drop $P$ or fill it with NaN.
- `UnscentedKalmanFilter` moves toward the measurement when sigma points go more than $\pi$ from the
  mean on $SO(2)$ or $SO(3)$ (#122). The gain used $\pm L_i$ where the point's offset was the shorter
  way round, with the opposite sign. Results on $\mathbb{R}^n$, and on rotations within $\pi$, are
  the same to rounding.
- `gaussian::InformationFilter::predict` no longer loses the belief, or makes $Y$ negative, when the
  prior is far more certain than the process noise (#119). It works on a square root of $Y$ and never
  subtracts. An $F$ whose inverse overflows, or is only rounding error, now takes the covariance-form
  fallback.
- `gaussian::Information` (#120): `from_mean_and_covariance` returns `NonFinite` for a NaN or infinite
  entry instead of `Ok` with $Y = 0$ or `NotPositiveDefinite`, and `mean` and `covariance` return
  `NonFinite` when they overflow. A mean that overflows no longer stops a filter with linear models.
  Whether $Y$ has full rank no longer depends on the state's units, so beliefs in mixed units have a
  mean, and an indefinite $Y$ is an error in `predict`.

## [0.4.1] - 2026-12-22

Tools to tell whether a filter is working: a measurement gate, consistency statistics and health
checks. Nothing breaks: code written for 0.4.0 compiles unchanged.

### Added

- `health`: checks for a filter that has gone wrong without returning an error (#107). `NisMonitor`
  judges one stream by its average NIS over a sliding window, `UncertaintyLimits` compares each
  standard deviation with the caller's limit, and `FailureCounter` counts errors in a row.
- `particle::ParticleReport::effective_fraction`: $N_{\text{eff}} / N$ before resampling.
- `gate`: `Gate` rejects a measurement whose NIS is too large, for any filter that reports one, and
  `GateRecovery` brings back a filter that has started to reject good readings, by covariance
  inflation, a forced update or both (#106). `GateOutcome` keeps a rejected measurement's report.
  Works inside `Rollback` and `DelayedHorizon`.
- `filter::InflateObserved`: grows a filter's uncertainty only in the directions a measurement
  observes. The KF/EKF, UKF and EnKF implement it.
- `consistency`: the statistics that say whether a filter's errors match the uncertainty it reports
  (#105). `nees` and `projected_nees` for any manifold state, `chi_squared_quantile` and
  `chi_squared_bounds` in `f32` or `f64`, and `RunningMean`. All `no_std` and allocation-free.
- `FilterError::InvalidArgument`, for a probability outside $(0, 1)$, zero samples or degrees of
  freedom, or a recovery that is not valid.

### Changed

- `estimate-examples` uses `estimate::consistency`; its own `nees`, `chi_squared_bounds` and
  `chi_squared_quantile` are gone. The examples' output is unchanged.
- The user guide's Filter interface page covers the gate, the statistics and the health checks.
- Releases are published to crates.io by a GitHub Actions workflow (#113).

## [0.4.0] - 2026-12-21

### Documentation

- Brand pass: a logo, a README banner (light and dark) with badges, and a user guide restyled in
  the crate's accent colour, in a look shared with its companion crates.
- User guide: Getting started runs as pasted, prints the uncertainty, and gives `no_std` dependency
  lines that build (#92, #93). The filter pages' code is complete, compiled and tested (#96). The
  Filter interface page explains how to gate outliers, which no filter does by itself (#94), and
  lists every `FilterError`.
- `estimate-examples/battery-monitor`: the battery example as firmware to deploy, on a
  Nucleo-F446RE with an INA226 sensor and Embassy. It reports once a second, carries on when the
  sensor does not answer, and restarts if it hangs. The battery page covers wiring and flashing.
  `just renode` and a CI job run the firmware image on an emulated board and sensor.
- `battery::SocEstimator::coast` in `estimate-examples`: a step without a reading, which widens the
  belief by how well the current is known.
- `just doctor` lists the developer tools you have and what the missing ones are for.
- `just serve` serves the user guide locally.
- The user guide's pages are wide enough for 120-column code (#101).
- The crate's `homepage` is the user guide on GitHub Pages; `www.estimate.rs` never resolved (#97).

### Added

- User guide: one page per filter (KF/EKF/ESKF, UKF, information filter, particle filter,
  histogram, EnKF, RBPF, delayed measurements), each opening with the model, assumptions and
  predict/update equations before the implementation, and a guide to choosing a filter.
- `UnscentedKalmanFilter::with_covariance_reset` and `UnscentedKalmanFilter::covariance_reset`:
  the opt-in covariance reset $P \leftarrow G P G^\top$ after each update, the same as
  `KalmanFilter`'s, off by default. On $SO(3)$ at large initial attitude errors the UKF without
  it is overconfident and converges in fewer runs than the EKF with it; with it, the UKF matches
  or beats the EKF (found by the attitude UKF example, #31).
- Examples `tracking_ukf` and `tracking_eif` (#27). `tracking_ukf` runs a UKF beside the EKF on the
  v0.1 radar scenario, with the same seed and the same model `impl`s; only the filter type
  changes. Through the close pass the EKF's mean NEES reaches 232 within 25 m of the radar, and
  the UKF's stays below 8. `tracking_eif` fuses three radars with the extended information filter
  from $Y_0 = 0$. It linearizes at a zero-weight guess triangulated from the bearings until $Y$
  is positive definite, and checks every scan that the summed `InformationContribution`s equal
  three sequential updates to rounding.
- Example `navigation_delayed` (#30): GNSS fixes 150–300 ms late, some out of order, handled by
  applying them on arrival, by `fusion::Rollback` and by `fusion::DelayedHorizon` around the
  unchanged navigation EKF, against the EKF given every fix at its time of validity. Once every
  fix is in, rollback matches that reference bit for bit, and the delayed EKF matches it at its
  own time; applying fixes on arrival lags along the track and is overconfident. Error, runtime
  per epoch and memory for each, and a sweep to 1 s and 3 s delays showing when the delayed
  horizon's output predictor stops being good enough.
- Example `attitude_ukf` (#31): the UKF against the EKF on the attitude models of #25, unchanged,
  with the right and left perturbations, from initial errors of 10° to 170° and at tumble rates up
  to 100 rad/s. The plain UKF converges in fewer runs than the EKF from 50° to 90° because its
  posterior covariance is not moved to the new mean; with its covariance reset on
  (`with_covariance_reset(true)`, the EKF's reset), it converges in at least as many runs at every
  error, sooner, and from 150° in three times as many. Gyro propagation is exact on $SO(3)$, so the
  two filters are identical at any rate; a nutating tumble breaks both together at 25 rad/s,
  through coning error in the model. The UKF costs about 8× the EKF per step, and its manifold mean
  never failed to converge.
- Example `epidemic_delayed` (#33): case reports by onset day arrive over two weeks, most of them
  after a report for a later day, and `fusion::Rollback` applies each increment to the unchanged
  particle filter at its onset day, one `update_batch` a day. Against treating the counts so far as complete, fusing only
  complete days, and a filter given every report on its onset day: once the reports are in,
  rollback matches that oracle bit for bit, and its nowcast of the last two weeks is close to the
  oracle's, while the counts so far read growth as decline and complete days lag the intervention.
  Nowcast error by lag, $\mathcal{R}_t$ by phase, and rollback's runtime and memory. The variant
  uses Poisson reports, whose increments are independent by delay.
- `epidemic::ReportingDelay`, `epidemic::Reports`, `epidemic::DelayedReports` and
  `epidemic::log_poisson` in `estimate-examples`: a discretized gamma reporting delay and the
  Poisson likelihood of report increments.
- `figure::Corner` and `Figure::legend` in `estimate-examples`, to move a figure's legend out of
  the way of the data.
- Examples `battery_ukf` and `battery_aging` (#34). In the flat part of the OCV curve, the UKF
  beside the EKF through the same process and measurement `impl`s: they match once converged, but
  from a wrong guess the UKF is within 1% in 2 s (median) and stays consistent, while the EKF takes
  25 s and is overconfident for over two minutes. Then SoC with $R_0$ and the capacity in the
  state, under both filters, tracking a 20% capacity fade and 50% $R_0$ growth to 1.4% and
  0.24 mΩ RMS, while an EKF that believes the datasheet drifts to 26% SoC error. The battery model
  gains `SocEstimator<T, F>`, generic over its filter with the EKF as default, `GaussianFilter`,
  and the augmented `Aging`, `AgingProcess`, `AgingVoltage`, `AgingEstimator` and `AgingEstimate`.
  The firmware replays its recording through the EKF, the UKF and both augmented filters, and
  reports flash, RAM and instructions per step for each.
- Example `navigation_grid` (#29): the histogram filter for localization. First a 1-D ring
  corridor of doors, checked for calibration over 1000 runs: the probability on the true cell
  averages what the filter expects, 0.698 against 0.700. Then the particle-filter example's room on
  a grid of 0.5 m cells and 36 heading bins, with the `Unicycle` as a stencil that wraps in heading
  and the `RangeFinder` cast once per cell, against the particle filter on the same drives and
  scans. The grid costs ten times as much per epoch and is less accurate (0.29 m against 0.21 m),
  but it holds every hypothesis and localized in all 20 runs, against 18. The cost and accuracy at
  the nominal 0.25 m are in the user guide.
- `navigation::Grid`, `GridMotion` and `GridRangeFinder`, and `figure::HeatMap`, in
  `estimate-examples`.
- `fusion::Rollback::update_batch`: fuses several measurements, in any order and each stamped at
  the current time or earlier, with one rollback to the oldest stamp and one replay, instead of
  one per measurement. The filter and history end exactly as `update` one at a time in order of
  time would leave them, and on any error none of the batch is fused. No allocation. In
  `epidemic_delayed` one batch a day cuts rollback from 20 ms to 3.5 ms a day, with identical
  results.

### Changed

- **Breaking:** the crate is `#![no_std]` unconditionally and has no Cargo features (#102). Float
  math comes from `libm`, or from the platform when another crate in the build enables nalgebra's
  `std`. Migrate: drop `default-features` and `features` from the `estimate` dependency.
- **Breaking:** `Manifold::Dim`, and every generic dimension in the API, is bounded by nalgebra's
  `DimName` instead of `Dim` (#102), so a mismatched shape is always a compile error. Migrate: write
  `D: DimName` in generic code. `FilterError::DimensionMismatch` now reports only sizes known at run
  time: cell indices and buffer lengths.
- The Lorenz-96 models in `estimate-examples` are generic over the state dimension `N`, and
  `EveryOther<M>` checks its own at compile time. `--dimension` is gone; the examples run at
  $n = 40$, and `--scaling` still covers 20 to 160. The estimates are unchanged. A
  cycle is faster at small $n$, but the tangent-linear EKF is about 1.5 times slower at $n = 160$:
  nalgebra uses its blocked matrix product only for run-time sizes.
- The battery example's `no_std` model and filters moved from the unpublished `estimate-battery`
  crate to `estimate_examples::battery`, and its firmware to `estimate-examples/firmware`.
  `estimate-examples` has a default `std` feature, which the firmware turns off, and its simulator
  and metrics now live in `estimate_examples::harness`, still re-exported at the crate root.
- User guide: the Models page now explains why a model is declared in two layers (a base trait
  for its types, capability traits for what it can compute) and shows each capability as compiled
  code (`estimate/tests/models_guide.rs`). The example pages show every model's trait impls, with
  short theory recaps, and the example programs are split into named components with a table of
  their models in each file's header. `estimate_examples::tracking::ConstantVelocity` is the
  constant-velocity process written out trait by trait; `tracking` and `tracking_ukf` use it, with
  bit-identical results.
- **Breaking:** `manifold::weighted_mean` returns the new `manifold::MeanError` instead of
  `FilterError`, so `manifold.rs` imports nothing from the rest of the crate and stays cheap to
  split into its own crate. `MeanError` has the two variants `weighted_mean` can
  raise (`NotConverged` and `NonFinite`), and `From<MeanError> for FilterError`
  maps each onto the variant of the same name, so `?` inside a filter is unchanged. Code that
  matched on the `FilterError` returned by `weighted_mean` matches on `MeanError` instead.
- `fusion::Rollback` keeps a filter snapshot only for stored predicts, not for updates, which
  never needed one: a late measurement always restarts at a predict. An update no longer clones
  the filter, a replay clones it once per predict instead of once per step, and a filter that
  keeps its data on the heap (a `Vec` of particles) holds heap memory for the stored predicts alone:
  15 particle sets instead of 120 in `epidemic_delayed`.

### Removed

- **Breaking:** support for run-time dimensions, nalgebra's `Dyn`, `DVector` and `DMatrix` (#102).
  Migrate: use `SVector<f64, N>` and `SMatrix<f64, N, M>`, with `N` a const generic where a model
  serves several sizes. Gone with it:
  - the `std`, `alloc` and `libm` features;
  - `gaussian::EkfDyn`: name the state, `Ekf<SVector<f64, N>>`;
  - `Manifold::tangent_dim`: delete it from your impls, and read the dimension as `X::Dim::DIM`;
  - `manifold::axioms::check_tangent_dim` and `AxiomViolation::TangentDim`;
  - the aliases `particle::ParticleVec<X>`, `ensemble::EnsembleVec<X>` and
    `discrete::HistogramVec<T>`: write `Vec<Particle<X, f64>>`, `Vec<X>` and `Vec<T>`, which work as
    storage as before.
- `estimate-derive`, an empty, unpublished placeholder. `#[derive(Manifold)]` is still planned.

### Fixed

- The battery firmware reported half the instructions per filter step: its calibration loop runs two
  instructions per iteration, and it counted one. The EKF takes 1,411 and the augmented UKF 18,913.
  The ratios between the filters were right.
- The covariance reset of `KalmanFilter` and `UnscentedKalmanFilter` takes $G$ at the correction
  read back through $\boxminus$, $x \boxminus x^-$, instead of at $K y$. This changes released
  behavior: the EKF's reset has been there since 0.1.0. The two agree unless $K y$ is past the
  region where $\boxminus$ undoes $\boxplus$, which on $SO(3)$ means a correction over $\pi$, as a
  filter far from the truth can make. There $G$ at $K y$ was ill-conditioned, and singular for a
  full turn, where it collapsed $P$ toward rank one and left the filter overconfident. In the
  `attitude_ukf` example (#31), 70 of about a million EKF updates made such a correction: the
  EKF's NEES over the 150° stress test drops from 7208 to 6556, and from 90° one more run of 100
  converges. The `attitude` example (#25) never makes one, and its results change only by
  rounding.

## [0.3.0] - 2026-12-14

### Added

- `ensemble::EnsembleKalmanFilter`: the ensemble Kalman filter on any manifold, with the
  stochastic (perturbed-observation) and serial adjustment (EAKF) analyses, multiplicative
  inflation, and fixed-size or `Vec` member storage. It never forms an $n \times n$ covariance.
- `rao_blackwell::RaoBlackwellizedParticleFilter`: the Rao-Blackwellized (marginalized)
  particle filter, composed from particles over the nonlinear part and one Gaussian filter per
  particle over the conditionally linear part. Models implement
  `rao_blackwell::ConditionallyLinearProcess` and `rao_blackwell::ConditionallyLinearMeasurement`.
  It covers continuous nonlinear parts on any manifold and discrete modes (jump Markov linear
  systems).
- Example `tracking_rbpf` (#41): a maneuvering target (constant velocity and ±3°/s coordinated
  turns on a Markov chain) tracked by the RBPF over the mode, against constant-velocity KFs and a
  KF given the true mode, reusing the v0.1 tracking models.
- Examples `machine_health` (#36) and `machine_health_rbpf` (#40): a three-mode hidden Markov
  model filtered exactly by the histogram filter with no allocation, then a switching linear
  vibration trend under the RBPF, compared with the histogram model on the same data. Detection
  delay against false alarms per 1000 hours, and the calibration of the mode probabilities.
- The epidemic (SEIR) examples, with a user-guide page and figures: `epidemic`, a particle filter on
  a chain-binomial model with an exact negative-binomial likelihood, a UKF on a positive-reals
  manifold, and SIR against SEIR by marginal likelihood; and `epidemic_enkf`, stochastic EnKF and
  EAKF forecasting against a particle filter of equal size. Models in `estimate_examples::epidemic`.
- Navigation examples: a UKF with landmarks (`navigation_ukf`), particle-filter global
  localization with kidnapped-robot recovery by augmented MCL (`navigation_pf`), and an RBPF that
  learns odometry scale factor and gyro bias against a bootstrap particle filter
  (`navigation_rbpf`). The shared `navigation` module gains landmarks, a map with a ray caster and
  a range-finder `Likelihood`.
- Example `lorenz96` (#35), the first on `Dyn` dimensions: EKF (finite differences and an analytic
  tangent-linear Jacobian) and UKF baselines, in a perfect-model twin and with model error, and the
  time per cycle as $n$ grows. Models in `estimate_examples::lorenz96`.
- Example `lorenz96_enkf` (#38): the EnKF with fewer members than state dimensions ($N = 20 < n$)
  and multiplicative inflation, an $N \times \lambda$ sweep that shows it diverging without
  inflation, and its error and cost against the #35 baselines as $n$ grows.

## [0.2.0] - 2026-12-12

### Added

- Example harness: per-step NEES and NIS (`MonteCarlo::record_estimate`, `record_innovation`,
  `record_nis`, `nees_per_step`, `nis_per_step`) and `chi_squared_quantile`.
- Four worked examples, each with a user-guide page, figures, and consistency checks that fail
  the run: 2-D target tracking (a KF on Cartesian and an EKF on range-bearing measurements), 2-D
  navigation on $\mathbb{R}^2 \times SO(2)$ (against an EKF that does not wrap the heading),
  attitude on $SO(3)$ with the right and the left perturbation, and battery state of charge.
- `estimate-battery` (unpublished): the battery example's `no_std` model and EKF, generic over
  the scalar, with a monotone piecewise-cubic OCV curve; its bare-metal firmware for
  `thumbv7em-none-eabihf`; and a `qemu` CI job that runs the firmware on an emulated Cortex-M4F
  and checks its estimates against the same code on the host.
- CI: a `Semver` workflow that runs cargo-semver-checks on pull requests against the latest
  crates.io release (skipped until a crate is published), and checks weekly for a
  semver-incompatible nalgebra release. Policy: a breaking nalgebra update is a breaking
  `estimate` release (minor while 0.x). See "Versioning" in CONTRIBUTING.md.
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

### Changed

- **Breaking:** `Covariance` has three new required methods, `from_dense`, `square_root` and
  `update_from_gain`, so implementations written against 0.1.0 must add them.

## [0.1.0] - 2026-12-08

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

### Changed

- Descriptive names throughout: `Manifold::boxminus(&self, base)`, `axioms::check(base, target,
  delta, tolerance)` and `AxiomViolation { residual, tolerance }` (was `tol`).
- `arithmetic_side_effects` now allows float scalars (`T`), `nalgebra::Matrix` and
  `nalgebra::Unit` (clippy.toml), so equations stay readable; it still checks integer arithmetic.

[Unreleased]: https://github.com/jbrodovsky/estimate/compare/v0.6.2...HEAD
[0.6.2]: https://github.com/jbrodovsky/estimate/compare/v0.6.0...v0.6.2
[0.6.0]: https://github.com/jbrodovsky/estimate/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jbrodovsky/estimate/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/jbrodovsky/estimate/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jbrodovsky/estimate/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jbrodovsky/estimate/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jbrodovsky/estimate/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jbrodovsky/estimate/releases/tag/v0.1.0
