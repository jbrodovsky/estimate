# The filter interface

A filter holds a belief and offers two operations, each generic over the model (static dispatch,
no `dyn Filter`):

- `Predict<P>`: push the belief through a process model
- `Update<H>`: condition the belief on a measurement

These are the two steps of the [Bayes recursion](bayesian-estimation.md). A program calls them in
a loop, once per time step or once per reading: `filter.predict(&motion, &input)?` takes the
belief at step $k-1$ to the prior at step $k$, and `filter.update(&sensor, &reading)?` takes that
prior to the posterior. [Getting started](../getting-started.md) has a complete loop.

`P` and `H` are your model types. Each filter implements `Predict<P>` only for process models
with the capabilities it needs (`GaussianProcess` for a Kalman filter, `SampleProcess` for a
particle filter), and likewise `Update<H>`. So the loop above is the same for every filter, and
passing a model a filter cannot use is a compile error. [Models](models.md) lists which
capability each filter asks for.

## Errors

The core never panics. Every failure (an innovation covariance that is not positive definite,
non-finite values, particle degeneracy) comes back as a `FilterError`, and a
filter that returns an error **leaves its belief unchanged**.

| Variant               | Meaning                                                              |
| --------------------- | -------------------------------------------------------------------- |
| `NotPositiveDefinite` | a covariance (usually S = H P Hᵀ + R) failed its Cholesky factorization |
| `NonFinite`           | a NaN or ±∞ in the state, covariance, weights or a model output     |
| `Degenerate`          | every particle or histogram weight is zero or non-finite            |
| `Gated`               | your own code rejected the measurement; no filter returns it, and a `Gate` reports a rejection as a value (see [Outliers](#outliers)) |
| `DimensionMismatch`   | an index or a buffer length is wrong, such as a histogram cell out of range; vector and matrix shapes are checked by the compiler |
| `NotConverged`        | a mean on a manifold did not settle, usually because the points are spread too widely |
| `OutsideHorizon`      | a late measurement is older than `Rollback`'s history                |
| `UnalignedTime`       | a measurement's time is not one the filter stepped to, and the wrapper does not [split steps](../filters/fusion.md#times-between-predicts) |
| `BufferFull`          | `DelayedHorizon` has no free measurement slot                        |
| `InvalidArgument`     | a call to `consistency` or `gate` is wrong, or a setting is one no filter can work with, such as a probability outside (0, 1) or a NaN as a particle filter's resampling threshold |

The enum is `#[non_exhaustive]`, so match with a `_` arm.

## Update reports

Every update returns an `UpdateReport` exposing the measurement log-likelihood

$$
\log p(z_k \mid z_{1:k-1}),
$$

which is what you need for tuning noise and comparing models. Gaussian filters also report the
innovation $y$, its covariance $S$ and the NIS, $y^\top S^{-1} y$.

## Is the filter consistent?

A consistent filter's errors are as large as its covariance says. The `consistency` module
measures that with two statistics:

- **NIS**, $y^\top S^{-1} y$: from every Gaussian update's report. It needs no truth, so it works on
  real data. Its reference is $\chi^2_m$, where $m$ is the measurement's dimension.
- **NEES**, $e^\top P^{-1} e$ with $e = x \boxminus \hat x$: `nees(&estimate, &covariance, &truth)`,
  for simulations. Its reference is $\chi^2_n$, where $n$ is the state's dimension.
  `projected_nees` takes a matrix that picks out part of the state, and has as many degrees of
  freedom as that matrix has rows.

Average many samples and compare the average with its bounds:

```rust
--8<-- "estimate/tests/filters_guide.rs:consistency"
```

An average above the bounds suggests that the filter is overconfident: its noise or its covariance is
too small. One below them suggests that it is underconfident. How strongly depends on the filter.

### When the bounds are exact

The bounds have exactly the probability you ask for when **all** of this holds:

- the process and the measurement are linear,
- the true initial state is Gaussian, with the mean and covariance that the filter starts from,
- the noise is Gaussian, white, and independent between process, sensors and the initial state,
- the model's matrices and its noise covariances are the true ones,
- every measurement is fused, without a gate, and no NIS is left out for its value,
- the samples you average are independent.

The right mean and covariance are not enough for the initial state. If it is −1 or +1 with equal chances,
its mean is 0 and its variance 1, but the first NEES of a filter that starts there is always 1.

Under the first five, a Kalman filter's NIS is $\chi^2_m$ and its NEES is $\chi^2_n$. The NIS values over
the steps of a run are then independent, and so are the NEES values at one step over many runs. The NEES
values over the steps of **one** run are not: the error at one step carries over to the next, so even this
filter's average falls outside the bounds more often than they say.

### When they are a diagnostic

Anywhere else the bounds are a yardstick, and their probability is not a confidence level:

| Case | What changes |
| --- | --- |
| EKF, UKF, EnKF, or any nonlinear model or state on a manifold | the errors are not exactly Gaussian and the covariance is an approximation. With mild nonlinearity and small errors the bounds are close; with a poor prior or a strong curvature they are not |
| a wrong model or wrong noise | neither the size of the statistics nor their independence is as assumed. That is what the check is there to find, but the average can also land inside by chance, when two mistakes cancel |
| correlated measurements: coloured noise, a constant bias, smoothed or repeated readings | the NIS values are correlated, so their average spreads wider than the bounds, or sits off the expected value |
| a gate | the readings that pass it have a NIS cut off at the threshold, so their average is too low. Count the rejected ones too. Even then the statistics are those of a filter that the gate has changed: see [Outliers](#outliers) |

So look at more than one number. An average inside its bounds does not prove a filter consistent, and one
just outside does not prove a nonlinear filter broken. In a simulation, compare filters on the same runs,
and see whether the average is far from $m$ or $n$, not only which side of a bound it is on. On real data,
plot the innovations too: a trend or a pattern in them is a modelling error that the average can hide.

### How wrong is a wrong model?

A NEES that is too high says that a filter is overconfident, and it takes many runs to say so. If you know the true model, or
can guess how bad it could be, the error can be worked out. A state that the filter lacks is never corrected and
disturbs the others. A noise that is larger than the filter was told comes in through a gain that is too high. A
`budget::TrueCovariance` carries both through the filter's own gains:

$$
P \leftarrow F P F^\top + Q, \qquad
P \leftarrow (I - S K H)\, P\, (I - S K H)^\top + S K R K^\top S^\top
$$

$F$, $H$, $Q$ and $R$ are the true ones. $K$ is the filter's gain, and $S$ puts the filter's states in their places in the true state.

Take a cart whose filter knows its position and velocity. The true state has the bias of the accelerometer, too, as another
[block](blocks.md):

```rust
--8<-- "estimate-examples/examples/unmodelled_bias.rs:states"
```

The filter runs as always. The real error goes beside it, with the true noises:

```rust
--8<-- "estimate-examples/examples/unmodelled_bias.rs:run"
```

```sh
cargo run --release -p estimate-examples --example unmodelled_bias -- --figure
```

The filter is told that a fix is good to 1 m, and it is good to 1.5 m. After two minutes (seed 166, 500 runs):

| | deviation of the position |
|---|---|
| the filter believes | 0.47 m |
| it really is | 1.07 m |
| of that, due to the bias | 0.84 m |
| RMSE over the runs | 1.11 m |

![Deviation of the position: what the filter believes, the real one, and the RMSE of the runs](../examples/figures/unmodelled_bias.svg)

`TrueCovariance::missing` names the blocks that the filter lacks, and `real.budget()` is the
[error budget](../filters/kalman.md#where-the-error-comes-from-the-error-budget) of the true state. So you see whether a bias is worth a
block of its own before you give it one.

- **Only the noises are wrong?** Then a plain `ErrorBudget` with the true noises does it, for a state without blocks, too.
- **What must be right:** how the states that both have move and are measured, given the missing ones. If the truth moves in another way,
  the error depends on the state itself, and this covariance leaves that out.
- **A constant that is known** is not a variance. The missing states vary about zero, or about the value the filter assumes.

## Outliers

A filter believes every measurement you give it. To reject the implausible ones, put a `Gate`
between the sensor and the filter, one per sensor:

```rust
--8<-- "estimate/tests/filters_guide.rs:gate"
```

The gate compares the NIS with the $\chi^2$ quantile for the measurement's dimension. The probability you
choose is that of one test: a good reading passes with exactly that chance if the prediction it is compared
with is Gaussian with the covariance the filter reports. A filter without a gate, [under the conditions
above](#when-the-bounds-are-exact), has such predictions at every step.

The share that passes over a run of the gated filter is another number, because each rejection changes the
predictions after it, and it can move either way. A good reading is rejected when the prediction is off, and
without that reading it stays off, so the next one is more likely to fail too. Inflation makes the filter less
sure, which lowers the NIS of the next readings, so more of them pass. Count the rejections on data you
trust.

The gate never looks at the state, so it works with any filter that reports a NIS (KF, EKF, UKF, EnKF) and
any manifold.
You choose the probability: a higher one loses fewer good readings and lets larger outliers in.

**Choose a recovery.** A gate cannot tell a bad reading from a bad filter. A filter that is wrong and
sure of itself rejects the readings that would correct it, and without recovery it may do so forever:

| `GateRecovery` | On a rejection | Use it when |
| --- | --- | --- |
| `none()` | nothing changes | something else corrects the filter, or you reset it yourself |
| `.with_inflation(factor)?` | the covariance grows, only in the directions the sensor observes | the usual choice; larger factors recover sooner and let outliers in sooner |
| `.with_forced_update(n)?` | the `n`-th failure in a row is applied | you need a bound on how long a sensor is ignored |

With recovery, a sensor that fails and stays wrong **is believed in the end**: from the NIS alone, that
looks the same as a filter that is wrong. If that is worse than losing the sensor, use `none()` and
watch `consecutive_rejections()`. Take care too while a filter is still converging, when it is often
overconfident. The [attitude example](../examples/attitude.md) shows a gate that works and one that
locks the filter out.

Inside `Rollback` or `DelayedHorizon`, keep the filter and its gates in one struct and wrap that, so a
replay restores the count of rejections too. Return the `GateOutcome` from `Models::update` as the
report. An error would stop the replay there.

A particle filter has no NIS; use a [heavy-tailed
likelihood](models.md#when-the-noise-is-not-gaussian) instead.

## Is the filter healthy?

A filter can be wrong without ever returning an error. The `health` module
has a check for each way that shows. They only report; what to do is up to you.

| Finding | From | Usual causes |
| --- | --- | --- |
| overconfident | `NisMonitor`: the average NIS over the last `W` updates is above its bounds | noise set too small, an unmodelled bias or motion, a failing sensor, a diverged estimate |
| underconfident | `NisMonitor`: the average is below its bounds | noise set too large, or readings that were smoothed or repeated |
| measurements persistently rejected | `Gate::consecutive_rejections` | a failed sensor, or a diverged filter: look at the other sensors |
| too uncertain | `UncertaintyLimits`: a standard deviation is above your limit for that component | nothing observes that direction any more |
| covariance corrupt | `UncertaintyLimits`: a variance is NaN, or negative by more than rounding | lost precision from a very precise sensor and a very uncertain state, or a wrong matrix in a model |
| weights degenerate | `ParticleReport::effective_fraction` stays low | too few particles, too little process noise, or a very precise sensor |
| filter failing | `FailureCounter`: errors in a row from `predict` or `update` | bad input or a broken model; the belief is stale |

Use one `NisMonitor` per sensor, and give it the report of every reading, rejected ones included.
Here, the level of a tank that has sprung a leak the model does not know about:

```rust
--8<-- "estimate/tests/filters_guide.rs:health"
```

Until its window is full a monitor is `Undecided`, which is not the same as healthy. The probability is
the chance that a consistent filter passes one look at a full window, exactly so only [for a linear
Gaussian filter with the right model](#when-the-bounds-are-exact). For any other, set the probability from
runs that you know to be good. A monitor read after every update
looks many times, so expect an occasional false alarm. A tight gate changes how often, by
changing the predictions. The checks count updates, not seconds: noticing that a sensor has gone silent takes your own clock.

An overconfident filter can pass `UncertaintyLimits` and be far off, so use both checks. Around
`Rollback` or `DelayedHorizon`, give the monitors the [reports](../filters/fusion.md#reports) that the
`_with` methods pass on: each measurement's once, when it is final.

## Time

The filter math is discrete-time; time enters only through a model's `Input`. Delayed and
out-of-sequence measurements are handled by wrappers in `fusion` that work around any filter:

- **Rollback** (`fusion::Rollback`): a fixed-capacity history of (time, step), with a filter
  snapshot before each predict. On a late measurement, restore the snapshot before it, update,
  and replay every later predict and update; `update_batch` does that once for several late
  measurements. Exact and general. You describe how to replay once, by implementing
  `fusion::Models` for your filter, with an `Input` type, a `Measurement` type (usually an
  enum over your sensors) and a `Report` type. Time is your own type (integer ticks or `f64`
  seconds), and a late measurement must carry a time the filter actually stepped to, unless your
  model can [split a predict](../filters/fusion.md#times-between-predicts) (`fusion::SplitInput`).
- **Delayed horizon** (`fusion::DelayedHorizon`): run the filter a fixed `D` steps behind real
  time and propagate an output predictor to the present (the PX4 EKF2 approach), pulled toward
  the delayed estimate by a complementary correction. No snapshots and a fixed cost per step,
  so it suits embedded targets, but the present estimate is approximate and there is one fixed
  delay. The output predictor needs `fusion::PropagateEstimate`, the process model's mean
  $f(\hat x, u)$.
