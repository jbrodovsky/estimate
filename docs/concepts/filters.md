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
| `Gated`               | your own `fusion::Models` rejected the measurement; no filter returns it itself (see [Outliers](#outliers)) |
| `DimensionMismatch`   | an index or a buffer length is wrong, such as a histogram cell out of range; vector and matrix shapes are checked by the compiler |
| `NotConverged`        | a mean on a manifold did not settle, usually because the points are spread too widely |
| `OutsideHorizon`      | a late measurement is older than `Rollback`'s history                |
| `UnalignedTime`       | a measurement's time is not one the filter stepped to                |
| `BufferFull`          | `DelayedHorizon` has no free measurement slot                        |
| `InvalidArgument`     | a call to `consistency` is wrong, such as a probability outside (0, 1) |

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
(unreleased: on `main`, not in 0.3.0) measures that with two statistics:

- **NIS**, $y^\top S^{-1} y$: from every Gaussian update's report. It needs no truth, so it works on
  real data. It is $\chi^2_m$-distributed, where $m$ is the measurement's dimension.
- **NEES**, $e^\top P^{-1} e$ with $e = x \boxminus \hat x$: `nees(&estimate, &covariance, &truth)`,
  for simulations. It is $\chi^2_n$-distributed, where $n$ is the state's dimension.
  `projected_nees` takes a matrix that picks out part of the state, and has as many degrees of
  freedom as that matrix has rows.

Average many samples and compare the average with its bounds:

```rust
--8<-- "estimate/tests/filters_guide.rs:consistency"
```

An average above the bounds means the filter is overconfident: its noise or its covariance is too
small. One below them means that it is underconfident.

The bounds assume independent samples. That holds for the NIS over the steps of a run, and for the
NEES at one step over many runs. It does **not** hold for the NEES averaged over the steps of one run:
the error at one step carries over to the next, so even a consistent filter falls outside the bounds
more often than they say.

## Outliers

Filters do not reject outliers for you. `update` commits the posterior before it returns the
report, so to gate a measurement, update a copy and keep it only if the NIS is plausible:

```rust
--8<-- "estimate/tests/filters_guide.rs:gate"
```

For a consistent filter the NIS follows a $\chi^2$ distribution with as many degrees of freedom as
the measurement has dimensions, and `chi_squared_quantile` gives the threshold for any share of good
measurements to let through. Compute it once: it is a search over a series, not for every step.
Be careful with a gate while the filter is still converging: one that is overconfident rejects the
good readings that would correct it. The [attitude example](../examples/attitude.md) shows both
sides. A particle filter can instead use a [heavy-tailed
likelihood](models.md#when-the-noise-is-not-gaussian).

## Time

The filter math is discrete-time; time enters only through a model's `Input`. Delayed and
out-of-sequence measurements are handled by wrappers in `fusion` that work around any filter:

- **Rollback** (`fusion::Rollback`): a fixed-capacity history of (time, step), with a filter
  snapshot before each predict. On a late measurement, restore the snapshot before it, update,
  and replay every later predict and update; `update_batch` does that once for several late
  measurements (unreleased: on `main`, not in 0.3.0). Exact and general. You describe how to replay once, by implementing
  `fusion::Models` for your filter, with an `Input` type and a `Measurement` type (usually an
  enum over your sensors). Time is your own type (integer ticks or `f64` seconds), and a late
  measurement must carry a time the filter actually stepped to.
- **Delayed horizon** (`fusion::DelayedHorizon`): run the filter a fixed `D` steps behind real
  time and propagate an output predictor to the present (the PX4 EKF2 approach), pulled toward
  the delayed estimate by a complementary correction. No snapshots and a fixed cost per step,
  so it suits embedded targets, but the present estimate is approximate and there is one fixed
  delay. The output predictor needs `fusion::PropagateEstimate`, the process model's mean
  $f(\hat x, u)$.
