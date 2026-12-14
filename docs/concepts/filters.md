# Filters

A filter holds a belief and offers two operations, each generic over the model (static dispatch,
no `dyn Filter`):

- `Predict<P>`: push the belief through a process model
- `Update<H>`: condition the belief on a measurement

## Errors

The core never panics. Every failure (an innovation covariance that is not positive definite,
non-finite values, particle degeneracy, a gated measurement) comes back as a `FilterError`, and a
filter that returns an error **leaves its belief unchanged**.

| Variant               | Meaning                                                              |
| --------------------- | -------------------------------------------------------------------- |
| `NotPositiveDefinite` | a covariance (usually S = H P Hᵀ + R) failed its Cholesky factorization |
| `NonFinite`           | a NaN or ±∞ in the state, covariance, weights or a model output     |
| `Degenerate`          | every particle or histogram weight is zero or non-finite            |
| `Gated`               | the measurement failed the validation gate; skip it and carry on    |
| `DimensionMismatch`   | a `Dyn`-sized input does not match the expected dimension           |

The enum is `#[non_exhaustive]`, so match with a `_` arm.

## Update reports

Every update returns an `UpdateReport` exposing the measurement log-likelihood

$$
\log p(z_k \mid z_{1:k-1}),
$$

which is what you need for gating outliers, tuning noise and comparing models.

## Time

The filter math is discrete-time; time enters only through a model's `Input`. Delayed and
out-of-sequence measurements are handled by wrappers in `fusion` that work around any filter:

- **Rollback** (`fusion::Rollback`): a fixed-capacity history of (time, step), with a filter
  snapshot before each predict. On a late measurement, restore the snapshot before it, update,
  and replay every later predict and update; `update_batch` does that once for several late
  measurements. Exact and general. You describe how to replay once, by implementing
  `fusion::Models` for your filter, with an `Input` type and a `Measurement` type (usually an
  enum over your sensors). Time is your own type (integer ticks or `f64` seconds), and a late
  measurement must carry a time the filter actually stepped to.
- **Delayed horizon** (`fusion::DelayedHorizon`): run the filter a fixed `D` steps behind real
  time and propagate an output predictor to the present (the PX4 EKF2 approach), pulled toward
  the delayed estimate by a complementary correction. No snapshots and a fixed cost per step,
  so it suits embedded targets, but the present estimate is approximate and there is one fixed
  delay. The output predictor needs `fusion::PropagateEstimate`, the process model's mean
  $f(\hat x, u)$.
