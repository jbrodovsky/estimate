# Delayed and out-of-sequence measurements

## Theory

The filters are discrete-time and assume each measurement arrives at the step it describes. Real
sensors are late: a GNSS fix computed 200 ms ago, a lab result for last week, a message over a
slow link. Fusing a late measurement as if it were current applies it to the wrong state. Two
standard remedies, both independent of the filter inside:

**Rollback (exact).** Keep a history of filter snapshots and steps. When a measurement stamped
$t_m < t$ arrives, restore the snapshot at $t_m$, apply it, and replay every later predict and
update. The result is identical to having received the measurement on time, at the cost of
storing snapshots and the replay.

**Delayed horizon (approximate, constant cost).** Run the filter a fixed $D$ steps behind the
present, so any measurement up to $D$ steps late arrives on time for it. A cheap output predictor
propagates a point estimate from the delayed filter to the present with the newest inputs,
$\hat x_{\text{out}} \leftarrow f(\hat x_{\text{out}}, u)$, and is pulled toward the delayed
estimate by a complementary correction whenever that filter changes:

$$
e = \hat x_{\text{delayed}} \boxminus \hat x_{\text{out}}(t - d), \qquad
\hat x_{\text{out}}(s) \leftarrow \hat x_{\text{out}}(s) \boxplus \tau e
\quad \text{for every stored } s \in [t - d, t]
$$

with gain $\tau \in (0, 1]$. This is the approach of PX4's EKF2: no snapshots and a fixed cost per
step, but the present estimate has no covariance and there is one fixed delay.

| | Rollback | Delayed horizon |
|---|---|---|
| Result | exact | approximate at the present |
| Memory | $O(N \cdot \text{filter})$ snapshots | $O(D)$ inputs and states, $K$ measurements |
| Cost per step | a replay on each late measurement | one predict plus the measurements due |
| Delay | any, within the history | at most $D$ steps; on-time measurements also wait $D$ |

## In estimate

Both wrappers live in `fusion` and work around any filter.

- **`fusion::Models<F>`** describes how to replay: an `Input` type, a `Measurement` type (usually an
  enum over your sensors), and `predict` / `update` methods that call the inner filter. Replay stays
  static dispatch. With a [gate](../concepts/filters.md#outliers), make `F` a struct that holds the
  filter and its gates, and return `Ok(())` when a gate rejects.
- **Time** is your own type (`PartialOrd + Copy`: integer ticks, `f64` seconds). A late
  measurement must be stamped with a time the filter actually stepped to; the wrapper does not split
  a predict interval. Times never run backwards, so a step to a wrong time far in the future blocks
  every step before that time.
- **`fusion::Rollback<F, M, Time, N>`**: history capacity `N`. `predict(input, time)`,
  `update(measurement, time)`, and `update_batch(&[(measurement, time)])`, which does one rollback
  and replay for several late measurements.
- **`fusion::DelayedHorizon<F, M, Time, D, K>`**: delay `D` steps, `K` measurement slots. Needs
  `PropagateEstimate` (the process model's mean $f(\hat x, u)$). `step(input, time)` returns a
  `StepReport`; `measure(measurement, time)` buffers; `output()` is the present estimate and
  `filter()` the delayed one. `with_correction_gain(tau)?` sets $\tau$ (default `1`).
    - An input that makes the output non-finite is refused with `NonFinite`, and nothing changes.
    - The delayed filter can still refuse an input $D$ steps later, for a NaN noise that
      `propagate` never sees. An error changes nothing, so that input stays first in line and every
      `step` fails until you repair or replace it through `oldest_input_mut()`.
- **Equality** (`==`) compares what a wrapper holds, not the order it arrived in. Measurements with
  the same time are the exception: they are fused in the order they arrive, so that order counts.

```rust
--8<-- "estimate/tests/filters_guide.rs:rollback"
```

**Worked examples:** [delayed GNSS](../examples/navigation.md#delayed-gnss-rollback-and-the-delayed-horizon),
[epidemic delayed and backfilled reports](../examples/epidemic.md#variant-delayed-and-backfilled-reports).
