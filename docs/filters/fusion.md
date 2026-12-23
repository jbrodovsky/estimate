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
  enum over your sensors), a `Report` type, and `predict` / `update` methods that call the inner
  filter. `update` returns the `Report`: the filter's own, an enum over sensors, or `()` if you need
  none. Replay stays static dispatch. With a [gate](../concepts/filters.md#outliers), make `F` a
  struct that holds the filter and its gates, and return the `GateOutcome` as the report.
- **Time** is your own type (`PartialOrd + Copy`: integer ticks, `f64` seconds). A late
  measurement must be stamped with a time the filter actually stepped to, unless your model can
  [split a predict](#times-between-predicts). Times never run backwards, so a step to a wrong time far
  in the future blocks every step before that time.
- **`fusion::Rollback<F, M, Time, N>`**: history capacity `N`. `predict(input, time)`,
  `update(measurement, time)`, and `update_batch(&[(measurement, time)])`, which does one rollback
  and replay for several late measurements.
- **Reports**: `predict_with`, `update_with`, `update_batch_with`, `step_with` and `measure_with` do the
  same as the methods without `_with`, and [pass on each measurement's report](#reports).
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

## Reports

Consistency statistics and [health checks](../concepts/filters.md#is-the-filter-healthy) need the NIS of
each measurement once, with its final value. Around a plain filter that is what `update` returns. A
wrapper updates later, or more than once, so it passes the reports to a closure instead:

| | A measurement is reported | At the end of a run |
|---|---|---|
| `Rollback` | when nothing can be fused before it any more: as soon as the horizon reaches its time | `flush` passes on the rest |
| `DelayedHorizon` | when it is fused, up to $D$ steps after it arrives | keep stepping until nothing waits |

```rust
--8<-- "estimate/tests/filters_guide.rs:rollback_reports"
```

- **Each measurement is reported once**, in order of time, with the report it has in a run where
  everything arrives on time. `Rollback` does not report at first use: every older measurement that
  arrives later would change that value.
- **Use one kind of method throughout.** `predict`, `update` and `update_batch` can make reports final as
  well, and drop them.
- **An error reports nothing**, because it changes nothing. A buffered measurement that fails inside
  `DelayedHorizon::step` has no report either; `StepReport::rejected` counts it.
- **Gated measurements** are not failures. `StepReport` counts them as fused, and their report, the
  `GateOutcome`, says what the gate did.
- **Cost.** `Rollback` stores no reports. It runs each predict that leaves the history, and the updates
  after it, once more from their snapshot, and only in the `_with` methods.

## Times between predicts

A camera frame or a radio message rarely falls on one of your predicts. By default its time is refused
with `UnalignedTime`. If your model can split a predict in two, implement `fusion::SplitInput` and call
`with_split_steps()`. A measurement may then have any time the wrapper still reaches:

```rust
--8<-- "estimate/tests/filters_guide.rs:split_steps"
```

`split` gets the step's input, the times it starts and ends at, and a time in between, and returns the
inputs of the two parts. Return `None` for an input that cannot be split; the measurement is then refused
as before.

**What your model must guarantee.** The wrapper cannot check it:

- **Two parts do what the whole step does.** With $u$ split into $u_1$ and $u_2$, and $F_2$ the Jacobian
  of the second part,

    $$
    f(f(x, u_1), u_2) = f(x, u), \qquad F_2 \, Q(u_1) \, F_2^\top + Q(u_2) = Q(u)
    $$

    An input held constant over the step and noise integrated from continuous time do this. So the input
    has to carry the step's duration, and $Q$ has to depend on it. Noise modelled as one constant
    acceleration per step does not: its two parts are two independent accelerations. A nonlinear model may
    only come close, and the belief is then as exact as that.

- **A part can be split again**, with the same inputs in whatever order the splits come. Compute the
  durations from the times, as above, rather than as a fraction of the old one.

- **Splitting is deterministic**, like `predict` and `update`.

The result is the belief of a run whose predict was split there from the start. A particle filter draws its
noise once for each part, so its particles are another sample from the same distribution.

The two wrappers pay differently. `Rollback` stores the extra predict, so such a measurement takes two
history slots instead of one: choose `N` accordingly. `DelayedHorizon` needs no extra slot, and `D` still
counts whole steps. It copies the filter for a step that it splits, because the second part can fail.

**Worked examples:** [delayed GNSS](../examples/navigation.md#delayed-gnss-rollback-and-the-delayed-horizon),
[epidemic delayed and backfilled reports](../examples/epidemic.md#variant-delayed-and-backfilled-reports).
