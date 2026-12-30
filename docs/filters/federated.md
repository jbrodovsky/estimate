# Federated filter

## Theory

One Kalman filter that gets every sensor is the best estimate there is, as long as every sensor is sound. When one of them goes
wrong, its measurements are in the estimate and can't be taken out again. A **federated filter** (Carlson, 1990) gives each
sensor, or group of sensors, a **local filter** of its own. A **master** combines what the local filters know. A local filter
whose sensor fails is left out, and the others never saw its measurements.

All local filters predict the same state with the same process model, so their errors are correlated: by the prior and by
the process noise, which they share. Adding up what they know would count that common part once for each. Carlson's
remedy is to split it. Of $n$ local filters, each gets $1/n$ of the information of the prior and of the process, which is
$n$ times the covariance:

$$
P_i(0) = n P_0, \qquad Q_i = n Q
$$

Then the parts add up to the whole, and the master is a sum of informations:

$$
P_m^{-1} = \sum_i P_i^{-1}, \qquad P_m^{-1} x_m = \sum_i P_i^{-1} x_i
$$

What remains to choose is whether the master gives its result back, so that each local filter restarts from $x_m$ with
$n P_m$:

| Sharing | The master | A fault in one local filter |
|---|---|---|
| none ("no reset") | never too sure, and less accurate: each local filter knows only its own sensors | stays in that one, and is gone when it is taken out |
| at a reset, now and then | between the two | has reached the others if it began before the last sharing |
| always ("fusion reset") | for linear models, the one filter with all sensors, within rounding | reaches all at the next sharing, so it has to be found before |

So sharing buys accuracy with fault tolerance. How much accuracy depends on the models: where every sensor sees the whole
state, as in the example below, no sharing loses almost nothing.

**Assumptions:** those of the [KF/EKF](kalman.md) for each local filter. The local filters have the whole state, and
equal shares. A sensor goes to one local filter only.

## In estimate

- **Type:** `federated::Federated<X, C, LOCALS>` holds `LOCALS` filters of the kind `KalmanFilter<X, C>`, on any manifold
  and with any covariance representation. Their number is fixed, and nothing is allocated.
- **A round:** `predict(&model, &input)` for all, with the model of the whole: each local filter gets $n Q$ of it. Then
  `update(index, &sensor, &measurement)` for each local filter with its own sensors, in any order and any number of
  times. It returns that filter's report.
- **The master** has no state of its own. `fuse()` computes its belief and changes nothing; `share()` also gives it back
  to the local filters. The three ways of sharing are which of the two you call, and when.
- **Taking out and putting back:** `take_out(index)` while the others run. That local filter stands still and has no
  part in the master. Its share of what all knew is lost with it, so the master is a little more cautious than it need be.
  `put_back(index)` gives it a share of what the others know, which is a sharing among all. The master's belief is the
  same before and after.
- **Finding the fault** is for an [`exclusion::FaultDetector`](#finding-the-faulty-one), which compares the local filters.
  `sources()` gives it their beliefs. Do it before you share.
- **On a manifold** the covariances are moved to one tangent space before they are summed, to first order. Turn the
  [covariance reset](kalman.md) on for all with `with_covariance_reset(true)`.
- **Errors change nothing:** if a local filter can't predict, none has. `fuse` returns `NotPositiveDefinite` for a
  covariance without a Cholesky factor, as when part of the state is known exactly.
- **Cost:** a Kalman filter per local filter, and for the master a Cholesky factorization and an inverse per local filter.

```rust
--8<-- "estimate/tests/filters_guide.rs:federated"
```

## Worked example

Three sensors read the position of one target. From 40 s on, the third drifts away at 2 m/s. At 60 s it is taken out,
and at 100 s it is repaired and put back. One round of the federated filter:

```rust
--8<-- "estimate-examples/examples/tracking_federated.rs:round"
```

```sh
cargo run --release -p estimate-examples --example tracking_federated -- --figure
```

Position RMSE in metres over 500 simulated runs (seed 168). The first three are told at 60 s to take the sensor out.
The last, "watching", [finds it](#finding-the-faulty-one):

| | one filter | federated, sharing always | federated, no sharing | no sharing, watching |
|---|---|---|---|---|
| before the drift | 3.09 | 3.09 | 3.09 | 3.09 |
| in the round where the sensor is taken out | 22.59 | 21.26 | 4.43 | 4.82 |
| ten seconds later | 4.90 | 5.28 | 4.48 | 4.48 |
| after it is put back | 3.02 | 3.02 | 3.02 | 3.02 |

![Position RMSE of the four trackers over time](../examples/figures/tracking_federated.svg)

With sharing after every round, the federated filter is the one filter, to nine digits, until the sensor is taken out. Both
have twenty seconds of drift in their estimates then, and need ten more to forget it. Without sharing, the drift was only
ever in the third local filter, and the master is right in the same round. Here that costs nothing before the drift,
because every sensor reads the whole position.

## Finding the faulty one

A [gate](../concepts/filters.md) on the third sensor would not have helped: its local filter follows the drift, so every
reading fits. But the three local filters don't share their sensors, so they can be compared with each other.
`exclusion::FaultDetector` does that, for a rate of false alarms and a rate of missed detections that you state:

```rust
--8<-- "estimate-examples/examples/tracking_federated.rs:detector"
```

With the estimates $x_i$, their covariances $P_i$ and the fusion $x_A$ of a set $A$ of them,

$$
T_A = \sum_{i \in A} (x_i \boxminus x_A)^\top P_i^{-1} (x_i \boxminus x_A)
$$

has a $\chi^2$ distribution with $(|A| - 1)\,n$ degrees of freedom while all are sound. A fault is **detected** when $T$ of all
is above the quantile for the false-alarm rate. Then each estimate is left out in turn, and if exactly one of the rests
passes the same test, the one that it leaves out is **excluded**. `check` returns one of four verdicts:

| Verdict | Meaning |
|---|---|
| `NoFault` | the estimates agree as well as chance allows |
| `Excluded(index)` | they disagree, and without this one the rest agree |
| `Unidentified` | they disagree, and it can't be said which is wrong: there are only two, several are wrong in different ways, or the fault is still too small to place |
| `Unchecked` | there is one estimate only |

In a round, after the updates and before any sharing:

```rust
--8<-- "estimate-examples/examples/tracking_federated.rs:watched"
```

In the 500 runs above, the watching tracker took the drifting sensor out in every run, after 14.5 s of drift on average and
23 s at the latest, and never a sound one. Its error peaks at 13 m, where the trackers that are told at 60 s reach 24 m.

**How large a fault it finds** is `protection`, from the covariances alone, so before any fault. For the settled local
filters of the example it gives an offset of 24.3 m in the third local filter: one of that size is missed once in 100
comparisons, and a larger one less often. Until an offset is that large, it can move the master by up to 18.9 m. That is
the error to plan for, with the noise of the master on top.

What the rates mean, and what they don't:

- The **false-alarm rate** is per comparison, for independent estimates with honest covariances. The local filters of a
  federated filter without sharing claim more than their share of the common error, so they give fewer false alarms than
  stated. After a sharing they aren't independent any more, so compare before.
- The **missed-detection rate** is that of not detecting a fault of the protected size. Saying which estimate it is in
  takes a larger fault, or more time with one that grows: 14.5 s of drift at 2 m/s is 29 m.
- **One fault at a time.** With more than one faulty estimate nothing is promised. Two that disagree with each other give
  `Unidentified`. Two that agree with each other pass as the sound ones, and the sound one is excluded: of three estimates
  at 0, 20 and 20 with unit variances, the first is.
- The detector works on any estimates of one state that don't share errors, not only on a federated filter.

## References

- N. A. Carlson, "Federated square root filter for decentralized parallel processes," *IEEE Transactions on Aerospace and
  Electronic Systems*, vol. 26, no. 3, 1990.
- M. Brenner, "Integrated GPS/inertial fault detection availability," *Navigation*, vol. 43, no. 2, 1996. Solution
  separation.
- N. A. Carlson and M. P. Berarducci, "Federated Kalman filter simulation results," *Navigation*, vol. 41, no. 3, 1994.
