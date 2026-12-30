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
- **Finding the fault** isn't done here. Compare the local filters, by `local(index)`, before you share.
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

Position RMSE in metres over 500 simulated runs (seed 168):

| | one filter | federated, sharing always | federated, no sharing |
|---|---|---|---|
| before the drift | 3.09 | 3.09 | 3.09 |
| in the round where the sensor is taken out | 22.59 | 21.26 | 4.43 |
| ten seconds later | 4.90 | 5.28 | 4.48 |
| after it is put back | 3.02 | 3.02 | 3.02 |

![Position RMSE of the three trackers over time](../examples/figures/tracking_federated.svg)

With sharing after every round, the federated filter is the one filter, to nine digits, until the sensor is taken out. Both
have twenty seconds of drift in their estimates then, and need ten more to forget it. Without sharing, the drift was only
ever in the third local filter, and the master is right in the same round. Here that costs nothing before the drift,
because every sensor reads the whole position.

Nobody finds the fault in this example: the time when the sensor is taken out is given.

## References

- N. A. Carlson, "Federated square root filter for decentralized parallel processes," *IEEE Transactions on Aerospace and
  Electronic Systems*, vol. 26, no. 3, 1990.
- N. A. Carlson and M. P. Berarducci, "Federated Kalman filter simulation results," *Navigation*, vol. 41, no. 3, 1994.
