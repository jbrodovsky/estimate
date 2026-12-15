# Ensemble Kalman filter (EnKF)

## Theory

The EnKF keeps the Kalman update but replaces the covariance with the sample statistics of an
ensemble of $N$ members $x^i$. It never forms or factors an $n \times n$ covariance, so it is the
standard method when the state is large (a discretized field, a chaotic system, an epidemic model
with many compartments) and $N \ll n$ members are affordable where $n^2$ entries are not.

Each member is propagated through the full nonlinear model; the update uses anomalies about the
ensemble means:

$$
\begin{aligned}
\text{predict:}\quad & x^{i-} \sim p(\cdot \mid x^i, u) \\
\text{anomalies:}\quad & a^i = x^{i-} \boxminus \bar x^-, \qquad \zeta^i = h(x^{i-}) \boxminus \bar z \\
\text{statistics:}\quad & P_{xz} = \tfrac{1}{N-1} \textstyle\sum_i a^i (\zeta^i)^\top, \qquad
  S = \tfrac{1}{N-1} \textstyle\sum_i \zeta^i (\zeta^i)^\top + R, \qquad K = P_{xz} S^{-1} \\
\text{update:}\quad & x^i = x^{i-} \boxplus K \left( (z \boxminus h(x^{i-})) + v^i \right),
  \qquad v^i \sim \mathcal{N}(0, R)
\end{aligned}
$$

The perturbations $v^i$ make the updated ensemble's spread match the Kalman posterior. A
deterministic alternative, the ensemble adjustment Kalman filter, shifts and shrinks the
ensemble to the exact scalar posterior one whitened measurement component at a time, without
perturbations.

A small ensemble underestimates its own spread and then ignores measurements. **Multiplicative
inflation** $x^i \leftarrow \bar x \boxplus \gamma (x^i \boxminus \bar x)$, $\gamma \ge 1$,
counters that.

**Assumptions:** the update is Gaussian (linear in the innovation), even though the forecast is
fully nonlinear; enough members to span the directions that matter. With $N$ far below the
number of unstable directions, it needs localization, which is not implemented yet.

## In estimate

- **Type:** `ensemble::EnsembleKalmanFilter<X, S, R>` for members on any manifold `X`, storage `S`
  and random number generator `R`.
- **Model capabilities:** `SampleProcess` for predict and `GaussianMeasurement` for update. No
  Jacobians.
- **Storage:** a fixed-size `EnsembleArray<X, N>` or an `EnsembleVec<X>` with `alloc`. The update
  never allocates; $P_{xz}$ and $S$ are built by rank-one updates.
- **Cost** per update: $O(N n m + m^3)$.

| Builder | Default | Purpose |
|---|---|---|
| `with_analysis(Analysis::..)` | `PerturbedObservations` | or `Adjustment` (EAKF), deterministic and serial |
| `with_inflation(gamma)?` | `1` (none) | multiplicative inflation after every predict |
| `with_mean_options(..)` | as the UKF | convergence of the manifold mean |

`estimate()` is the members' manifold mean, `covariance()` their sample covariance, `members()` the
ensemble itself.

```rust
use estimate::ensemble::{Analysis, EnsembleKalmanFilter};
use estimate::filter::{Estimate, Predict, Update};
use rand_pcg::Pcg64Mcg;

let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(7))?
    .with_analysis(Analysis::Adjustment)
    .with_inflation(1.02)?;
filter.predict(&motion_model, &input)?;
filter.update(&sensor_model, &measurement)?;
```

**Worked examples:** [Lorenz-96 with N < n](../examples/lorenz96.md#variant-enkf-with-fewer-members-than-state-dimensions-v03),
[epidemic forecasting](../examples/epidemic.md#variant-ensemble-forecasting-enkf-v03).
