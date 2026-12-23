# Information filter (IF / EIF)

## Theory

The information filter is the Kalman filter written in terms of the **information matrix**
$Y = P^{-1}$ and the **information vector** $y = P^{-1} x$ instead of $x$ and $P$. The two forms
carry the same belief, but they trade which step is cheap:

- **Update is a sum.** A measurement adds its information, independent of every other measurement:
  $\Delta Y = H^\top R^{-1} H$, $\Delta y = H^\top R^{-1} z$ for a linear sensor. Contributions from
  many sensors or nodes can be computed separately and fused in any order.
- **"Nothing known" is representable.** $Y = 0$ is a valid prior (infinite covariance), which has
  no covariance-form equivalent. The mean exists once enough information has arrived to make $Y$
  positive definite.
- **Predict is the expensive step**, since process noise mixes the information.

For nonlinear models (the extended information filter) $f$ and $h$ are linearized at
$\bar x = Y^{-1} y$:

$$
\begin{aligned}
\text{update:}\quad & Y = Y^- + H^\top R^{-1} H, \qquad
  y = y^- + H^\top R^{-1} \left( z \boxminus h(\bar x) + H \bar x \right) \\
\text{predict:}\quad & M = F^{-\top} Y F^{-1}, \qquad
  Y^- = (I + M Q)^{-1} M, \qquad
  y^- = Y^- f(\bar x, u) + (I + M Q)^{-1} F^{-\top} \left( y - Y \bar x \right)
\end{aligned}
$$

At the mean $y - Y \bar x = 0$, so $y^-$ is just $Y^-$ times the predicted mean.

**Assumptions:** those of the [KF/EKF](kalman.md), plus a vector-space state ($y = Y x$ needs
one). Use it when you start with no prior, or fuse many independent sensors or nodes; otherwise
the covariance-form KF is simpler.

## In estimate

- **Type:** `gaussian::InformationFilter<T, N>` over `OVector<T, N>`; the belief is
  `gaussian::Information` (`new(vector, matrix)` or `from_mean_and_covariance`).
- **Model capabilities:** `GaussianProcess + LinearizeProcess` and `GaussianMeasurement +
  LinearizeMeasurement`, as for the EKF. With linear models it is the exact IF.
- **Distributed fusion:** `filter.contribution(&model, &measurement)?` returns an
  `InformationContribution` $(\Delta y, \Delta Y)$; `combined` sums contributions and
  `filter.fuse(&total)?` adds them to the belief. `update` does both in one call.
- **Mean and covariance:** `mean()` and `covariance()` return `FilterError::NotPositiveDefinite`
  while some direction of the state is unobserved, whatever units the state is in, and
  `FilterError::NonFinite` if the result overflows.
- **Linearization point:** the mean once $Y$ is positive definite, the origin before that or if the
  mean overflows. That is exact for linear models, but a nonlinear model needs enough information
  for a mean before its first step.
- **Prediction:** needs $F$ invertible, and works for any $Y$ including $0$. It never subtracts, so
  $Y^-$ is accurate even when the prior is far more certain than the process noise. If $F$ is
  singular to working precision and $Y$ is positive definite it predicts in covariance form instead;
  with both singular it returns `FilterError::NotPositiveDefinite`.
- **Log-likelihood** is reported only once the prior is proper.

```rust
--8<-- "estimate/tests/filters_guide.rs:information"
```

**Worked example:** [three radars from no prior](../examples/tracking.md#three-radars-from-no-prior-the-information-filter).
