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
  y^- = (I + M Q)^{-1} \left( F^{-\top} y + M c \right), \quad c = f(\bar x, u) - F \bar x
\end{aligned}
$$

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
- **Linearization point:** the mean once $Y$ is positive definite, the origin before that. That is
  exact for linear models, but a nonlinear model needs enough information for a mean before its
  first step.
- **Prediction:** needs $F$ invertible, and works for any $Y$ including $0$. If $F$ is singular and
  $Y$ is positive definite it predicts in covariance form instead; with both singular it returns
  `FilterError::NotPositiveDefinite`.
- **Log-likelihood** is reported only once the prior is proper.

```rust
use estimate::filter::Update;
use estimate::gaussian::{Information, InformationFilter};

// No prior at all.
let mut filter = InformationFilter::new(Information::new(Vector2::zeros(), Matrix2::zeros())?);
filter.update(&along_x, &Vector1::new(3.0))?;
filter.update(&along_y, &Vector1::new(-1.0))?;
let mean = filter.belief().mean()?; // exists now that Y is positive definite
```

**Worked example:** [three radars from no prior](../examples/tracking.md#three-radars-from-no-prior-the-information-filter).
