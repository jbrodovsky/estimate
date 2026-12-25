# Unscented Kalman filter (UKF)

## Theory

The UKF solves the same problem as the EKF, a Gaussian belief through nonlinear $f$ and $h$, but
replaces linearization with the **unscented transform**: pick $2n + 1$ deterministic *sigma
points* that match the mean and covariance, push each through the nonlinear function, and refit a
Gaussian to the images. This captures the mean and covariance of the result to second order
(third for the mean of a Gaussian input), needs no Jacobians, and handles functions whose
derivatives are awkward or discontinuous.

With scaling parameters $\alpha$ (spread), $\beta$ (distribution correction) and $\kappa$
(secondary scaling):

$$
\lambda = \alpha^2 (n + \kappa) - n, \qquad
w_0^m = \frac{\lambda}{n + \lambda}, \qquad
w_0^c = w_0^m + 1 - \alpha^2 + \beta, \qquad
w_i^m = w_i^c = \frac{1}{2 (n + \lambda)}
$$

$$
\begin{aligned}
\text{sigma points:}\quad & \mathcal{X}_0 = x, \qquad
  \mathcal{X}_{\pm i} = x \boxplus \left(\pm \sqrt{(n+\lambda) P}\right)_i, \quad i = 1, \dots, n \\
\text{predict:}\quad & \mathcal{Y}_i = f(\mathcal{X}_i, u), \qquad
  x^- = \operatorname{mean}_{\mathcal{M}} \lbrace \mathcal{Y}_i \rbrace, \qquad
  P^- = \textstyle\sum_i w_i^c (\mathcal{Y}_i \boxminus x^-)(\mathcal{Y}_i \boxminus x^-)^\top + Q \\
\text{update:}\quad & \mathcal{Z}_i = h(\mathcal{X}_i^-), \qquad
  \hat z = \operatorname{mean}_{\mathcal{M}} \lbrace \mathcal{Z}_i \rbrace, \qquad
  S = \textstyle\sum_i w_i^c (\mathcal{Z}_i \boxminus \hat z)(\mathcal{Z}_i \boxminus \hat z)^\top + R \\
& P_{xz} = \textstyle\sum_i w_i^c (\mathcal{X}_i^- \boxminus x^-)(\mathcal{Z}_i \boxminus \hat z)^\top,
  \qquad K = P_{xz} S^{-1} \\
& x = x^- \boxplus K (z \boxminus \hat z), \qquad P = P^- - K S K^\top
\end{aligned}
$$

On a manifold the sigma points are built with $\boxplus$ and averaged with an iterated
$\boxminus$/$\boxplus$ mean, so the same equations run on rotations. On a linear model the UKF
reproduces the Kalman filter exactly.

A rotation has room for a deviation of $\pi$ at most. Sigma points past that come round to the other
side, and the filter uses the offset they then have, the shorter one, so that an update still moves
toward the measurement. The points no longer show how wide the belief is, though, and a prediction can
come out far too certain. Keep standard deviations below $\pi / \sqrt{n + \lambda}$ rad. With the
default scaling and $n = 3$ that is 1.8 rad, as wide as a heading that is not known at all.

**Assumptions:** additive Gaussian process and measurement noise; a unimodal belief that a Gaussian
describes well after the transform. It costs $2n + 1$ evaluations of $f$ and of $h$ per step,
against one each (plus Jacobians) for the EKF.

## In estimate

- **Type:** `gaussian::UnscentedKalmanFilter<X, C>`, alias `Ukf<X>` with a dense covariance.
- **Model capabilities:** only `GaussianProcess` and `GaussianMeasurement`. No linearization
  traits, so any model written for the EKF runs here unchanged.
- **Construct:** `Ukf::new(mean, Dense::new(covariance)?)?`, then optionally:

| Builder | Default | Purpose |
|---|---|---|
| `with_parameters(UnscentedParameters::new(alpha, beta, kappa)?)` | $\alpha = 1$, $\beta = 2$, $\kappa = 0$ | sigma-point scaling |
| `with_mean_options(MeanOptions::new(tolerance, iterations)?)` | tolerance $\sqrt{\varepsilon}$, 20 iterations | the manifold mean's convergence |
| `with_covariance_reset(true)` | off | move $P$ to the tangent space at $x$ after an update, as in the [KF](kalman.md) |

The default $\alpha = 1$ is deliberate: the often quoted $\alpha = 10^{-3}$ gives a central weight
near $-10^6$ for small $n$, which amplifies rounding error, can make $P$ indefinite, and keeps the
sigma points too close to the mean to see the nonlinearity.

A step that would leave $P$ without a Cholesky factor returns `FilterError::NotPositiveDefinite` and
keeps the belief as it was, because the next sigma points come from that factor. A negative $w_0^c$ can
cause it, and so can a step without noise that makes $P$ singular, such as a perfect measurement.
Parameters whose weights overflow return `FilterError::NonFinite` at the first step.

```rust
--8<-- "estimate/tests/filters_guide.rs:unscented"
```

**Worked examples:** [tracking](../examples/tracking.md#the-ukf-through-the-close-pass),
[navigation](../examples/navigation.md#landmarks-with-the-ukf),
[attitude on SO(3)](../examples/attitude.md), [battery](../examples/battery.md),
[Lorenz-96](../examples/lorenz96.md).
