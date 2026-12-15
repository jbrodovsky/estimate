# Kalman filter (KF / EKF / ESKF)

## Theory

The Kalman filter is the exact Bayes filter for a linear system with Gaussian noise. With

$$
x_k = F x_{k-1} + B u_k + w_k, \quad w_k \sim \mathcal{N}(0, Q), \qquad
z_k = H x_k + v_k, \quad v_k \sim \mathcal{N}(0, R),
$$

and a Gaussian prior, every belief $p(x_k \mid z_{1:k})$ stays Gaussian, so the recursion only has
to carry a mean $x$ and a covariance $P$.

- **Predict** pushes the mean through the model and grows the covariance by the process noise.
- **Update** weighs the innovation $y$ (measured minus predicted) by the gain $K$, which balances
  the predicted uncertainty $P^-$ against the sensor noise $R$.

$$
\begin{aligned}
\text{predict:}\quad & x^- = f(x, u), \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & y = z \boxminus h(x^-), \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& x = x^- \boxplus K y, \qquad P = (I - K H) P^- (I - K H)^\top + K R K^\top
\end{aligned}
$$

The covariance update is the Joseph form: algebraically the same as $(I - K H) P^-$, but it stays
symmetric and positive semidefinite under rounding.

**Nonlinear models (EKF).** For $x_k = f(x_{k-1}, u_k) + w_k$, $z_k = h(x_k) + v_k$, linearize
about the current estimate, $F = \partial f / \partial x$ and $H = \partial h / \partial x$, and
run the same equations. The belief is no longer exactly Gaussian, so the result is a first-order
approximation. It is good when $f$ and $h$ are close to linear over the spread of $P$, and can
diverge or turn overconfident when they are not.

**Manifold states (ESKF).** When the state is a rotation or another
[manifold](../concepts/manifolds.md), the mean lives on $\mathcal{M}$ and $P$ in its tangent
space. The tangent vector is the error state, $\boxminus$ forms the innovation, and $\boxplus$
injects the correction. On $\mathbb{R}^n$, $\boxplus$ and $\boxminus$ are $+$ and $-$, and these are
the textbook equations.

**Assumptions:** white, zero-mean, Gaussian noise uncorrelated between process and measurement; a
unimodal belief; for the EKF, mild nonlinearity relative to $P$.

## In estimate

!!! note "One type, three names"
    There is no separate EKF or ESKF type. `gaussian::KalmanFilter<X, C>` is the only Kalman
    filter, and `Kf<X>` and `Ekf<X>` (and `EkfDyn`) are aliases of it with a dense covariance.
    Which name you write documents your model, not a different algorithm.

| Name | Model | Where $F$, $H$ come from | Result |
|---|---|---|---|
| KF | `model::LinearProcess`, `model::LinearMeasurement` on $\mathbb{R}^n$ | the model's own matrices | exact |
| EKF | any `GaussianProcess` / `GaussianMeasurement` | `transition_jacobian` / `observation_jacobian` (finite differences unless overridden) | first order |
| ESKF | a state on a manifold, such as `So3<f64, Right>` | the same, taken with respect to the tangent perturbation | first order |

- **Model capabilities:** predict needs `GaussianProcess + LinearizeProcess`; update needs
  `GaussianMeasurement + LinearizeMeasurement`. See [Models](../concepts/models.md).
- **Construct:** `Kf::new(mean, Dense::new(covariance)?)?`.
- **Covariance reset** (`with_covariance_reset(true)`, off by default): after a large correction on
  a manifold, $P$ is still expressed at $x^-$. The reset moves it to $x$ with $P \leftarrow G P
  G^\top$, $G$ taken at the correction $x \boxminus x^-$. On $\mathbb{R}^n$ it changes nothing.
- **Update report:** `GaussianReport`, with the innovation, $S$, the NIS $y^\top S^{-1} y$ and
  $\log p(z_k \mid z_{1:k-1})$.
- **Covariance representation** is the type parameter `C`: dense today, with square-root and UD
  forms planned. See [Design decisions](../design.md).

```rust
use estimate::covariance::Dense;
use estimate::filter::{Predict, Update};
use estimate::gaussian::Kf;

let mut filter = Kf::new(initial_mean, Dense::new(initial_covariance)?)?;
filter.predict(&motion_model, &input)?;
let report = filter.update(&sensor_model, &measurement)?;
```

**Worked examples:** [tracking](../examples/tracking.md), [navigation](../examples/navigation.md),
[attitude on SO(3)](../examples/attitude.md), [battery](../examples/battery.md).
