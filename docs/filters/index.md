# Filters

| Filter | Family | Belief | Model capabilities | Milestone |
|---|---|---|---|---|
| Kalman filter (KF / EKF / ESKF) | Gaussian | mean on $\mathcal{M}$, covariance in tangent space | `GaussianProcess` + `LinearizeProcess`, `GaussianMeasurement` + `LinearizeMeasurement` | [v0.1](https://github.com/jbrodovsky/estimate/issues/10) |
| Unscented KF (UKF) | Gaussian | sigma points through $\boxplus$/$\boxminus$ | `GaussianProcess`, `GaussianMeasurement` | [v0.2](https://github.com/jbrodovsky/estimate/issues/14) |
| Information filter (IF/EIF) | Gaussian | $Y = P^{-1}$, $y = P^{-1}x$ | + linearization for EIF | [v0.2](https://github.com/jbrodovsky/estimate/issues/15) |
| Particle filter (SIR) | Sampling | weighted particles | `SampleProcess`, `Likelihood` | [v0.2](https://github.com/jbrodovsky/estimate/issues/16) |
| Histogram / grid filter | Discrete | probability per cell | `TransitionDensity`, `Likelihood` | [v0.2](https://github.com/jbrodovsky/estimate/issues/17) |
| Rollback fusion | Wrapper | any | any | [v0.2](https://github.com/jbrodovsky/estimate/issues/18) |
| Delayed-horizon fusion | Wrapper | any | any | [v0.2](https://github.com/jbrodovsky/estimate/issues/19) |
| Ensemble KF (EnKF) | Gaussian / sampling | ensemble | `SampleProcess`, `GaussianMeasurement` | [v0.3](https://github.com/jbrodovsky/estimate/issues/20) |
| Rao-Blackwellized PF | Sampling + Gaussian | particles, each with a KF | conditionally linear substructure | [v0.3](https://github.com/jbrodovsky/estimate/issues/21) |

## KF, EKF and ESKF are one filter

!!! note "One type, three names"
    There is no separate EKF or ESKF type. `gaussian::KalmanFilter` is the only Kalman filter, and
    `Kf<X>` and `Ekf<X>` (and `EkfDyn`) are type aliases of it with a dense covariance. Which name
    you write documents your model, not a different algorithm.

- **KF:** a linear model on $\mathbb{R}^n$, such as `model::LinearProcess` and
  `model::LinearMeasurement`. The Jacobians are the model's own matrices and $\boxplus$,
  $\boxminus$ are $+$, $-$, so the equations are the textbook KF and the result is exact.
- **EKF:** a nonlinear model. The same code, with $F$ and $H$ from `transition_jacobian` and
  `observation_jacobian` at the current estimate (finite differences unless you override them).
  The result is a first-order approximation.
- **ESKF:** a state on a manifold, such as `So3<f64, Right>`. The covariance lives in the tangent
  space, so the tangent vector is the error state and $x^- \boxplus K y$ is the error injection.

$$
\begin{aligned}
\text{predict:}\quad & x^- = f(x, u), \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & y = z \boxminus h(x^-), \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& x = x^- \boxplus K y, \qquad P = (I - K H) P^- (I - K H)^\top + K R K^\top
\end{aligned}
$$

After a large correction on a manifold, $P$ is still expressed at $x^-$. The opt-in covariance reset
(`with_covariance_reset(true)`) moves it to $x$ with $P \leftarrow G P G^\top$, with $G$ taken at
the correction $x \boxminus x^-$; on $\mathbb{R}^n$ it changes nothing. The UKF has the same switch.

Covariance for the Gaussian filters is a type parameter: a dense representation first, with
square-root and UD forms later. See [Design decisions](../design.md).

Each filter has at least one worked [example](../examples/index.md).
