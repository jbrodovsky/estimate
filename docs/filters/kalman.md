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

## Estimates from another filter

An update assumes that the measurement's error is independent of the filter's. An estimate that comes from
another filter usually isn't: the two may have exchanged data before, share a sensor, or use the same
process model for the same target. `filter.intersect(&other)?` fuses such an estimate by **covariance
intersection**, which is safe for any correlation:

$$
P^{-1} = \omega P_a^{-1} + (1 - \omega) P_b^{-1}, \qquad
x = x_a \boxplus (1 - \omega)\, P P_b^{-1} (x_b \boxminus x_a), \qquad \omega \in [0, 1]
$$

- **What it promises:** if neither estimate claims less than its error, the result doesn't either. Fusing an
  estimate with itself changes nothing.
- **What it costs:** for two estimates that are independent, the variances come out up to twice as large as
  an update would give. If you know that they are independent, use `update`.
- **The weight** $\omega$ makes $\det P$ smallest. If one estimate adds nothing to the other, the better one
  comes back as it was.
- **On a manifold** the other covariance is moved to this filter's tangent space, to first order. The promise
  then holds as far as an EKF's covariance does.
- **What it doesn't do:** it takes two estimates of the *same whole state*, at the same time. It does not
  reject a wrong one.

`intersect` is a method of `KalmanFilter`, of `UnscentedKalmanFilter` and of their belief,
`gaussian::Gaussian`. `Gaussian::new` makes one from a mean and a covariance that came over the network. The
[two trackers](../examples/tracking.md#two-trackers-that-share-estimates) show what happens without it.

## Looking back: the smoother

A filter's estimate at time $k$ knows only the measurements up to $k$. Once a recording is over, those after
$k$ can help too. `belief.smooth(&model, &input, &next)?` is one step of the **Rauch–Tung–Striebel smoother**:
it takes the filter's belief at $k$ and the smoothed one at $k + 1$, and returns the smoothed one at $k$.

$$
G = P_k F^\top (F P_k F^\top + Q)^{-1}, \qquad
x_k^s = x_k \boxplus G \left( x_{k+1}^s \boxminus f(x_k, u_k) \right), \qquad
P_k^s = (I - G F) P_k (I - G F)^\top + G (P_{k+1}^s + Q) G^\top
$$

It starts from the filter's last belief and goes back to the first:

```rust
--8<-- "estimate-examples/examples/navigation_smoothed.rs:smooth"
```

- **What to keep:** for each prediction, the belief before it and its input. The measurements aren't needed. The
  filter itself keeps nothing for this and doesn't know about it, so on a vehicle that only filters it costs
  nothing.
- **What it gives:** on a linear problem, exactly the least-squares fit to all the measurements at once. With an
  EKF, or on a manifold, a first-order approximation, linearized at the filter's estimates. Where the filter was
  far off, so is the linearization.
- **Which filters:** the KF, EKF and ESKF, but not the UKF. The step computes the filter's prediction again, and
  what `next` has beyond it counts as news from later measurements. The UKF predicts with sigma points, so with a
  nonlinear model the difference between the two methods would count as news too. Its belief has the same type,
  so the compiler doesn't stop you.
- **A few steps late** instead of at the end: keep the last $L$ beliefs, and run back over those after each
  update. The cost is $L$ steps of about one prediction and one update each.

[A drive with a gap in GNSS](../examples/navigation.md#looking-back-on-a-gap-in-gnss) shows what it gains.

## Where the error comes from: the error budget

The covariance says how large the error is. It doesn't say whether a better compass would help. To a linearized filter
each source of error adds a share of its own, whatever the others do. A `budget::ErrorBudget` carries one share $P_i$ per
source along, through the filter's own $F$, $H$ and $K$:

$$
P_i \leftarrow F P_i F^\top + Q_i, \qquad
P_i \leftarrow (I - K H)\, P_i\, (I - K H)^\top + K R_i K^\top
$$

$Q_i$ and $R_i$ are the source's part of the process noise and of the measurement noise. The program names the sources
and says what each one adds. Here the process noise of a vehicle is split into its two odometry readings and its slip:

```rust
--8<-- "estimate-examples/examples/navigation_budget.rs:noises"
```

- **The start** is a source too, or one for each block of [a state made of blocks](../concepts/blocks.md):
  `State::blocks().map(|block| (block.name, block.part_of(&covariance)))`.
- **Compare `budget.total()` with the filter's covariance.** They agree within rounding. If a noise was forgotten, the
  total is too small.
- **What it costs:** a covariance per source, in memory, and a covariance step per source at each step of the filter.
  With 15 states and 6 sources, a step of the filter and its budget takes about seven times as long as one of the filter
  alone. The filter itself doesn't know about it.
- **What it believes:** the filter's models. If their noises are wrong, so are the shares.
- **Which filters:** the KF, EKF and ESKF. A UKF has no $F$ and $H$, and the compiler refuses it.

[The same drive](../examples/navigation.md#where-the-error-comes-from) shows which sensor to improve.

## In estimate

!!! note "One type, three names"
    There is no separate EKF or ESKF type. `gaussian::KalmanFilter<X, C>` is the only Kalman
    filter, and `Kf<X>` and `Ekf<X>` are aliases of it with a dense covariance.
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
--8<-- "estimate/tests/filters_guide.rs:kalman"
```

**Worked examples:** [tracking](../examples/tracking.md), [navigation](../examples/navigation.md),
[attitude on SO(3)](../examples/attitude.md), [battery](../examples/battery.md).
