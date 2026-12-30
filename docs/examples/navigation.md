# 2-D 3-DOF ground vehicle navigation

A wheeled vehicle drives in the plane. Its pose is propagated from wheel odometry and corrected by
whatever is available: GNSS, a compass, known landmarks, or a range finder in a known map. This one
system demonstrates more filters than any other example. It is also the walkthrough for
**implementing `Manifold` yourself** for a product state, until `#[derive(Manifold)]` exists.

The page assumes you have met Bayes' rule and the Kalman filter. Every filter here runs the same
two steps: predict the state forward with a process model, then update it with a measurement.
They differ in how they hold the belief. The EKF and the UKF keep a mean and a covariance. The
particle filter keeps a set of weighted samples. The histogram filter keeps one probability per
cell of a grid. Each filter gets a short recap where it first appears. The models are given as
equations first, and each code section then shows how every equation is written as a model:
the struct, its base trait and its capability traits. [Models](../concepts/models.md) explains
those two layers. The base trait says what a model is, and each capability trait says one thing
it can compute for a filter.

Issues: [#24](https://github.com/jbrodovsky/estimate/issues/24) (EKF),
[#28](https://github.com/jbrodovsky/estimate/issues/28) (UKF, particle filter),
[#29](https://github.com/jbrodovsky/estimate/issues/29) (histogram),
[#30](https://github.com/jbrodovsky/estimate/issues/30) (delayed GNSS),
[#39](https://github.com/jbrodovsky/estimate/issues/39) (RBPF),
[#149](https://github.com/jbrodovsky/estimate/issues/149) (shared covariance),
[#151](https://github.com/jbrodovsky/estimate/issues/151) (smoother)

## State

$$
x = (p, \theta) \in \mathcal{M} = \mathbb{R}^2 \times SO(2), \qquad \text{tangent space } \mathbb{R}^3.
$$

A heading is an angle, not a number on a line: $179°$ and $-179°$ are $2°$ apart. So the state
is not a vector, and a filter cannot add a correction to it or subtract two of them directly. It
uses two operations in their place. $x \boxplus \delta$ moves a state by a small vector $\delta$,
and $x_1 \boxminus x_2$ is the small vector that takes $x_2$ to $x_1$. The vectors live in the
tangent space, here an ordinary $\mathbb{R}^3$, and so do the covariance, the Jacobians and the
Kalman gain. A state type supplies the two operations and the filters do the rest; see
[Manifolds](../concepts/manifolds.md).

$\boxplus$ and $\boxminus$ act componentwise:

$$
(p, \theta) \boxplus \begin{bmatrix} \delta_p \\ \delta_\theta \end{bmatrix} = \left(p + \delta_p,\ \theta \boxplus \delta_\theta\right),
\qquad
(p_1, \theta_1) \boxminus (p_2, \theta_2) = \begin{bmatrix} p_1 - p_2 \\ \theta_1 \boxminus \theta_2 \end{bmatrix},
\qquad \theta_1 \boxminus \theta_2 \in (-\pi, \pi].
$$

This is the product manifold, not SE(2): the position perturbation is expressed in the world frame
and is not coupled to the heading. It is the simplest correct choice and the one a user would
write first. SE(2) is planned separately.

## Process model

Odometry supplies the input $u_k = (\tilde v_k, \tilde\omega_k)$, forward speed and yaw rate,
measured with noise $\tilde u_k = u_k + n_k$, where $n_k \sim \mathcal{N}(0, \Sigma_u)$ and
$\Sigma_u = \operatorname{diag}(\sigma_v^2, \sigma_\omega^2)$. The unicycle model over a step
$\Delta t$:

$$
f(x, \tilde u) = \left( p + \tilde v\, \Delta t \begin{bmatrix} \cos\theta \\ \sin\theta \end{bmatrix},\ \ \theta \boxplus \tilde\omega\, \Delta t \right).
$$

Input noise maps into the tangent space through $G = \partial f / \partial u$:

$$
G = \begin{bmatrix} \Delta t \cos\theta & 0 \\ \Delta t \sin\theta & 0 \\ 0 & \Delta t \end{bmatrix},
\qquad
Q = G\, \Sigma_u\, G^\top + Q_0,
$$

where a small additive $Q_0$ covers wheel slip and other unmodeled motion. The tangent-space
Jacobian, $F = \partial [f(x \boxplus \delta, u) \boxminus f(x, u)] / \partial \delta$ at
$\delta = 0$, is

$$
F = \begin{bmatrix} 1 & 0 & -\tilde v\, \Delta t \sin\theta \\ 0 & 1 & \tilde v\, \Delta t \cos\theta \\ 0 & 0 & 1 \end{bmatrix}.
$$

For sampling filters, the same model draws $n_k$ and pushes the noisy input through $f$
(`SampleProcess`).

## What is observed

### GNSS position

$$
z = p + v, \qquad v \sim \mathcal{N}(0, \sigma_g^2 I_2), \qquad H = \begin{bmatrix} I_2 & 0 \end{bmatrix}.
$$

### Compass heading

$$
z = \theta \boxplus v \in SO(2), \qquad v \sim \mathcal{N}(0, \sigma_c^2), \qquad z \boxminus h(x) = z \boxminus \theta.
$$

The innovation is computed with $\boxminus$, so a heading of $179°$ against a measurement of
$-179°$ gives an innovation of $2°$, not $-358°$. The v0.1 example drives a trajectory that
crosses $\pm\pi$ several times and compares with a naive EKF that treats $\theta$ as a real number.

### Landmark range and bearing

Known landmarks $m_j \in \mathbb{R}^2$ with known correspondences. With $\Delta_j = m_j - p$:

$$
z_j = h_j(x) \boxplus v_j, \qquad
v_j \sim \mathcal{N}\!\left(0, \operatorname{diag}(\sigma_r^2, \sigma_b^2)\right),
$$

$$
h_j(x) = \begin{bmatrix} \lVert \Delta_j \rVert \\ \operatorname{atan2}(\Delta_{j,y}, \Delta_{j,x}) \boxminus \theta \end{bmatrix}
\in \mathbb{R} \times SO(2).
$$

### Range finder in a known map

$B$ beams at fixed angles $\alpha_i$ relative to the heading. The expected range
$\hat r_i(x) = \operatorname{raycast}(\text{map}, p, \theta + \alpha_i)$ comes from the occupancy
map. Each beam's likelihood is a mixture of a hit model and uniform clutter, and the beams are
treated as independent:

$$
p(z \mid x) = \prod_{i=1}^{B} \left[ w_{\mathrm{hit}}\, \mathcal{N}\!\left(z_i;\ \hat r_i(x), \sigma_{\mathrm{hit}}^2\right) + \frac{1 - w_{\mathrm{hit}}}{r_{\max}} \right],
\qquad 0 \le z_i \le r_{\max}.
$$

This is a `Likelihood` only. There is no Gaussian form to linearize, which is why it is used with
the particle and histogram filters.

## Variant: global localization (particle filter)

The start is unknown: particles are drawn uniformly over the free space with uniform heading. The
posterior is multimodal in a map with repeated structure, and it collapses as distinguishing
measurements arrive. Partway through, the vehicle is **kidnapped**: moved without the filter
being told. Recovery uses augmented MCL. Short- and long-term averages of the measurement
likelihood, $w_{\mathrm{fast}}$ and $w_{\mathrm{slow}}$, are tracked, and each resampled particle
is replaced by a uniformly drawn pose with probability
$\max\!\left(0,\ 1 - w_{\mathrm{fast}} / w_{\mathrm{slow}}\right)$. The likelihood comes from the
`UpdateReport`'s $\log p(z_k \mid z_{1:k-1})$.

## Variant: grid localization (histogram filter)

The state is discretized into cells, $(x, y)$ at resolution $\Delta_{xy}$ and $\theta$ into
$N_\theta$ bins, with one probability per cell:

$$
\text{predict:}\quad P^-(j) = \sum_i T(j \mid i, u_k)\, P(i), \qquad
\text{update:}\quad P(j) \propto p(z_k \mid j)\, P^-(j).
$$

The transition $T$ is the motion model above, evaluated on the grid as a local stencil
(`TransitionDensity`). The likelihood is the range-finder model evaluated at each cell's center.

The minimal version is the classic 1-D corridor: $N$ cells, doors at known cells, a motion of $u$
cells with probabilities of undershoot or overshoot by one cell, and a door detector with
$p(\text{door} \mid \text{at a door}) > p(\text{door} \mid \text{not at a door})$.

## Variant: delayed GNSS

GNSS fixes are stamped at the time of validity $t_s$ but arrive at $t_a = t_s + \tau$, with
$\tau \sim \mathcal{U}(150, 300)$ ms. At a 10 Hz fix rate the delay spread exceeds the fix period,
so fixes sometimes arrive out of order. Odometry runs at 100 Hz. Three strategies are compared on
the same data:

1. **Apply on arrival:** use $z(t_s)$ as if it were $z(t_a)$. Biased by roughly $v\tau$ along the
   track.
2. **Rollback:** restore the stored belief at $t_s$, apply the update, and re-predict through the
   stored inputs on $(t_s, t_a]$. Exact.
3. **Delayed horizon:** run the filter at $t - \tau_{\max}$, so every fix arrives on time relative
   to it, and propagate an output predictor from the delayed estimate to the present with the
   buffered inputs, plus a complementary correction. Approximate, with fixed memory.

The code and results are in [Delayed GNSS](#delayed-gnss-rollback-and-the-delayed-horizon) below.

## Variant: map matching with odometry biases (RBPF)

The state is split into a nonlinear part, the pose, and a part that is linear and Gaussian given
the pose: the wheel-speed scale factor $s$ and the gyro bias $b$.

$$
x^n = (p, \theta) \in \mathbb{R}^2 \times SO(2), \qquad x^l = (s, b) \in \mathbb{R}^2.
$$

The dynamics are linear in $x^l$ given $x^n$:

$$
x^n_{k+1} = f^n(x^n_k, \tilde u_k) \boxplus \left( A^n(x^n_k, \tilde u_k)\, x^l_k + w^n_k \right), \qquad
x^l_{k+1} = x^l_k + w^l_k,
$$

$$
f^n(x^n, \tilde u) = (p,\ \theta \boxplus \tilde\omega\Delta t), \qquad
A^n(x^n, \tilde u) = \begin{bmatrix} \tilde v\Delta t\cos\theta & 0 \\ \tilde v\Delta t\sin\theta & 0 \\ 0 & -\Delta t \end{bmatrix}.
$$

Expanding the $\boxplus$: $p_{k+1} = p_k + s_k \tilde v \Delta t\,(\cos\theta_k, \sin\theta_k)$ and
$\theta_{k+1} = \theta_k \boxplus (\tilde\omega - b_k)\Delta t$, plus noise.

The measurement is map matching against a known map (the range finder above, or a terrain or
magnetic-anomaly map) and depends on the pose only: $z_k \sim p(z_k \mid x^n_k)$.

Each particle samples a pose trajectory, and each particle's KF tracks $x^l$. Because $x^l$ never
appears in the measurement, it is learned **only through the sampled pose**. The particle's own
step,

$$
\xi_k = x^n_{k+1} \boxminus f^n(x^n_k, \tilde u_k) = A^n x^l_k + w^n_k,
$$

acts as a linear measurement of $x^l_k$ in that particle's KF. This is the mixed
linear/nonlinear model of the marginalized particle filter (Schön, Gustafsson and Nordlund, 2005).

The RBPF ([#21](https://github.com/jbrodovsky/estimate/issues/21)) supports this case through
`ConditionallyLinearProcess`. The example and its findings are in
[Map matching with odometry biases](#map-matching-with-odometry-biases-rbpf) below.

## Scenario

The vehicle drives at a steady 5 m/s and weaves about due west. Its heading follows
$\theta(t) = \pi + A \sin(2\pi t / T + \phi)$ with $A = 1.5$ rad and $T = 20$ s, so it crosses
$\pm\pi$ every 10 s, first at 2 s: six times in each 60 s run. The truth starts from a draw of the
filters' prior, follows the commanded speed and turn rate exactly, and picks up slip from $Q_0$.
The odometry readings are the commanded input plus noise. The filters' model is therefore exact,
up to linearization.

| Quantity | Symbol | Value |
|---|---|---|
| Odometry rate | $1/\Delta t$ | 100 Hz |
| Speed noise | $\sigma_v$ | 0.05 m/s |
| Yaw-rate noise | $\sigma_\omega$ | 0.01 rad/s |
| Slip, per odometry step | $Q_0$ | 1 cm and 0.3 mrad: random walks of 10 cm/√s and 3 mrad/√s, about 2% of the distance driven |
| GNSS noise / rate | $\sigma_g$ | 2 m at 10 Hz |
| Compass noise / rate | $\sigma_c$ | 3° at 10 Hz |
| Speed | $v$ | 5 m/s |
| Heading weave | $A, T$ | 1.5 rad, 20 s |
| Prior standard deviation | | 2 m in position, 5° in heading |
| Monte Carlo | $M$ | 100 runs of 60 s (600 epochs of 10 odometry steps) |

The first draft of this page left $Q_0$ open. A smaller slip, 1 mm per step, made the filter average GNSS
over nearly a minute, so the errors of one run were correlated over the whole run. 1 cm per step
is a more honest figure for wheel odometry and shortens that to a few seconds.

The landmark, particle-filter and grid examples list their own values below. The grid's nominal
0.25 m and 36 heading bins became 0.5 m and 36 bins, for the reason given there.

## Metrics

- Position RMSE and heading error $\lvert \hat\theta \boxminus \theta \rvert$
- NEES on the 3-D tangent space
- Global localization: time to converge, and time to recover after the kidnapping
- Grid localization: runtime per step, memory, position RMSE and heading error, against the
  particle filter on the same drives and scans
- Delayed fusion: error, runtime per step and memory for each strategy
- RBPF: bias convergence, and estimator variance against a bootstrap PF over the full
  5-dimensional state at equal particle count

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| GNSS + compass | EKF | `GaussianProcess`, `GaussianMeasurement`, linearization | v0.1 |
| Landmarks | UKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |
| Global localization | Particle filter | `SampleProcess`, `Likelihood` | v0.2 |
| Grid localization | Histogram | `TransitionDensity`, `Likelihood` | v0.2 |
| Delayed GNSS | Rollback, delayed horizon over the EKF | as the EKF | v0.2 |
| Gap in GNSS, looked back on | EKF and smoother | as the EKF | next |
| Map matching + biases | RBPF | mixed conditionally linear model | v0.3 |
| Anomaly map | RBPF with one covariance | `SharedLinearProcess`, `SharedLinearMeasurement` | next |

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $(p, \theta) \in \mathbb{R}^2 \times SO(2)$ | `estimate_examples::navigation::Pose` (a `Vector2<f64>` and a `manifold::so2::So2<f64>`) with a hand-written `Manifold` impl: `Dim = U3`, $\boxplus$ and $\boxminus$ componentwise as above. `#[derive(Manifold)]` is not in v0.1, so this is also the walkthrough for writing a `Manifold`; it is tested with `manifold::axioms::check` |
| Odometry $f(x, \tilde u)$, $Q$, $F$ | `estimate_examples::navigation::Unicycle`, implementing `ProcessModel` (`Input = Odometry`, the measured speed and turn rate), `GaussianProcess` (`transition`, `process_noise`) and `LinearizeProcess` (analytic `transition_jacobian`) |
| GNSS | `estimate_examples::navigation::Gnss`, a `GaussianMeasurement` with `Z = Vector2<f64>` |
| Compass | `estimate_examples::navigation::Compass`, a `GaussianMeasurement` with `Z = So2<f64>`, so the innovation wraps |
| Landmark range and bearing | `estimate_examples::navigation::Landmark`, a `GaussianMeasurement` with `Z = RangeBearing`, an $\mathbb{R} \times SO(2)$ manifold, and the default (central-difference) `LinearizeMeasurement` |
| Map and range finder | `estimate_examples::navigation::Map` (walls and rectangular obstacles, with a ray caster) and `RangeFinder<B>`, a `Likelihood` only, with `expected_ranges` and a matching `scan` |
| Grid | `estimate_examples::navigation::Grid` (cells over the room and a ring of heading bins), `GridMotion` (the `Unicycle` as a `TransitionDensity<usize>` with a `Neighbourhood` stencil that wraps in heading) and `GridRangeFinder<B>` (the beam model as a `Likelihood<usize>`, from ranges cast once) |
| Filter | `gaussian::Ekf<Pose>` (the same type as `Kf`); `gaussian::Ukf<Pose>` for landmarks; `particle::ParticleFilter<Pose, Vec<Particle<Pose, f64>>, StdRng>` for global localization; `discrete::HistogramFilter` over a `Vec<f64>` for grid localization, and over a `HistogramArray` for the 1-D corridor; `rao_blackwell::RaoBlackwellizedParticleFilter` with a `Kf<Vector2<f64>>` per particle for the biases; `fusion::Rollback` and `fusion::DelayedHorizon` around the `Ekf<Pose>` for delayed GNSS, through a `fusion::Models` impl |
| Truth, NEES/NIS, CSV | the [example harness](harness.md); NEES uses $\boxminus$, so heading error wraps correctly |

## Code

!!! note "Dimensions"
    The pose is a product manifold with a three-dimensional tangent space, so every state and
    covariance here is stack-allocated. Sensors that report at different times or rates (GNSS,
    compass, landmarks) are fused by calling `update` once per reading, each with its own
    measurement model and size. Particle and grid storage is a separate choice from the state
    dimension: an array on a microcontroller, a `Vec` here. See
    [Dimensions are part of the type](../concepts/models.md#dimensions-are-part-of-the-type).

The example is `estimate-examples/examples/navigation.rs`; the state and the models are in the
`estimate_examples::navigation` module, so the later navigation examples
([#28](https://github.com/jbrodovsky/estimate/issues/28),
[#29](https://github.com/jbrodovsky/estimate/issues/29),
[#30](https://github.com/jbrodovsky/estimate/issues/30),
[#39](https://github.com/jbrodovsky/estimate/issues/39)) import them unchanged.

```sh
cargo run --release -p estimate-examples --example navigation -- --figure
```

Each model is a struct holding its parameters, a base trait that names its types, and one
capability trait per thing a filter may ask of it. [Models](../concepts/models.md) explains why
they are layered that way; this section is the code for each. The EKF asks a model for the six
quantities in its equations:

| Math | Trait | Method | Called from |
|---|---|---|---|
| $f(x, \tilde u)$ | `GaussianProcess` | `transition` | `predict` |
| $Q$ | `GaussianProcess` | `process_noise` | `predict` |
| $F$ | `LinearizeProcess` | `transition_jacobian` | `predict` |
| $h(x)$ | `GaussianMeasurement` | `observe` | `update` |
| $R$ | `GaussianMeasurement` | `measurement_noise` | `update` |
| $H$ | `LinearizeMeasurement` | `observation_jacobian` | `update` |

### Your own state

A state that is not a vector needs a `Manifold` impl: its tangent dimension, $\boxplus$ and
$\boxminus$. `Manifold` is not a model trait. It describes the state, and every model and filter
is then written for that state type. For a product of manifolds, each operation splits the
tangent vector into its parts and hands each part to that component's own impl. `Vector2` and
`So2` already implement `Manifold`, so `Pose` only delegates; the wrap-around lives in `So2`'s
$\boxminus$ and is not written again here:

```rust
--8<-- "estimate-examples/src/navigation.rs:pose"
```

`reset_jacobian` is optional. It tells the filter how the tangent space rotates when a correction
moves the mean. Both parts here are commutative, so it is the identity, and returning it saves the
filter a numerical derivative; the default would compute the same matrix by finite differences.

Test the impl with `manifold::axioms::check`, which checks that $\boxminus$ undoes $\boxplus$ and
the other identities a filter relies on. The module's test samples half of its headings within
$10^{-3}$ rad of $\pm\pi$, where a hand-written $\boxminus$ is most likely to be wrong. Inside `proptest!`:

```rust
--8<-- "estimate-examples/src/navigation.rs:axioms"
```

### The process model

A process model's input is whatever it is handed at each step. Here that is one odometry reading,
a plain struct:

```rust
--8<-- "estimate-examples/src/navigation.rs:odometry"
```

The model itself is a struct of its parameters and three trait impls. `ProcessModel<Pose>` is the
base trait: it has no methods, and names the state (`Pose`) and the input (`Odometry`).
`GaussianProcess` is the model proper. `transition` is $f(x, \tilde u)$ and `process_noise` is
$Q = G \Sigma_u G^\top + Q_0$, both from [the process model above](#process-model).
`LinearizeProcess` gives the EKF its Jacobian: `transition_jacobian` is the analytic $F$. It is
checked against the central-difference default to $10^{-7}$ in the module's tests:

```rust
--8<-- "estimate-examples/src/navigation.rs:unicycle_struct"

--8<-- "estimate-examples/src/navigation.rs:unicycle"
```

`transition` returns the noise-free prediction. The model never adds the noise; it describes it
with $Q$, and the filter adds $Q$ to its covariance in `predict`. $Q$ and $F$ are matrices in the
tangent space, ordered $(\delta_p, \delta_\theta)$ as `Pose`'s `boxplus` takes them, which is why
`transition_jacobian` returns a plain `Matrix3` although the state is not a vector. The step
$\Delta t$ is a field of the struct because the odometry rate is fixed; a model with a varying
step would take it in its input, as the [tracking example](tracking.md#the-process-model) does.

### The sensors

A measurement model has the same shape. `MeasurementModel<Pose>` is the base trait and names the
measurement type `Z`. `GaussianMeasurement` is the model: `observe` is $h(x)$ and
`measurement_noise` is $R$. `LinearizeMeasurement` gives the EKF `observation_jacobian`, $H$.

GNSS is [$z = p + v$](#gnss-position). Its measurement is a point in the plane, a `Vector2`, and
its $H$ picks the position out of the tangent vector:

```rust
--8<-- "estimate-examples/src/navigation.rs:gnss"
```

The compass is [$z = \theta \boxplus v$](#compass-heading). The model is three one-line methods.
What makes it right is the base trait: `type Z = So2<f64>` declares the reading to be an angle.
The filter computes every innovation as $z \boxminus h(x)$ with the measurement type's own
$\boxminus$, so an `So2` reading wraps and nothing in the model or the filter mentions $\pi$:

```rust
--8<-- "estimate-examples/src/navigation.rs:compass"
```

### Building the models

A model is only its parameters. The example builds the three once, from the
[scenario](#scenario)'s constants, with a second copy of the unicycle for the simulated truth:

```rust
--8<-- "estimate-examples/examples/navigation.rs:models"
```

### The naive baseline

The baseline is the same filter type on $\mathbb{R}^3$. The model traits take the state as a type
parameter, `ProcessModel<X>`, so the same models can be declared a second time for the state
`Vector3<f64>`. A wrapper type does it by converting the state and forwarding, and wraps the
heading after each prediction, as a navigation engineer would. The one thing it does differently
is the compass: its base trait declares `type Z = Vector1<f64>`, a plain number, so the
innovation is $z - \theta$:

```rust
--8<-- "estimate-examples/examples/navigation.rs:naive"
```

### The filters

Recall the extended Kalman filter's two steps, written for a state on a manifold:

$$
\begin{aligned}
\text{predict:}\quad & x^- = f(x, \tilde u), \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & y = z \boxminus h(x^-), \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& x = x^- \boxplus K y, \qquad P = (I - K H) P^- (I - K H)^\top + K R K^\top
\end{aligned}
$$

They are the Kalman filter's equations with $\boxminus$ where the innovation is taken and
$\boxplus$ where the correction is applied. `predict` takes a process model and its input and
calls `transition`, `process_noise` and `transition_jacobian`. `update` takes a measurement model
and a reading and calls `observe`, `measurement_noise` and `observation_jacobian`. Nothing in the
filter is specific to navigation.

Both filters start from the same prior and differ only in their state type. Each 10 Hz epoch runs
ten odometry predictions, a GNSS update and a compass update, timed for the runtime column. Two
sensors read at the same instant are two updates, one after the other:

```rust
--8<-- "estimate-examples/examples/navigation.rs:filters"
```

Each `update` returns a report with the innovation $y$, the NIS $y^\top S^{-1} y$ and the
log-likelihood of the reading, which the example passes to the [harness](harness.md) for the
consistency checks.

## Results

With the defaults (seed 7, 100 runs, 600 epochs) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF R²×SO(2)     0.4162   2.910 [2.539, 3.499]  96.0%       -                                  1.32
  GNSS                -  -                                   2.013 [1.627, 2.411]  95.3%       -
  compass             -  -                                   1.007 [0.742, 1.296]  95.2%       -
  position RMSE 0.416 m, heading RMSE 0.458°, largest heading error 7.06°, compass innovations over 90°: 0
naive EKF R³    40.8154  96257.518 [2.539, 3.499]   2.3%    -                                  1.66
  GNSS                -  -                                  419.520 [1.627, 2.411]   2.5%      -
  compass             -  -                                  2460.849 [0.742, 1.296]   2.3%     -
  position RMSE 40.775 m, heading RMSE 103.793°, largest heading error 180.00°, compass innovations over 90°: 35301
```

The RMSE column is over the whole tangent vector, metres and radians together, so read the
position and heading lines below it. A step is one epoch: ten predictions and two updates, about
1.3 µs.

### The manifold EKF is consistent

Its NEES averages 2.91 against an expected 3 ($n = 3$), and its GNSS and compass NIS average 2.01
and 1.01 against 2 and 1, each inside its 95% bounds on 95% of epochs. Its compass innovation never
exceeded 16°, although 534 compass readings landed on the other side of $\pm\pi$ from the
estimate.

![Run-averaged NEES of the manifold EKF against the 95% bounds](figures/navigation_nees.svg)

The run-averaged NEES wanders in and out of its bounds together for seconds at a time. The
estimation error is correlated over the filter's time constant, so neighbouring epochs are not
independent samples. The innovations of a linear filter with the right model are white, and here, where the
model is right and its nonlinearity mild, they are close to it, so the NIS does not do this. The bounds are
[approximate](../concepts/filters.md#when-they-are-a-diagnostic) for an EKF. The example therefore
checks that the NEES's mean over every run and epoch lies inside the bounds for a single epoch,
and that each NIS is inside its bounds on at least 80% of epochs.

### The naive EKF runs away at the wrap

Every one of the 100 naive runs met a compass innovation over 90°, half of them at the first
crossing, around 2 s, and all of them ended more than 30° off in heading. Run 0 got through the first
crossing by luck and failed at the second:

![Heading error of both filters in run 0, with the crossings of ±180° marked](figures/navigation_heading.svg)

At 11.7 s the true heading is $-174.9°$, and a compass reading 7.6° off (a 2.5$\sigma$ draw)
lands at $+177.6°$. The manifold EKF's innovation is $-7.8°$, and its estimate barely moves. The
naive EKF's is $+352.2°$, so its update turns the estimate 6.5° the wrong way, to $-168.1°$. The
true heading crosses 0.2 s later, and from then on every reading is on the positive side while the
naive estimate is on the negative side. Each innovation is about $+350°$, each update pushes the
estimate further from the cut, and it never crosses back:

![Headings around the naive EKF's first compass spike in run 0](figures/navigation_wrap.svg)

The kick is the Kalman gain times a $2\pi$ error. Here the gain is about 0.02, so one bad
innovation turns the heading by 6–7°. Odometry turns the estimate toward the cut by only 2–3° per
epoch near the crossing, so the kicks win. Once the heading is wrong, the odometry drives the
position the wrong way and the GNSS innovations grow too, which is why the position RMSE reaches
41 m. Nothing about this is specific to the EKF: any filter that subtracts angles as numbers fails
the same way, and $\boxminus$ on `So2` is the fix.

## Landmarks with the UKF

`estimate-examples/examples/navigation_ukf.rs` drives the same weave through a field of known
landmarks: a grid with 20 m spacing, of which the vehicle measures every landmark within 25 m
(4 to 6 per epoch) at 10 Hz, nearest first, with known correspondences. Odometry, slip and the
prior are as in the v0.1 scenario. Range noise is 0.3 m and bearing noise is 2°.

```sh
cargo run --release -p estimate-examples --example navigation_ukf -- --figure
```

### The unscented Kalman filter

The UKF holds the same belief as the EKF, a mean and a covariance, and does without the
Jacobians. For a tangent space of dimension $n$ it places $2n + 1$ sigma points: the mean, and
the mean moved both ways along each column $L_i$ of a square root of the covariance,
$P = L L^\top$:

$$
\mathcal{X}_0 = \hat x, \qquad
\mathcal{X}_{\pm i} = \hat x \boxplus \left( \pm \sqrt{n + \lambda}\, L_i \right), \quad i = 1, \dots, n.
$$

It passes every point through the function itself, $f$ in `predict` and $h$ in `update`, and
takes the weighted mean and covariance of the results, adding $Q$ or $R$. Where the EKF follows
the tangent line at one point, the UKF samples the function across the belief's spread, so it
sees curvature the EKF misses. Here $n = 3$, so there are seven sigma points.

For a model that means the UKF calls `transition`, `process_noise`, `observe` and
`measurement_noise`, the two `Gaussian` capabilities, and never a Jacobian.

### The landmark model

The landmark model lives in the shared module, beside the pose. Its measurement is a range and a
bearing, $\mathbb{R} \times SO(2)$. A measurement type needs $\boxplus$ and $\boxminus$ as a state
does: the innovation is $z \boxminus h(x)$, and the UKF averages the sigma points' predicted
measurements with them. So `RangeBearing` gets its own small `Manifold` impl, and the bearing
innovation wraps for the same reason the compass's does:

```rust
--8<-- "estimate-examples/src/navigation.rs:range_bearing"
```

The model is [the landmark equations above](#landmark-range-and-bearing). `MeasurementModel`
names `RangeBearing` as the measurement. `GaussianMeasurement` is `observe`, $h_j(x)$, and
`measurement_noise`, $R = \operatorname{diag}(\sigma_r^2, \sigma_b^2)$. One `Landmark` value is
one landmark: it holds that landmark's position $m_j$:

```rust
--8<-- "estimate-examples/src/navigation.rs:landmark"
```

The empty `LinearizeMeasurement` impl gives the EKF its central-difference Jacobian; the UKF
needs none. The process model is the v0.1 [`Unicycle`](#the-process-model), unchanged. The
example builds it and the landmark field, a list of `Landmark` models, once:

```rust
--8<-- "estimate-examples/examples/navigation_ukf.rs:models"
```

### The filters

The UKF and the EKF start from the same prior and differ only in type. One function runs an epoch
for either: ten odometry predictions, then one update per visible landmark, each update handed
the model of the landmark it saw. Its `where` clause is the whole of what it asks of a filter.
The UKF moves its sigma points with $\boxplus$ and averages them with $\boxminus$ on `Pose`, so
nothing in the loop knows that the heading wraps:

```rust
--8<-- "estimate-examples/examples/navigation_ukf.rs:filters"
```

Each epoch calls it once per filter, timed for the runtime column:

```rust
--8<-- "estimate-examples/examples/navigation_ukf.rs:updates"
```

### Results

With the defaults (seed 7, 100 runs, 600 epochs) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
UKF R²×SO(2)     0.0953   2.975 [2.539, 3.499]  94.7%       -                                  23.04
  landmark            -  -                                   2.001 [1.627, 2.411]  95.3%       -
  position RMSE 0.095 m, heading RMSE 0.231°, largest heading error 2.24°
EKF R²×SO(2)     0.1714  26.871 [2.539, 3.499]  90.2%       -                                  6.29
  landmark            -  -                                   2.698 [1.627, 2.411]  92.8%       -
  position RMSE 0.171 m, heading RMSE 0.263°, largest heading error 4.54°
landmarks measured per epoch: 4 to 6
```

The landmark NIS is that of the nearest landmark each epoch, one sample per epoch, so its reference
is $\chi^2_2$. The UKF is consistent: its NEES averages 2.98 against 3 and its NIS 2.00 against 2,
each inside its bounds on about 95% of epochs. Its position error is 10 cm, a quarter of the
GNSS-aided EKF's in v0.1, because a landmark 10 m away at 2° pins the position to about 35 cm per
reading, and there are several per epoch.

The EKF tracks almost as well once it has settled, but its mean NEES is 27. Nearly all of that is
the first second:

![Run-averaged NEES of the UKF and EKF, on a log scale, against the 95% bounds](figures/navigation_ukf_nees.svg)

The prior is 2 m off in position, so the first landmark bearings are linearized about a point
metres from the truth. A range-and-bearing model is strongly curved at 10–25 m: a 2 m error moves
a bearing by several degrees, and the Jacobian taken at the wrong point understates how much the
update can move the heading. The EKF takes a confident step to the wrong place and its NEES starts
near $10^4$. It recovers within about 3 s, as the estimate moves close enough for the
linearization to hold. The spike at 22 s is the same effect, smaller: a landmark passes within a
few metres, where the bearing changes fastest. The UKF's sigma points span the prior's spread, so
its first updates already see the curvature. This is why the example checks only the UKF.

![Heading error of both filters in run 0, with the UKF's 2σ band](figures/navigation_ukf_heading.svg)

![Run 0's track through the landmark field](figures/navigation_ukf_track.svg)

The UKF costs about four times the EKF per epoch here, 23 µs against 6 µs. Most of the difference
is the ten predictions per epoch: the EKF's uses the unicycle's analytic $F$, while the UKF's
factors the covariance and moves seven sigma points through the unicycle each time.

## Global localization with the particle filter

`estimate-examples/examples/navigation_pf.rs` puts a robot in a 20 × 12 m room it has a map of,
with no idea where it is. The room has five pillars arranged symmetrically under a half turn about
its centre, so for much of the time a pose and its half-turned twin see the same ranges. The one
asymmetry is a block on the south wall, between $x = 11$ and 14 m. The robot drives a loop of
radius 3 m around the central pillar at 2 m/s, with odometry and a 16-beam scan every 0.4 s.
Halfway through, at 60 s, it is carried 150° round the loop without the filter being told.

```sh
cargo run --release -p estimate-examples --example navigation_pf -- --figure
```

| Quantity | Symbol | Value |
|---|---|---|
| Step | $\Delta t$ | 0.4 s, one odometry reading and one scan |
| Speed, yaw-rate noise | $\sigma_v, \sigma_\omega$ | 0.05 m/s, 0.02 rad/s |
| Slip | $Q_0$ | random walks of 0.11 m/√s and 0.022 rad/√s |
| Range finder | $B, r_{\max}, \sigma_{\mathrm{hit}}, w_{\mathrm{hit}}$ | 16 beams, 4 m, 0.3 m, 0.9 |
| Particles | $N$ | 20 000 for the first scan, then 500 |
| Averaging rates | $\alpha_{\mathrm{slow}}, \alpha_{\mathrm{fast}}$ | 0.02, 0.5 |
| Monte Carlo | $M$ | 50 runs of 120 s (300 epochs) |

### The particle filter

A particle filter holds the belief as $N$ samples of the state, the particles $x^i$, each with a
weight $w^i$. It can therefore hold a belief that no mean and covariance describes, such as two
separate places the robot might be. Its two steps are

$$
\text{predict:}\quad x^i_k \sim p(x_k \mid x^i_{k-1}, \tilde u_k), \qquad
\text{update:}\quad w^i_k \propto w^i_{k-1}\; p(z_k \mid x^i_k).
$$

Predict draws each particle's next state from the process model, noise included. Update multiplies
each weight by the likelihood of the reading at that particle. Over time most of the weight
collects on a few particles. When the effective sample size
$N_{\text{eff}} = 1 / \sum_i (w^i)^2$ falls below $N/2$, the filter resamples: it draws $N$ new
particles from the old ones in proportion to their weights and makes the weights equal again.

So the particle filter asks a process model for one random draw, `SampleProcess::sample`, and a
measurement model for one number, `Likelihood::log_likelihood`. It needs no Jacobian, no $Q$ and
no $R$, and the measurement noise need not be Gaussian.

### The map and the range finder

The map, the ray caster and the beam model are in the shared module. The model's struct holds the
map and the [beam model](#range-finder-in-a-known-map)'s parameters:

```rust
--8<-- "estimate-examples/src/navigation.rs:range_finder"
```

`RangeFinder` implements the base trait and `Likelihood`, and nothing else. `log_likelihood` is
$\log p(z \mid x)$, the sum over the beams of the log of each beam's mixture. The clutter term
leaves no covariance $R$ that would describe the reading, so there is no `GaussianMeasurement`
impl, and handing this model to an EKF or a UKF is a compile error:

```rust
--8<-- "estimate-examples/src/navigation.rs:range_finder_likelihood"
```

Two inherent methods sit beside the impls. `expected_ranges` casts the beams, $\hat r(x)$, and
`scan` draws a reading from the same mixture, so the simulated sensor and the filter's model
agree.

The filter reuses the v0.1 [`Unicycle`](#the-process-model) unchanged. The particle filter needs
`SampleProcess`, which every `GaussianProcess` gets from a blanket impl in the library: it draws
tangent noise from $Q$ and moves each particle with $\boxplus$,
$x' = f(x, \tilde u) \boxplus L \xi$ with $L L^\top = Q$ and $\xi \sim \mathcal{N}(0, I)$. No
sampling code is written for the unicycle.

```rust
--8<-- "estimate-examples/examples/navigation_pf.rs:models"
```

### The filter

The first scan weights 20 000 poses drawn uniformly over the free space. With 16 beams at
$\sigma_{\mathrm{hit}} = 0.3$ m the likelihood is sharp, and 500 uniform particles leave only one
or two near the truth. The cloud is then thinned to 500 by resampling:

```rust
--8<-- "estimate-examples/examples/navigation_pf.rs:filter"
```

Each epoch predicts with the odometry reading and updates with the scan. The update's report
carries $\log p(z_k \mid z_{1:k-1})$, the log of the mean particle likelihood, which is what
augmented MCL needs:

```rust
--8<-- "estimate-examples/examples/navigation_pf.rs:update"
```

The recovery keeps the two averages of that evidence. A 16-beam likelihood varies over orders of
magnitude from one scan to the next even when the filter is right, so the averages are of its
per-beam geometric mean, $p(z_k \mid z_{1:k-1})^{1/B}$; averaging the raw likelihood made the
filter inject constantly:

```rust
--8<-- "estimate-examples/examples/navigation_pf.rs:recovery"
```

The injection happens right after the filter resamples, when the weights are equal, so replacing a
particle with a uniform draw keeps the set an equally weighted sample:

```rust
--8<-- "estimate-examples/examples/navigation_pf.rs:inject"
```

`ParticleFilter` owns its particles and its generator and gives no mutable access to either, so
injection (and the thinning after the first scan) builds a new filter from the edited set, with a
generator seeded from the experiment's own stream. That is a few lines here, but a
`ParticleFilter::into_parts` or a `particles_mut` would make it direct.

### Results

With the defaults and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
PF R²×SO(2)      0.1501   3.341 [2.360, 3.716]   NaN%       -                                  666.76
  localized for good before the kidnapping in 44 of 50 runs: median 2.8 s, slowest 60.0 s
  kidnapped at 60.0 s; recovered for good in 46 of 50 runs: median 9.4 s after it, slowest 59.6 s
  two modes (at least 20% of the weight on the truth and on its twin) in 19 of 50 runs; 0 localized epochs with a collapsed cloud
  NEES is recorded only on settled, localized epochs; the % column counts the 0 epochs settled in every run
```

The filter is **localized** when 90% of the weight is within 1 m and 15° of the truth, and
localized for good from the start of the last localized streak before (or after) the kidnapping.
The RMSE and NEES are over those streaks only, from five epochs in, against the weighted sample
covariance of the cloud. A global localizer's error before it converges is the distance to
whichever mode it favours, which says nothing about its consistency. Because no epoch is settled
in every run, the per-epoch column has nothing to count and prints NaN; the mean NEES, 3.34 against
3, is inside the 95% bounds for a single epoch, which is the check.

**Time to converge**: median 2.8 s, seven scans. In 44 of 50 runs the filter localized for good
before the kidnapping. In the other six, and in the four that did not recover, the filter spent
most of the time on the half-turn twin: the twin explains every scan except those that see the
block, and by the time the block comes into view the cloud near the truth may have been resampled
away. 19 runs showed both modes with at least
20% of the weight each before one won.

![Particles of run 0: the first scan's survivors, two modes, and localized](figures/navigation_pf_localization.svg)

In run 0 the first scan leaves clusters all over the room, wherever 16 ranges look like a robot
next to a pillar. By 2.8 s the weight is split between the truth and its twin (the orange point
near (9.6, 10.5) is many copies of one particle), and by 3.2 s the block is in range and the twin
is gone.

**Time to recover**: median 9.4 s after the kidnapping, in 46 of 50 runs. The kidnapping drops
the short-term average of the evidence far below the long-term one, so the injection probability
jumps and each resampling replaces up to about half the cloud with uniform draws. Those draws find the
truth, and its twin, within a few seconds.

![Particles of run 0 before the kidnapping, while searching, and recovered](figures/navigation_pf_kidnapping.svg)

![Weight near the truth and near its twin in run 0, with the injection probability](figures/navigation_pf_weights.svg)

Run 0 shows both effects in turn. After the kidnapping the weight near the truth falls to zero at
once. Injected particles find the twin first, which takes 75% of the weight at about 63 s; then
scans the twin cannot explain move the weight to the truth by 72 s. The injection probability
never stays at zero, even when the filter is localized: the evidence varies from scan to scan, so
$w_{\mathrm{fast}}$ dips below $w_{\mathrm{slow}}$ often, and a few particles are replaced at most
resamplings. That costs a little accuracy and keeps the filter able to recover.

The runtime is dominated by ray casting: 500 particles × 16 beams per epoch, about 0.7 ms in
release.

## Grid localization with the histogram filter

`estimate-examples/examples/navigation_grid.rs` runs the histogram filter twice. First comes the
textbook case, a robot in a corridor of doors. Then it runs the particle-filter example's room on a
grid of poses, on the same drives and scans as a particle filter beside it.

```sh
cargo run --release -p estimate-examples --example navigation_grid -- --figure
```

### The histogram filter

The histogram filter is Bayes' rule on a finite set of cells, with sums where the general
recursion has integrals; the two equations are in
[the variant above](#variant-grid-localization-histogram-filter). It approximates nothing but the
discretization, and it holds any belief the cells can show. Its state is a cell index, a `usize`,
so its models are written for `ProcessModel<usize>` and `MeasurementModel<usize>`. It asks each
for one number:

| Math | Trait | Method | Called from |
|---|---|---|---|
| $\log T(j \mid i, u)$ | `TransitionDensity` | `log_transition(next, cell, input)` | `predict`, for each pair of cells |
| $\log p(z \mid j)$ | `Likelihood` | `log_likelihood(cell, measurement)` | `update`, for each cell |

Both are logarithms, because a product of many small probabilities underflows. A `usize` is not a
manifold and has no $\boxplus$; neither trait needs one.

### The corridor

The corridor is a ring of 20 cells: driving off the end leads back to the start. Ten cells have a
door. The robot moves one cell per step and can slip a cell either way. Its detector reports a door
or a wall at every step:

| Quantity | Symbol | Value |
|---|---|---|
| Cells | $N$ | 20, in a ring |
| Doors | | cells 1, 2, 5 to 9 and 15 to 17 |
| Move | $u$ | 1 cell: 0.05 short, 0.9 exact, 0.05 past |
| Door detector | | $p(\text{door} \mid \text{at a door}) = 0.95$, $p(\text{door} \mid \text{elsewhere}) = 0.02$ |
| Drive | | 20 moves, once around the ring |
| Monte Carlo | $M$ | 1000 runs, each starting at a cell drawn from the filter's uniform prior |

Both models are written in the example file, in full. The motion's base trait names the input,
the commanded move in cells, and its `TransitionDensity` impl returns $\log T(j \mid i, u)$. It
also implements `Neighbourhood`, which is not a model capability but a hint to the filter:
`sources` lists the cells a move can have come from. A move lands on one of three cells, so each
target cell has three sources, and the prediction costs $3N$ terms instead of $N^2$. The door
detector's base trait names its reading, a `bool`, and its `Likelihood` impl returns
$\log p(z \mid j)$:

```rust
--8<-- "estimate-examples/examples/navigation_grid.rs:corridor_models"
```

The filter keeps 20 log-probabilities in a fixed-size array, with no allocation. It predicts with
each move and updates with each reading:

```rust
--8<-- "estimate-examples/examples/navigation_grid.rs:corridor_filter"
```

With the defaults, run 0 starts at cell 8 and goes from uniform to peaked:

```text
cell            0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
door                D   D           D   D   D   D   D                       D   D   D
step  0 door    ·  10  10   ·   ·  10  10  10  10* 10   ·   ·   ·   ·   ·  10  10  10   ·   ·
step  1 door    ·   1  13   ·   ·   1  13  14  14  14*  ·   ·   ·   ·   ·   1  13  14   ·   ·
step  2 wall    ·   ·   ·  27   2   ·   ·   1   2   2  30*  2   ·   ·   ·   ·   ·   1  30   2
step  3 wall    4   ·   ·   2  26   ·   ·   ·   ·   ·   3  29*  4   ·   ·   ·   ·   ·   3  29
step  4 wall   37   ·   ·   ·   4   2   ·   ·   ·   ·   ·   6  37*  7   ·   ·   ·   ·   ·   6
step  5 wall   12   3   ·   ·   ·   ·   ·   ·   ·   ·   ·   1  12  57* 13   ·   ·   ·   ·   1
step  6 wall    2   1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   2  20  73*  1   ·   ·   ·   ·
step  7 door    ·   2   1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   1  89*  6   ·   ·   ·
step  8 door    ·   ·   2   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   5  82* 10   ·   ·
step  9 door    ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  10  88*  ·   ·
step 10 wall    ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   1  93*  5
step 11 wall   10   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   5* 85
step 12 wall   88   1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  10*
step 13 wall   72* 21   1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   4
step 14 door    ·  74* 26   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
step 15 door    ·   5  94*  1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
step 16 wall    ·   ·   1  93*  6   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
step 17 wall    ·   ·   ·   6  94*  1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
step 18 door    ·   ·   ·   ·   ·  94*  6   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
step 19 door    ·   ·   ·   ·   ·   5  85* 10   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
step 20 door    ·   ·   ·   ·   ·   ·   9  77* 13   1   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·
over 1000 runs from uniform starts, the final belief puts 0.698 on the true cell (uniform: 0.050; calibrated: Σ P(j)² averages 0.700), and its peak is within one cell of the truth in 98% of runs
```

The first reading, a door, leaves ten equal hypotheses, one per door. Two doors in a row narrow
them to doors that follow a door. The first wall leaves the three cells just past a run of doors:
3, 10 and 18, about 30% each. Four more walls rule out 3 and 18, which reach a door within three
cells. By step 7 the belief is 89% on cell 15, the first door after the long wall. At step 11 the
robot slips a cell short, and for two steps the peak sits one cell ahead of the truth. The wall
read at step 13 pulls it back, because one cell further on is a door. The drive ends with 77% on
the true cell.

![Corridor belief at every step of run 0, with the truth and the door readings](figures/navigation_grid_corridor.svg)

A corridor with walls at both ends did worse. A robot driving into an end wall stays there, so
every hypothesis that would have driven past the end piles up on the last cell. A run of wall
readings near the end fits them all, and some seeds ended peaked on the wall cell, far from the
truth. A ring has no ends. It is also a 1-D preview of the heading dimension below.

One run ending peaked does not show that the filter is right. The averages over 1000 runs do. When
the truth is drawn from the filter's prior and the model is exact, the probability the filter puts
on the true cell is, on average, what it expects to put there:

$$
\mathbb{E}\!\left[P(x_{\mathrm{true}})\right] = \mathbb{E}\!\left[\sum_j P(j)^2\right].
$$

The run fails unless the two averages agree to within 0.04, about four standard errors. It also
fails unless the true cell holds at least 0.5 of the final belief on average, ten times uniform,
and unless the peak is within one cell of the truth in 95% of runs. The first check is about
calibration and the other two are about sharpness. A filter with the wrong model can pass the
second and third. The averages are 0.698 against 0.700, and every seed tried gives between 0.69 and
0.71.

### The grid

The room, map, drive, odometry, range finder and particle filter are those of
[the particle-filter example](#global-localization-with-the-particle-filter). Every run simulates
one drive, and both filters see its odometry and scans. The particle filter has 500 particles,
seeded from 20 000 at the first scan, with augmented MCL. The grid replaces the particles with
every pose at once:

| Quantity | Symbol | Value |
|---|---|---|
| Cell | $\Delta_{xy}$ | 0.5 m, twice the nominal 0.25 m |
| Heading bins | $N_\theta$ | 36 of 10° |
| Cells | | 40 × 24 × 36 = 34 560, of which 30 744 are free |
| Stencil | | moves within $d^2 \le 9$ of the mean move |
| Monte Carlo | $M$ | 20 runs of 60 s (150 epochs) |

A cell stands for the pose at its centre. The heading bins form a ring, as the corridor did:

```rust
--8<-- "estimate-examples/src/navigation.rs:grid"
```

The motion is the `Unicycle` of the EKF example, carried onto the grid. The histogram filter
cannot use the unicycle's `GaussianProcess` impl directly, because it needs the probability of a
move between two given cells, not a mean and a covariance. `GridMotion` is a second model, for
the state `usize`, built from the first:

```rust
--8<-- "estimate-examples/src/navigation.rs:grid_motion"
```

Each heading bin gets its own Gaussian, built from the unicycle's $f$, $F$ and $Q$ at the bin's
centre. A move's probability depends only on the offset between cells and on the source's heading
bin. So `new` tabulates $\log T$ over each bin's stencil once per odometry reading. A stencil holds
about ten moves, and the prediction looks values up instead of evaluating a Gaussian for each of
its few hundred thousand pairs of cells. Each move also records which target bin it reaches. That bin's list of sources is
what `Neighbourhood` returns, and it wraps: a target in bin 0 that turned left has its source in
bin 35.

```rust
--8<-- "estimate-examples/src/navigation.rs:grid_motion_kernels"
```

The trait impls then only look values up. The base trait's input is `()`: the odometry reading
went into building the model, so `predict` has nothing left to pass. `log_transition` finds the
offset between the two cells and reads $\log T$ from the source bin's table, and `sources` reads
the target bin's list:

```rust
--8<-- "estimate-examples/src/navigation.rs:grid_motion_density"
```

The covariance adds the cell's own spread $S$ twice: once carried through $F$ for the source, and
once for the target. A cell stands for anywhere in its square and bin, and the probability of
moving from cell $i$ to cell $j$ is the Gaussian integrated over both, which the extra $S$
approximates. The cost is a blur the particle filter does not have. At 0.5 m, $S$ alone spreads a
pose by 0.2 m a step, three times the 0.07 m of slip. The unit tests check the stencil
(`grid_motion_*` in `navigation.rs`). Transitions from every source sum to one, `sources` matches
the density, and a turn across 0°, from 350° to 0° or back, lands on its bin as surely as a turn
from 180° to 190°.

The range finder on the grid casts every free cell's expected ranges once, 4.7 MB in about 30 ms,
and evaluates only the beam model in the update:

```rust
--8<-- "estimate-examples/src/navigation.rs:grid_range_finder"
```

It is the particle filter's [`RangeFinder`](#the-map-and-the-range-finder) declared for the other
state type. The base trait names the same reading, one range per beam, and `log_likelihood` takes
a cell where `RangeFinder`'s takes a pose:

```rust
--8<-- "estimate-examples/src/navigation.rs:grid_range_finder_likelihood"
```

The example builds the grid and the range table once:

```rust
--8<-- "estimate-examples/examples/navigation_grid.rs:grid_models"
```

The filter starts from the uniform prior over the free cells:

```rust
--8<-- "estimate-examples/examples/navigation_grid.rs:grid_filter"
```

One epoch builds the motion model from the odometry reading, predicts, and updates with the scan:

```rust
--8<-- "estimate-examples/examples/navigation_grid.rs:grid_update"
```

`GridMotion` borrows the grid and lives for one prediction. It is built from each odometry reading,
as the RBPF example builds its models.

### Results

With the defaults and `--release`:

```text
2-D grid: 40 × 24 cells of 0.5 m, 36 heading bins of 10°: 34560 cells, 30744 of them free
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
grid             0.2990   2.663 [2.024, 4.165]   NaN%       -                                  7329.66
PF R²×SO(2)      0.2255   3.274 [2.024, 4.165]   NaN%       -                                  743.76
  grid position RMSE 0.287 m, heading RMSE 4.74°; localized for good in 20 of 20 runs, median 2.2 s, slowest 57.6 s; two modes in 19 runs
  PF   position RMSE 0.210 m, heading RMSE 4.72°; localized for good in 18 of 20 runs, median 1.8 s, slowest 26.8 s; two modes in 8 runs
  errors and NEES over the 1855 epochs where both filters are localized and settled; 0 with a collapsed particle cloud
  memory: grid belief 0.28 MB (and a copy while predicting), ranges cast once 4.7 MB in 25 ms; PF 20.0 kB for 500 particles, 800 kB for the first 20000
```

The filter is **localized** when 90% of its probability is within 1 m and 15° of the truth, the
particle-filter example's test, applied to both filters. It stays localized until less than 10% is
near the truth. The gap between the two thresholds keeps the grid's spread over neighbouring cells
from restarting the count. With a single threshold of 90%, the median time to localize for good
was 55 s of a 60 s run, though the grid first localized by 2.8 s in every run. The errors and NEES are over the epochs where
*both* filters have been localized for at least five epochs, so the two are scored on the same
epochs. The per-epoch NEES column prints NaN for the reason given for the particle filter.

| | Grid, 0.5 m | Particle filter, 500 |
|---|---|---|
| Runtime per epoch | 7.3 ms | 0.74 ms |
| Memory | 0.28 MB of belief, twice that while predicting; 4.7 MB of cast ranges | 20 kB; 800 kB for the first scan's 20 000 |
| Position, heading RMSE | 0.287 m, 4.74° | 0.210 m, 4.72° |
| Mean NEES (bounds 2.02 to 4.17) | 2.66 | 3.27 |
| Localized for good | 20 of 20 runs, median 2.2 s | 18 of 20, median 1.8 s |
| Truth and twin both held | 19 runs | 8 runs |

**Cost.** An epoch of the grid takes ten times as long as one of the particle filter. It evaluates
the beam model at 30 744 cells, where the particle filter casts 500 × 16 rays. Its memory is set by
the map, not by the problem: 0.28 MB of belief and 4.7 MB of ranges, against 20 kB of particles.
The particle filter needs more only for its first scan.

**Accuracy.** Once both are localized, the particle filter is closer in position, 0.21 m against
0.29 m. Most of the grid's error is its own blur: a cell is 0.5 m across, and the prediction
spreads each pose by 0.2 m a step. The heading errors are the same. Both filters are consistent.
The grid's NEES is the lower of the two because its covariance adds the spread of a pose within a
cell, $S$, to the spread over cells, which errs on the side of caution.

**Robustness.** The grid keeps every hypothesis, which is what makes it slow. In 19 of 20 runs it
held both the truth and its half-turned twin at some point, with at least 20% on each, and it
localized for good in every run. The particle filter held both in 8
runs. In the others its cloud settled on one mode early, right or wrong, and in two runs it was
not localized at the end. Run 0 shows the difference:

![Grid belief over position in run 0, with the particles and the truth](figures/navigation_grid_belief.svg)

The heat map is the grid's belief over position, summed over heading. The first scan leaves
clusters wherever 16 ranges look like a robot next to a pillar, as the particle filter's
survivors do. One scan later the grid has about half its probability on the truth and half on the
twin, while the particles are mostly on the twin. At 2.8 s the grid is localized and the particles
are still on the twin. They stay there until 17 s, when particles injected by augmented MCL find
the truth.

![Probability near the truth and near its twin in run 0, for both filters](figures/navigation_grid_weights.svg)

**Losing the truth for a moment.** The median time to localize for good, 2.2 s, hides a tail. In 6
of the 20 runs the grid lost the truth for a few epochs (7 times in all), and in run 0 it did so at
53.6 s. Each time its heading was 15° to 18° off and its position 0.4 to 0.9 m off. The scan
likelihood is taken at cell centres, and a pose can be 0.35 m and 5° from its cell's centre. A
16-beam scan with $\sigma_{\mathrm{hit}} = 0.3$ m can tell those apart, so sometimes a neighbouring
cell with the wrong heading explains a scan better than the right one. Widening
$\sigma_{\mathrm{hit}}$ to cover the spread of a pose within a cell cut the position RMSE by 3% to
5%. It also brought the NEES down to its lower bound or below and left the lost epochs, so the
example keeps the plain beam model. Finer cells do help (below).

![Grid belief over heading in run 0, with the true heading](figures/navigation_grid_heading.svg)

The loop turns 15° a step, so the true heading climbs through all 36 bins every 9.4 s and wraps
from 180° to −180°. The belief follows it across the wrap without a seam, because the stencil's
heading bins form a ring.

### Why 0.5 m, and what 0.25 m costs

The nominal grid is 0.25 m. On the ten runs of 100 epochs that CI runs, with `CELL_SIZE` set to
0.25 and everything else unchanged:

| | 0.5 m | 0.25 m |
|---|---|---|
| Cells | 34 560 | 138 240 |
| Runtime per epoch, release | 7.2 ms | 31.7 ms |
| Belief, cast ranges | 0.28 MB, 4.7 MB | 1.1 MB, 18.8 MB |
| Position, heading RMSE | 0.262 m, 4.17° | 0.199 m, 3.78° |
| Localized for good: slowest | 32.0 s | 2.4 s |
| The whole example, release | 9 s | 35 s |

On the same runs the particle filter scores 0.16 m and 2.1°, at 0.8 ms an epoch. Halving the cell
quadruples the cells, the runtime and the memory. In return the grid's position error drops by a
quarter, still short of the particle filter's, and the lost epochs go away. The example uses 0.5 m so that
CI's short run stays near 10 s. At 0.25 m it would take over half a minute.

Three other choices keep an epoch at 7 ms:

- **36 heading bins of 10°**, the nominal value. 24 bins of 15° cost a third less, but then a belief
  one bin off is 15° to 22° from the truth. That is outside the 15° that counts as near, and the
  time to localize stopped meaning anything.
- **A stencil of $d^2 \le 9$**, three standard deviations. The 3% of each Gaussian it leaves out is
  given back by normalizing over the stencil. $d^2 \le 16$ has about three times the sources and
  moved the errors by under 1%.
- **Lookups and one logarithm.** The prediction looks $\log T$ up in the tabulated stencil rather
  than evaluating a Gaussian per pair of cells, which made it about 1.7 times faster. The update
  takes one logarithm per cell, not per beam, which made it about twice as fast.

## Map matching with odometry biases (RBPF)

`estimate-examples/examples/navigation_rbpf.rs` drives the loop of the localization example, in
the same room, from a known start (0.1 m and 2°). Its odometry is biased: the wheels read the
speed short by a scale factor $s = 1.03$, and the gyro adds $b = 0.5$ °/s. The filters start from
$s \sim \mathcal{N}(1, 0.05^2)$ and $b \sim \mathcal{N}(0, (1\ \text{°/s})^2)$. The RBPF samples the
pose and runs a Kalman filter over $(s, b)$ in each particle; the baseline is a bootstrap particle
filter over the full state $(p, \theta, s, b)$. Both have 120 particles and the same models.

```sh
cargo run --release -p estimate-examples --example navigation_rbpf -- --figure
```

| Quantity | Symbol | Value |
|---|---|---|
| Step | $\Delta t$ | 0.4 s, one odometry reading and one scan |
| Speed, yaw-rate noise | $\sigma_v, \sigma_\omega$ | 0.05 m/s, 0.02 rad/s |
| Slip | $Q_0$ | random walks of 0.05 m/√s and 0.01 rad/√s |
| Range finder | $B, r_{\max}, \sigma_{\mathrm{hit}}$ | 6 beams, 6 m, 0.2 m, no clutter |
| Bias drift in the filters | $Q^l$ | random walks of $3 \times 10^{-4}$/√s and 0.02 °/s/√s |
| Particles | $N$ | 120 for each filter |
| Monte Carlo | $M$ | 50 runs of 120 s (300 epochs) |

### The Rao-Blackwellized particle filter

A particle filter needs more particles for every dimension it samples. Rao-Blackwellization
samples only the part of the state that needs it. Here, once the pose $x^n$ is fixed, the biases
$x^l$ enter the [model above](#variant-map-matching-with-odometry-biases-rbpf) linearly with
Gaussian noise, which is the Kalman filter's case. So each particle is a sampled pose together
with its own Kalman filter over the biases: three dimensions are sampled and two are filtered
exactly.

The RBPF asks its models for the pieces of that conditionally linear form, through two capability
traits of its own:

| Math | Trait | Method | Returns |
|---|---|---|---|
| $f^n$, $A^n$, $Q^n$ | `ConditionallyLinearProcess` | `nonlinear_step` | `base`, `coupling`, `noise` |
| $f^n \boxplus \delta$ | `ConditionallyLinearProcess` | `couple` | the next $x^n$ |
| $x^l_{k+1} = A^l x^l_k + f^l + w^l_k$, $w^l_k \sim \mathcal{N}(0, Q^l)$ | `ConditionallyLinearProcess` | `linear_step` | `transition`, `offset`, `noise` |
| $z = h(x^n) \boxplus (C x^l + e)$, $e \sim \mathcal{N}(0, R)$ | `ConditionallyLinearMeasurement` | `linear_observation` | `offset`, `matrix`, `noise` |

In `predict`, for each particle, the filter calls `nonlinear_step`, draws the increment
$\delta = A^n x^l + w^n$ from what that particle's Kalman filter believes about $x^l$, applies it
with `couple`, updates the Kalman filter with $\delta$ as a linear measurement of $x^l$, and
predicts it with `linear_step`. In `update` it calls `linear_observation`, runs the Kalman update
in each particle, and adds that update's log-likelihood to the particle's weight.

### The models

The process model implements `ConditionallyLinearProcess`. Given the pose, the step is
$f^n \boxplus (A^n x^l + w^n)$ with $f^n$ the turn by the raw gyro reading and
$A^n = G \operatorname{diag}(\tilde v, -1)$, where $G$ is the unicycle's input Jacobian from the
shared module. The biases only drift, so `linear_step` returns $A^l = I$, $f^l = 0$ and $Q^l$.
The same type implements `GaussianProcess` on the full state for the bootstrap
filter, so both filters move their particles with the same distribution. It therefore has two
base-trait impls, one per state type: `ProcessModel<(Pose, Vector2<f64>)>` for the RBPF, whose
state is the pair of the sampled part and the filtered part, and `ProcessModel<BiasedPose>` for
the bootstrap filter:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:odometry"
```

The bootstrap filter's state is a hand-written product manifold, `Pose` and $\mathbb{R}^2$:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:biased_pose"
```

The scan depends on the pose only, so for the RBPF it is a `ConditionallyLinearMeasurement` with
$C = 0$: the update reweights the particles and leaves their bias filters as they are. For the
bootstrap filter it is the same Gaussian, as a `GaussianMeasurement`, whose density the library
turns into the `Likelihood` a particle filter calls:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:map_matching"
```

Both models wrap a shared one and call its methods, so the unicycle and the ray caster are not
written again:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:models"
```

The truth moves with the commanded input. The readings carry the biases:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:readings"
```

### The filters

Both filters start from the same poses. Each RBPF particle starts with the prior over the biases
as its Kalman filter; each bootstrap particle draws its biases from that prior:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:filters"
```

From there the two filters are used identically:

```rust
--8<-- "estimate-examples/examples/navigation_rbpf.rs:updates"
```

The RBPF's estimate of the biases is the mixture mean of its particles' filters, and its covariance
is the mixture covariance, both from `linear_mixture`. The bootstrap filter's are the weighted
mean and covariance of its particles' biases.

### Results

With the defaults and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
RBPF (s, b)      0.0088   2.202 [1.484, 2.591]  64.3%       -                                  146.81
bootstrap PF (s, b)   0.0241  3653788619210847744.000 [1.484, 2.591]   0.5% -                                  105.53
  120 particles each; true scale factor 1.03, gyro bias 0.5 °/s
  at 120 s, over 50 runs:   mean        spread (std)  RMS error
  RBPF          scale       1.0304      0.0034        0.0034
                gyro bias    0.502°/s    0.076°/s       0.075°/s
  bootstrap PF  scale       1.0299      0.0222        0.0220
                gyro bias    0.329°/s    0.500°/s       0.524°/s
  RBPF          position RMSE 0.092 m, heading RMSE 0.986°; epochs with a singular bias covariance: 0
  bootstrap PF  position RMSE 0.638 m, heading RMSE 14.339°; epochs with a singular bias covariance: 138
```

The harness summary is over the biases $(s, b)$, with $b$ in rad/s, so the NEES has 2 degrees of
freedom. The pose is scored by its RMSE alone. After a resampling, a cloud whose weight sat on a
few particles is a few distinct poses, so its sample covariance is near singular, and a pose NEES
measures the resampling more than the filter.

**The RBPF learns both biases.** After 120 s its scale factor is $1.0304 \pm 0.0034$ over the runs
and its gyro bias $0.502 \pm 0.076$ °/s, against 1.03 and 0.5. Its bias NEES averages 2.20
against 2. The run-averaged NEES leaves its bounds on a third of the epochs, because a bias
estimate changes slowly, so its error is correlated over most of a run, as with the v0.1 NEES.

**The bootstrap filter's estimates spread 6.5 times wider** in the scale factor (0.022) and
6.6 times wider in the gyro bias (0.50 °/s), at the same particle count. Its particles' biases are
fixed at their prior draws, up to the small drift. Resampling keeps the draws whose odometry
matched the first scans and discards the rest, so after about 10 s every particle holds one of a
few bias values, and the estimate stops moving wherever that left it. Its sample covariance of
the biases then collapses, which is why its NEES is astronomical. The RBPF keeps a Gaussian over
the biases in every particle, so resampling copies a distribution rather than a point, and each
step's sampled increment keeps updating it.

![Scale-factor estimates, mean and ±1σ over 50 runs, for both filters](figures/navigation_rbpf_scale.svg)

![Gyro-bias estimates, mean and ±1σ over 50 runs, for both filters](figures/navigation_rbpf_gyro_bias.svg)

The RBPF's band narrows steadily, the scale factor within about 10 s and the gyro bias over the
first 40 s. The bootstrap filter's band freezes after about 10 s, and its mean gyro bias settles at
0.33 °/s. A wrong gyro bias turns every particle the same wrong way between scans, so over the
full 120 s its heading RMSE grows to 14°, against 1.2° over the first 40 s (the CI horizon). In
some runs it loses the pose.

The RBPF costs 40% more per step, 147 µs against 106 µs, though it moves the same number of
particles. Each update also runs a 6-dimensional Kalman update in every particle that changes
nothing ($C = 0$).

### Findings for the RBPF

The mixed model, where $x^l$ enters the nonlinear state's dynamics, fits
`ConditionallyLinearProcess` directly: $f^n$, $A^n$ and $Q^n$ come from the shared unicycle, and
the example contains no filter logic. The measurement side is narrower:

- **The update takes only a Gaussian, conditionally linear measurement.** The range finder's
  clutter mixture is a `Likelihood`, so the example drops the clutter term and uses
  $\mathcal{N}(\hat r(x^n), \sigma^2 I)$ with $C = 0$. Without clutter, a beam that grazes a
  pillar can put a residual of metres on most particles, and the cloud occasionally collapses to a
  handful of them (it recovers, because the bias filters keep their covariance). The smallest fix
  is an update that takes a `Likelihood` of $x^n$ alone, adds $\log p(z \mid x^{n,i})$ to each
  weight and leaves the particles' filters untouched: for example an `Update<H>` impl for a
  wrapper type such as `rao_blackwell::NonlinearOnly<H>`, where `H: Likelihood<N>`. It would also
  skip the wasted $B$-dimensional Kalman update per particle.
- **Path degeneracy shows as overconfidence at small $N$.** With a bias drift of $10^{-4}$/√s and
  0.005 °/s/√s and 120 particles, the bias NEES was 3 to 4 against 2: resampling leaves few
  distinct trajectories, and their filters agree with each other more than the truth warrants.
  The larger $Q^l$ in the table fixes it here. With 200 particles and eight beams the smaller
  drift gave a NEES of 2.15, but the example then took 27 s in an unoptimized CI build.

## Navigation on an anomaly map (shared covariance)

`estimate-examples/examples/navigation_anomaly.rs` leaves the ground vehicle for an aircraft whose
inertial navigation system drifts. It finds its position from a magnetometer and a map of the magnetic
anomaly, in the way of Canciani and Raquet (2017). The filter estimates the errors of the inertial
solution:

$$
\begin{aligned}
\delta p_{k+1} &= \delta p_k + \Delta t\, \delta v_k + \tfrac{1}{2} \Delta t^2\, \delta a_k + w^n_k \\
z_k &= m(\bar p_k + \delta p_k) + V_k + c + e_k
\end{aligned}
$$

The position error $x^n = \delta p$ goes through the map $m$, so it is sampled. The rest,
$x^l = (\delta v, \delta a, V, c)$, is linear: $\delta v$ integrates $\delta a$, which decays as a
Gauss-Markov process, and the magnetometer's bias has a part $V$ that varies and a part $c$ that does not.

```sh
cargo run --release -p estimate-examples --example navigation_anomaly
```

No matrix here depends on the particle, only $m(\bar p + \delta p)$ does. The biased odometry of the
[RBPF above](#map-matching-with-odometry-biases-rbpf) is different: its coupling turns with each
particle's heading. So here all particles can share one covariance, and the model says so by
implementing `SharedLinearProcess`:

```rust
--8<-- "estimate-examples/examples/navigation_anomaly.rs:process"
```

```rust
--8<-- "estimate-examples/examples/navigation_anomaly.rs:measurement"
```

The example runs the filter beside the one with a Kalman filter in each particle, on the same readings
and random numbers:

```rust
--8<-- "estimate-examples/examples/navigation_anomaly.rs:updates"
```

With the defaults and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
shared           7.8804   6.336 [4.579, 7.611]  98.0%       -                                  266.51
per particle     7.8804   6.336 [4.579, 7.611]  98.0%       -                                  2198.70
  2000 particles each; position RMSE 45.2 m, from 200 m per axis at the start
  largest difference between the filters: 4.5e-13
  a covariance per particle takes 8.2 times as long
```

**The two filters are the same filter.** No particle's state differs by more than rounding, so their
errors and NEES are equal. The NEES is over the 6 linear states.

**One covariance is much cheaper,** and more so with more linear states: see
[the table](../filters/rbpf.md#one-covariance-for-all-particles).

**The number of particles matters more than it may seem.** With 1000 particles and a position walk of
1 m/√s, both filters were overconfident, with a mean NEES of about 8 over six seeds. With 16 000 it was
about 6. As above, resampling leaves few distinct paths, and one covariance does not change that. The
time it saves can pay for more particles.

## Delayed GNSS: rollback and the delayed horizon

`estimate-examples/examples/navigation_delayed.rs` drives the v0.1 weave with the v0.1 sensors,
but the GNSS fixes reach the filter late. Each fix is stamped at its time of validity $t_s$ and
arrives $\tau \sim \mathcal{U}(150, 300)$ ms later. The filter handles it at the next odometry
tick, so a fix is 16 to 30 ticks late, 230 ms on average. A fix whose predecessor was delayed 11
or more ticks longer overtakes it, which happens to about 4% of fixes (2582 of 60 000 here).
Odometry (100 Hz) and the compass (10 Hz) are on time.

```sh
cargo run --release -p estimate-examples --example navigation_delayed -- --figure
```

Four strategies see identical data. Each one is the `Ekf<Pose>` from v0.1 with the `Unicycle`,
`Gnss` and `Compass` models, unchanged:

- **On arrival** applies each fix when it arrives, as if it had been taken then.
- **Rollback** (`fusion::Rollback`) restores the belief at $t_s$, applies the fix and replays every
  later step. It is exact.
- **Delayed horizon** (`fusion::DelayedHorizon`) runs the EKF $\tau_{\max}$ behind the present,
  where every fix is on time. An output predictor carries its estimate to the present on the
  odometry. It is approximate, and needs no filter snapshots.
- **Reference** applies every fix at $t_s$, as if GNSS had no latency. No causal filter can do
  that, so it is a lower bound for the others.

### The models

The process and measurement models are the v0.1 [`Unicycle`](#the-process-model),
[`Gnss` and `Compass`](#the-sensors), with no new model trait. What the wrappers add is one more
piece of glue. A plain filter is handed a model with every `predict` and `update` call. A wrapper
stores the readings and replays them later, so it holds one `fusion::Models` value that
knows how to predict and update the EKF, with the sensors in an enum. `fusion::Models` is not a
model capability: its `predict` and `update` say which model each stored input and reading goes
to. The delayed horizon also needs `PropagateEstimate`, the mean of the process model
$f(\hat x, \tilde u)$, to drive its output predictor. Both
impls only forward to the v0.1 models:

```rust
--8<-- "estimate-examples/examples/navigation_delayed.rs:models"
```

The four strategies start from the same prior. Time is the odometry tick, a `usize`, so a fix's
stamp is exactly the time of a stored step:

```rust
--8<-- "estimate-examples/examples/navigation_delayed.rs:strategies"
```

The example drives all four through one small trait of its own, `Strategy`, so one loop serves
them all. Its impls show how each wrapper is called. Both own the EKF and the models, so their
calls take an input or a reading and a time stamp, and no model.
A compass reading is on time for rollback and an ordinary update. A late fix makes it restore,
update and replay. The delayed horizon buffers both until its EKF reaches their stamp. Both hand
the NIS of each fix to a closure when it is final; `score` keeps it:

```rust
--8<-- "estimate-examples/examples/navigation_delayed.rs:rollback"
```

```rust
--8<-- "estimate-examples/examples/navigation_delayed.rs:horizon"
```

### Sizing the buffers

Both wrappers hold fixed-capacity buffers, sized at compile time from $\tau_{\max}$. Rollback must
still hold every step after the oldest fix it may yet receive. That is $\tau_{\max}/\Delta t = 30$
predicts, plus the 3 compass updates and at most 3 earlier fixes that fall in the same window, so
$N = 36$. The delayed horizon runs $D = \tau_{\max}/\Delta t = 30$ ticks behind. It buffers the
compass readings and the arrived fixes newer than its EKF, at most $K = 6$:

```rust
--8<-- "estimate-examples/examples/navigation_delayed.rs:sizing"
```

A buffer that was too small would show up as an error, `FilterError::OutsideHorizon` from rollback
or `FilterError::BufferFull` from the delayed horizon, and the example would fail. Memory is
`size_of` each strategy. Nothing allocates, so that is the whole cost on a microcontroller too:

```rust
--8<-- "estimate-examples/examples/navigation_delayed.rs:memory"
```

### Results

With the defaults (seed 30, 100 runs, 600 epochs) and `--release`:

```text
GNSS delayed U(150, 300] ms, mean τ̄ = 230 ms; 2582 fixes overtook the one before
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
on arrival       0.9006  11.661 [2.539, 3.499]   0.5%       -                                  1.32
  GNSS                -  -                                   2.188 [1.627, 2.411]  81.0%       -
rollback         0.4661   3.003 [2.539, 3.499]  97.2%       -                                  4.28
  GNSS                -  -                                   1.999 [1.627, 2.411]  95.5%       -
delayed horizon        -  -                                  -                                  4.76
  GNSS                -  -                                   1.999 [1.627, 2.411]  95.5%       -
reference        0.4230   2.998 [2.539, 3.499]  98.0%       -                                  1.30
  GNSS                -  -                                   1.999 [1.627, 2.411]  95.5%       -
  on arrival: after 5 s, position RMSE 0.841 m, heading RMSE 0.445°, mean along-track error -0.490 m
  rollback: after 5 s, position RMSE 0.376 m, heading RMSE 0.421°, mean along-track error -0.019 m
  delayed horizon: after 5 s, position RMSE 0.377 m, heading RMSE 0.432°, mean along-track error -0.019 m
  reference: after 5 s, position RMSE 0.366 m, heading RMSE 0.420°, mean along-track error -0.018 m
  -v τ̄ = -1.150 m, the distance driven during the mean delay
memory: EKF 112 B; rollback, N = 36: 5152 B; delayed horizon, D = 30, K = 6: 2496 B
rollback ends every run on the reference's belief: largest difference 0.0e0
the delayed EKF is the reference 300 ms earlier: largest difference 0.0e0
both wrappers report each fix once, with the reference's NIS: yes
```

A step is an epoch: ten odometry predictions, a compass reading and, on average, one fix. The
delayed horizon has no covariance at the present, only the output predictor's point estimate, so
it has no NEES. The position and heading errors are averaged from 5 s on, to compare the
strategies in steady state.

**Rollback is exact.** Once the last fix of a run has arrived, rollback's mean and covariance are
the reference's, bit for bit: it replays the same arithmetic in the same order, whatever order the
fixes arrived in. The delayed horizon's EKF is exact at its own time. At every epoch it is the
reference 300 ms earlier, again bit for bit, because every fix is on time for it. At the present,
both are a little less accurate than the reference (0.376 m against 0.366 m). The newest fixes are
still in flight, and no strategy can use a fix before it arrives.

**The wrappers' innovations are the reference's too.** Rollback applies a fix again for every older
one that arrives after it, and the NIS changes each time. The example asks both wrappers for the
[reports](../filters/fusion.md#reports) and gets one per fix: 60 000 values, each equal to the
reference's bit for bit. So a NIS test on the live system works as it does with a plain filter, up to
$\tau_{\max}$ later.

**Applying fixes on arrival lags the vehicle.** A fix taken $\tau$ ago says where the vehicle was,
not where it is, so on a straight road the estimate settles $v \bar\tau$ behind the truth. With the
weave's amplitude set to zero the example measures a lag of 1.155 m against
$v \bar\tau = 5 \times 0.23 = 1.150$ m. On the weave the mean is 0.49 m. The EKF averages the lag
over its time constant of a few seconds while the track turns under it, so only part of the lag
points along the present heading. It swings with the weave between about 0.15 m and 0.95 m:
largest a few seconds after the straightest stretches, smallest a few seconds after the sharpest
turns.

![Along-track error, averaged over runs, of the four strategies](figures/navigation_delayed_along_track.svg)

The innovations hardly show the lag. The GNSS NIS is 2.19 against 2, inside its bounds on 81% of
epochs, because a lag of half a metre to a metre hides in 2 m GNSS noise. The NEES is 11.7, nearly
four times its expected 3: the filter is sure of a position that is up to a metre out. A NIS test
on the live system would miss this. Only a reference with the true times, here the simulation,
shows it.

![Position RMSE over runs of the four strategies](figures/navigation_delayed_error.svg)

For its first $\tau_{\max}$ the delayed horizon has fused nothing. Its output is the prior,
dead-reckoned, which is the green spike at the start. After that it sits on rollback's curve.

**Memory and time.** Rollback keeps its last 36 steps, with a snapshot of the EKF before each
prediction, in 5.2 kB. The delayed horizon keeps 30 odometry readings and output poses and 6
buffered readings, 2.5 kB. They cost 4.3 µs and 4.8 µs an epoch, against 1.3 µs for the plain EKF.
Rollback replays 16 to 30 predictions when a fix arrives. The delayed horizon moves all 30 stored
output poses at every tick, because its correction shifts the whole output trajectory. So the
delayed horizon is no faster on average here, but its cost is the same every tick. Rollback's comes
in bursts, a replay of up to $N$ steps in one tick, and that burst is what a real-time loop has to
budget for. With a bigger filter, a particle filter for example, each rollback snapshot is a copy of
the whole particle set. That is where the delayed horizon's memory pays off.

### When is the delayed horizon good enough?

The sweep repeats the scenario with $\tau_{\max}$ = 1 s and 3 s (delays $\mathcal{U}(\tau_{\max}/2,
\tau_{\max})$), with both wrappers resized by the same formulas:

```text
sweep: position RMSE after 5 s for each strategy; memory and time per epoch for the two wrappers
τ_max    on arrival  rollback  delayed horizon  reference    rollback B  horizon B    rollback µs  horizon µs
 0.3 s      0.841 m   0.376 m          0.377 m    0.366 m          5152       2496           4.28        4.76
 1.0 s      2.480 m   0.394 m          0.402 m    0.366 m         16576       7536          11.14       11.05
 3.0 s      7.326 m   0.440 m          0.481 m    0.366 m         49216      21936          29.05       27.20
```

![Position RMSE against the longest delay](figures/navigation_delayed_sweep.svg)

Rollback and the delayed horizon stay exact at every delay, and rollback consistent, but both get worse
with $\tau_{\max}$, because the newest information is older. The delayed horizon loses more, for
two reasons. It holds back fixes that have already arrived until they are $\tau_{\max}$ old. And
its output predictor dead-reckons over all of $\tau_{\max}$, with no covariance, so odometry drift
over that interval adds straight to the present error. That drift is the slip's random walk,
$\sigma_{\text{slip}} \sqrt{\tau_{\max}}$ with $\sigma_{\text{slip}} = 10$ cm/√s, plus the heading
error swung over the distance driven, $\sigma_\theta v \tau_{\max}$ with $\sigma_\theta = 0.42°$:

| $\tau_{\max}$ | Slip drift | Heading × distance | Delayed horizon against rollback |
|---|---|---|---|
| 0.3 s | 5.5 cm | 1 cm | +0.3% |
| 1 s | 10 cm | 4 cm | +2% |
| 3 s | 17 cm | 11 cm | +9% |

So the delayed horizon is good enough while that drift is small beside the filter's own error,
here 0.37 m. At 300 ms it is within 0.3% of rollback with half the memory and an even step cost,
and the PX4-style trade costs almost nothing. At 3 s the dead reckoning costs 9%. Rollback costs
2.4 times the memory there, and a fix that arrives late replays up to 360 steps in one tick.

## Looking back on a gap in GNSS

`estimate-examples/examples/navigation_smoothed.rs` drives the same weave for 90 s with poorer odometry (0.2 m/s
and 0.02 rad/s, ten readings a second), a GNSS fix of 1 m and a compass reading every second. GNSS is missing from
30 to 60 s. After each drive the [smoother](../filters/kalman.md#looking-back-the-smoother) runs back over the
EKF's beliefs:

```sh
cargo run --release -p estimate-examples --example navigation_smoothed -- --figure
```

With the defaults (seed 151, 100 runs):

| | largest position RMSE after the start | mean NEES (3 if consistent) |
|---|---|---|
| EKF | 1.71 m | 3.02 |
| smoother | 0.92 m | 3.06 |

![Position RMSE over the runs, with the gap in GNSS shaded](figures/navigation_smoothed_error.svg)

The EKF's error grows until GNSS is back. The smoother knows the fixes on both sides of the gap, so its error is
largest near the middle, and there about half of the EKF's worst. At the end of the drive the two are the same
belief: nothing has been learned after it.

## Where the error comes from

`estimate-examples/examples/navigation_budget.rs` runs that drive once more, with an
[error budget](../filters/kalman.md#where-the-error-comes-from-the-error-budget) beside the EKF:

```sh
cargo run --release -p estimate-examples --example navigation_budget -- --figure
```

With the defaults (seed 165, 100 runs), the variance of the position, east and north together, in m²:

| | start | GNSS | compass | slip | speed | turn rate | sum | squared error of the runs |
|---|---|---|---|---|---|---|---|---|
| before the gap, 30 s | 0.000 | 0.211 | 0.034 | 0.108 | 0.009 | 0.009 | 0.371 | 0.358 |
| at its end, 60 s | 0.000 | 0.209 | 0.593 | 1.752 | 0.129 | 0.148 | 2.831 | 3.274 |
| at the end, 90 s | 0.000 | 0.211 | 0.034 | 0.108 | 0.009 | 0.009 | 0.371 | 0.314 |

![The variance of the position, stacked by source, with the squared error of the runs](figures/navigation_budget.svg)

The shares add up to the EKF's own covariance within $10^{-14}$ of it. The dots are what the filter really got wrong. With 100 runs
they scatter by about a tenth. With 2000 runs the error at the end of the gap is 2.89 m², where the EKF expects 2.83 m².

With GNSS, more than half of the variance is due to GNSS itself. In the gap it is the slip, and the compass is next: a heading that is
wrong turns the way travelled. So to get through a longer gap, better wheels would help more than a better compass, and a better
speed sensor would hardly help at all.

## References

- S. Thrun, W. Burgard, D. Fox. *Probabilistic Robotics.* MIT Press, 2005. (Beam model, grid and
  Monte Carlo localization, augmented MCL.)
- T. Schön, F. Gustafsson, P.-J. Nordlund. "Marginalized particle filters for mixed
  linear/nonlinear state-space models." *IEEE Trans. Signal Processing* 53(7), 2005.
- A. J. Canciani, J. F. Raquet. "Airborne magnetic anomaly navigation." *IEEE Trans. Aerospace and
  Electronic Systems* 53(1), 2017.
- C. Hertzberg, R. Wagner, U. Frese, L. Schröder. "Integrating generic sensor fusion algorithms
  with sound state representations through encapsulation of manifolds." *Information Fusion*
  14(1), 2013.
