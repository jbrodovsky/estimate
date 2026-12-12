# 2-D 3-DOF ground vehicle navigation

A wheeled vehicle drives in the plane. Its pose is propagated from wheel odometry and corrected by
whatever is available: GNSS, a compass, known landmarks, or a range finder in a known map. This one
system demonstrates more filters than any other example. It is also the walkthrough for
**implementing `Manifold` yourself** for a product state, until `#[derive(Manifold)]` exists.

Issues: [#24](https://github.com/jbrodovsky/estimate/issues/24) (EKF),
[#28](https://github.com/jbrodovsky/estimate/issues/28) (UKF, particle filter),
[#29](https://github.com/jbrodovsky/estimate/issues/29) (histogram),
[#30](https://github.com/jbrodovsky/estimate/issues/30) (delayed GNSS),
[#39](https://github.com/jbrodovsky/estimate/issues/39) (RBPF)

## State

$$
x = (p, \theta) \in \mathcal{M} = \mathbb{R}^2 \times SO(2), \qquad \text{tangent space } \mathbb{R}^3.
$$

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

!!! warning "Design implication for the RBPF"
    This variant needs the RBPF ([#21](https://github.com/jbrodovsky/estimate/issues/21)) to
    support $x^l$ entering the nonlinear state's dynamics, not only the triangular case where
    $x^l$ is observed through $z_k$.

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

!!! note "Nominal values for the later variants"
    These are starting points for the v0.2 and v0.3 variants and will be tuned when they are
    written.

    | Quantity | Symbol | Value |
    |---|---|---|
    | Landmark range / bearing noise | $\sigma_r, \sigma_b$ | 0.3 m, 2° |
    | Range finder | $B, r_{\max}, \sigma_{\mathrm{hit}}$ | 36 beams, 10 m, 0.1 m |
    | Grid | $\Delta_{xy}, N_\theta$ | 0.25 m, 36 bins |
    | GNSS delay | $\tau$ | 150–300 ms |
    | True scale factor, gyro bias (RBPF) | $s, b$ | 1.03, 0.5 °/s |

## Metrics

- Position RMSE and heading error $\lvert \hat\theta \boxminus \theta \rvert$
- NEES on the 3-D tangent space
- Global localization: time to converge, and time to recover after the kidnapping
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
| Map matching + biases | RBPF | mixed conditionally linear model | v0.3 |

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $(p, \theta) \in \mathbb{R}^2 \times SO(2)$ | `estimate_examples::navigation::Pose` (a `Vector2<f64>` and a `manifold::so2::So2<f64>`) with a hand-written `Manifold` impl: `Dim = U3`, $\boxplus$ and $\boxminus$ componentwise as above. `#[derive(Manifold)]` is not in v0.1, so this is also the walkthrough for writing a `Manifold`; it is tested with `manifold::axioms::check` |
| Odometry $f(x, \tilde u)$, $Q$, $F$ | `estimate_examples::navigation::Unicycle`, implementing `ProcessModel` (`Input = Odometry`, the measured speed and turn rate), `GaussianProcess` (`transition`, `process_noise`) and `LinearizeProcess` (analytic `transition_jacobian`) |
| GNSS | `estimate_examples::navigation::Gnss`, a `GaussianMeasurement` with `Z = Vector2<f64>` |
| Compass | `estimate_examples::navigation::Compass`, a `GaussianMeasurement` with `Z = So2<f64>`, so the innovation wraps |
| Filter | `gaussian::Ekf<Pose>` (the same type as `Kf`) |
| Truth, NEES/NIS, CSV | the [example harness](harness.md); NEES uses $\boxminus$, so heading error wraps correctly |

## Code

The example is `estimate-examples/examples/navigation.rs`; the state and the models are in the
`estimate_examples::navigation` module, so the later navigation examples
([#28](https://github.com/jbrodovsky/estimate/issues/28),
[#29](https://github.com/jbrodovsky/estimate/issues/29),
[#30](https://github.com/jbrodovsky/estimate/issues/30),
[#39](https://github.com/jbrodovsky/estimate/issues/39)) import them unchanged.

```sh
cargo run --release -p estimate-examples --example navigation -- --figure
```

### Your own state

A state that is not a vector needs a `Manifold` impl: its tangent dimension, $\boxplus$ and
$\boxminus$. For a product of manifolds, each operation splits the tangent vector into its parts
and hands each part to that component's own impl. `Vector2` and `So2` already implement
`Manifold`, so `Pose` only delegates; the wrap-around lives in `So2`'s $\boxminus$ and is not
written again here:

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

### The models

The unicycle implements the three process traits. The analytic $F$ is checked against the
central-difference default to $10^{-7}$ in the module's tests:

```rust
--8<-- "estimate-examples/src/navigation.rs:unicycle"
```

The example builds the models once:

```rust
--8<-- "estimate-examples/examples/navigation.rs:models"
```

### The naive baseline

The baseline is the same filter type on $\mathbb{R}^3$. It reuses the models by converting the
state, and wraps the heading after each prediction, as a navigation engineer would. The one thing
it does differently is the compass: its measurement is a plain number, so the innovation is
$z - \theta$:

```rust
--8<-- "estimate-examples/examples/navigation.rs:naive"
```

### The filters

Both filters start from the same prior. They differ only in their state type:

```rust
--8<-- "estimate-examples/examples/navigation.rs:filters"
```

Each 10 Hz epoch runs ten odometry predictions, a GNSS update and a compass update, timed for the
runtime column:

```rust
--8<-- "estimate-examples/examples/navigation.rs:updates"
```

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
independent samples; the innovations are white, so the NIS does not do this. The example therefore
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

## References

- S. Thrun, W. Burgard, D. Fox. *Probabilistic Robotics.* MIT Press, 2005. (Beam model, grid and
  Monte Carlo localization, augmented MCL.)
- T. Schön, F. Gustafsson, P.-J. Nordlund. "Marginalized particle filters for mixed
  linear/nonlinear state-space models." *IEEE Trans. Signal Processing* 53(7), 2005.
- C. Hertzberg, R. Wagner, U. Frese, L. Schröder. "Integrating generic sensor fusion algorithms
  with sound state representations through encapsulation of manifolds." *Information Fusion*
  14(1), 2013.
