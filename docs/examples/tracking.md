# 2-D target tracking

A target moves in the plane at nearly constant velocity, observed by one or more sensors. This is
the linear baseline of the example suite. It is where the consistency checks (NEES, NIS) are
introduced, and the first place the same process model is reused unchanged across filters.

Issues: [#23](https://github.com/jbrodovsky/estimate/issues/23) (KF, EKF),
[#27](https://github.com/jbrodovsky/estimate/issues/27) (UKF, information filter),
[#41](https://github.com/jbrodovsky/estimate/issues/41) (RBPF, stretch)

## State

$$
x = \begin{bmatrix} p_x & p_y & v_x & v_y \end{bmatrix}^\top \in \mathbb{R}^4,
\qquad p = (p_x, p_y), \quad v = (v_x, v_y)
$$

The state is a plain vector, so $\boxplus$ and $\boxminus$ are $+$ and $-$, and the filters use
`Const<4>` dimensions.

## Process model

Continuous white-noise acceleration: the velocity is driven by white noise of power spectral
density $\tilde q$,

$$
\dot p = v, \qquad \dot v = w(t), \qquad \mathbb{E}\!\left[w(t)\, w(\tau)^\top\right] = \tilde q\, I_2\, \delta(t - \tau).
$$

Discretized exactly over a step $\Delta t$:

$$
x_{k+1} = F x_k + w_k, \qquad
F = \begin{bmatrix} I_2 & \Delta t\, I_2 \\ 0 & I_2 \end{bmatrix}, \qquad
Q = \tilde q \begin{bmatrix} \tfrac{\Delta t^3}{3} I_2 & \tfrac{\Delta t^2}{2} I_2 \\[2pt] \tfrac{\Delta t^2}{2} I_2 & \Delta t\, I_2 \end{bmatrix}.
$$

There is no control input. The model provides `GaussianProcess` (and, being linear, its own exact
Jacobian $F$).

## What is observed

### Cartesian position sensor

$$
z_k = H x_k + v_k, \qquad H = \begin{bmatrix} I_2 & 0 \end{bmatrix}, \qquad v_k \sim \mathcal{N}(0, \sigma_p^2 I_2).
$$

Linear and Gaussian: the KF is exact here.

### Range-bearing radar

A radar at a known position $s = (s_x, s_y)$ measures range and bearing to the target. With
$\Delta = p - s$ and $r = \lVert \Delta \rVert$:

$$
z_k = h(x_k) \boxplus v_k, \qquad
h(x) = \begin{bmatrix} r \\ \operatorname{atan2}(\Delta_y, \Delta_x) \end{bmatrix} \in \mathbb{R} \times SO(2), \qquad
v_k \sim \mathcal{N}\!\left(0, \operatorname{diag}(\sigma_r^2, \sigma_b^2)\right).
$$

The bearing lives on SO(2), so the innovation $z \boxminus h(x)$ wraps to $(-\pi, \pi]$ rather than
jumping by $2\pi$ when the target crosses the $\pm\pi$ line behind the radar. The Jacobian is

$$
H = \frac{\partial h}{\partial x} = \begin{bmatrix}
\Delta_x / r & \Delta_y / r & 0 & 0 \\
-\Delta_y / r^2 & \Delta_x / r^2 & 0 & 0
\end{bmatrix}.
$$

The curvature of $h$ grows like $1/r$, so the first-order approximation the EKF relies on gets
worse as the target passes close to the radar. The KF/EKF and UKF comparison is built around that
close pass.

### Three radars, unknown start (information filter)

Radars at $s_1, s_2, s_3$ give independent measurements $z^{(j)}_k = h_j(x_k) \boxplus v^{(j)}_k$.
In information form, with $Y = P^{-1}$ and $y = Y \hat x$, the extended information filter update
is a sum of per-sensor contributions:

$$
Y_k = Y_k^- + \sum_{j} H_j^\top R_j^{-1} H_j, \qquad
y_k = y_k^- + \sum_{j} H_j^\top R_j^{-1} \left[ \left(z^{(j)}_k \boxminus h_j(\bar x)\right) + H_j \bar x \right],
$$

with each $H_j$ evaluated at the linearization point $\bar x$. The filter starts from $Y_0 = 0$:
no information at all about the target, which the covariance form cannot represent. The EIF still
needs a linearization point, so $\bar x_0$ is a coarse guess (e.g. triangulated from the first
bearings) that carries zero weight.

### Maneuvering target (RBPF, stretch)

The target switches between a discrete set of motion modes, $m_k \in \{\mathrm{CV}, \mathrm{CT}(+\omega_0), \mathrm{CT}(-\omega_0)\}$,
following a Markov chain with transition matrix $\Pi$. Given the mode, the motion is linear:
constant velocity uses $F$ above, and a coordinated turn at known rate $\omega$ uses

$$
F_{\mathrm{CT}}(\omega) = \begin{bmatrix}
1 & 0 & \frac{\sin \omega\Delta t}{\omega} & -\frac{1 - \cos \omega\Delta t}{\omega} \\
0 & 1 & \frac{1 - \cos \omega\Delta t}{\omega} & \frac{\sin \omega\Delta t}{\omega} \\
0 & 0 & \cos \omega\Delta t & -\sin \omega\Delta t \\
0 & 0 & \sin \omega\Delta t & \cos \omega\Delta t
\end{bmatrix}.
$$

With the Cartesian sensor, this is a jump Markov linear system. The RBPF samples the mode sequence
$m_{0:k}$ and runs one KF per particle on $x_k$.

## Scenario

A target starts 1 km out and passes close to a radar at the origin. Its nominal track crosses the
radar's $\pm\pi$ bearing line (the negative $x$ axis) 500 m behind the radar, so the measured
bearings straddle the cut for the first part of every run. The truth starts from a draw of the
filters' prior and is driven by the process model's own noise, so the KF is exactly consistent by
construction.

| Quantity | Symbol | Value |
|---|---|---|
| Time step | $\Delta t$ | 1 s |
| Acceleration noise PSD | $\tilde q$ | 0.5 m²/s³ |
| Target speed | $\lVert v \rVert$ | 20 m/s |
| Position sensor noise | $\sigma_p$ | 10 m |
| Radar range noise | $\sigma_r$ | 10 m |
| Radar bearing noise | $\sigma_b$ | 1° |
| Start | | 1 km before the nominal closest approach |
| Nominal closest approach | | 25 m |
| Prior standard deviation | | 50 m in position, 2 m/s in velocity |
| Monte Carlo | $M$ | 500 runs of 100 steps |
| Turn rate (maneuvering variant) | $\omega_0$ | 3°/s |

The first draft of this page proposed a closest approach of about 100 m from a start about 5 km
away. Two things changed that. First, with $\sigma_r = 10$ m the EKF's linearization error only
matters within about 50 m of the radar (see [Results](#results)). Second, over a 5 km approach the
white-noise acceleration scatters the true paths by more than a kilometre ($\sigma \approx
\sqrt{\tilde q\, t^3 / 3}$), so almost no run would pass that close. From 1 km out, the realized
closest approaches still spread widely (10th, 50th and 90th percentiles of about 20, 120 and
310 m), but enough runs pass within 50 m to measure the effect.

## Metrics

Over $M$ Monte Carlo runs:

- RMSE of position and velocity
- NEES $\epsilon_k = (x_k - \hat x_k)^\top P_k^{-1} (x_k - \hat x_k)$, averaged over runs, against
  the two-sided 95 % bounds of $\chi^2_{4M}/M$
- NIS $\nu_k^\top S_k^{-1} \nu_k$ against the $\chi^2_{mM}/M$ bounds, where $m$ is the measurement
  dimension

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| Cartesian sensor | KF | `GaussianProcess`, `GaussianMeasurement` | v0.1 |
| Range-bearing radar | EKF | + `LinearizeMeasurement` | v0.1 |
| Range-bearing radar | UKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |
| Three radars, $Y_0 = 0$ | Extended information filter | + linearization | v0.2 |
| Maneuvering target | RBPF over the mode | conditionally linear given $m_k$ | v0.3 (stretch) |

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $x \in \mathbb{R}^4$ | `nalgebra::Vector4<f64>` (already a `Manifold`) |
| Constant-velocity $F$, $Q$ | `estimate_examples::tracking::constant_velocity(time_step, acceleration_density)`, a `model::LinearProcess` with a zero-column input matrix (`SMatrix<f64, 4, 0>`) |
| Cartesian sensor $H$, $R$ | `estimate_examples::tracking::position_sensor(standard_deviation)`, a `model::LinearMeasurement` |
| Range-bearing radar | `estimate_examples::tracking::Radar`, implementing `MeasurementModel` (`type Z`), `GaussianMeasurement` (`observe`, `measurement_noise`) and `LinearizeMeasurement` (analytic `observation_jacobian`) |
| Bearing wrap-around | `Z` is `RangeBearing`, a (range, `So2`) manifold whose $\boxminus$ wraps the bearing; with a plain `Vector2`, an innovation across $\pm\pi$ is wrong by $2\pi$ |
| Filter | `gaussian::Kf<Vector4<f64>>`; the same type serves as the EKF for the radar |
| Truth, NEES/NIS, CSV | the [example harness](harness.md) |

## Code

The example is `estimate-examples/examples/tracking.rs`; the models are in the
`estimate_examples::tracking` module, so the later tracking examples
([#27](https://github.com/jbrodovsky/estimate/issues/27),
[#41](https://github.com/jbrodovsky/estimate/issues/41)) import them unchanged.

```sh
cargo run -p estimate-examples --example tracking -- --figure
```

The radar's measurement space is a small hand-written manifold, $\mathbb{R} \times SO(2)$. Its
$\boxminus$ delegates the bearing to `So2`, which wraps to $(-\pi, \pi]$:

```rust
--8<-- "estimate-examples/src/tracking.rs:range_bearing"
```

The radar itself implements the three traits the EKF needs: the measurement type, $h$ and $R$, and
the analytic $H$:

```rust
--8<-- "estimate-examples/src/tracking.rs:radar"
```

The process model is a ready-made `LinearProcess`, built once and shared by both variants:

```rust
--8<-- "estimate-examples/examples/tracking.rs:models"
```

Each run drives both filters over the same truth. The KF and the EKF are the same type and make
the same calls; only the measurement model differs:

```rust
--8<-- "estimate-examples/examples/tracking.rs:filters"
```

## Results

With the defaults (seed 42, 500 runs, 100 steps):

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
KF position      8.4127   4.014 [3.756, 4.252]  91.0%        2.005 [1.829, 2.179]  95.0%       34.27
EKF radar        8.5748   4.562 [3.756, 4.252]  84.0%        2.013 [1.829, 2.179]  94.0%       34.36
```

The KF is consistent: its average NEES is 4.01 against an expected 4 ($n = 4$), and its NIS 2.01
against an expected 2. The example exits with an error if either falls inside its 95% bounds on
fewer than 80% of steps. The runtime column is a debug build; use `--release` for real timings.

### The EKF near the radar

Averaged over runs, the EKF's NEES leaves its bounds at about 43 s, when most targets pass the
radar, while the KF's stays flat:

![Run-averaged NEES of the KF and EKF against the 95% bounds](figures/tracking_nees.svg)

Binning every step of every run by its true range to the radar shows where the EKF stops being
consistent. For a consistent filter the NEES averages 4, and 1% of samples exceed the 99% quantile
of $\chi^2_4$ (13.28):

```text
  range (m)       samples   KF mean  KF >99%   EKF mean  EKF >99%
      0 to    25       124      4.23     0.0%     231.62     28.2%
     25 to    50       350      4.14     0.6%      11.89      7.1%
     50 to   100      1206      4.26     0.8%       4.79      2.3%
    100 to   200      4447      4.18     1.5%       4.03      0.9%
    200 to   500     17341      4.02     1.1%       3.97      0.8%
    500 to   inf     26532      3.97     0.9%       3.87      1.0%
```

The KF does not care where the radar is. The EKF is consistent beyond 100 m and breaks down
inside 50 m, where more than a quarter of its samples are outside the 99% bound.

This is linearization error. The EKF evaluates $h$ and $H$ at the prior mean. The bearing's
curvature is about $1/r^2$, so a prior spread of $\sigma$ across the line of sight biases the
predicted bearing by roughly $\sigma^2 / (2 r^2)$ and makes the linearized $S = H P H^\top + R$
too small. Here $\sigma$ is a few metres, so the bias is negligible at 500 m, but at 25 m it
exceeds $\sigma_b = 1°$. The update then pulls the estimate the wrong way with too much
confidence. The bias scales with $(\sigma / r)^2$, so it depends on the target's agility as well
as the geometry: in a run with $\tilde q = 0.005$ m²/s³ (a much steadier target) the effect
vanished. The UKF in [#27](https://github.com/jbrodovsky/estimate/issues/27) propagates the prior
spread through $h$ instead of linearizing it, and is compared on this scenario.

### The bearing across $\pm\pi$

Run 0's bearing innovation, as the filter computes it ($z \boxminus h(x^-)$) and as plain
subtraction of the two angles would give it:

![Bearing innovation: plain subtraction spikes by 360 degrees, the manifold difference does not](figures/tracking_bearing.svg)

While the target is behind the radar, the measured and predicted bearings sometimes fall on
opposite sides of $\pm\pi$. Plain subtraction then reports an innovation of about $360°$, which an
EKF would read as a wildly wrong measurement. On the manifold the innovation is the short way
round, a few degrees. Across all runs, the largest bearing innovation within $5°$ of $\pm\pi$ was
$9.7°$, and the example fails if it ever exceeds $90°$.

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan. *Estimation with Applications to Tracking and
  Navigation.* Wiley, 2001. (Kinematic models, NEES/NIS consistency tests.)
