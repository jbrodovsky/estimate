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

## Maneuvering target with the RBPF

Issue: [#41](https://github.com/jbrodovsky/estimate/issues/41). The target now switches between
constant velocity and coordinated turns at $\pm\omega_0$, as in
[the model above](#maneuvering-target-rbpf-stretch). The RBPF samples the mode and runs one KF
per particle on $x \in \mathbb{R}^4$. The constant-velocity model and the position sensor are the
ones above, unchanged; only the turn matrix $F_{\mathrm{CT}}$ and the mode chain are new.

```sh
cargo run --release -p estimate-examples --example tracking_rbpf -- --figure
```

### Scenario

The radar plays no part here. Two things differ from the scenario above. The target starts at the
origin flying east, and within a mode it is much steadier: $\tilde q = 0.01$ m²/s³ in place of
0.5. A real maneuvering target holds its course and then turns, so the mode switches carry the
maneuvers and the noise carries only small deviations from them.

| Quantity | Symbol | Value |
|---|---|---|
| Acceleration noise PSD within a mode | $\tilde q$ | 0.01 m²/s³ |
| Turn rate | $\omega_0$ | 3°/s |
| Stay straight, per step | $\Pi_{\mathrm{CV},\mathrm{CV}}$ | 0.95 (mean straight stretch 20 s) |
| Keep turning, per step | $\Pi_{\mathrm{CT},\mathrm{CT}}$ | 0.92 (mean turn 12.5 s, about 37°) |
| Particles | $N$ | 200 |
| Monte Carlo | $M$ | 200 runs of 100 steps |

Leaving constant velocity, the target turns either way with equal probability; a turn always ends
in constant velocity. The true mode follows this chain, and the truth is driven by each mode's
own linear model and noise, so the RBPF's model is exact. At 20 m/s, a 3°/s turn is a lateral
acceleration of about 1 m/s².

Four filters run on the same data:

- **RBPF**: modes sampled from $\Pi$ (the prior proposal), one KF per particle.
- **KF, constant velocity**: the v0.1 model at the target's $\tilde q$. It cannot represent a turn.
- **KF, inflated noise**: the same model at $\tilde q = 1$ m²/s³, enough to absorb a turn's
  acceleration as noise. This is the usual engineering fix.
- **KF, true mode**: given the true mode at every step, so its error is the lower bound for any
  filter here.

### Code

The mode is the RBPF's sampled part $x^n$ and the kinematic state its linear part $x^l$. The mode
never depends on $x$, so the coupling has dimension zero, and `linear_step` hands each particle's
KF the transition for the mode it just drew:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:maneuvering"
```

The v0.1 position sensor becomes a conditionally linear measurement by reading its $H$ and $R$
through the linearization traits, with $h(x^n) = 0$:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:sensor"
```

The models, and the filters, all starting from the same prior:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:models"
```

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:filters"
```

Each step, the RBPF predicts and updates like any other filter. Its point estimate is the
moment-matched mixture of the particles' KFs, and the mode probabilities are the particles'
weights summed by mode:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:step"
```

### Results

With the defaults (seed 42, 200 runs, 100 steps), in a release build:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
RBPF             7.6934   4.204 [3.618, 4.401]  83.0%       -                                  59.70
KF CV           34.8112  303.629 [3.618, 4.401]   4.0%      15.052 [1.732, 2.287]   8.0%       0.20
KF CV inflated   9.3129   3.621 [3.618, 4.401]  51.0%        2.043 [1.732, 2.287]  93.0%       0.20
KF true mode     5.9168   3.982 [3.618, 4.401]  90.0%        1.967 [1.732, 2.287]  96.0%       0.20

position error (m)    RMSE straight   RMSE turning   largest in a turn
  RBPF                        7.11           7.89      27.6
  KF CV                      29.47          42.24     108.3
  KF CV inflated              8.18          10.11      30.1
  KF true mode                6.02           5.48      24.7

RBPF mode: mean probability of the true mode 0.615; most probable mode correct on 73.6% of steps (87.9% straight, 45.3% turning)
RBPF turns: 261 of 262 turns lasting at least 10 s detected (99.6%); median delay 6 s after onset
```

The RBPF's NEES is computed from the mixture's mean and covariance; it has no single innovation,
so it has no NIS. The example exits with an error if the RBPF's or the mode-matched KF's NEES is
inside its 95% bounds on fewer than 80% of steps, if the RBPF is not more accurate than the
constant-velocity KF in the turns, if its most probable mode is right on fewer than 70% of steps,
or if it detects fewer than 80% of the turns lasting at least 10 s.

**The constant-velocity KF loses the target in every turn.** Its NEES averages 300 against an
expected 4. After each turn it is off by tens of metres, up to 108 m, and only recovers slowly,
because at the target's own $\tilde q$ it trusts its prediction far more than a 10 m sensor.

**Inflating the noise fixes the divergence at a price.** At $\tilde q = 1$ m²/s³ the KF is safe in
turns (10.1 m RMSE) but needlessly loose on the straight stretches, where its NEES sits at the
bottom of its bounds: its covariance is too large most of the time.

**The RBPF gets close to the filter that knows the mode.** It is more accurate than the inflated
KF both straight (7.1 against 8.2 m) and turning (7.9 against 10.1 m), and it is consistent: its
mixture NEES averages 4.2 against 4. It cannot match the mode-matched KF (5.9 m), because it has to
learn the mode from the data, and that takes a few seconds:

![RBPF mode probabilities in run 0, with the true turns shaded](figures/tracking_rbpf_modes.svg)

A 3°/s turn moves the target off a straight line by only about $\tfrac12 a t^2 \approx t^2/2$
metres after $t$ seconds, against a 10 m sensor. So the posterior probability of the turn passes
0.5 a median of 6 s after the turn begins, and the most probable mode is right on only 45% of
turning steps. Short turns are often over before they are seen; of the turns that last at least
10 s, the RBPF detects all but one. While the mode is uncertain, the mixture covers both
hypotheses, so the error stays bounded:

![Position error in run 0 for the four filters, with turns shaded](figures/tracking_rbpf_error.svg)

Each particle's KF is cheap, so the RBPF costs about 60 µs per step with 200 particles, against
0.2 µs for one KF. The mode-conditioned KF bank is also what an interacting multiple model (IMM)
filter runs, with three KFs merged deterministically instead of 200 sampled; IMM is not in the
library.

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan. *Estimation with Applications to Tracking and
  Navigation.* Wiley, 2001. (Kinematic models, NEES/NIS consistency tests.)
- A. Doucet, N. J. Gordon, V. Krishnamurthy. Particle filters for state estimation of jump Markov
  linear systems. *IEEE Transactions on Signal Processing* 49(3), 2001. (The RBPF for switching
  linear models.)
