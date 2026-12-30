# 2-D target tracking

A target moves in the plane at nearly constant velocity, observed by one or more sensors. This is
the linear baseline of the example suite. It is where the consistency checks (NEES, NIS) are
introduced, and the first place the same process model is reused unchanged across filters.

The page assumes you have met the Kalman filter. In brief: when the motion and the sensor are both
linear with Gaussian noise, the belief stays Gaussian and the Kalman filter (KF) computes it
exactly. When either is nonlinear, the extended Kalman filter (EKF) replaces the function by its
tangent line at the current estimate, and the unscented Kalman filter (UKF) instead pushes a small
set of sample points through the function. Both are approximations, and this example measures
where they hold. Each section below gives the model as equations first, and
[Code](#code) then shows how each equation is written as a model.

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

There is no control input, so the only thing the model is handed each step is $\Delta t$. The
model provides `GaussianProcess` (and, being linear, its own exact Jacobian $F$).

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
needs a linearization point, and while $Y$ is singular there is no mean to use, so $\bar x$ is a
coarse guess triangulated from the bearings that carries zero weight (see
[below](#three-radars-from-no-prior-the-information-filter)).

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

A filter reports an estimate $\hat x_k$ and a covariance $P_k$ that says how wrong it expects to
be. A filter is **consistent** when its actual errors are as large as $P_k$ claims. NEES (normalized
estimation error squared) tests that against the truth, which only a simulation has, and NIS
(normalized innovation squared) tests it against the measurements, which a real system has too.
Both should average their number of dimensions.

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
| Constant-velocity $F$, $Q$ | `estimate_examples::tracking::ConstantVelocity`, implementing `ProcessModel` (`type Input = f64`, the time step), `GaussianProcess` (`transition`, `process_noise`) and `LinearizeProcess` (`transition_jacobian`); or `constant_velocity(time_step, acceleration_density)`, the same model as a `model::LinearProcess` with a zero-column input matrix (`SMatrix<f64, 4, 0>`) |
| Cartesian sensor $H$, $R$ | `estimate_examples::tracking::position_sensor(standard_deviation)`, a `model::LinearMeasurement` |
| Range-bearing radar | `estimate_examples::tracking::Radar`, implementing `MeasurementModel` (`type Z`), `GaussianMeasurement` (`observe`, `measurement_noise`) and `LinearizeMeasurement` (analytic `observation_jacobian`) |
| Bearing wrap-around | `Z` is `RangeBearing`, a (range, `So2`) manifold whose $\boxminus$ wraps the bearing; with a plain `Vector2`, an innovation across $\pm\pi$ is wrong by $2\pi$ |
| Filter | `gaussian::Kf<Vector4<f64>>`; the same type serves as the EKF for the radar |
| UKF | `gaussian::Ukf<Vector4<f64>>`, on the same `ConstantVelocity` and `Radar`; it calls only `GaussianProcess` and `GaussianMeasurement` |
| Information form, $Y_0 = 0$ | `gaussian::InformationFilter<f64, U4>` from `Information::new(Vector4::zeros(), Matrix4::zeros())` |
| One radar's $(H_j^\top R_j^{-1} H_j, \dots)$ | `gaussian::InformationContribution::from_measurement(radar, z, linearization_point)`, summed with `combined` and added with `InformationFilter::fuse` |
| Truth, NEES/NIS, CSV | the [example harness](harness.md) |

## Code

The example is `estimate-examples/examples/tracking.rs`; the models are in the
`estimate_examples::tracking` module, so the later tracking examples
([the UKF and the information filter](#the-ukf-through-the-close-pass), #27, and
[the RBPF](#maneuvering-target-with-the-rbpf), #41) import them unchanged.

```sh
cargo run -p estimate-examples --example tracking -- --figure
```

Each model is a struct holding its parameters, a base trait that names its types, and one
capability trait per thing a filter may ask of it. [Models](../concepts/models.md) explains why
they are layered that way; this section is the code for each.

A tracking state always has four entries, so the state is a stack-allocated `Vector4<f64>`, its size
is checked by the compiler, and the code works under `no_std`. See
[Dimensions are part of the type](../concepts/models.md#dimensions-are-part-of-the-type).

### The process model

The motion is linear, so there are two ways to write it. The first is by hand, which is what a
nonlinear model would need. `ProcessModel` names the input, here the time step $\Delta t$.
`GaussianProcess` is the model itself: `transition` is $f(x, \Delta t) = F x$ and `process_noise`
is $Q(\Delta t)$, both from [the process model above](#process-model). `LinearizeProcess` gives
the EKF its Jacobian, which for a linear model is $F$ itself:

```rust
--8<-- "estimate-examples/src/tracking.rs:constant_velocity"
```

`transition` returns the noise-free prediction. The noise is never added by the model; it is
described by $Q$, and the filter adds $Q$ to its covariance in `predict`.

The second way is to hand the matrices to the library. `model::LinearProcess` implements the same
three traits from $F$, an input matrix and $Q$, for a fixed $\Delta t$:

```rust
--8<-- "estimate-examples/src/tracking.rs:linear_process"
```

The two are the same model, and the module's tests check that they agree. This example uses the
hand-written one. The [information filter](#three-radars-from-no-prior-the-information-filter)
and [RBPF](#maneuvering-target-with-the-rbpf) variants use the `LinearProcess`.

### The position sensor

The Cartesian sensor is linear too, and here the ready-made type is all that is needed:
`model::LinearMeasurement` from $H$ and $R$.

```rust
--8<-- "estimate-examples/src/tracking.rs:position_sensor"
```

### The radar

The radar is nonlinear, so its traits are written by hand. Its measurement is a range and a
bearing, and a bearing is an angle: $179°$ and $-179°$ are $2°$ apart, not $358°$. The measurement
type therefore cannot be a plain `Vector2`. It is a small hand-written manifold,
$\mathbb{R} \times SO(2)$, whose $\boxminus$ delegates the bearing to `So2`, which wraps to
$(-\pi, \pi]$:

```rust
--8<-- "estimate-examples/src/tracking.rs:range_bearing"
```

The radar itself implements the three traits the EKF needs. `MeasurementModel` names the
measurement type. `GaussianMeasurement` is $h$ and $R$ from
[the radar model above](#range-bearing-radar). `LinearizeMeasurement` is the analytic $H$;
leaving that impl empty would use finite differences instead:

```rust
--8<-- "estimate-examples/src/tracking.rs:radar"
```

`observation_jacobian` is the one model method that returns a `Result`. The bearing is undefined
at the radar itself, and the model reports that as an error rather than returning a NaN.

### Building the models

The example builds the three models once, from the [scenario](#scenario)'s constants:

```rust
--8<-- "estimate-examples/examples/tracking.rs:models"
```

### The filters

Each run drives two filters over the same truth. Recall the Kalman filter's two steps:

$$
\begin{aligned}
\text{predict:}\quad & x^- = f(x, u), \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & y = z \boxminus h(x^-), \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& x = x^- \boxplus K y, \qquad P = (I - K H) P^- (I - K H)^\top + K R K^\top
\end{aligned}
$$

`predict` takes a process model and its input and calls `transition`, `process_noise` and
`transition_jacobian`. `update` takes a measurement model and a reading and calls `observe`,
`measurement_noise` and `observation_jacobian`. Nothing in the filter is specific to tracking.
The KF and the EKF are the same type and make the same calls; only the measurement model handed
to `update` differs:

```rust
--8<-- "estimate-examples/examples/tracking.rs:filters"
```

`update` returns a report with the innovation $y$, the NIS $y^\top S^{-1} y$ and the
log-likelihood of the reading, which the example passes to the harness for the consistency checks.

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
vanished. The [UKF below](#the-ukf-through-the-close-pass) propagates the prior spread through
$h$ instead of linearizing it, on this same data.

### The bearing across $\pm\pi$

Run 0's bearing innovation, as the filter computes it ($z \boxminus h(x^-)$) and as plain
subtraction of the two angles would give it:

![Bearing innovation: plain subtraction spikes by 360 degrees, the manifold difference does not](figures/tracking_bearing.svg)

While the target is behind the radar, the measured and predicted bearings sometimes fall on
opposite sides of $\pm\pi$. Plain subtraction then reports an innovation of about $360°$, which an
EKF would read as a wildly wrong measurement. On the manifold the innovation is the short way
round, a few degrees. Across all runs, the largest bearing innovation within $5°$ of $\pm\pi$ was
$9.7°$, and the example fails if it ever exceeds $90°$.

## The UKF through the close pass

Issue: [#27](https://github.com/jbrodovsky/estimate/issues/27). The radar scenario
[above](#scenario), unchanged: the same seed, the same truth and the same radar echoes, with a UKF
beside the EKF. Both filters are handed `ConstantVelocity` and `Radar` exactly as the EKF was.

```sh
cargo run --release -p estimate-examples --example tracking_ukf -- --figure
```

### The unscented Kalman filter

The EKF handles a nonlinear $h$ by replacing it with its tangent line at the mean. The UKF keeps
$h$ as it is and represents the belief by a few points instead. For an $n$-dimensional state it
picks $2n + 1$ **sigma points**: the mean, and a pair either side of it along each column of a
square root of $P$,

$$
\mathcal{X}_0 = x, \qquad
\mathcal{X}_{\pm i} = x \boxplus \left(\pm\sqrt{(n + \lambda) P}\right)_i, \quad i = 1, \dots, n .
$$

It sends every point through the model and takes the weighted mean and covariance of what comes
out as the new belief:

$$
\begin{aligned}
\text{predict:}\quad & \mathcal{Y}_i = f(\mathcal{X}_i, u), \qquad
  x^- = \operatorname{mean} \{ \mathcal{Y}_i \}, \qquad
  P^- = \sum_i w_i (\mathcal{Y}_i \boxminus x^-)(\mathcal{Y}_i \boxminus x^-)^\top + Q \\
\text{update:}\quad & \mathcal{Z}_i = h(\mathcal{X}^-_i), \qquad
  \hat z = \operatorname{mean} \{ \mathcal{Z}_i \}, \qquad
  S = \sum_i w_i (\mathcal{Z}_i \boxminus \hat z)(\mathcal{Z}_i \boxminus \hat z)^\top + R \\
& P_{xz} = \sum_i w_i (\mathcal{X}^-_i \boxminus x^-)(\mathcal{Z}_i \boxminus \hat z)^\top, \qquad
  K = P_{xz} S^{-1} \\
& x = x^- \boxplus K (z \boxminus \hat z), \qquad P = P^- - K S K^\top
\end{aligned}
$$

The last line is the Kalman update. What changed is where $\hat z$, $S$ and the cross-covariance
$P_{xz}$ come from. They are sample statistics of the sigma points, where the EKF used $h(x^-)$,
$H P^- H^\top + R$ and $P^- H^\top$. The weights $w_i$ and the spread $\lambda$ are fixed by the
filter's scaling parameters. No derivative appears anywhere.

### What the UKF asks of the models

No model is written for the UKF. The equations above use four things from the models, and each is
a trait method that [the code above](#code) already implements:

| In the equations | Trait method | Called | Written in |
|---|---|---|---|
| $f(\mathcal{X}_i, u)$ | `GaussianProcess::transition` | once per sigma point | [The process model](#the-process-model) |
| $Q$ | `GaussianProcess::process_noise` | once per prediction | [The process model](#the-process-model) |
| $h(\mathcal{X}_i)$ | `GaussianMeasurement::observe` | once per sigma point | [The radar](#the-radar) |
| $R$ | `GaussianMeasurement::measurement_noise` | once per update | [The radar](#the-radar) |
| $\boxminus$ on a range and bearing | `Manifold::boxminus` of `RangeBearing` | to average the $\mathcal{Z}_i$ and to take the innovation | [The radar](#the-radar) |

The base traits are used too, by the compiler: `ProcessModel::Input` is the type of the $u$ that
`predict` accepts, and `MeasurementModel::Z` is the type of the $z$ that `update` accepts.

`LinearizeProcess` and `LinearizeMeasurement` are not in the table. The UKF's `predict` and
`update` do not require them, so the radar's analytic Jacobian goes unused here. A model with no
Jacobian impl at all would run in the UKF, and handing it to the EKF would be a compile error.
That is what declaring capabilities as separate traits buys; [Models](../concepts/models.md)
gives the reasoning.

The example builds the models with the calls `tracking` makes. The position sensor is built only
so that the simulator draws the same random numbers as that example:

```rust
--8<-- "estimate-examples/examples/tracking_ukf.rs:models"
```

The two filters differ only in type. `Ekf<X>` is the `Kf<X>` above under its other name. Each
step makes the same two calls on each filter, with the same models and the same echo:

```rust
--8<-- "estimate-examples/examples/tracking_ukf.rs:filters"
```

The UKF averages its sigma points' predicted measurements on $\mathbb{R} \times SO(2)$ with
$\boxminus$, so its bearing innovation $z \boxminus \hat z$ wraps across $\pm\pi$ just as the EKF's
does. Both `update` calls return the same report type, so the scoring code does not know which
filter it is scoring.

### Results

With the defaults (seed 42, 500 runs, 100 steps), in a release build:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF radar        8.5748   4.562 [3.756, 4.252]  84.0%        2.013 [1.829, 2.179]  94.0%       0.27
UKF radar        8.5687   3.934 [3.756, 4.252]  93.0%        2.000 [1.829, 2.179]  97.0%       1.90
```

The EKF row is the one in [Results](#results) above, digit for digit apart from the runtime. The
example draws its random numbers in the same order as `tracking`, position fixes included, so
both filters see that example's data. Over a whole run the two are equally accurate, because the
close pass is a few steps out of a hundred. But the UKF is consistent where the EKF is not: its
NEES averages 3.93 against 4 and is inside its bounds on 93% of steps, against 84% for the EKF.
The example fails if the UKF's NEES or NIS is inside its bounds on fewer than 80% of steps.

On a log scale, the EKF's run-averaged NEES leaves its bounds as the targets pass the radar, and
the UKF's barely moves:

![Run-averaged NEES of the EKF and the UKF, on a log scale, against the 95% bounds](figures/tracking_ukf_nees.svg)

By true range to the radar, over every step of every run:

```text
  range (m)       samples   EKF NEES  EKF >99%  EKF RMSE   UKF NEES  UKF >99%  UKF RMSE
      0 to    25       124     231.62     28.2%      4.20       7.71      5.6%      3.28
     25 to    50       350      11.89      7.1%      4.18       4.48      2.6%      4.05
     50 to   100      1206       4.79      2.3%      5.30       4.24      1.6%      5.26
    100 to   200      4447       4.03      0.9%      5.81       4.00      0.8%      5.78
    200 to   500     17341       3.97      0.8%      6.73       3.97      0.8%      6.73
    500 to   inf     26532       3.87      1.0%      9.60       3.86      1.0%      9.60
```

The NEES columns are the mean (4 if consistent) and the share of samples above the 99% quantile
of $\chi^2_4$ (1% if consistent); the RMSE is of position only, in metres. Beyond 100 m the two
filters are nearly indistinguishable. Inside 50 m the EKF's mean NEES is 12 to 232, and the UKF's
stays within a factor of two of 4. The UKF is also more accurate there: 3.3 m of position error
inside 25 m, against 4.2 m.

![Mean NEES of the EKF and the UKF in 10 m bins of true range, on a log scale](figures/tracking_ukf_range.svg)

**Why.** The EKF evaluates $h$ and $H$ at the prior mean alone. It predicts the bearing *of* the
mean rather than the mean bearing, and its $S = H P H^\top + R$ counts only the linear part of the
prior spread. Near the radar both errors grow like $(\sigma / r)^2$, as
[above](#the-ekf-near-the-radar). The UKF instead sends $2n + 1 = 9$ sigma points through $h$
itself: the prior mean $\bar x$ and $\bar x \boxplus \pm\sqrt{n + \lambda}\, L_i$ for each column
$L_i$ of a square root of $P$. The defaults $\alpha = 1$, $\kappa = 0$ give $\lambda = 0$, so the
points sit two standard deviations out. It takes $\hat z$ and $S$ from their images. The
predicted bearing then includes the curvature's bias, and $S$ includes the spread the curvature
adds. The unscented transform is accurate to second order in the prior spread where
linearization is first order, and here that is the term that matters.

**Where it stops.** Second order is not enough right next to the radar. Inside 25 m the UKF's mean
NEES is 7.7 and 5.6% of its samples are above the 99% bound. Inside 10 m (18 samples in 500
runs) its NEES averages about 20, against about 1500 for the EKF. There the sigma points, $2\sigma$
out with $\sigma$ about 3 m, span tens of degrees of bearing, and for the closest samples they lie
on both sides of the radar. No Gaussian describes that well; a particle filter would.

**Cost.** The UKF costs about seven times the EKF per step here, 1.9 µs against 0.27 µs. It
factors $P$, moves nine sigma points through the process and the radar, and averages their
bearings on $SO(2)$, where the EKF evaluates $F$ and $H$ once each.

## Three radars from no prior: the information filter

Issue: [#27](https://github.com/jbrodovsky/estimate/issues/27). This is the
[model above](#three-radars-unknown-start-information-filter). Three radars, at
$s_1 = (-2, 1)$ km, $s_2 = (2, 1)$ km and $s_3 = (0, -1.5)$ km, scan a target once a second. Each is
the `Radar` above, with the same noise ($\sigma_r = 10$ m, $\sigma_b = 1°$). The target moves with
the same `constant_velocity` model. It starts near $(-1, 0)$ km heading east at about 20 m/s (with
standard deviations of 50 m and 2 m/s), but the filter is told none of this: it starts from
$Y_0 = 0$, $y_0 = 0$. The radars
stay about 1 km or more from the track, so no close pass muddies the linearization; near a radar
the EIF would have the EKF's problem above. Monte Carlo: 500 runs of 100 scans, seed 42.

```sh
cargo run --release -p estimate-examples --example tracking_eif -- --figure
```

![The three radars, run 0's true track, its EIF estimate and the triangulated guesses](figures/tracking_eif_geometry.svg)

### Code

**The information form.** A Kalman filter carries a Gaussian as its mean $\hat x$ and covariance
$P$. An information filter carries the same Gaussian as the information matrix $Y = P^{-1}$ and
the information vector $y = Y \hat x$. Two things follow. Knowing nothing is $Y = 0$, an ordinary
matrix, where the covariance form would need an infinite $P$. And the measurement update, which in
covariance form goes through the gain $K$, becomes an addition: each sensor adds
$H^\top R^{-1} H$ to $Y$ and a matching vector to $y$, as in
[the model above](#three-radars-unknown-start-information-filter). A sum can be taken in any
order and in pieces, which is why this form is used to fuse sensors. The costs are a harder
prediction step, and that the mean has to be solved for, $\hat x = Y^{-1} y$, whenever it is
wanted. The *extended* information filter (EIF) is the same filter for a nonlinear $h$. Like the
EKF, it replaces $h$ by its tangent at a linearization point $\bar x$.

**The models.** None is new:

```rust
--8<-- "estimate-examples/examples/tracking_eif.rs:models"
```

`constant_velocity` returns the library's `LinearProcess`, built from $F$ and $Q$
[above](#the-process-model). That type implements `ProcessModel`, `GaussianProcess` and
`LinearizeProcess` from its matrices. The filter's `predict` calls `transition_jacobian` for $F$,
`process_noise` for $Q$ and `transition` for $f(\bar x)$.
The hand-written `ConstantVelocity` implements the same traits and would serve as well. Each radar
is the `Radar` [above](#the-radar): one struct, three values that differ in `position`. The fused
update calls `observe` for $h_j$, `observation_jacobian` for $H_j$ and `measurement_noise` for
$R_j$. So the EIF asks a model for exactly what the EKF asks, the `Gaussian*` and `Linearize*`
capabilities, and a model that runs in one runs in the other.

**The filter** starts from nothing. The covariance form would need $P_0 = \infty$; a large finite
$P_0$ is the usual stand-in, but that is still a prior, centred on a guess.

```rust
--8<-- "estimate-examples/examples/tracking_eif.rs:filter"
```

**The linearization point.** The EIF linearizes each radar at a point $\bar x$, normally the prior
mean $(Y^-)^{-1} y^-$. For the first two scans there is none. Before the first, $Y^- = 0$. Before
the second, $Y^-$ holds the first scan's position, predicted through $F$, but nothing about the
velocity, because a radar sees position only. For those two scans the radars are linearized at a
coarse guess triangulated from that scan's bearings:

```rust
--8<-- "estimate-examples/examples/tracking_eif.rs:triangulate"
```

The guess carries zero weight: it is where $h_j$ and $H_j$ are evaluated, and nothing more. It
adds nothing to $Y$, and as long as it is close enough for the linearization to hold, the
estimate does not depend on it. Here it is 61 m off (RMS) at 1 km or more from the radars, close
enough. It does have to be a real guess, though. While it has no mean, the library's
`InformationFilter` linearizes at the origin, which is exact for linear models but here about
1 km from the target. In a modified run that linearized there, the first estimate was about
150 m off rather than 12 m, and the mean NEES was 38.

**One scan.** The filter first predicts to the scan's time, which works on a singular $Y$. Each
radar's contribution is then computed on its own with `InformationContribution::from_measurement`,
all at the same $\bar x$, as a node beside each radar would compute and send it:

$$
\Delta Y_j = H_j^\top R_j^{-1} H_j, \qquad
\Delta y_j = H_j^\top R_j^{-1} \left[ \left(z^{(j)} \boxminus h_j(\bar x)\right) + H_j \bar x \right]
$$

`from_measurement` is where the radar's trait methods are called: it takes any model with
`GaussianMeasurement` and `LinearizeMeasurement`, a reading and a point. The three contributions
are summed with `combined` and fused once:

```rust
--8<-- "estimate-examples/examples/tracking_eif.rs:scan"
```

**Scoring.** A mean and a covariance exist only once $Y$ is positive definite, after the second
scan, so nothing asks for either before then:

```rust
--8<-- "estimate-examples/examples/tracking_eif.rs:score"
```

**The sum against sequential updates.** Every scan, the example also applies the three radars one
at a time, through the ordinary `Update`, to a copy of the filter as it was before the fused
update, and fails if the two disagree beyond rounding. For that to be the same update, each radar
is first written as the linear sensor it is at $\bar x$:

```rust
--8<-- "estimate-examples/examples/tracking_eif.rs:linearized"
```

This is a model built at run time from another model. $H_j$ comes from the radar's
`observation_jacobian` and $R_j$ from its `measurement_noise`, and `LinearMeasurement::new` turns
the two matrices into a model with every Gaussian capability. No trait is implemented by hand.

The filter's own `update` on each radar in turn is not the same thing. It linearizes each radar at
the mean the previous one left, so the radars no longer share $\bar x$. The sum rule, and with it
decentralized fusion, needs every node to linearize at the same point.

### Results

With the defaults (seed 42, 500 runs, 100 scans), in a release build:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EIF 3 radars     7.4580   4.000 [3.756, 4.252]  99.0%       -                                  1.23

Run 0, after each of the first scans (Y starts at 0):
  scan 1: Y has rank 2; position sd 8.3 m from its position block, velocity information 0.0e0: no mean or covariance yet
  scan 2: Y has rank 4; position sd 8.3 m, velocity sd 11.8 m/s
Over every run: the triangulated guesses are 61.2 m off (RMS); the first estimate, after scan 2, is 11.7 m off

largest relative difference between the summed and the sequential updates: 2.8e-16
largest shift if the filter's own update relinearizes between radars instead: 0.70 m
```

**The sum equals the sequential updates.** Over every scan of every run, the summed contributions
and the three sequential updates agree to $2.8 \times 10^{-16}$, relative: a unit or two in the
last place. The example fails above $10^{-10}$. Had each scan used the filter's own update radar by
radar instead, the position would have moved by up to 0.70 m. That is small against a 5 m
standard deviation, but it is not rounding: it is the second-order effect of moving $\bar x$
between radars.

**Consistent from the first estimate.** The NEES averages 4.000 against 4, inside its 95% bounds on
99% of the 99 scans that have a covariance (the first has none). `InformationReport` carries the
log-likelihood rather than the innovation, so there is no NIS column. The example fails if the
NEES is inside its bounds on fewer than 80% of scans.

![Run-averaged NEES of the EIF against the 95% bounds, from the second scan](figures/tracking_eif_nees.svg)

**From nothing.** After one scan $Y$ has rank 2. Its position block alone gives a standard
deviation of 8.3 m per axis, while its velocity block is exactly zero: the filter knows where the
target is and nothing about where it is going. `Information::mean()` returns
`NotPositiveDefinite` here rather than invent a velocity. The second scan, after a prediction,
makes $Y$ positive definite, with a velocity standard deviation of 11.8 m/s: two positions 1 s
apart, each good to about 8 m. Over every run that first estimate is 11.7 m off, RMS, which is
$\sqrt 2 \times 8.3$ m for two axes, so it is consistent from the start. From there the
information builds up, faster for the velocity than for the position:

![Run 0's standard deviations of position and velocity, per axis, from the second scan](figures/tracking_eif_deviation.svg)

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

**The Rao-Blackwellized particle filter.** A particle filter represents the belief by weighted
samples of the whole state. That copes with any model, but the number of particles it needs grows
quickly with the dimension. Here most of the state does not need sampling. If the mode sequence
were known, the model would be linear and Gaussian, and a Kalman filter would be exact. So the
RBPF samples only the mode, and attaches a Kalman filter to each sample:

$$
p(m_{0:k}, x_k \mid z_{1:k}) =
\underbrace{p(x_k \mid m_{0:k}, z_{1:k})}_{\text{one KF per particle}}\;
\underbrace{p(m_{0:k} \mid z_{1:k})}_{\text{the particles}} .
$$

Each step, every particle $i$ draws its next mode from its row of $\Pi$. Its KF predicts with
$F(m^i_k)$ and updates on $z_k$. The particle's weight is then multiplied by how well its KF
predicted the measurement,

$$
w^i_k \propto w^i_{k-1}\; \mathcal{N}\!\left(z_k;\ H \hat x^{i-}_k,\ S^i_k\right),
$$

so particles whose mode history explains the data gain weight, and resampling replaces the rest.
The library calls the sampled part $x^n$ and the linear part $x^l$; here $x^n = m$ and $x^l = x$.

**What the RBPF asks of a model.** A conditionally linear model describes the pair
$(x^n, x^l)$, so its base trait is `ProcessModel<(Mode, Vector4<f64>)>`. Its capability is
neither `GaussianProcess` nor `SampleProcess` but a third, with a little of each: a random draw
for the sampled part and matrices for the linear part.

| Math | Trait method | In this example |
|---|---|---|
| draw the sampled part, $m_{k+1} \sim \Pi_{m_k, \cdot}$ | `ConditionallyLinearProcess::nonlinear_step` | a row of $\Pi$ and one uniform draw |
| how $x^n$ depends on $x^l$ | `type Coupling` and `couple` | not at all: dimension zero, `U0` |
| $x^l_{k+1} = A^l x^l_k + f^l + w^l$, $w^l \sim \mathcal{N}(0, Q^l)$ | `linear_step`, returning `LinearStep { transition, offset, noise }` | $F(m_{k+1})$, $0$, $Q$ |
| $z = h(x^n) \boxplus (C x^l + e)$, $e \sim \mathcal{N}(0, R)$ | `ConditionallyLinearMeasurement::linear_observation`, returning `LinearObservation { offset, matrix, noise }` | $0$, $H$, $R$ |

The RBPF's `predict` calls `nonlinear_step`, `couple` and `linear_step` once per particle, and its
`update` calls `linear_observation` once per particle. The constant-velocity model and the
position sensor are the `LinearProcess` and `LinearMeasurement` [above](#the-process-model),
unchanged. The models below are written in the example file, because only this variant needs
them.

**The mode** is the sampled state. It is a plain enum, with no manifold structure: the RBPF never
averages or differentiates it.

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:mode"
```

Its Markov chain is two methods on the enum, a row of $\Pi$ and a draw from that row:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:mode_chain"
```

**The process model.** The struct holds one transition matrix per mode and the shared $Q$. The
base trait declares it a process on the pair, with no input. `nonlinear_step` draws the next mode
with the generator the filter passes in, so the model holds no random state of its own.
`linear_step` hands each particle's KF the transition for the mode it just drew:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:maneuvering"
```

The constructor reads $F(\mathrm{CV})$ and $Q$ out of the linear model through its
`transition_jacobian` and `process_noise`, and adds the two turns:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:maneuvering_new"
```

The turn matrix is $F_{\mathrm{CT}}(\omega)$ from
[the model above](#maneuvering-target-rbpf-stretch), written out:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:turn"
```

**The measurement model.** The position sensor reads $z = H x + v$ whatever the mode. It becomes
a conditionally linear measurement by a wrapper that reads its $H$ and $R$ through the
linearization traits and reports $h(x^n) = 0$:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:sensor"
```

**Building the models:**

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:models"
```

**The filters** all start from the same prior. A particle is a mode paired with a KF on $x$, and
the RBPF is built from a vector of them and its own random number generator:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:filters"
```

**One step.** The RBPF predicts and updates like any other filter. Its point estimate is the
moment-matched mixture of the particles' KFs, and the mode probabilities are the particles'
weights summed by mode:

```rust
--8<-- "estimate-examples/examples/tracking_rbpf.rs:step"
```

The three Kalman filters run on the same fixes with `predict` and `update` as in
[The filters](#the-filters) above. They differ only in the process model each is handed.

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

## Two trackers that share estimates

Two trackers follow the same target, each with its own sensor: one reads the position to 10 m along $x$
and 50 m along $y$, the other the reverse. After every reading they send each other their estimates.
Those estimates share errors: the target's accelerations, which neither tracker knows, and all that they
told each other before. How much they share isn't known to either.

The tempting way is to use the other's estimate like a measurement of the whole state, with its covariance
as the noise. That counts the shared part again on every exchange. [Covariance
intersection](../filters/kalman.md#estimates-from-another-filter) doesn't need to know what is shared:

```rust
--8<-- "estimate-examples/examples/tracking_shared.rs:exchange"
```

```sh
cargo run --release -p estimate-examples --example tracking_shared -- --figure
```

With the defaults (seed 150, 100 runs of 100 steps), for the first tracker:

| | RMSE | mean NEES (4 if consistent) |
|---|---|---|
| one filter with both sensors | 8.2 | 3.8 |
| alone, no exchange | 21.4 | 3.9 |
| exchange, fused as independent | 49.6 | 2400 |
| exchange, `intersect` | 8.4 | 2.8 |

The RMSE is over the whole state, metres and metres per second together.

![Run-averaged NEES of the three ways, on a logarithmic scale](figures/tracking_shared_nees.svg)

Fused as independent, the estimate is worse than with no exchange at all: within seconds the filters are so
sure of themselves that they ignore their sensors. With intersection the tracker is nearly as good as one
filter with both sensors. Its NEES is below the bounds: it claims less than it could, which is the price of
not knowing the correlation.

## Three sensors, one of which drifts

A [federated filter](../filters/federated.md#worked-example) keeps a local filter for each of three sensors. When one of them
drifts and is taken out, the estimate is right at once, where one filter with all three sensors needs ten seconds to forget
the drift. The example is `tracking_federated`, and its page has the numbers.

## References

- S. J. Julier, J. K. Uhlmann. A non-divergent estimation algorithm in the presence of unknown
  correlations. *American Control Conference*, 1997. (Covariance intersection.)

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan. *Estimation with Applications to Tracking and
  Navigation.* Wiley, 2001. (Kinematic models, NEES/NIS consistency tests.)
- A. Doucet, N. J. Gordon, V. Krishnamurthy. Particle filters for state estimation of jump Markov
  linear systems. *IEEE Transactions on Signal Processing* 49(3), 2001. (The RBPF for switching
  linear models.)
