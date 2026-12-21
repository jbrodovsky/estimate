# Attitude estimation (AHRS) on SO(3)

Estimate the 3-D orientation of a rigid body from a gyroscope, corrected by an accelerometer
(which way is down) and a magnetometer (which way is north). The example covers both perturbation
conventions on SO(3), and how the choice changes the Jacobians.

The page assumes you have met the extended Kalman filter (EKF). One idea is added to it. A
rotation is not a vector: it has three degrees of freedom, it is stored as a unit quaternion of
four numbers, and two rotations cannot be added or subtracted. So the filter keeps its estimate as
a rotation and its *error* as an ordinary 3-vector $\delta$, a small rotation about the estimate.
Two operations connect them. $R \boxplus \delta$ applies the small rotation $\delta$ to $R$, and
$R_1 \boxminus R_2$ is the small rotation that separates two rotations. The covariance $P$ is a
$3 \times 3$ matrix over $\delta$. With those, the EKF's equations stand as they are, with
$\boxplus$ where the vector form adds and $\boxminus$ where it subtracts.
[Manifolds](../concepts/manifolds.md) covers the idea in general. Each section below gives the
model as equations first, and [Code](#code) then shows how each equation is written as a model.

Issues: [#25](https://github.com/jbrodovsky/estimate/issues/25) (EKF),
[#31](https://github.com/jbrodovsky/estimate/issues/31) (UKF)

## State

$$
x = R \in SO(3), \qquad \text{tangent space } \mathbb{R}^3,
$$

stored as a unit quaternion $q$, with $R = R(q)$ rotating body to world. The world frame is
East-North-Up. Both perturbation sides are implemented, as a type parameter:

$$
\begin{aligned}
\text{right (local, body frame):}\quad & R \boxplus \delta = R \operatorname{Exp}(\delta), \\
\text{left (global, world frame):}\quad & R \boxplus \delta = \operatorname{Exp}(\delta) R.
\end{aligned}
$$

$q$ and $-q$ are the same rotation. $\boxminus$ picks the representative with non-negative scalar
part before taking $\operatorname{Log}$, so $\lVert y \boxminus x \rVert \in [0, \pi]$ is always the
shorter way round. The scenario includes a rotation through $\pi$ to exercise this.

## Process model

The gyroscope measures body angular rate with white noise, $\tilde\omega = \omega + n_g$, with
$n_g$ of spectral density $\sigma_g^2$. Over a step $\Delta t$:

$$
R_{k+1} = f(R_k, \tilde\omega_k) = R_k \operatorname{Exp}(\tilde\omega_k \Delta t), \qquad
Q \approx \sigma_g^2\, \Delta t\, I_3.
$$

The Jacobian depends on the perturbation side:

$$
\begin{aligned}
\text{right:}\quad & f(R \operatorname{Exp}(\delta)) = R \operatorname{Exp}(\tilde\omega\Delta t) \operatorname{Exp}\!\left(\operatorname{Exp}(\tilde\omega\Delta t)^\top \delta\right)
&&\Rightarrow\quad F = \operatorname{Exp}(\tilde\omega\Delta t)^\top, \\
\text{left:}\quad & f(\operatorname{Exp}(\delta) R) = \operatorname{Exp}(\delta)\, f(R)
&&\Rightarrow\quad F = I_3.
\end{aligned}
$$

With the left convention, gyro propagation leaves the error untouched: the error is in the world
frame, and the gyro rotates the body. Gyro noise enters in the body frame. Under the left
convention it maps to $R\, Q\, R^\top$, which is the same $Q$ here because $Q$ is isotropic.

A gyro-bias state $b_g \in \mathbb{R}^3$ (state $SO(3) \times \mathbb{R}^3$) is a natural
extension, left out of the first version to keep the example on SO(3) alone.

## What is observed

Both sensors measure a known world-frame vector expressed in the body frame:

$$
h_{\mathbf{v}}(R) = R^\top \mathbf{v}.
$$

- **Accelerometer:** at low dynamics it measures the reaction to gravity, $\mathbf{v} = \mathbf{g}_0 = (0, 0, g)$,
  with noise $\sigma_a$. Linear acceleration is unmodeled. It shows up as large innovations, and
  the NIS is used to gate it.
- **Magnetometer:** the local field direction, $\mathbf{v} = \mathbf{m}_0 = (0, \cos I, -\sin I)$
  for dip angle $I$, normalized, with noise $\sigma_m$.

Linearizing with $\operatorname{Exp}(\delta) \approx I + [\delta]_\times$ and
$-[\delta]_\times \mathbf{a} = [\mathbf{a}]_\times \delta$:

$$
\text{right:}\quad H = \left[ R^\top \mathbf{v} \right]_\times, \qquad
\text{left:}\quad H = R^\top [\mathbf{v}]_\times.
$$

Gravity alone leaves rotation about the vertical (yaw) unobservable: $H$ annihilates
perturbations about the vertical, $\delta \parallel \mathbf{g}_0$ (left) or
$\delta \parallel R^\top \mathbf{g}_0$ (right). The magnetometer restores it. The example shows the yaw variance
growing without bound when the magnetometer is switched off.

## Scenario

The body cones slowly, tumbles through a full turn, then cones again. The full turn takes the
rotation from the start through $\pi$, wherever the run begins. The truth is integrated from the
true body rate, and the gyro reads that rate plus white noise. The truth is stored as its
canonical quaternion ($w \ge 0$) at every step, as a truth source outside the filter, such as a
motion-capture system, would report it; the filter's own quaternion is integrated step by step and
is free to cross to $w < 0$.

| Quantity | Symbol | Value |
|---|---|---|
| Gyro rate | $1/\Delta t$ | 100 Hz |
| Accelerometer and magnetometer rate | | 10 Hz |
| Gyro noise density | $\sigma_g$ | 0.005 rad/s/√Hz |
| Accelerometer noise | $\sigma_a$ | 0.05 m/s² |
| Magnetometer noise (unit vector) | $\sigma_m$ | 0.02 |
| Magnetic dip | $I$ | 60° |
| Coning | | body rate 0.3 rad/s, $\omega = 0.3\,(\cos 2\pi t/T, \sin 2\pi t/T, 0)$ with $T = 10$ s |
| Tumble | | from 4 s to 8 s, one full turn about the body axis $(1, 2, 2)/3$ |
| Linear acceleration | | 1 m/s² east for 1 s every 10 s, from 9 s |
| Initial attitude error | | 30° RMS, so 17.3° on each axis; in the [UKF comparison](#ukf-comparison), exactly $\theta_0$ about a random axis, from 10° to 170° |
| Accelerometer gate | | reject when the NIS exceeds $\chi^2_3(0.999) = 16.27$, armed after 2 s |
| Magnetometer-off variant | | the magnetometer is ignored from 5 s on |
| Monte Carlo | $M$ | 100 runs of 60 s |

The first draft of this page ran every sensor at 100 Hz. The accelerometer and magnetometer now
run at 10 Hz, as they do in many AHRS designs, which also keeps the CI run (100 epochs) long
enough to include the tumble and an acceleration burst.

## Metrics

- Attitude error angle $\lVert \hat R \boxminus R \rVert$ in degrees, reported in the body frame
  for both conventions so they are comparable
- NEES on the 3-D tangent space
- EKF against UKF: the runs that converge from large initial errors, the NEES while they do, and
  the NEES at high angular rates (the [UKF comparison](#ukf-comparison))

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| Right and left perturbation | EKF | `GaussianProcess`, `GaussianMeasurement`, linearization (analytic) | v0.1 |
| Large errors, high rates | UKF, and the UKF with the EKF's covariance reset | `GaussianProcess`, `GaussianMeasurement` | v0.2 |

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $R \in SO(3)$, right or left perturbation | `manifold::so3::So3<f64, Right>` or `So3<f64, Left>`; the side is a type parameter |
| $\operatorname{Exp}$ / $\operatorname{Log}$ | `So3::from_rotation_vector` and `rotation_vector`; `boxplus` and `boxminus` apply them on the chosen side |
| Gyro propagation, $Q$ | `estimate_examples::attitude::Gyroscope`: `ProcessModel` (`Input` = the measured body rate) and `GaussianProcess` once for any `P: Perturbation`, and `LinearizeProcess` once per side with the analytic $F$ |
| Accelerometer, magnetometer | `estimate_examples::attitude::VectorSensor`, one type with the reference vector as a field: `GaussianMeasurement` with `Z = Vector3<f64>` for any side, and `LinearizeMeasurement` per side with the analytic $H$ |
| Gating on NIS | `update` commits the posterior before it returns its `GaussianReport`, so the update runs on a clone, which replaces the filter only if `report.nis()` is under the gate |
| Covariance reset | `with_covariance_reset(true)`, on `KalmanFilter` or `UnscentedKalmanFilter` (the latter unreleased: on `main`, not in 0.3.0), applies $P \leftarrow G P G^\top$ after each update |
| Filter | `gaussian::Ekf<So3<f64, Right>>` and `gaussian::Ekf<So3<f64, Left>>`; for the comparison, `gaussian::Ukf<So3<f64, P>>` on either side |
| Truth, NEES/NIS, CSV | the [example harness](harness.md) |

## Code

!!! note "Fixed size only"
    The state is a rotation, an `So3`, whose tangent space always has three dimensions, so every
    type here is fixed-size and stack-allocated and the code works under `no_std`. The two
    sensors are fused by calling `update` once for each, with its own fixed-size model. There is
    nothing for a dynamically sized state to add. See [Fixed and dynamic
    dimensions](../concepts/models.md#fixed-and-dynamic-dimensions) for when a dynamic state is
    the right choice.

The example is `estimate-examples/examples/attitude.rs`; the models are in the
`estimate_examples::attitude` module, so the [UKF comparison](#ukf-comparison),
`estimate-examples/examples/attitude_ukf.rs`, imports them unchanged.

```sh
cargo run --release -p estimate-examples --example attitude -- --figure
```

Each model is a struct holding its parameters, a base trait that names its types, and one
capability trait per thing a filter may ask of it. [Models](../concepts/models.md) explains why
they are layered that way; this section is the code for each.

### The state

The state type is the library's `So3<f64, P>`. It already implements `Manifold`, so $\boxplus$,
$\boxminus$ and the choice between $q$ and $-q$ described in [State](#state) come with it, and the
example writes no manifold of its own. The [tracking example](tracking.md#the-radar) writes a
small one by hand, for a range and bearing. `P` is the perturbation side, `Right` or `Left`: a
marker type with no data. It selects which of the two definitions of $\boxplus$ applies, and so
which frame the error $\delta$ and its covariance are expressed in.

### The gyroscope

The gyroscope is the process model. This is the usual arrangement in an attitude filter. The
gyro's reading is not a measurement to update on. It is the input $u$ that drives each
prediction, and the gyro's noise becomes the process noise $Q$. So `ProcessModel` names the
reading, a `Vector3<f64>` of body rates, as its `Input`.

`GaussianProcess` is the model itself: `transition` is
$f(R, \tilde\omega) = R \operatorname{Exp}(\tilde\omega \Delta t)$ and `process_noise` is
$Q = \sigma_g^2 \Delta t\, I_3$, both from [the process model above](#process-model). Neither
depends on the perturbation side, so these impls are written once, for any `P: Perturbation`.
`LinearizeProcess` gives the EKF its Jacobian $F$. That is a derivative with respect to $\delta$,
so it does depend on the side, and it is written once per side:

```rust
--8<-- "estimate-examples/src/attitude.rs:gyroscope"
```

The state is the trait's type parameter, `ProcessModel<So3<f64, P>>`, and that is what lets one
struct be a model of two state types. The EKF's `predict` calls `transition`, `process_noise`
and `transition_jacobian`; the compiler picks the Jacobian impl from the filter's side.
`transition` returns the noise-free rotation. The model never adds noise; it describes it by $Q$,
and the filter adds $Q$ to its covariance.

### The vector sensors

The accelerometer and the magnetometer are one type, a known world vector seen in the body frame,
with the vector as a field. `MeasurementModel` names the measurement type, a plain `Vector3<f64>`,
so the innovation $z \boxminus h(R)$ is an ordinary subtraction. `GaussianMeasurement` is the
model: `observe` is $h(R) = R^\top \mathbf{v}$ and `measurement_noise` is $\sigma^2 I_3$, from
[What is observed](#what-is-observed). They are written once for either side.
`LinearizeMeasurement` is $H$, again once per side:

```rust
--8<-- "estimate-examples/src/attitude.rs:vector_sensor"
```

The EKF's `update` calls `observe`, `measurement_noise` and `observation_jacobian`. The module's
tests check each analytic $F$ and $H$ against the central-difference defaults, on both sides, to
$10^{-6}$. Leaving a `Linearize` impl empty would use those defaults instead.

### Building the models

The example builds one gyroscope and two vector sensors, from the [scenario](#scenario)'s
constants:

```rust
--8<-- "estimate-examples/examples/attitude.rs:models"
```

### The filters

Recall the EKF's two steps, here in their manifold form:

$$
\begin{aligned}
\text{predict:}\quad & x^- = f(x, u), \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & y = z \boxminus h(x^-), \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& x = x^- \boxplus K y, \qquad P = (I - K H) P^- (I - K H)^\top + K R K^\top
\end{aligned}
$$

`predict` takes the gyroscope and one gyro reading. `update` takes a vector sensor and its
reading. After an update, $P$ is still expressed about $x^-$, and the mean has moved to $x$. The
covariance reset, $P \leftarrow G P G^\top$, re-expresses it about $x$. It matters when the
correction $K y$ is large, as the first ones here are, so it is on. Each filter is the same call
with a different side:

```rust
--8<-- "estimate-examples/examples/attitude.rs:filter"
```

The accelerometer update is gated. The normalized innovation squared (NIS), $y^\top S^{-1} y$,
says how surprising a reading is given what the filter expected. For a consistent filter and a
3-vector reading it follows $\chi^2_3$, so a NIS above the 99.9% quantile marks a reading the
model does not explain, here a burst of linear acceleration. `update` commits the posterior
before it returns its report, so the gate runs the update on a clone and keeps it only if it
passes:

```rust
--8<-- "estimate-examples/examples/attitude.rs:gate"
```

Each 10 Hz epoch runs ten gyro predictions, the gated accelerometer update and the magnetometer
update. Nothing requires one `predict` per `update`: the filter is predicted whenever an input
arrives and updated whenever a measurement does.

```rust
--8<-- "estimate-examples/examples/attitude.rs:epoch"
```

## Results

With the defaults (seed 25, 100 runs, 600 epochs) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF So3<Right>   0.0201   5.873 [2.539, 3.499]  84.2%       -                                  2.29
  accelerometer        -  -                                   4.292 [2.539, 3.499]  95.0%       -
  magnetometer        -  -                                   3.193 [2.539, 3.499]  91.2%       -
  after 5 s: NEES 3.035 (91.7% in), accelerometer NIS 2.986 (96.7% in), magnetometer NIS 2.993 (95.8% in)
  after 5 s: attitude RMSE 0.522°, largest 3.119°; during the tumble, largest change between epochs 0.495°
  accelerometer gate: rejected 6000 of 6000 burst epochs, 39 of 49100 others (0.08%)
EKF So3<Left>    0.0201   5.873 [2.539, 3.499]  84.2%       -                                  2.18
  accelerometer        -  -                                   4.292 [2.539, 3.499]  95.0%       -
  magnetometer        -  -                                   3.193 [2.539, 3.499]  91.2%       -
  after 5 s: NEES 3.035 (91.7% in), accelerometer NIS 2.986 (96.7% in), magnetometer NIS 2.993 (95.8% in)
  after 5 s: attitude RMSE 0.522°, largest 3.119°; during the tumble, largest change between epochs 0.495°
  accelerometer gate: rejected 6000 of 6000 burst epochs, 39 of 49100 others (0.08%)
  no magnetometer   0.0323   5.976 [2.539, 3.499]  79.2%       -                                  1.53
  accelerometer        -  -                                   4.291 [2.539, 3.499]  94.6%       -
  magnetometer        - (off after 5 s)
  after 5 s: NEES 3.147 (86.2% in), accelerometer NIS 2.987 (96.2% in)
  after 5 s: attitude RMSE 1.603°, largest 5.906°; during the tumble, largest change between epochs 0.495°
  accelerometer gate: rejected 6000 of 6000 burst epochs, 40 of 49100 others (0.08%)
right and left estimates differ by at most 1.61e-9°; the filter's quaternion was opposite the truth's on 46571 epochs
run 0, world-frame yaw deviation: 0.475° at 5 s, 2.158° at 60 s without the magnetometer, 0.467° with it
```

The harness rows cover the whole run, including the convergence from the prior; the lines below
them start at 5 s. A step is one epoch: ten predictions and up to two updates, plus the clone for
the gate.

### The two sides give the same filter

The right and left EKFs agree to $2 \times 10^{-9}$ degrees on every epoch of every run, and so do
all their statistics. That is expected, and it is a check on both sets of Jacobians. The two error
coordinates are related by the adjoint, $\delta_L = \hat R\, \delta_R$, so $P_L = \hat R P_R
\hat R^\top$; the Jacobians satisfy $H_R = H_L \hat R$ and $F_R = \hat R_{k+1}^\top F_L \hat R_k$;
and $Q$ is isotropic. A Kalman filter is unchanged by a linear change of its error coordinates, so
with exact Jacobians the two are one filter, written in two frames.

So for an EKF on $SO(3)$, the side is a choice of frame, not of accuracy:

- **Right (body frame)** puts the covariance on the body axes. It is natural when the errors live
  in the body: gyro noise and biases, sensor misalignment, or the pointing of an instrument fixed
  to the body. It is the usual choice for an error-state Kalman filter (Solà, 2017).
- **Left (world frame)** puts it on the world axes. $F = I_3$, so a prediction is just
  $P \leftarrow P + Q$; the yaw variance is $P_{zz}$, read off directly; and the direction gravity
  cannot see is the fixed world vertical, not an axis that moves with the body. It is natural when
  the references are world-fixed and when you report heading uncertainty.

The equivalence rests on the noise mapping being exact: $\hat R Q \hat R^\top = Q$ because $Q$
is isotropic. With a gyro whose noise differs by axis, the left filter would have to rotate $Q$ by
the estimate $\hat R$ instead of the true $R$, and the two would differ slightly. On larger groups,
such as the extended pose $SE_2(3)$ of an inertial navigation system, the side matters more: the
invariant EKF picks the side that matches the measurements, so that the linearization does not
depend on the estimate (Barrau and Bonnabel, 2017).

### Convergence from a 30° error

![Run-averaged NEES of the EKF, on a log scale, against the 95% bounds](figures/attitude_nees.svg)

The EKF is overconfident while it converges. Its run-averaged NEES is about 250 at the first epoch
and takes about 5 s to settle into its bounds; from then on it averages 3.04 against an expected 3,
and the accelerometer and magnetometer NIS average 2.99 each. This is linearization error. The
first accelerometer update is precise ($\sigma_a / g \approx 0.3°$), so it collapses the tilt
variance to a fraction of a degree, but it is linearized at an estimate tens of degrees off, so the
correction is wrong by several degrees. The covariance then says the error is far smaller than it
is, and later updates, with their small gain, take seconds to remove it. The
[UKF comparison](#ukf-comparison) follows this transient from 10° to 170°.

The accelerometer gate is armed only after 2 s. Before that, the same linearization error inflates
the NIS of the updates that are needed: with the gate armed from the start, the runs with the
largest initial errors rejected every accelerometer update and stayed 30° to 60° off.

### The rotation through π

![The truth's rotation angle, and run 0's attitude error through ⊟ and read from 2 arccos w](figures/attitude_double_cover.svg)

In every run, the truth's rotation angle passes through $\pi$ during the tumble (between 5.0 and
5.9 s). The canonical truth quaternion flips sign there, and the filter's does not, so from then on
$\hat q \approx -q$: the same rotation, opposite quaternions. An error read naively from the
quaternions, $2 \arccos w$ of $\hat q^{-1} q$, jumps from about 0° to about 360°. The error through
$\boxminus$, which picks $w \ge 0$ before taking $\operatorname{Log}$, changes by at most 0.5°
between epochs during the tumble.

### Gating the accelerometer

Linear acceleration is not in the model. A 1 m/s² burst moves the accelerometer reading by 1 m/s²,
about 20 times $\sigma_a$, and its NIS is far above the gate. All 6000 burst epochs were rejected.
Outside the bursts, after 5 s, 39 of 49100 updates were rejected (0.08%), in line with the 0.1%
that a $\chi^2_3(0.999)$ gate rejects from a consistent filter. While the accelerometer is gated
out, the tilt deviation grows on gyro noise alone and drops back when the burst ends: the green
spikes in the next figure.

### Yaw without the magnetometer

![Run 0's world-frame yaw and tilt deviations, with and without the magnetometer](figures/attitude_yaw.svg)

With the magnetometer, the yaw deviation settles at about 0.47°. Without it after 5 s, it grows
from 0.48° to 2.16° at 60 s, while the tilt deviation stays at about 0.2°. Gravity cannot see yaw:
$H$ annihilates rotation about the vertical, so nothing but the gyro informs it, and its variance
grows by the integrated gyro noise, $\sigma_g^2$ per second. That predicts
$\sqrt{0.475^2 + (0.005 \cdot \sqrt{55}\ \text{rad})^2} = 2.18°$ at 60 s. The attitude error
follows: 1.60° RMS after 5 s without the magnetometer, against 0.52° with it. The NEES stays
consistent (3.15), because the filter knows its yaw is getting worse.

## UKF comparison

Issue [#31](https://github.com/jbrodovsky/estimate/issues/31). The UKF needs only
`GaussianProcess` and `GaussianMeasurement`, so it runs the same `Gyroscope` and `VectorSensor`
`impl`s, and their analytic Jacobians simply go unused. Only the filter type changes. Each flight
is simulated once, and three filters run on it:

- **EKF**: the filter above, with its covariance reset on;
- **UKF**: `gaussian::Ukf` with the default scaling ($\alpha = 1$, $\beta = 2$, $\kappa = 0$, so
  the sigma points sit $\sqrt{3}$ standard deviations out);
- **UKF+reset**: the same UKF with its covariance reset on, `with_covariance_reset(true)`
  (unreleased: on `main`, not in 0.3.0), the reset the EKF applies after each update. The
  [next section](#why-the-reset-decides-it) explains why it is there.

```sh
cargo run --release -p estimate-examples --example attitude_ukf -- --figure
```

There are three experiments, each on its own flights:

| Experiment | Initial error | Tumble | Sides | Runs |
|---|---|---|---|---|
| Stress test | 150° | as above, one turn in 4 s | right and left | 100 of 60 s |
| Initial-error sweep | 10° to 170°, in steps of 20° | as above | right | 100 of 30 s each |
| Rate sweep | 10° | 1 to 64 turns in 4 s (1.6 to 100.5 rad/s), about a fixed axis and nutating | right | 100 of 10 s each |

The scenario is the one above, with three changes:

- **Initial error.** The truth starts exactly $\theta_0$ from the prior mean, about a uniformly
  random axis, and the prior is isotropic with RMS $\theta_0$, so $\theta_0^2/3$ on each axis. Its
  second moment then matches the error's. A Gaussian with an RMS of 150° would put many draws past
  $\pi$, where they wrap round.
- **Truth and gyro.** The truth is integrated at 2 kHz, and the gyro reports the mean rate over
  each 10 ms sample, as an integrating gyro does. For the motions above this changes nothing
  measurable. It matters for the nutating tumble.
- **Nutating tumble.** In the rate sweep's second case, the rate vector cones about the tumble
  axis $\hat a$ once per turn, at a half-angle $\beta = 30°$:
  $\omega = \Omega (\cos\beta\, \hat a + \sin\beta (\cos\phi\, \hat b + \sin\phi\, \hat c))$, with
  $\phi = \Omega (t - 4\ \text{s})$ and $(\hat a, \hat b, \hat c)$ orthonormal.

A run has **converged** once its attitude error stays under 5° to the end of the run, and it is
**settled** from 5 s after that.

### The code

**The UKF on a manifold.** The unscented Kalman filter does not linearize. It represents the
belief by $2n + 1$ sigma points, sends each through $f$ or $h$ as written, and takes the weighted
mean and covariance of the results; the [tracking example](tracking.md#the-unscented-kalman-filter)
gives the equations. Here $n = 3$, so there are seven points: the mean rotation, and the mean
turned a little either way about three axes,

$$
\mathcal{X}_0 = R, \qquad
\mathcal{X}_{\pm i} = R \boxplus \left(\pm\sqrt{(n + \lambda) P}\right)_i, \quad i = 1, 2, 3 .
$$

The predicted measurements are 3-vectors and are averaged as usual. The predicted states are
rotations, which cannot be averaged by adding them up. Their mean is the rotation $\bar R$ about
which the weighted deviations cancel, $\sum_i w_i\, (\mathcal{Y}_i \boxminus \bar R) = 0$, and the
library finds it by iteration.

**The models** are not touched. The UKF's `predict` calls `GaussianProcess::transition` on each
sigma point and `process_noise` once. Its `update` calls `GaussianMeasurement::observe` on each
sigma point and `measurement_noise` once. It never calls `transition_jacobian` or
`observation_jacobian`. Those impls stay on the models for the EKF, and a model without them
would still run here. Sigma points are placed with $\boxplus$ and compared with $\boxminus$, both
from the state's `Manifold` impl, so the UKF runs on either perturbation side.

Each filter is one line, from the same prior:

```rust
--8<-- "estimate-examples/examples/attitude_ukf.rs:filters"
```

**One loop for two filter types.** Everything else is written once, against a private trait that
names what the example needs of a filter. Its supertraits are the library's filter traits with
this example's models filled in: `Filter` with a Gaussian belief on $SO(3)$, `Predict<Gyroscope>`,
`Update<VectorSensor>` with a Gaussian report, and `Clone` for the gate. The blanket impl gives
the trait to every type that meets them, so the EKF and the UKF both have it:

```rust
--8<-- "estimate-examples/examples/attitude_ukf.rs:attitude_filter"
```

The epoch is the one above, with the filter type generic:

```rust
--8<-- "estimate-examples/examples/attitude_ukf.rs:epoch"
```

The UKF's posterior covariance lives in the tangent space at its prior mean. With
`with_covariance_reset(true)`, it is moved to the tangent space at the posterior mean after each
update, by the same $P \leftarrow G P G^\top$ as the EKF's reset; the `UnscentedKalmanFilter`
docs describe it. The reset is off by default on both filters, so the plain UKF runs without it.

The UKF averages its sigma points on $SO(3)$ with `weighted_mean`, which gives up with
`FilterError::NotConverged` after a bounded number of iterations. Every step goes through
`surfaced`, which counts that error instead of hiding it; the example prints the count and fails
if it is not zero:

```rust
--8<-- "estimate-examples/examples/attitude_ukf.rs:surfaced"
```

### Results

With the defaults (seed 31) and `--release`:

```text
stress test from 150°; converged: error under 5° from then to the end; settled: from 5 s after that
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF right        1.2047  6555.574 [2.539, 3.499]   0.0%     -                                  2.25
  accelerometer        -  -                                  1872.828 [2.539, 3.499]   0.0%     -
  magnetometer        -  -                                  66.370 [2.539, 3.499]  82.2%       -
  converged in 17 of 100 runs, median 5.4 s; settled: NEES 2.898, attitude RMSE 0.501°; mean not converged on 0 steps
  gate, armed and outside bursts: rejected 99.9% of accelerometer updates in the runs that did not converge, 0.16% in those that did
UKF right        1.0413  6155.830 [2.539, 3.499]   0.0%     -                                  18.15
  accelerometer        -  -                                  473.946 [2.539, 3.499]   0.0%      -
  magnetometer        -  -                                  38.956 [2.539, 3.499]  82.5%       -
  converged in 46 of 100 runs, median 4.9 s; settled: NEES 2.956, attitude RMSE 0.512°; mean not converged on 0 steps
  gate, armed and outside bursts: rejected 99.9% of accelerometer updates in the runs that did not converge, 0.19% in those that did
UKF+reset right   0.9997  4358.570 [2.539, 3.499]   0.0%     -                                  18.89
  accelerometer        -  -                                  300.762 [2.539, 3.499]   0.0%      -
  magnetometer        -  -                                  37.122 [2.539, 3.499]  82.3%       -
  converged in 49 of 100 runs, median 4.4 s; settled: NEES 2.996, attitude RMSE 0.515°; mean not converged on 0 steps
  gate, armed and outside bursts: rejected 99.9% of accelerometer updates in the runs that did not converge, 0.10% in those that did
EKF left         1.2047  6555.574 [2.539, 3.499]   0.0%     -                                  2.15
  accelerometer        -  -                                  1872.828 [2.539, 3.499]   0.0%     -
  magnetometer        -  -                                  66.370 [2.539, 3.499]  82.2%       -
  converged in 17 of 100 runs, median 5.4 s; settled: NEES 2.898, attitude RMSE 0.501°; mean not converged on 0 steps
  gate, armed and outside bursts: rejected 99.9% of accelerometer updates in the runs that did not converge, 0.16% in those that did
UKF left         0.7642  2521.419 [2.539, 3.499]   0.0%     -                                  17.66
  accelerometer        -  -                                  673.058 [2.539, 3.499]   0.0%      -
  magnetometer        -  -                                  32.683 [2.539, 3.499]  83.3%       -
  converged in 67 of 100 runs, median 2.8 s; settled: NEES 2.985, attitude RMSE 0.512°; mean not converged on 0 steps
  gate, armed and outside bursts: rejected 100.0% of accelerometer updates in the runs that did not converge, 0.15% in those that did
UKF+reset left   1.0180  4434.711 [2.539, 3.499]   0.0%     -                                  18.50
  accelerometer        -  -                                  220.157 [2.539, 3.499]   0.0%      -
  magnetometer        -  -                                  38.185 [2.539, 3.499]  82.3%       -
  converged in 61 of 100 runs, median 5.1 s; settled: NEES 3.009, attitude RMSE 0.517°; mean not converged on 0 steps
  gate, armed and outside bursts: rejected 99.9% of accelerometer updates in the runs that did not converge, 0.15% in those that did
right and left estimates differ by at most 5.00e-7° (EKF), 179.9° (UKF), 180.0° (UKF+reset)

initial error sweep, right perturbation, 100 runs of 30 s; NEES: run-averaged over the first 5 s, then over the converged runs once settled
         ------------ EKF -------------   ------------ UKF -------------   --------- UKF+reset ----------
error    runs  median    NEES early settled  runs  median    NEES early settled  runs  median    NEES early settled
  10°     100   0.1 s      3.073e0    3.07   100   0.1 s      3.322e0    3.07   100   0.1 s      3.068e0    3.07
  30°     100   0.4 s      1.217e1    3.00   100   1.1 s      5.152e1    3.05   100   0.3 s      9.508e0    3.00
  50°     100   1.3 s      9.807e1    3.06    99   2.4 s      9.920e2    3.12   100   0.7 s      3.966e1    3.03
  70°      97   3.4 s      2.133e3    3.11    92   4.6 s      2.830e3    3.13    99   1.7 s      5.406e2    3.05
  90°      90   5.5 s      4.490e3    3.00    64   5.3 s      1.138e4    2.95    95   3.1 s      2.075e3    2.99
 110°      46   6.3 s      1.714e4    3.09    53   4.9 s      2.533e4    3.08    75   2.8 s      6.269e3    3.05
 130°      30   5.6 s      2.870e4    2.96    46   4.7 s      5.482e4    2.98    55   3.9 s      1.886e4    3.11
 150°      15   5.4 s      5.385e4    2.98    49   3.6 s      6.040e4    2.93    43   3.0 s      4.222e4    2.97
 170°       3   3.0 s      1.201e5    2.69    33   5.2 s      1.007e5    3.20    31   5.0 s      5.431e4    3.30

tumble rate sweep, right perturbation, from 10°; NEES run-averaged over the tumble (4 to 8 s), 95% bounds [2.539, 3.499], and % of its epochs in
               ------------ fixed axis ------------   ------------- nutating -------------
rate (rad/s)       EKF NEES           UKF NEES           EKF NEES           UKF NEES        RMSE EKF, UKF
        1.57        2.940  92.5%        2.940  92.5%        2.828  92.5%        2.824  95.0%    0.48°,   0.48°
        3.14        2.992  97.5%        3.008  97.5%        2.927 100.0%        2.952 100.0%    0.48°,   0.49°
        6.28        2.752  90.0%        2.754  90.0%        3.124  92.5%        3.135  92.5%    0.54°,   0.54°
       12.57        3.127  90.0%        3.131  90.0%        3.150  92.5%        3.149  92.5%    0.54°,   0.54°
       25.13        3.091  95.0%        3.084  95.0%        6.068   5.0%        6.105   5.0%    0.62°,   0.62°
       50.27        3.009 100.0%        3.023 100.0%      711.030   2.5%      714.222   2.5%    9.67°,   9.66°
      100.53        2.894  92.5%        2.912  92.5%    69486.573   0.0%    72720.274   0.0%   88.03°,  87.23°

runtime per epoch (10 predictions, up to 2 updates and the gate's clone), right perturbation: EKF 2.25 µs, UKF 18.15 µs (8.1×), UKF+reset 18.89 µs (8.4×)
one gyro step at 100.5 rad/s, right perturbation: EKF and UKF means differ by 1.2e-16 rad, covariances by 4.6e-16 of their size
one gyro step at 100.5 rad/s, left perturbation: EKF and UKF means differ by 3.7e-16 rad, covariances by 8.8e-16 of their size
UKF sigma-point mean: FilterError::NotConverged on 0 steps, over every filter and run
```

The harness rows of the stress test cover every run, including the runs that never converged, so
their NEES and NIS are far outside the bounds. The lines under them split the runs.

### Convergence from large errors

![Runs converged against the initial attitude error, for the EKF, the UKF and the UKF with the reset](figures/attitude_ukf_sweep.svg)

Up to 30°, all three converge in every run. Beyond that they part (runs converged, of 100):

| Initial error | 50° | 70° | 90° | 110° | 130° | 150° | 170° |
|---|---|---|---|---|---|---|---|
| EKF | 100 | 97 | 90 | 46 | 30 | 15 | 3 |
| UKF | 99 | 92 | 64 | 53 | 46 | 49 | 33 |
| UKF+reset | 100 | 99 | 95 | 75 | 55 | 43 | 31 |

The plain UKF converges in fewer runs than the EKF from 50° to 90°, and in more from 110° on.
With the reset, it never converges in fewer runs than the EKF, and it gets there sooner: a median
of 0.7 s against 1.3 s from 50°, 1.7 s against 3.4 s from 70°, and 3.1 s against 5.5 s from 90°.
At 150° and 170° the two UKFs are level, and both converge in far more runs than the EKF. The
stress test agrees: from 150°, 17 of 100 EKF runs converge, against 46 (right) and 67 (left) for
the UKF, and 49 and 61 with the reset.

Once a run has converged, every filter is consistent: the settled NEES is between 2.90 and 3.01
in the stress test and between 2.69 and 3.30 across the sweep, and the attitude RMSE is 0.50° to
0.52°, as in the EKF results above.

### Why the reset decides it

![Run-averaged NEES of the three filters from a 30° error, on a log scale, against the 95% bounds](figures/attitude_ukf_nees.svg)

An update ends at $x = x^- \boxplus \delta$, with the posterior covariance $P$ computed in the
tangent space at $x^-$. On $\mathbb{R}^n$ every tangent space is the same, but on $SO(3)$ an
error $\epsilon$ about $x^-$ is, to first order, the error $G(\epsilon - \delta)$ about $x$,
with $G = J_r(\delta)$ for the right perturbation. For small $\delta$,
$G \approx I - \tfrac{1}{2}[\delta]_\times$, a rotation by about half the correction. A 20° correction leaves the covariance turned 10° from where
the errors are. The covariance is far from isotropic after the first updates: tilt is known to a
fraction of a degree, yaw less well. Turned by 10°, it puts the tilt's small variance on part of
the larger yaw error, and the filter becomes overconfident. The reset, $P \leftarrow G P G^\top$,
turns it back.

The EKF above has always applied it (`with_covariance_reset(true)`), because its first
corrections are large. The plain UKF leaves it off, the library's default for both filters, since
for small corrections the difference is second order. From large initial errors the corrections
are tens of degrees. Every filter is overconfident while it converges, but the plain UKF most of
all. Its NEES over the first 5 s averages 52 from 30°, against 12 for the EKF and 9.5 for the UKF
with the reset, and 990 against 98 and 40 from 50°. From 30° it takes about 8 s to come into its bounds, against 4 to 5 s for the
other two.

The issue expected the UKF to hold up better than the EKF at large errors because it needs no
Jacobians. It does, but only with the reset, and the reset is itself a Jacobian, of $\boxplus$.
The unscented transform alone does not deliver the improvement on $SO(3)$. The covariance has to
move with the mean.

At 150° and 170° the reset no longer helps. The sigma points sit up to 170° from the mean there,
and the Gaussian approximation itself, not the frame of its covariance, is what fails.

### The gate locks out an overconfident filter

![The share of stress-test runs within 5° of the truth, over time, from 150°](figures/attitude_ukf_converged.svg)

No run converges after 8 s. A run that has not converged by then never does, however long it
flies. This is the accelerometer gate, armed at 2 s, acting on an overconfident filter. The filter
believes its tilt to a fraction of a degree while it is tens of degrees off, so every
accelerometer update has a NIS far above the gate. In the runs that did not converge, the gate
rejected 99.9% of the accelerometer updates once armed, outside the bursts, against 0.1% to 0.2%
in the runs that did, about the 0.1% a $\chi^2_3(0.999)$ gate rejects from a consistent filter.
The magnetometer is not gated, but it cannot see rotation about the field direction, so the error
that is left stays.

Overconfidence is therefore what decides convergence here, and the UKF with the reset converges
most often from 70° to 130° because it is the least overconfident. The #25 results above already
noted that a gate armed from the start locks out the runs with the largest errors. From beyond
90°, many runs are still far off, and sure of themselves, when it arms at 2 s.

### The UKF's two sides differ

The right and left EKFs agree to $5 \times 10^{-7}$ degrees from 150°, as they do from 30°. A
Kalman update is unchanged by a linear change of error coordinates, and that is all the side is
to the EKF. The two UKFs end up as much as 180° apart, and different runs converge: 46 on the
right and 67 on the left, or 49 and 61 with the reset. The sigma points
$x \boxplus \pm\left(\sqrt{(n+\lambda) P}\right)_i$ step along the body axes on the right and
along the world axes on the left. Once $P$ is no longer isotropic, the two sets are not rotations
of each other, because a Cholesky factor of $\hat R P \hat R^\top$ is not $\hat R$ times one of
$P$. With a 150° spread the two sets sample different parts of the nonlinearity. For the UKF, the
side is more than a choice of frame.

### High angular rates

![NEES during the tumble against the tumble rate, about a fixed axis and nutating, with the 95% bounds](figures/attitude_ukf_rates.svg)

The issue expected the EKF's NEES to leave its bounds as the tumble rate rises, and the UKF to do
better. Neither happens. About a fixed axis, both filters stay inside their bounds at every rate,
up to 64 turns in 4 s (100.5 rad/s), with a tumble NEES between 2.75 and 3.13. They are also the
same filter, to within the noise.

Gyro propagation on $SO(3)$ has no linearization error at any rate.
$f(R) = R \operatorname{Exp}(\tilde\omega\Delta t)$ is a translation on the group. With the right
perturbation, $f(R \operatorname{Exp}(\delta)) = f(R) \operatorname{Exp}(\operatorname{Exp}(\tilde\omega\Delta t)^\top \delta)$
holds exactly, so $F = \operatorname{Exp}(\tilde\omega\Delta t)^\top$ is the exact map of the error,
not an approximation of it. The UKF's sigma points are carried by the same map, so its predicted
mean and covariance equal the EKF's. One gyro step at 100.5 rad/s gives means
$1.2 \times 10^{-16}$ rad apart and covariances that differ by $5 \times 10^{-16}$ of their size,
and $4 \times 10^{-16}$ and $9 \times 10^{-16}$ on the left. A high rate is not a source of linearization error
here, so there is nothing for the UKF to improve.

What does break at high rates is the model. When the rate vector cones (the nutating tumble), the
rotation over one gyro sample is not $\operatorname{Exp}$ of the mean rate, because rotations
about different axes do not commute. This is the coning error of strapdown integration, of order
$\tfrac{1}{12} \lvert \omega \times \dot\omega \rvert \Delta t^3$ per sample, and it is not in
the process model. Both filters leave their bounds together, at 25.1 rad/s, with a tumble NEES of
6.07 and 6.11. At 50.3 rad/s the NEES is 711 and 714, and at 100.5 rad/s the attitude RMSE during
the tumble is 88° and 87°. Model error is the same for both filters. The remedy is in the process
model: a coning correction from gyro sub-samples, or a faster gyro.

### Runtime

Per epoch (ten predictions, up to two updates and the gate's clone), with the right perturbation,
in the run above: the EKF takes 2.25 µs, the UKF 18.15 µs (8.1×) and the UKF with the reset
18.89 µs (8.4×). Timings vary by a few tenths with the machine's load; the ratio holds at about 8.
A UKF prediction maps seven sigma points, each a quaternion product, and averages them on
$SO(3)$, while the EKF's is one product $F P F^\top$. The reset adds a central-difference
Jacobian of $\boxplus$, $2n + 1 = 7$ evaluations each of $\boxplus$ and $\boxminus$, per update.

### The manifold mean never failed

`FilterError::NotConverged` occurred on none of the steps of any filter, run or experiment. The
gyro moves every sigma point by the same translation on the group, so their images stay symmetric
about the image of the center, and the iterated mean stops at its first step. In an update the
sigma points are averaged in the measurement space $\mathbb{R}^3$, where the mean is exact after
one step and confirmed by the second. The failure path is there, and the example would report it,
but this problem does not reach it. That would take a process that is not a translation on the
group.

### Is the UKF worth it?

| Situation | EKF | UKF | UKF with the reset |
|---|---|---|---|
| Started within 30° | converges in every run | the same, 8× the cost | the same, 8× the cost |
| Started 50° to 130° off | locked out in 0% to 70% of runs | worse than the EKF to 90° | the most runs and the fastest |
| Started 150° to 170° off | 3% to 15% converge | 33% to 67% converge | 31% to 61% converge |
| Tumbling at up to 100 rad/s | consistent | identical to the EKF | — |
| Coning faster than 25 rad/s | inconsistent | identical to the EKF | — |

An AHRS that starts near the truth gains nothing from the UKF but its cost. One that may power up
in any orientation gains a lot, provided the UKF moves its covariance with its mean. The UKF
cannot fix a gyro integration that drops coning, and neither can the EKF.

## References

- J. Solà, J. Deray, D. Atchuthan. "A micro Lie theory for state estimation in robotics."
  arXiv:1812.01537, 2018.
- J. Solà. "Quaternion kinematics for the error-state Kalman filter." arXiv:1711.02508, 2017.
- A. Barrau, S. Bonnabel. "The invariant extended Kalman filter as a stable observer." *IEEE
  Trans. Automatic Control* 62(4), 2017.
