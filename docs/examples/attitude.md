# Attitude estimation (AHRS) on SO(3)

Estimate the 3-D orientation of a rigid body from a gyroscope, corrected by an accelerometer
(which way is down) and a magnetometer (which way is north). The example covers both perturbation
conventions on SO(3), and how the choice changes the Jacobians.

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
| Initial attitude error | | 30° RMS, so 17.3° on each axis (EKF); 150° (UKF stress test, [#31](https://github.com/jbrodovsky/estimate/issues/31)) |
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
- For v0.2: EKF vs. UKF convergence from large initial errors and at high angular rates

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| Right and left perturbation | EKF | `GaussianProcess`, `GaussianMeasurement`, linearization (analytic) | v0.1 |
| Large errors, high rates | UKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $R \in SO(3)$, right or left perturbation | `manifold::so3::So3<f64, Right>` or `So3<f64, Left>`; the side is a type parameter |
| $\operatorname{Exp}$ / $\operatorname{Log}$ | `So3::from_rotation_vector` and `rotation_vector`; `boxplus` and `boxminus` apply them on the chosen side |
| Gyro propagation, $Q$ | `estimate_examples::attitude::Gyroscope`: `ProcessModel` (`Input` = the measured body rate) and `GaussianProcess` once for any `P: Perturbation`, and `LinearizeProcess` once per side with the analytic $F$ |
| Accelerometer, magnetometer | `estimate_examples::attitude::VectorSensor`, one type with the reference vector as a field: `GaussianMeasurement` with `Z = Vector3<f64>` for any side, and `LinearizeMeasurement` per side with the analytic $H$ |
| Gating on NIS | `update` commits the posterior before it returns its `GaussianReport`, so the update runs on a clone, which replaces the filter only if `report.nis()` is under the gate |
| Covariance reset | `KalmanFilter::with_covariance_reset(true)` applies $P \leftarrow G P G^\top$ after each update |
| Filter | `gaussian::Ekf<So3<f64, Right>>` and `gaussian::Ekf<So3<f64, Left>>` |
| Truth, NEES/NIS, CSV | the [example harness](harness.md) |

## Code

The example is `estimate-examples/examples/attitude.rs`; the models are in the
`estimate_examples::attitude` module, so the UKF comparison
([#31](https://github.com/jbrodovsky/estimate/issues/31)) imports them unchanged.

```sh
cargo run --release -p estimate-examples --example attitude -- --figure
```

### The models

$f$, $h$, $Q$ and $R$ do not depend on the perturbation side, so each is implemented once, for any
`P: Perturbation`. The Jacobians do, so `LinearizeProcess` and `LinearizeMeasurement` are
implemented once per side. Gyro integration turns the body, $R \operatorname{Exp}(\tilde\omega
\Delta t)$, whichever side the filter perturbs:

```rust
--8<-- "estimate-examples/src/attitude.rs:gyroscope"
```

The accelerometer and the magnetometer are one type, a known world vector seen in the body frame:

```rust
--8<-- "estimate-examples/src/attitude.rs:vector_sensor"
```

The module's tests check each analytic $F$ and $H$ against the central-difference defaults, on
both sides, to $10^{-6}$. The example builds the models once:

```rust
--8<-- "estimate-examples/examples/attitude.rs:models"
```

### The filters

Each filter is the same call with a different side, and with the covariance reset on, since the
first corrections are large:

```rust
--8<-- "estimate-examples/examples/attitude.rs:filter"
```

The accelerometer update is gated on its NIS. `update` commits the posterior before it returns,
so the gate runs the update on a clone and keeps it only if it passes:

```rust
--8<-- "estimate-examples/examples/attitude.rs:gate"
```

Each 10 Hz epoch runs ten gyro predictions, the gated accelerometer update and the magnetometer
update:

```rust
--8<-- "estimate-examples/examples/attitude.rs:epoch"
```

## Results

With the defaults (seed 25, 100 runs, 600 epochs) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF So3<Right>   0.0201   5.873 [2.539, 3.499]  84.2%       -                                  2.15
  accelerometer        -  -                                   4.292 [2.539, 3.499]  95.0%       -
  magnetometer        -  -                                   3.193 [2.539, 3.499]  91.2%       -
  after 5 s: NEES 3.035 (91.7% in), accelerometer NIS 2.986 (96.7% in), magnetometer NIS 2.993 (95.8% in)
  after 5 s: attitude RMSE 0.522°, largest 3.119°; during the tumble, largest change between epochs 0.495°
  accelerometer gate: rejected 6000 of 6000 burst epochs, 39 of 49100 others (0.08%)
EKF So3<Left>    0.0201   5.873 [2.539, 3.499]  84.2%       -                                  2.04
  accelerometer        -  -                                   4.292 [2.539, 3.499]  95.0%       -
  magnetometer        -  -                                   3.193 [2.539, 3.499]  91.2%       -
  after 5 s: NEES 3.035 (91.7% in), accelerometer NIS 2.986 (96.7% in), magnetometer NIS 2.993 (95.8% in)
  after 5 s: attitude RMSE 0.522°, largest 3.119°; during the tumble, largest change between epochs 0.495°
  accelerometer gate: rejected 6000 of 6000 burst epochs, 39 of 49100 others (0.08%)
  no magnetometer   0.0323   5.976 [2.539, 3.499]  79.2%       -                                  1.44
  accelerometer        -  -                                   4.291 [2.539, 3.499]  94.6%       -
  magnetometer        - (off after 5 s)
  after 5 s: NEES 3.147 (86.2% in), accelerometer NIS 2.987 (96.2% in)
  after 5 s: attitude RMSE 1.603°, largest 5.906°; during the tumble, largest change between epochs 0.495°
  accelerometer gate: rejected 6000 of 6000 burst epochs, 40 of 49100 others (0.08%)
right and left estimates differ by at most 2.23e-9°; the filter's quaternion was opposite the truth's on 46571 epochs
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
is, and later updates, with their small gain, take seconds to remove it. The UKF in
[#31](https://github.com/jbrodovsky/estimate/issues/31) is compared on this transient and on a
150° error.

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

## References

- J. Solà, J. Deray, D. Atchuthan. "A micro Lie theory for state estimation in robotics."
  arXiv:1812.01537, 2018.
- J. Solà. "Quaternion kinematics for the error-state Kalman filter." arXiv:1711.02508, 2017.
- A. Barrau, S. Bonnabel. "The invariant extended Kalman filter as a stable observer." *IEEE
  Trans. Automatic Control* 62(4), 2017.
