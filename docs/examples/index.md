# Examples

!!! note "Models first"
    Each example page starts with the mathematical model: the system, the state, the process and
    what is observed, as equations. Its Code section then shows how each equation is written as
    a model: the struct, the base trait and every capability trait, taken from the source that
    runs. Results come last. [Models](../concepts/models.md) explains what the traits are and
    why a model is declared in two layers. Progress is tracked under the
    [`example` label](https://github.com/jbrodovsky/estimate/labels/example).

Every filter gets at least one example, and most get two: one in navigation, where state
estimation is the everyday tool, and one somewhere else, to show that the filters never know
what problem they are solving. Within an example the same model `impl`s are reused across filters,
so swapping the filter is a one-line change. That is the point to demonstrate.

The pages assume you know Bayes' rule, linear algebra and the basic Kalman filter. Each filter or
idea beyond that gets a short recap where a page first uses it. To write a model of your own,
read [Models](../concepts/models.md) first, then the Code section of the example closest to your
problem. The [harness page](harness.md) walks through the smallest complete example.

## Coverage

| Filter | [Tracking](tracking.md) | [Navigation](navigation.md) | [Attitude](attitude.md) | [Epidemic](epidemic.md) | [Battery](battery.md) | [Lorenz-96](lorenz96.md) | [Machine health](machine-health.md) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| KF               | ✓ | | | | | | |
| EKF / ESKF       | ✓ | ✓ | ✓ | | ✓ | ✓ | |
| UKF              | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | |
| Information      | ✓ | | | | | | |
| Particle         | | ✓ | | ✓ | | ○ | |
| Histogram        | | ✓ | | | | | ✓ |
| Rollback fusion  | | ✓ | | ✓ | | | |
| Delayed horizon  | | ✓ | | | | | |
| EnKF             | | | | ✓ | | ✓ | |
| RBPF             | ✓ | ✓ | | | | | ✓ |
| RBPF, one covariance | | ✓ | | | | | |

✓ implemented  ● planned  ○ optional

## The examples

[**2-D target tracking**](tracking.md): a nearly-constant-velocity target in $\mathbb{R}^4$, seen
by a position sensor, a range-bearing radar, or three radars from an unknown start. The linear
baseline, and where the consistency checks are introduced.

[**2-D 3-DOF navigation**](navigation.md): a wheeled vehicle with pose in
$\mathbb{R}^2 \times SO(2)$, propagated by odometry and corrected by GNSS, a compass, landmarks or
a range finder. Covers the most filters: EKF, UKF, global and grid localization, delayed GNSS and
an RBPF that learns odometry biases. Also the walkthrough for writing your own `Manifold`.

[**Attitude on SO(3)**](attitude.md): gyro propagation with accelerometer and magnetometer
updates. Left vs. right perturbations, the quaternion double cover, the observability of yaw, and
the UKF against the EKF at large initial errors and high rates.

[**Epidemic (SEIR)**](epidemic.md): an outbreak tracked from noisy, delayed case counts while
learning the transmission rate. Count likelihoods, a positive-reals manifold, model comparison by
marginal likelihood, nowcasting from backfilled reports by rollback, and ensemble forecasting.

[**Battery state of charge**](battery.md): an equivalent-circuit cell model, run unchanged on the
desktop and on a Cortex-M4F with `f32` and no allocation. Includes the flat-OCV observability
problem, parameter tracking as the cell ages, and firmware to deploy with a real sensor.

[**Lorenz-96**](lorenz96.md): the 40-variable chaotic benchmark from data assimilation. How
filter cost scales with dimension, and an EnKF with fewer members than state dimensions.

[**Machine health**](machine-health.md): a hidden condition inferred from vibration. Exact
discrete Bayes first, then a switching linear trend where the RBPF samples the mode and runs a KF
per particle.

## Notation

Shared by every example page:

| Symbol | Meaning |
|---|---|
| $k$, $\Delta t$ | step index; time between steps |
| $x_k$, $u_k$, $z_k$ | state, input, measurement |
| $f$, $h$ | process and measurement functions |
| $Q$, $R$ | process and measurement noise covariances |
| $F$, $H$ | Jacobians with respect to the tangent perturbation: $F = \partial[f(x \boxplus \delta) \boxminus f(x)]/\partial\delta$ at $\delta = 0$ |
| $\boxplus$, $\boxminus$ | the manifold operators (see [Manifolds](../concepts/manifolds.md)); $+$ and $-$ on $\mathbb{R}^n$ |
| $\tilde u$ | a measured (noisy) quantity |
| $\mathcal{N}(x; \mu, \Sigma)$ | Gaussian density; $\mathcal{N}(\mu, \Sigma)$ as a distribution |

Process and measurement noises are zero-mean, white and mutually independent unless a page says
otherwise.

## Where examples live

Settled in the harness issue, [#22](https://github.com/jbrodovsky/estimate/issues/22), and the
battery example, [#26](https://github.com/jbrodovsky/estimate/issues/26).

- **Crates.** Examples live in `estimate-examples`, a separate, unpublished workspace crate, so
  simulation and plotting dependencies (`rand`, `rand_distr`, `plotters`) never touch the core
  crate's dependency tree. The battery example's model and filter live in `estimate_examples::battery`,
  a `no_std` module that both the desktop example and its bare-metal firmware
  (`estimate-examples/firmware`) compile unchanged.
- **Plots.** Examples render their figures in Rust (`estimate_examples::figure::Figure`, built on
  `plotters`) when run with `--figure`; no Python.
- **Shared harness.** A seeded truth simulator and metrics (RMSE, NEES, NIS, runtime) shared by
  all examples, so filter comparisons are like for like. See [the harness](harness.md).
