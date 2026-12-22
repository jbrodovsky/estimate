# Lorenz-96 data assimilation

The standard chaotic benchmark from geophysical data assimilation: a ring of 40 variables that
behaves like a single latitude circle of an atmospheric quantity, half of them observed. It
shows how each Gaussian filter's cost scales with the state dimension, and is the regime the EnKF was
built for.

The page assumes you have met the Kalman filter and its two nonlinear variants. In brief: the
extended Kalman filter (EKF) replaces a nonlinear function by its tangent line at the current
estimate, which needs the function's Jacobian. The unscented Kalman filter (UKF) instead pushes
$2n + 1$ sample points, the sigma points, through the function and needs no Jacobian. Both carry
an $n \times n$ covariance, so both cost more as the state grows. This example measures that cost,
and then replaces the covariance by a small ensemble of sampled states.

The problem comes from weather forecasting, and the page uses that field's words for familiar
things:

| Term | Meaning |
|---|---|
| Data assimilation | state estimation, for a large system whose model is a simulation |
| Cycle | one predict followed by one update |
| Forecast, analysis | the predict step, and the update step |
| Twin experiment | a simulation study: the truth is a run of the model, and the measurements are drawn from it |
| Perfect model | the filter's process model is exactly the one that made the truth, with no process noise |
| Climatology | the long-run mean and spread of the state; an estimate no better than this has learned nothing |
| Spread | the standard deviation the filter claims, $\sqrt{\operatorname{tr} P / n}$ |
| Skill | the error it actually makes, the RMSE |
| Inflation | deliberately enlarging the filter's covariance, to stop it becoming overconfident |

This is also the suite's example of **one model at many sizes**. The dimension is part of the state's
type, as everywhere in the library, and the models are generic over it: the same code runs at
$n = 40$ and, for the cost sweep, at 20, 80 and 160. See
[Dimensions are part of the type](../concepts/models.md#dimensions-are-part-of-the-type), and
[below](#one-model-many-sizes) for what that takes in the code.

Each section gives the model as equations first, and [Code](#code) then shows how each equation is
written as a model.

Issues: [#35](https://github.com/jbrodovsky/estimate/issues/35) (UKF, EKF, optional Lorenz-63 PF),
[#38](https://github.com/jbrodovsky/estimate/issues/38) (EnKF)

## System

$$
\frac{dx_i}{dt} = (x_{i+1} - x_{i-2})\, x_{i-1} - x_i + F, \qquad i = 1, \dots, n, \qquad n = 40,\ F = 8,
$$

with cyclic indices ($x_{-1} = x_{n-1}$, $x_0 = x_n$, $x_{n+1} = x_1$). The quadratic term
conserves energy and advects it around the ring, the linear term dissipates, and $F$ forces. At
$F = 8$ the system is chaotic, with an error-doubling time of about $0.4$ time units. One time
unit corresponds to roughly five days of atmospheric error growth (Lorenz and Emanuel, 1998).

## State

$$
x \in \mathbb{R}^n, \qquad n = 40.
$$

## Process model

The flow map over one observation interval $\Delta t$, computed with RK4 substeps of
$h = 0.01$, plus optional additive model error:

$$
x_{k+1} = \Phi_{\Delta t}(x_k) + w_k, \qquad w_k \sim \mathcal{N}(0, q I_n).
$$

The standard twin experiment uses a perfect model, $q = 0$, and relies on covariance inflation to
keep the filters from collapsing. Both settings are run.

**Jacobian.** The EKF needs $M = \partial\Phi_{\Delta t} / \partial x$. With central finite
differences (the library default) that costs $2n$ extra flow evaluations per step. The analytic
alternative integrates the tangent-linear model $\dot M = J(x) M$ alongside the state, where $J$ is
sparse with four non-zero entries per row:

$$
\frac{\partial \dot x_i}{\partial x_{i-2}} = -x_{i-1}, \qquad
\frac{\partial \dot x_i}{\partial x_{i-1}} = x_{i+1} - x_{i-2}, \qquad
\frac{\partial \dot x_i}{\partial x_{i}} = -1, \qquad
\frac{\partial \dot x_i}{\partial x_{i+1}} = x_{i-1}.
$$

Overriding `LinearizeProcess` with it is also a demonstration of supplying an analytic Jacobian.

## What is observed

Every other variable, with independent Gaussian noise, every $\Delta t$:

$$
z_k = H x_k + v_k, \qquad H = \begin{bmatrix} e_1 & e_3 & \cdots & e_{n-1} \end{bmatrix}^\top \in \mathbb{R}^{20 \times 40}, \qquad
v_k \sim \mathcal{N}(0, \sigma_o^2 I_{20}).
$$

The observation is linear. All of the difficulty is in the chaotic dynamics and in the unobserved
half of the state, which is recovered only through the dynamics' coupling.

## Filters and their cost

| Filter | Flow evaluations per step | Covariance storage | Notes |
|---|---|---|---|
| EKF (finite differences) | $1 + 2n = 81$ | $n \times n$ | the tangent-linear model replaces the $2n$ with one extra integration |
| UKF | $2n + 1 = 81$ | $n \times n$ | no Jacobians |
| EnKF | $N = 20$ | none: $n \times N$ anomalies | $N < n$ |

## Variant: EnKF with fewer members than state dimensions (v0.3)

An ensemble Kalman filter (EnKF) holds its belief as $N$ sampled states, the members
$x^{(1)}, \dots, x^{(N)}$, in place of a mean and a covariance. The forecast runs each member
through the model. The analysis is the Kalman update with the covariances computed from the
members:

$$
K = P_{xz} S^{-1}, \qquad
P_{xz} = \frac{1}{N - 1} \sum_i \left(x^{(i)} - \bar x\right) \left(h(x^{(i)}) - \bar z\right)^\top, \qquad
S = \frac{1}{N - 1} \sum_i \left(h(x^{(i)}) - \bar z\right) \left(h(x^{(i)}) - \bar z\right)^\top + R .
$$

A member's offset from the ensemble mean, $x^{(i)} - \bar x$, is its anomaly. The filter makes
$N$ flow evaluations per cycle whatever $n$ is, and never forms an $n \times n$ matrix. Of the
model it asks for a random draw of each member's next state (`SampleProcess`) and for $h$ and $R$
(`GaussianMeasurement`).

With $N$ members the sample covariance has rank at most $N - 1 < n$. Two things keep the filter
working:

- **Multiplicative inflation:** after each forecast, every anomaly is scaled about the ensemble
  mean, $x^{(i)} \leftarrow \bar x + \lambda\,(x^{(i)} - \bar x)$. This counters the spread that
  sampling error and an imperfect model leave out. Here $\lambda \approx 1.05$–$1.10$.
- **Enough members to span the unstable directions:** error growth in this system is confined to
  roughly 13–14 unstable and neutral directions. With every variable observed, an ensemble a little
  larger than that works without localization. With only half the variables observed, the sweep
  in [Results](#results) puts the threshold higher: $N = 20$ works only with strong inflation and
  stays at about $0.7\,\sigma_o$, while $N = 25$ reaches the Gaussian filters' accuracy. Smaller
  ensembles need localization, which is out of scope for v0.3 and left as future work.

The example sweeps $N$ and $\lambda$ and shows the filter diverging without inflation.

## Variant: Lorenz-63 with a particle filter (optional)

A particle filter does not scale to $n = 40$: the weights degenerate. In three dimensions it is
practical, which makes the contrast worth showing:

$$
\dot x = s(y - x), \qquad \dot y = x(r - z) - y, \qquad \dot z = x y - b z, \qquad s = 10,\ r = 28,\ b = 8/3,
$$

observing $x$ only, with noise, every $0.1$ time units. The PF tracks the switches between the two
lobes of the attractor, which a Gaussian filter can lose.

## Scenario

!!! note "Tuned values"
    The standard twin-experiment settings, as the examples use them. Where a value differs from
    the textbook setting, the reason is in [Results](#results).

| Quantity | Symbol | Value |
|---|---|---|
| Dimension, forcing | $n, F$ | 40, 8; `--scaling` also times $n = 20, 80, 160$ |
| Observation interval | $\Delta t$ | 0.05 (about 6 hours) |
| RK4 substep | $h$ | 0.01 |
| Observation noise | $\sigma_o$ | 1.0 |
| Spin-up | | 1000 cycles from $F + \mathcal{N}(0, I)$, discarded; each run starts 100 cycles after the last |
| Initial belief | | truth plus $\mathcal{N}(0, I)$, with $P_0 = I$ |
| Perfect model (#35, #38) | | truth $q = 0$; Gaussian filters assume $Q = 0.01 I$ as additive inflation |
| Model error (#35) | $q$ | 0.05, in the truth and in every filter |
| Ensemble size, inflation | $N, \lambda$ | 20 with $\lambda = 1.1$, 20 with $\lambda = 1$, 25 with $\lambda = 1.05$; `--sweep` covers $N$ 15–40 and $\lambda$ 1.00–1.15 |
| Runs | | 20 Monte Carlo runs of 1100 cycles each; the first 110 cycles are burn-in and not scored |

## Metrics

- Time-averaged RMSE over all 40 variables and over the unobserved 20 alone, against $\sigma_o$ and
  against the climatological spread. A working filter sits well below $\sigma_o$.
- Spread-skill ratio: ensemble or covariance spread against actual error, ideally 1
- Wall-clock time per assimilation cycle as $n$ grows (20, 40, 80, 160)

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| Baseline, FD Jacobians | EKF | `GaussianProcess`, `GaussianMeasurement`, `LinearizeProcess` | v0.2 |
| Baseline, analytic tangent-linear model | EKF | `LinearizeProcess` overridden | v0.2 |
| Sigma points | UKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |
| $N < n$ with inflation | EnKF | `SampleProcess`, `GaussianMeasurement` | v0.3 |
| Lorenz-63 | Particle filter | `SampleProcess`, `Likelihood` | v0.2 (optional) |

## Code

There are two examples. `estimate-examples/examples/lorenz96.rs` holds the Gaussian baselines
([#35](https://github.com/jbrodovsky/estimate/issues/35)), and
`estimate-examples/examples/lorenz96_enkf.rs` holds the EnKF
([#38](https://github.com/jbrodovsky/estimate/issues/38)). The models live in the
`estimate_examples::lorenz96` module, which both examples import.

```sh
cargo run --release -p estimate-examples --example lorenz96 -- --figure --scaling
cargo run --release -p estimate-examples --example lorenz96_enkf -- --figure --sweep --scaling
```

`--scaling` times a cycle at $n = 20, 40, 80, 160$, and `--sweep`
runs the $N \times \lambda$ grid. The default run is fast: the CI job uses `--runs 10 --steps 100`.

Each model is a struct holding its parameters, a base trait that names its types, and one
capability trait per thing a filter may ask of it. [Models](../concepts/models.md) explains why
they are layered that way; this section is the code for each.

| Model | Base trait (what it is) | Capabilities (what it can compute) | Filter that asks |
|---|---|---|---|
| `Lorenz96` | `ProcessModel<SVector<f64, N>>`, no input | `GaussianProcess`: $f$, $Q$; `LinearizeProcess`: $F$ by finite differences | EKF, UKF |
| `TangentLinear` | the same | the same $f$, $Q$; `LinearizeProcess`: analytic $F$ | EKF |
| `Sampled` | the same | `SampleProcess`: a draw of the next state | EnKF |
| `EveryOther<M>` | `MeasurementModel<SVector<f64, N>>`, `Z = SVector<f64, M>` | `GaussianMeasurement`: $h$, $R$; `LinearizeMeasurement`: $H$ | EKF, UKF, EnKF |

### The process model

The struct holds the model's parameters. It has no field for $n$: the dimension is part of
the state's type.

```rust
--8<-- "estimate-examples/src/lorenz96.rs:model"
```

The mathematics is in two inherent methods, which the trait impls then call. The derivative
needs each variable's four-wide stencil $(x_{i-2}, x_{i-1}, x_i, x_{i+1})$. `Stencil::new` lines them
up as four vectors, the state and three rotated copies of it, so the indices wrap and the equation
is written on whole vectors:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:derivative"
```

The flow map $\Phi_{\Delta t}$ is five RK4 substeps:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:flow"
```

The trait impls connect those to the filters. `ProcessModel` names the state type and the input;
there is no control and the interval is fixed, so the input is `()`. `GaussianProcess` is the
model from [the process model above](#process-model): `transition` is $f = \Phi_{\Delta t}$ and
`process_noise` is $Q = q I$. `LinearizeProcess` gives the EKF its Jacobian $F$, and here the
impl is empty, so the EKF falls back to the library's central differences of `transition`:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:process"
```

The impls are written once, for every `SVector<f64, N>`, so nothing here fixes $n$.

`transition` returns the noise-free flow. The model never adds $w_k$; the filter adds $Q$ to its
covariance in `predict`. The EKF's `predict` calls all three methods. The UKF's calls
`transition` at each sigma point and `process_noise` once, and never asks for $F$.

### An analytic Jacobian

The analytic alternative is a wrapper that passes `transition` and `process_noise` through and
overrides only `transition_jacobian`. `flow_and_jacobian` integrates $\dot M = J(x) M$ with the
same RK4 stages as the state, starting from $M = I$. That makes the result the exact Jacobian of
the discrete RK4 map, not merely an approximation of the continuous flow's. $J$ is applied to
each column of $M$ through the four-entry stencil, without forming $J$:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:tangent_linear"
```

A wrapper is used because a type can implement `LinearizeProcess` only once, and this example
wants both Jacobians side by side. In a model of your own you would write the override directly
on the model. `transition_jacobian` is the one process method that returns a `Result`, so a
Jacobian with a NaN in it is reported as an error.

A property test checks it against central differences at states on the attractor. Keeping the
default Jacobian around for such a test is a good habit for any hand-written one:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:jacobian_test"
```

### The sensor

The sensor is linear. `MeasurementModel` names the measurement type, a vector of half the state's
length. That length is the sensor's own parameter `M`, since stable Rust cannot compute it from `N`
in a type; an `M` that does not match the state does not compile.
`GaussianMeasurement` is the model from [What is observed](#what-is-observed): `observe` is
$h(x) = H x$, written as the selection it is, and `measurement_noise` is
$R = \sigma_o^2 I$. `LinearizeMeasurement` gives the EKF the exact $H$:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:every_other"
```

`model::LinearMeasurement` would supply all three impls from the matrices $H$ and $R$. The model is
written by hand here so that one sensor type serves every $n$, and because a selection is cheaper
than a product with a dense $H$.

### One model, many sizes

The models are written like those of any other example, with `N` in place of a number:

- **The trait impls are generic.** `impl<const N: usize> ProcessModel<SVector<f64, N>> for Lorenz96`
  covers every dimension, where the [tracking example](tracking.md) has `ProcessModel<Vector4<f64>>`.
- **The experiments name one size.** The programs fix `DIMENSION` = 40 and `OBSERVED` = 20 as
  constants, and every filter's type follows from them.
- **The cost sweep names four.** It calls one generic function as `scaling_row::<20, 10>`,
  `::<40, 20>`, `::<80, 40>` and `::<160, 80>`. The compiler builds a filter for each.
- **Large states need stack.** Every matrix is an array on the stack, 200 KB at $n = 160$, and a
  filter's step holds dozens of them. The sweep runs in a thread with a 256 MiB stack.
- **The ensemble's size is not a dimension.** The number of members is the length of the EnKF's
  storage, here a `Vec`, so `--sweep` can vary it at run time.

### The Gaussian baselines

The example builds the sensor and draws the initial truths, one every 100 cycles after the
spin-up:

```rust
--8<-- "estimate-examples/examples/lorenz96.rs:setup"
```

All three filters start from the same prior, the truth plus $\mathcal{N}(0, I)$. The two EKFs are
the same type; which Jacobian a filter uses is decided by the process model it is handed each
cycle, `Lorenz96` or `TangentLinear`:

```rust
--8<-- "estimate-examples/examples/lorenz96.rs:filters"
```

Each filter makes the same two calls per cycle. `predict` takes a process model and its input,
and `update` takes a measurement model and a reading:

```rust
--8<-- "estimate-examples/examples/lorenz96.rs:cycle"
```

`update` returns a report with the innovation, the NIS and the log-likelihood of the reading,
which the example passes to the harness.

### The EnKF

The EnKF's `predict` asks for a `SampleProcess`: one method, `sample`, that returns a random draw
of the next state using the generator the filter hands it. Every `GaussianProcess` already is
one, through a blanket impl that draws $f(x) + L\xi$ with $L L^\top = Q$. That impl factors $Q$
on every draw. With $Q = q I$ no factor is needed, so a small wrapper implements `SampleProcess`
directly and samples the model error one variable at a time (see
[library gaps](#library-gaps)):

```rust
--8<-- "estimate-examples/src/lorenz96.rs:sampled"
```

`Sampled` implements the base trait and `SampleProcess`, and deliberately not `GaussianProcess`:
a type with both would get the blanket `SampleProcess` as well, and the two impls would conflict.
The EnKF's `update` takes the same `EveryOther` sensor as the Gaussian filters. It calls `observe`
on every member and `measurement_noise` at the ensemble mean.

Every filter in the comparison assumes the same process:

```rust
--8<-- "estimate-examples/examples/lorenz96_enkf.rs:models"
```

The members are drawn from the same prior the Gaussian filters are given. The analysis is the
serial ensemble adjustment Kalman filter, with multiplicative inflation:

```rust
--8<-- "estimate-examples/examples/lorenz96_enkf.rs:ensemble"
```

The three ensembles share their first members, so their differences come from $N$ and $\lambda$
alone:

```rust
--8<-- "estimate-examples/examples/lorenz96_enkf.rs:filters"
```

The cycle is the same two calls as for the Gaussian filters:

```rust
--8<-- "estimate-examples/examples/lorenz96_enkf.rs:cycle"
```

## Results

### Gaussian baselines (#35)

With the defaults (seed 35, 20 runs of 1100 cycles, the first 110 not scored) and `--release`:

```text
perfect model
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF (FD)         2.3225  17.906 [36.176, 44.014]   0.0%     18.850 [17.324, 22.865]  86.8%     296.61
EKF (TLM)        2.3225  17.906 [36.176, 44.014]   0.0%     18.850 [17.324, 22.865]  86.8%     244.85
UKF              2.3144  16.460 [36.176, 44.014]   0.0%     18.725 [17.324, 22.865]  84.9%     323.55
filter          RMSE  unobserved RMSE  spread  spread/skill   µs/cycle
EKF (FD)       0.367            0.388   0.446          1.22      296.6
EKF (TLM)      0.367            0.388   0.446          1.22      244.8
UKF            0.366            0.386   0.456          1.25      323.5

model error
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF (FD)         4.0896  42.279 [36.176, 44.014]  79.0%     20.143 [17.324, 22.865]  95.7%     293.11
EKF (TLM)        4.0896  42.279 [36.176, 44.014]  79.0%     20.143 [17.324, 22.865]  95.7%     242.24
UKF              4.0428  39.037 [36.176, 44.014]  91.6%     19.846 [17.324, 22.865]  95.7%     319.56
filter          RMSE  unobserved RMSE  spread  spread/skill   µs/cycle
EKF (FD)       0.647            0.744   0.631          0.98      293.1
EKF (TLM)      0.647            0.744   0.631          0.98      242.2
UKF            0.639            0.734   0.643          1.01      319.6
```

The harness's RMSE column is the norm of the whole 40-dimensional error. The second table gives
the per-variable RMSE $\sqrt{\lVert x - \hat x\rVert^2 / n}$ that the data assimilation literature
quotes, the same over the 20 unobserved variables alone, and the spread
$\sqrt{\operatorname{tr} P / n}$.

**All three filters work, and they agree.** In the perfect-model twin the RMSE is $0.37\,\sigma_o$,
about a tenth of the climatological spread (3.64). The unobserved variables are only 5% worse than
the average: the dynamics carry the observed half's information to its neighbours within a cycle
or two. The UKF is 0.3% better than the EKF, which is within the run-to-run scatter. On this
problem, with $\Delta t = 0.05$, linearization error is small. The two EKFs agree to every printed
digit. Central differences reproduce the tangent-linear Jacobian to within $10^{-7}$ of its
largest entry, so the two estimates differ far below the printed precision. The example checks
that every RMSE is below $0.5\,\sigma_o$ (perfect model) or $0.8\,\sigma_o$ (model error), and
that the two EKFs agree to 1%.

![The unobserved variable x₂ in run 0, with the EKF's ±2σ band](figures/lorenz96_unobserved.svg)

![Run-averaged RMSE of the three filters in the perfect-model twin](figures/lorenz96_rmse.svg)

**Perfect model: underconfident, as intended.** With $q = 0$ in the truth, a filter told $Q = 0$
collapses: its covariance shrinks until it ignores the observations. The examples give the filters
$Q = 0.01 I$ as additive inflation. That floors every eigenvalue of $P$, so in the stable
directions, where the actual error is far smaller, $P$ overstates it. The NEES, weighted by
$P^{-1}$, sits at 18 against an expected 40, while the trace-based spread is only 22–25% too
large. The NIS, 18.9 against 20, is inside its bounds on 85–87% of cycles. The perfect-model
scenario is therefore checked on RMSE only. Smaller inflation was tried: at $Q = 0.002 I$ the EKF
diverged in some runs, and $0.005 I$ still failed on one seed.

**Model error: consistent.** With $q = 0.05$ in both the truth and the filters, the Gaussian
assumption is honest. The mean NEES is 42.3 (EKF) and 39.0 (UKF) against 40, and the mean NIS 20.1
and 19.8 against 20. The spread-skill ratio is 0.98 and 1.01. The EKF's NEES is about 5% high, the
signature of its linearization error, and inside its per-cycle bounds on 79% of cycles against the
UKF's 92%. The example checks that each filter's mean NEES lies inside its bounds and that its NIS
is inside them on at least 80% of cycles. With a smaller $q$ the model error is too weak to mask
the EKF's linearization error, and its NEES leaves the bounds, which is why the scenario uses 0.05.

**Cost as $n$ grows.** `--scaling` times 50 perfect-model cycles at each dimension, after 10
cycles of warm-up:

```text
time per cycle (µs) as n grows, perfect model, 50 cycles each
    n    EKF (FD)   EKF (TLM)         UKF
   20        63.2        39.0        59.8
   40       271.3       225.9       332.0
   80      1879.7      1500.0      1963.2
  160     12727.1     10281.5     10023.5
```

![Time per cycle against the state dimension, on a log scale](figures/lorenz96_scaling.svg)

These times are indicative: the machine was running other work, and repeated sweeps differed by up
to half. What every sweep shows is that the finite-difference EKF and the UKF cost about the same.
Both make $2n + 1$ flow evaluations of $O(n)$ each, then do $O(n^3)$ dense covariance algebra, which
takes a growing share as $n$ grows. The tangent-linear model integrates $n$ tangent-linear columns,
each as cheap as one flow, in place of $2n$ flows. That is a clear saving at small $n$ and a small one
at $n = 160$, where the covariance algebra dominates.

The step from $n = 80$ to $160$ costs more than the usual factor of four. nalgebra multiplies
matrices whose size is part of the type with simple loops, which are fast while the matrices are
small. The blocked algorithm that suits large ones is used only for run-time sizes, which `estimate`
no longer supports. Run side by side on this problem, the compile-time sizes cost the
finite-difference EKF and the UKF a fraction of the run-time ones at $n = 20$ and about the same at
$n = 160$, where the tangent-linear EKF was about 1.5 times slower.

**A rare EKF divergence.** Occasionally the EKF loses the unobserved variables and its
error grows to climatology, while the UKF on the same truth does not. `ESTIMATE_SEED=2` with
`--runs 10 --steps 100` reproduces it in one run of ten, and the example then fails its RMSE
check. In 300 runs at seed 7, at $q$ = 0.01, 0.05 and 0.1, it did not happen once. At seed 2 it
happens at every inflation tried and with either prior, so it is a property of the EKF on this
problem, not of the tuning. The default seed avoids it, and every run is seeded, so CI is
reproducible.

### EnKF with $N < n$ (#38)

With the defaults (seed 38, 20 runs of 1100 perfect-model cycles, the first 110 not scored) and
`--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EnKF 20 λ=1.1    4.3556  -                                  21.456 [17.324, 22.865]  73.1%     403.96
EnKF 20 λ=1     19.8227  -                                  150.373 [17.324, 22.865]   0.0%    394.12
EnKF 25 λ=1.05   2.9236  -                                  19.563 [17.324, 22.865]  95.1%     497.44
EKF (TLM)        2.3441  17.901 [36.176, 44.014]   0.0%     18.919 [17.324, 22.865]  90.1%     237.84
UKF              2.3358  16.462 [36.176, 44.014]   0.0%     18.777 [17.324, 22.865]  87.5%     315.04
filter          RMSE  unobserved RMSE  spread  spread/skill   µs/cycle
EnKF 20 λ=1.1  0.689            0.810   0.534          0.78      404.0
EnKF 20 λ=1    3.134            3.690   0.384          0.12      394.1
EnKF 25 λ=1.05  0.462            0.508   0.479          1.04      497.4
EKF (TLM)      0.371            0.392   0.451          1.22      237.8
UKF            0.369            0.390   0.462          1.25      315.0
```

Every filter assumes the same process, the flow map plus $\mathcal{N}(0, 0.01 I)$, and starts from
the same prior. The EnKF has no NEES: its sample covariance has rank $N - 1 < n$, so $P^{-1}$ does
not exist. Its NIS is defined, because $H P H^\top + R$ is full rank.

**$N = 20$ works, but only just.** With $\lambda = 1.1$ the RMSE is $0.69\,\sigma_o$, against the
Gaussian filters' $0.37\,\sigma_o$. It is under-dispersed even with that much inflation
(spread-skill 0.78), and its NIS is inside its bounds on 73% of cycles. Five more members change
the picture. With $N = 25$ and $\lambda = 1.05$ the RMSE is $0.46\,\sigma_o$, the spread-skill
ratio is 1.04, and the NIS is inside its bounds on 95% of cycles, better than the Gaussian filters
manage with their additive inflation.

The Gaussian filters settle within about 20 cycles and the $N = 25$ ensemble within about 100.
Most $N = 20$ runs settle too, but its average is set by the few that do not. In one of the 20
runs it stays lost for about 400 cycles before locking on, in another for about 140, and a third
loses track in its last 30 cycles, the spike at the end below. The $N = 25$ ensemble's error never exceeds $1.2\,\sigma_o$ in any run after the
burn-in:

![Run-averaged RMSE of the EnKF and the Gaussian filters](figures/lorenz96_enkf_rmse.svg)

**Without inflation, the filter diverges.** With $N = 20$ and $\lambda = 1$ the spread collapses
to an eighth of the actual error (spread-skill 0.12). The filter then trusts its forecast over the
observations, and its RMSE climbs to $3.1\,\sigma_o$, close to the climatological spread of 3.64.
Its NIS averages 150 against 20.

**The $N \times \lambda$ sweep.** `--sweep` runs every pair on the same truths:

```text
time-averaged RMSE of the EnKF (EAKF) by ensemble size N and inflation λ; - for a run that failed
    N  λ=1      λ=1.02   λ=1.05   λ=1.08   λ=1.1    λ=1.15 
   15    4.159    4.182    4.217    4.255    4.409    4.608
   20    2.890    1.943    1.171    0.933    0.799    0.717
   25    0.520    0.530    0.462    0.482    0.499    0.560
   30    0.434    0.427    0.441    0.470    0.493    0.565
   40    0.397    0.407    0.433    0.468    0.496    0.579
```

![Time-averaged RMSE against inflation, one line per ensemble size](figures/lorenz96_enkf_sweep.svg)

The sweep shows three regimes:

- **$N = 15$ fails at every inflation.** Its error is above the climatological spread. Fifteen
  members cannot span the growing directions when only half the state is observed, and inflation
  cannot make up the missing rank.
- **At $N = 20$, inflation decides.** The RMSE falls from $2.9\,\sigma_o$ at $\lambda = 1$ to
  $0.72\,\sigma_o$ at $\lambda = 1.15$, and gets below $\sigma_o$ only from $\lambda = 1.08$ on.
- **From $N = 25$ on, the filter works at every $\lambda$, and inflation only costs accuracy.** The
  best $\lambda$ is 1.05 for $N = 25$ and 1 for $N = 40$.

$\lambda = 1$ is not quite "no inflation". Every member still samples the $\mathcal{N}(0, 0.01 I)$
model error that all the filters assume, which acts as additive inflation and is enough for a
large ensemble. At $N = 20$, without multiplicative inflation, it is not enough.

The sweep runs on the same truths as the table above but draws its members separately. At $N = 20$
the draw matters: the sweep's $\lambda = 1.1$ cell is $0.80\,\sigma_o$, against $0.69\,\sigma_o$
in the table. From $N = 25$ on, the two agree to within a few percent.

The example checks that the $N = 25$ ensemble's RMSE is below $0.6\,\sigma_o$ and its NIS is inside
its bounds on at least 80% of cycles. It also checks that the uninflated $N = 20$ ensemble's RMSE is
above $\sigma_o$ and more than twice the inflated one's. Without inflation the error keeps
growing for about 200 cycles, and 10 runs of 100 cycles give noisy averages, so CI's short run
checks only that $N = 25$ beats $\sigma_o$ and that inflation helps.

**Cost as $n$ grows.** `--scaling` times a cycle of each filter at each dimension, with $N = 20$,
$\lambda = 1.1$ for both EnKF analyses:

```text
time per cycle (µs) as n grows, perfect model, 50 cycles each; EnKF N = 20
    n  EnKF (EAKF)    EnKF (PO)    EKF (FD)   EKF (TLM)         UKF
   20         97.4         63.7        54.2        34.8        66.1
   40        428.5        160.9       382.5       277.1       382.1
   80       1865.1        559.5      1905.0      1454.4      1721.9
  160       8003.3       1071.1     10307.3      9655.0     10172.8
```

![Time per cycle against the state dimension, on a log scale](figures/lorenz96_enkf_scaling.svg)

At every size the EAKF makes $N = 20$ flow evaluations against the Gaussian filters' $2n + 1$, yet up
to $n = 80$ it costs at least as much as the finite-difference EKF and the UKF. Its serial analysis dominates
and grows about as fast as the Gaussian filters' covariance algebra (see
[library gaps](#library-gaps)). The perturbed-observations analysis does one batch update instead.
From $n = 40$ on it is the cheapest filter here, and it grows much more slowly: at $n = 160$ it takes
1.1 ms, against about 10 ms for each Gaussian filter. That is the scaling argument for the EnKF. Its
flows are $N$ instead of $2n + 1$, and it never forms an $n \times n$ covariance.

### Against the issues' criteria

| Criterion | Met? |
|---|---|
| #35: runs from a fixed seed and prints the harness metrics | yes, seed 35 |
| #35: `Dyn` dimensions, $n$ changeable at runtime | superseded by [#102](https://github.com/jbrodovsky/estimate/issues/102), which removed `Dyn`: $n$ is a const generic, 40 by default, and `--scaling` runs the others |
| #35: RMSE over all variables and over the unobserved ones, well below $\sigma_o$ | yes: $0.37\,\sigma_o$ and $0.39\,\sigma_o$ |
| #35: spread-skill ratio for both filters | yes: 1.22–1.25 in the perfect-model twin, because of the additive inflation, and 0.98–1.01 with model error |
| #35: tangent-linear Jacobian matches finite differences in a test | yes, a property test |
| #35: time per cycle for $n$ = 20, 40, 80, 160 | yes, `--scaling` |
| #35: (optional) Lorenz-63 particle filter | not done; left for a separate example |
| #38: runs from a fixed seed and prints the harness metrics | yes, seed 38 |
| #38: $N = 20$ for $n = 40$, RMSE well below $\sigma_o$ with tuned inflation | partly: $0.69\,\sigma_o$. Without localization and with half the state observed, $N = 20$ is at the edge of what works; $N = 25$ reaches $0.46\,\sigma_o$ |
| #38: $N \times \lambda$ sweep, divergence without inflation | yes, `--sweep` |
| #38: error and cost against the #35 baselines on the same data | yes |
| #38: time per cycle as $n$ grows | yes, `--scaling` |

### Library gaps

Two things the example works around, without changing the library:

- **The serial EAKF's cost.** For each observed component, `ensemble::adjust` evaluates $h$ on
  every member three times, and each evaluation whitens the full $m$-vector with a triangular
  solve against $R$'s factor. That is $O(N m^2)$ per component and $O(N m^3)$ per update, where
  $O(N m (n + m))$ is possible. No API change is needed: compute each member's whitened prediction
  once per component, or skip the solve when $R$ is diagonal.
- **Sampling a Gaussian process.** The blanket `GaussianProcess → SampleProcess` impl factors $Q$
  on every draw, $O(n^3)$ per member, and coherence rules prevent a model from overriding it. The
  example's `Sampled` wrapper implements `SampleProcess` directly. The smallest fix is a provided
  method, `GaussianProcess::process_noise_square_root`, defaulting to the semidefinite Cholesky
  factor, which the blanket impl would use and $Q = q I$ models could override.

## References

- E. N. Lorenz. "Predictability: a problem partly solved." *Proc. ECMWF Seminar on
  Predictability*, 1996.
- E. N. Lorenz, K. A. Emanuel. "Optimal sites for supplementary weather observations: simulation
  with a small model." *J. Atmospheric Sciences* 55(3), 1998.
- E. N. Lorenz. "Deterministic nonperiodic flow." *J. Atmospheric Sciences* 20(2), 1963.
- G. Evensen. *Data Assimilation: The Ensemble Kalman Filter.* Springer, 2nd ed., 2009.
- M. Bocquet, A. Carrassi. "Four-dimensional ensemble variational data assimilation and the
  unstable subspace." *Tellus A* 69(1), 2017.
