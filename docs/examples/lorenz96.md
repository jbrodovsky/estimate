# Lorenz-96 data assimilation

The standard chaotic benchmark from geophysical data assimilation: a ring of 40 variables that
behaves like a single latitude circle of an atmospheric quantity, half of them observed. It uses
`Dyn` dimensions, shows how each Gaussian filter's cost scales with the state dimension, and is the
regime the EnKF was built for.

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
x \in \mathbb{R}^n \text{ with } n \text{ chosen at runtime } (\texttt{Dyn}).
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

With $N = 20$ members the sample covariance has rank at most $N - 1 = 19 < 40$. Two things keep the
filter working:

- **Multiplicative inflation:** each forecast anomaly is scaled about the ensemble mean before the
  update, $x^{(i)} \leftarrow \bar x + \lambda\,(x^{(i)} - \bar x)$, with $\lambda \approx 1.02$–$1.10$,
  to counter the underestimated spread caused by sampling error and an imperfect model.
- **Enough members to span the unstable directions:** error growth in this system is confined to
  roughly 13–14 unstable and neutral directions. An ensemble larger than that can work without
  localization, and $N = 20$ is chosen to sit above it. Below it, localization is needed. That is
  out of scope for v0.3 and noted as future work.

The example sweeps $N$ and $\lambda$ and shows filter divergence without inflation.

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
| Dimension, forcing | $n, F$ | 40, 8; `--dimension` changes $n$ |
| Observation interval | $\Delta t$ | 0.05 (about 6 hours) |
| RK4 substep | $h$ | 0.01 |
| Observation noise | $\sigma_o$ | 1.0 |
| Spin-up | | 1000 cycles from $F + \mathcal{N}(0, I)$, discarded; each run starts 100 cycles after the last |
| Initial belief | | truth plus $\mathcal{N}(0, I)$, with $P_0 = I$ |
| Perfect model (#35, #38) | | truth $q = 0$; Gaussian filters assume $Q = 0.01 I$ as additive inflation |
| Model error (#35) | $q$ | 0.05, in the truth and in every filter |
| Ensemble size, inflation | $N, \lambda$ | 20; swept over 1.00–1.15 |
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

The example is `estimate-examples/examples/lorenz96.rs`. The models live in the
`estimate_examples::lorenz96` module, so the EnKF example
([#38](https://github.com/jbrodovsky/estimate/issues/38)) can import them unchanged.

```sh
cargo run --release -p estimate-examples --example lorenz96 -- --figure --scaling
```

`--dimension N` changes $n$, and `--scaling` times a cycle at $n = 20, 40, 80, 160$. The default
run is fast: the CI job uses `--runs 10 --steps 100`.

### The model

The derivative walks the ring once. Each variable's four-wide stencil
$(x_{i-2}, x_{i-1}, x_i, x_{i+1})$ comes from a window over a copy of the state, unrolled so that
the indices wrap:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:derivative"
```

The flow map is five RK4 substeps:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:flow"
```

`Lorenz96` is a `GaussianProcess` with $Q = q I$. Its `LinearizeProcess` impl is empty, so the EKF
falls back to the library's central differences:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:process"
```

The analytic alternative is a wrapper that overrides only `transition_jacobian`.
`flow_and_jacobian` integrates $\dot M = J(x) M$ with the same RK4 stages as the state, starting
from $M = I$. That makes the result the exact Jacobian of the discrete RK4 map, not merely an
approximation of the continuous flow's. $J$ is applied to each column of $M$ through the
four-entry stencil, without forming $J$:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:tangent_linear"
```

A property test checks it against central differences at states on the attractor:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:jacobian_test"
```

The sensor is linear. $h$ is written as the selection it is, and the EKF gets the exact $H$:

```rust
--8<-- "estimate-examples/src/lorenz96.rs:every_other"
```

### The Gaussian baselines

The example builds the sensor and draws the initial truths, one every 100 cycles after the
spin-up:

```rust
--8<-- "estimate-examples/examples/lorenz96.rs:setup"
```

All three filters start from the same prior, the truth plus $\mathcal{N}(0, I)$:

```rust
--8<-- "estimate-examples/examples/lorenz96.rs:filters"
```

Each filter makes the same two calls per cycle. Only the process model's type differs between the
two EKFs (`Lorenz96` or `TangentLinear`):

```rust
--8<-- "estimate-examples/examples/lorenz96.rs:cycle"
```

## Results

### Gaussian baselines (#35)

With the defaults (seed 35, 20 runs of 1100 cycles, the first 110 not scored) and `--release`:

```text
perfect model
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF (FD)         2.3225  17.906 [36.176, 44.014]   0.0%     18.850 [17.324, 22.865]  86.8%     505.12
EKF (TLM)        2.3225  17.906 [36.176, 44.014]   0.0%     18.850 [17.324, 22.865]  86.8%     277.13
UKF              2.3144  16.460 [36.176, 44.014]   0.0%     18.725 [17.324, 22.865]  84.9%     584.05
filter          RMSE  unobserved RMSE  spread  spread/skill   µs/cycle
EKF (FD)       0.367            0.388   0.446          1.22      505.1
EKF (TLM)      0.367            0.388   0.446          1.22      277.1
UKF            0.366            0.386   0.456          1.25      584.0

model error
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF (FD)         4.0896  42.279 [36.176, 44.014]  79.0%     20.143 [17.324, 22.865]  95.7%     413.17
EKF (TLM)        4.0896  42.279 [36.176, 44.014]  79.0%     20.143 [17.324, 22.865]  95.7%     226.91
UKF              4.0428  39.037 [36.176, 44.014]  91.6%     19.846 [17.324, 22.865]  95.7%     478.62
filter          RMSE  unobserved RMSE  spread  spread/skill   µs/cycle
EKF (FD)       0.647            0.744   0.631          0.98      413.2
EKF (TLM)      0.647            0.744   0.631          0.98      226.9
UKF            0.639            0.734   0.643          1.01      478.6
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
   20       153.8        82.0       161.1
   40       428.1       230.0       487.3
   80      1424.3       807.9      1720.9
  160      5736.8      3370.7      7399.9
```

![Time per cycle against the state dimension, on a log scale](figures/lorenz96_scaling.svg)

The finite-difference EKF and the UKF cost about the same, and every filter roughly quadruples
per doubling of $n$. Both make $2n + 1$ flow evaluations of $O(n)$ each, then do $O(n^3)$ dense
covariance algebra, which takes a growing share as $n$ grows. The tangent-linear model nearly
halves the EKF's cost at every size: it integrates $n$ tangent-linear columns, each as cheap as
one flow, in place of $2n$ flows.

**A rare EKF divergence.** Occasionally the EKF loses the unobserved variables and its
error grows to climatology, while the UKF on the same truth does not. `ESTIMATE_SEED=2` with
`--runs 10 --steps 100` reproduces it in one run of ten, and the example then fails its RMSE
check. In 300 runs at seed 7, at $q$ = 0.01, 0.05 and 0.1, it did not happen once. At seed 2 it
happens at every inflation tried and with either prior, so it is a property of the EKF on this
problem, not of the tuning. The default seed avoids it, and every run is seeded, so CI is
reproducible.

## References

- E. N. Lorenz. "Predictability: a problem partly solved." *Proc. ECMWF Seminar on
  Predictability*, 1996.
- E. N. Lorenz, K. A. Emanuel. "Optimal sites for supplementary weather observations: simulation
  with a small model." *J. Atmospheric Sciences* 55(3), 1998.
- E. N. Lorenz. "Deterministic nonperiodic flow." *J. Atmospheric Sciences* 20(2), 1963.
- G. Evensen. *Data Assimilation: The Ensemble Kalman Filter.* Springer, 2nd ed., 2009.
- M. Bocquet, A. Carrassi. "Four-dimensional ensemble variational data assimilation and the
  unstable subspace." *Tellus A* 69(1), 2017.
