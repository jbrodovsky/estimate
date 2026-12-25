# Example harness

Every example uses the shared harness in the `estimate-examples` crate, so comparisons between
filters, and between examples, are like for like. This page shows what the harness gives an
example and checks it end to end on the simplest possible system.

## What the harness provides

| Piece | What it does |
|---|---|
| `Options` | `--seed`, `--runs`, `--steps` and `--figure` from the command line (or `ESTIMATE_SEED`), with defaults the example picks. |
| `Simulator` | Draws the truth from a seeded generator: $x_k = f(x_{k-1}, u_k) \boxplus w_k$, $z_k = h(x_k) \boxplus v_k$. `simulate` returns one `Record { time, truth, input, measurement }` per step. |
| `MonteCarlo` | Accumulates RMSE, NEES and NIS over runs, and the runtime of the filter steps you wrap in `time`. |
| `Summary` | The printed table: RMSE, mean NEES and NIS against their 95% $\chi^2$ bounds, the percentage of steps inside them, and µs per step. |
| `Csv` | One file per run under `target/examples/<example>/`, for your own analysis. |
| `figure::Figure` | An SVG chart (lines, measurement dots, $\pm 2\sigma$ bands) saved to `docs/examples/figures/<example>.svg` when the example runs with `--figure`. Drawn in Rust with `plotters`. |

The error is taken with $\boxminus$ in the tangent space at the estimate, where $P_k$ lives, so
manifold states need nothing extra:

$$
e_k = x_k \boxminus \hat x_k, \qquad
\text{NEES}_k = e_k^\top P_k^{-1} e_k, \qquad
\text{NIS}_k = y_k^\top S_k^{-1} y_k
$$

For a linear Gaussian filter with the right model, NEES averaged over $N$ runs at step $k$ is
distributed as $\chi^2_{Nn} / N$, where $n$ is the state dimension (NIS: $\chi^2_{Nm} / N$). For a
nonlinear one this is [an approximation](../concepts/filters.md#when-they-are-a-diagnostic). The harness
checks each step against the two-sided 95% bounds. About 95% of steps should land inside; far fewer
means the filter is overconfident (NEES too high) or underconfident (too low). That is why the examples
ask for 80% and not 95%.

The same seed gives bit-identical output, so every number and figure on these pages can be
reproduced exactly.

## Smoke test: a 1-D random walk

The system is a position that drifts by white noise each step, measured directly by a noisy
sensor:

$$
\begin{aligned}
x_k &= x_{k-1} + w_k, & w_k &\sim \mathcal{N}(0,\ 0.1) \\
z_k &= x_k + v_k, & v_k &\sim \mathcal{N}(0,\ 1)
\end{aligned}
$$

This is a linear-Gaussian system, so the Kalman filter is optimal and must be consistent. If the
harness reports NEES or NIS outside its bounds here, the bug is in the harness or the filter, not
in the model. The example fails (non-zero exit) if fewer than 80% of steps are inside the bounds,
and CI runs it on every pull request.

```sh
cargo run -p estimate-examples --example random_walk -- --figure
```

### The models

!!! note "Dimensions"
    The random walk has one state, the stack-allocated `Vector1<f64>`. See
    [Dimensions are part of the type](../concepts/models.md#dimensions-are-part-of-the-type).

A model is a struct holding its parameters, a base trait that names its types, and one capability
trait per thing a filter may ask of it. [Models](../concepts/models.md) explains the two layers.
The process is written out in full, since this file is the template. `ProcessModel` names the
input, which here is `()` because nothing drives the walk. `GaussianProcess` is the model itself:
`transition` is $f(x) = x$ and `process_noise` is $Q = 0.1$. `LinearizeProcess` is the Jacobian
$F = 1$, which the Kalman filter uses to move its covariance:

```rust
--8<-- "estimate-examples/examples/random_walk.rs:random_walk"
```

`transition` returns the noise-free prediction. The model never adds the noise: it describes it
with $Q$, and each caller decides what to do with that. The filter adds $Q$ to its covariance,
and the simulator draws $w_k$ from it.

The sensor is linear with fixed matrices, so it needs no impls of its own. `LinearMeasurement`
implements `MeasurementModel`, `GaussianMeasurement` ($h(x) = Hx$ as `observe`, $R$ as
`measurement_noise`) and `LinearizeMeasurement` ($H$) from the two matrices:

```rust
--8<-- "estimate-examples/examples/random_walk.rs:position_sensor"
```

The example builds both once, from the constants at the top of the file:

```rust
--8<-- "estimate-examples/examples/random_walk.rs:models"
```

### The filter

The Kalman filter keeps a Gaussian belief, a mean $\hat x$ and a covariance $P$, and alternates
two steps:

$$
\begin{aligned}
\text{predict:}\quad & \hat x^- = f(\hat x, u), \qquad P^- = F P F^\top + Q \\
\text{update:}\quad & y = z \boxminus h(\hat x^-), \qquad S = H P^- H^\top + R, \qquad K = P^- H^\top S^{-1} \\
& \hat x = \hat x^- \boxplus K y, \qquad P = (I - K H) P^- (I - K H)^\top + K R K^\top
\end{aligned}
$$

`predict` takes the process model and its input, and `update` takes the measurement model and a
reading. Every quantity in the equations comes from a model method. The harness times the two
calls together:

```rust
--8<-- "estimate-examples/examples/random_walk.rs:step"
```

One Monte Carlo run simulates a truth from the same two models, runs the filter over it, and
scores each posterior against the truth:

```rust
--8<-- "estimate-examples/examples/random_walk.rs:run"
```

### Results

With the defaults (seed 42, 50 runs, 200 steps):

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
KF               0.5120   0.978 [0.647, 1.428]  98.0%        0.999 [0.647, 1.428]  95.0%       13.43
```

Run 0, with the filter's $\pm 2\sigma$ band:

![Random walk: truth, measurements and the KF estimate with its 2-sigma band](figures/random_walk.svg)

The runtime column is a debug build on a CI-class machine; use `--release` for real timings.

## Writing an example

`estimate-examples/examples/random_walk.rs` is the template. Its header lists the models and the
functions of the file in two tables, and every example follows the same layout:

1. Add `estimate-examples/examples/<name>.rs`. It runs with
   `cargo run -p estimate-examples --example <name>`. Start the file with a `//!` header that
   says what the example shows, lists the models and the traits each implements ("The models"),
   and lists the file's functions ("How this file is laid out").
2. Define the models. For each one, write a struct holding its parameters, implement the base
   trait (`ProcessModel<X>` with `type Input`, or `MeasurementModel<X>` with `type Z`), and add
   the capability traits its filters need, as `RandomWalk` does.
   [Which traits do I write?](../concepts/models.md#which-traits-do-i-write) has the table. A
   model with fixed matrices uses `LinearProcess` or `LinearMeasurement` instead. Models shared
   by several examples go in a module of the `estimate-examples` crate, such as
   `estimate_examples::tracking`.
3. Build the models once, in a `models` function, from the scenario's named constants.
4. Write one filter step as its own function: `predict`, then `update`, wrapped in
   `MonteCarlo::time`.
5. Write one Monte Carlo run as its own function: call `Simulator::simulate`, start the filter
   from its prior, and for each step call the filter step, `record` the posterior and the
   update's report, and write a `Csv` row.
6. Keep `main` short: read `Options::from_env` with the example's defaults, loop over the runs,
   print `Summary::HEADER` and the summary, and finish with a `check` that fails the example if
   the result is out of bounds.
7. When `options.figure` is set, build a `Figure` from run 0 and `save` it, then embed the SVG on
   the example's page.
8. Mark the model code and the filter step with `// --8<-- [start:name]` and
   `// --8<-- [end:name]`, and include them in the example's page with `--8<-- "path:name"`, so
   the page shows the code that runs.
