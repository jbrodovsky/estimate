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

For a consistent filter, NEES averaged over $N$ runs at step $k$ is distributed as
$\chi^2_{Nn} / N$, where $n$ is the state dimension (NIS: $\chi^2_{Nm} / N$). The harness checks each
step against the two-sided 95% bounds. About 95% of steps should land inside; far fewer means
the filter is overconfident (NEES too high) or underconfident (too low).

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

With the defaults (seed 42, 50 runs, 200 steps):

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
KF               0.5120   0.978 [0.647, 1.428]  98.0%        0.999 [0.647, 1.428]  95.0%       13.43
```

Run 0, with the filter's $\pm 2\sigma$ band:

![Random walk: truth, measurements and the KF estimate with its 2-sigma band](figures/random_walk.svg)

The runtime column is a debug build on a CI-class machine; use `--release` for real timings.

## Writing an example

1. Add `estimate-examples/examples/<name>.rs`. It runs with
   `cargo run -p estimate-examples --example <name>`.
2. Read `Options::from_env` with the example's defaults, build the models, and call
   `Simulator::simulate` once per run.
3. Wrap each `predict` and `update` in `MonteCarlo::time`, then `record` the posterior and the
   update's report.
4. Print `Summary::HEADER` and the summary, and write a `Csv` per run.
5. When `options.figure` is set, build a `Figure` from run 0 and `save` it, then embed the SVG on
   the example's page.

`estimate-examples/examples/random_walk.rs` is the template.
