# Getting started

```sh
cargo add estimate
```

or, in `Cargo.toml`:

```toml
[dependencies]
estimate = "0.3"
```

Before 1.0, a minor release (0.x) may contain breaking changes; the
[changelog](https://github.com/jbrodovsky/estimate/blob/main/CHANGELOG.md) marks them.

## Features

| Flag    | Default | Enables |
|---------|---------|---------|
| `std`   | on      | `std` support (implies `alloc`) |
| `alloc` | on      | `Dyn` dimensions, Vec-backed particle/ensemble storage |
| `libm`  | off     | float math for `no_std` targets |

For a microcontroller, turn off the defaults and use fixed (`Const<N>`) dimensions, the
"Fixed size" tab below:

```toml
estimate = { git = "https://github.com/jbrodovsky/estimate", default-features = false, features = ["libm"] }
```

## The shape of a program

Every program has the same three steps: describe the problem with models, pick a filter, and run
the predict/update recursion. Here a constant-velocity target is tracked from position readings
with a Kalman filter. This code is compiled and tested in CI (`estimate/tests/getting_started.rs` and
`getting_started_dynamic.rs`), so it is always current.

The examples import `nalgebra` directly, so add it alongside `estimate` (or use the re-export,
`estimate::nalgebra`):

```toml
nalgebra = "0.35"
```

The program comes in two flavours. **Fixed size** is the default: states are stack-allocated
vectors such as `Vector2<f64>`, sizes are checked by the compiler, and the code runs without an
allocator, so it is what you put on a microcontroller. **Dynamic** uses heap-allocated `DVector`
and `DMatrix`, for problems whose size is only known when the program runs; it needs the `alloc`
feature and an operating system or allocator. Pick a tab, and every example in the guide that has
both flavours follows your choice.

=== "Fixed size (embedded)"

    ```rust
    --8<-- "estimate/tests/getting_started.rs:program"
    ```

=== "Dynamic (OS)"

    ```rust
    --8<-- "estimate/tests/getting_started_dynamic.rs:program"
    ```

What to notice:

- Each model is declared in two layers. `ProcessModel` and `MeasurementModel` say what the model
  is: its state, input and measurement types. `GaussianProcess` and `GaussianMeasurement` say what
  it can compute: a mean and a covariance. [Models](concepts/models.md) explains why, and what
  to implement when the noise is not Gaussian.
- The models implement `transition`, `process_noise`, `observe` and `measurement_noise`, and the
  filter calls nothing else. The same models would run unchanged in a UKF or particle filter.
- `LinearizeProcess` and `LinearizeMeasurement` are empty: the Jacobians default to central
  differences through $\boxplus$ / $\boxminus$. Override `transition_jacobian` and
  `observation_jacobian` when you have analytic ones.
- The two flavours make the same calls. Only the types differ, and in the dynamic one the model
  is written with matrix products, since a `DVector` has no `.x` and `.y`. See
  [Fixed and dynamic dimensions](concepts/models.md#fixed-and-dynamic-dimensions).
- `Kf` and `Ekf` are the same type. See [KF, EKF and ESKF are one filter](filters/index.md).
- `update` returns a report: NIS for consistency checks, and $\log p(z_k \mid z_{1:k-1})$ for
  comparing models.

For a model whose matrices are fixed, `model::LinearProcess` and `model::LinearMeasurement` save
writing the traits; the crate-level rustdoc shows that version.

## Building the docs

```bash
uvx --with-requirements docs/requirements.txt mkdocs serve
```

API reference: `cargo doc --workspace --no-deps --open`.
