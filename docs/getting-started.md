# Getting started

In `Cargo.toml`:

```toml
[dependencies]
estimate = "0.3"
nalgebra = "0.35"
```

`nalgebra` supplies the vector and matrix types your models use. `estimate` 0.3 needs version 0.35
exactly, because its API takes nalgebra's types (it also re-exports the crate as
`estimate::nalgebra`).

Before 1.0, a minor release (0.x) may contain breaking changes; the
[changelog](https://github.com/jbrodovsky/estimate/blob/main/CHANGELOG.md) marks them. This
guide follows the `main` branch; anything the latest release does not have yet is marked
"unreleased".

## On a microcontroller

`estimate` is `no_std`, never allocates, and has no Cargo features to choose: the same crate runs on
a desktop and on a microcontroller. nalgebra does have a default `std` feature, which has to go:

```toml
[dependencies]
estimate = "0.3"
nalgebra = { version = "0.35", default-features = false }
```

Float math such as $\sin$ and $\sqrt{\cdot}$ comes from the pure-Rust `libm` crate. When something
in the build turns nalgebra's `std` on, as its default does on a desktop, the platform's math
library is used instead.

!!! note "Version 0.3.0"
    A crate without features is unreleased: it is on `main`, not in 0.3.0. With 0.3.0, a
    microcontroller also needs `default-features = false, features = ["libm"]` on `estimate`.

## The shape of a program

Every program has the same three steps: describe the problem with models, pick a filter, and run
the predict/update recursion. Here a constant-velocity target is tracked from position readings
with a Kalman filter. This code is compiled and tested in CI
(`estimate/tests/getting_started.rs`), so it is always current. The states are stack-allocated
vectors such as `Vector2<f64>`, and their sizes are part of the types, so a matrix of the wrong
shape does not compile.

```rust
--8<-- "estimate/tests/getting_started.rs:program"
```

Paste it into `src/main.rs`, and `cargo run` prints:

```text
log-likelihood of the readings: -5.88
position: 6.00 ± 0.36
velocity: 0.99 ± 0.17
```

Only `println!` and the `Vec` of NIS values need `std`. The models and the filter calls build
for a microcontroller as they are.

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
- `Kf` and `Ekf` are the same type. See [KF, EKF and ESKF are one filter](filters/index.md).
- The belief is a mean and a covariance. The square roots of the covariance's diagonal are the
  standard deviations printed after each $\pm$.
- `update` returns a report: NIS for consistency checks, and $\log p(z_k \mid z_{1:k-1})$ for
  comparing models.

For a model whose matrices are fixed, `model::LinearProcess` and `model::LinearMeasurement` save
writing the traits; the crate-level rustdoc shows that version.

## Where next

- [Models](concepts/models.md): write the models for your own problem.
- [Choosing a filter](filters/index.md#choosing-one): which one fits it.
- [Outliers](concepts/filters.md#outliers) and [late measurements](filters/fusion.md): what real
  sensors do.
- [API reference](https://docs.rs/estimate) on docs.rs.
