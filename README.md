<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jbrodovsky/estimate/main/docs/assets/brand/banner-dark.svg">
    <img alt="estimate: Recursive Bayesian estimation in Rust. Written the way the math is written." src="https://raw.githubusercontent.com/jbrodovsky/estimate/main/docs/assets/brand/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://crates.io/crates/estimate"><img alt="crates.io" src="https://img.shields.io/crates/v/estimate?style=flat-square&logo=rust&color=0B6FA8"></a>
  <a href="https://docs.rs/estimate"><img alt="docs.rs" src="https://img.shields.io/docsrs/estimate?style=flat-square&logo=docsdotrs&label=docs.rs"></a>
  <a href="https://github.com/jbrodovsky/estimate/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/jbrodovsky/estimate/ci.yml?branch=main&style=flat-square&logo=github&label=CI"></a>
  <a href="https://jbrodovsky.github.io/estimate/"><img alt="user guide" src="https://img.shields.io/badge/guide-GitHub%20Pages-0B6FA8?style=flat-square&logo=materialformkdocs&logoColor=white"></a>
  <a href="https://docs.rs/estimate"><img alt="no_std, allocation-free" src="https://img.shields.io/badge/no__std-allocation--free-0B6FA8?style=flat-square"></a>
  <a href="https://github.com/jbrodovsky/estimate/blob/main/rust-toolchain.toml"><img alt="MSRV" src="https://img.shields.io/crates/msrv/estimate?style=flat-square&label=MSRV"></a>
  <a href="https://github.com/jbrodovsky/estimate#license"><img alt="license" src="https://img.shields.io/crates/l/estimate?style=flat-square"></a>
</p>

# estimate

Recursive Bayesian estimation in Rust, written the way the math is written.

> **Status:** v0.6.2 is on [crates.io](https://crates.io/crates/estimate); the API may still
> change between minor versions before 1.0. Manifolds (ℝⁿ, SO(2), SO(3)), the model and filter
> traits, every filter in the catalog below (KF/EKF/ESKF, UKF, information, particle, histogram,
> EnKF and RBPF) and the delayed-measurement wrappers are implemented. Worked examples cover 2-D
> tracking, 2-D navigation, attitude on SO(3), battery state of charge on a Cortex-M4F, an
> epidemic, machine health and Lorenz-96.
>
> ```sh
> cargo add estimate
> ```

## Thesis

**estimate** is a library for recursive Bayesian estimation in Rust, written the way the math is written. Filters only ever call the model's functions — f(x), h(x), and the noise models — and never know what problem they are solving. States live on manifolds, so the same filter code handles vectors, rotations, and poses. One API runs from a desktop research notebook to a microcontroller.

**Positioning:** FilterPy's breadth, with manifold rigor and embedded deployability. No Rust crate currently occupies this niche: existing crates are single-filter (`adskalman`, `kfilter`), abandoned (`filter`, `ukf`, `eskf`), or domain-locked (`nyx-space`).

## Scope and non-goals

Scope is **recursive Bayesian estimation of state-space models**: computing p(xₖ | z₁:ₖ) one step at a time, for any domain — navigation, tracking, robotics, finance, epidemiology.

Non-goals for v1, stated up front to prevent scope creep:

- Smoothers for particle, grid and ensemble beliefs. A Kalman filter's belief can be [smoothed](https://jbrodovsky.github.io/estimate/filters/kalman/#looking-back-the-smoother), and the filter traits know nothing of it
- Factor graphs and batch MAP optimization
- Parameter learning (EM, gradient-based)
- MCMC and general probabilistic programming
- Domain-specific models (INS mechanization, sensor models) — these belong in downstream crates

## Design principles

1. **Math-first API.** Code reads like the equations. Models describe the problem; filters implement inference; neither knows the other's internals.
2. **Manifolds are first-class.** ⊞/⊟ is the abstraction the Gaussian and sampling filters are built on. Vector spaces are the trivial case, not the default assumption.
3. **Capability-based models.** A model implements what it can (Gaussian, sampleable, density, linearizable). Each filter requires only what it needs, so one model runs across filter families.
4. **Embedded-capable from day one.** The core is `no_std`, allocation-free, and panic-free, with no features to configure: the same crate runs on a desktop and a microcontroller.
5. **Static dispatch.** Generic, monomorphized code; no `dyn Filter`. Deterministic and inlinable.
6. **Correctness is verified, not claimed.** Every filter ships with Monte Carlo consistency tests against analytic cases.

## Architecture

Three layers, each depending only on the one below: **geometry** (manifolds), **models** (what the problem is), and **filters** (how inference is done). Scalar genericity (`T: RealField`) is omitted from the sketches below for brevity.

### Geometry: the manifold layer

A state lives on an n-dimensional manifold; all uncertainty lives in its tangent space ℝⁿ. Two operators define it, satisfying x ⊞ (y ⊟ x) = y and (x ⊞ δ) ⊟ x = δ.

```rust
pub trait Manifold: Clone {
    type Scalar: RealField;
    type Dim: DimName;                              // n, as Const<N>
    fn boxplus(&self, delta: &Tangent<Self>) -> Self;  // x ⊞ δ
    fn boxminus(&self, base: &Self) -> Tangent<Self>;  // y ⊟ x
}
```

- Provided impls: ℝⁿ (trivial), `So2` and `So3` in v0.1; SE(2), SE(3) and SE₂(3) later.
- Perturbation side (left/global vs. right/local) is part of the type, e.g. `So3<f64, Right>`. It changes every Jacobian, so it is never a runtime flag.
- Composite states will use `#[derive(Manifold)]` (planned) with a declared dimension; the macro emits a compile-time check that it equals the sum of its components.

### Models: capability traits

Models own f, h and the noise; they never see the filter. Base traits carry only types:

```rust
pub trait ProcessModel<X> { type Input; }       // Input = () if none; time goes here
pub trait MeasurementModel<X> { type Z; }
```

Capabilities are layered on top. A filter's impl names only the ones it needs.

| Capability              | Provides                 | Required by            |
| ----------------------- | ------------------------ | ---------------------- |
| `GaussianProcess`     | `transition` f(x, u), `process_noise` Q(x, u) | KF, EKF, UKF, IF |
| `SampleProcess`       | x′ \~ p(· \| x, u)     | PF, EnKF               |
| `TransitionDensity`   | log p(x′ \| x, u)       | Histogram              |
| `GaussianMeasurement` | `observe` h(x), `measurement_noise` R(x) | KF, EKF, UKF, IF, EnKF |
| `Likelihood`          | log p(z \| x)            | PF, Histogram          |
| `LinearizeProcess`, `LinearizeMeasurement` | `transition_jacobian` F, `observation_jacobian` H | KF, EKF, IF |

Blanket impls make Gaussian models usable everywhere: every `GaussianProcess` is a `SampleProcess` (sample w in the tangent space, apply ⊞), and every `GaussianMeasurement` is a `Likelihood` (via z ⊟ h(x)). There is no blanket `TransitionDensity`: on a manifold the tangent Gaussian is only an approximation of that density. Sampling takes the caller's `rand_core::Rng`; the core never constructs one. `LinearizeProcess` and `LinearizeMeasurement` have default central-difference Jacobians taken with respect to the tangent perturbation; users override them with analytic Jacobians.

Late measurements are not a model's concern: `fusion::Rollback` and `fusion::DelayedHorizon` wrap any filter and replay or delay its steps. One capability is optional there. With `SplitInput`, a measurement may fall between two predicts, and the model must then guarantee that the two parts of a split step do what the whole step does: the same mean, f(f(x, u₁), u₂) = f(x, u), and the same accumulated noise, F₂ Q(u₁) F₂ᵀ + Q(u₂) = Q(u).

### Filters: belief + predict + update

```rust
pub trait Filter {
    type State;
    type Belief;                    // (mean, cov) | particles | probability vector
    fn belief(&self) -> &Self::Belief;
}

pub trait Predict<P: ProcessModel<Self::State>>: Filter {
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError>;
}

pub trait Update<H: MeasurementModel<Self::State>>: Filter {
    type Report: UpdateReport;
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<Self::Report, FilterError>;
}

// Requirements live on the impl, not the trait:
impl<X: Manifold, C: Covariance<..>, P: LinearizeProcess<X>> Predict<P> for KalmanFilter<X, C> { … }
impl<X: Manifold, P: GaussianProcess<X>>                     Predict<P> for Ukf<X> { … }
impl<X, P: SampleProcess<X>>                             Predict<P> for ParticleFilter<X> { … }
```

- Heterogeneous measurements are natural: one filter implements `Update<H>` for every compatible model, so GNSS, baro and terrain updates are just different `H` types.
- `UpdateReport` must expose `log_marginal_likelihood()` — the one diagnostic every filter can compute, enabling model comparison and parameter estimation downstream. Filter-specific reports add NIS and innovation (Gaussian) or effective sample size (particle).
- Errors (singular S, gated-out measurement, particle degeneracy) return `FilterError`; the core never panics.
- Covariance reset after a manifold update (P ← G P Gᵀ) is explicit and opt-in.

### Crate layout

```
estimate/            core: manifold, model, filter traits + all filters (no_std)
estimate-examples/   worked examples and their simulation harness; firmware/ and battery-monitor/ are the battery example on a microcontroller (unpublished)
estimate-py/         PyO3 bindings (later)
```

## Dimensions and embedded strategy

One codebase serves desktop and embedded because there is only one kind of filter: every dimension is a compile-time `Const<N>`, so every filter is stack-allocated and `no_std`. nalgebra's run-time dimension `Dyn` is not supported; it was through v0.3, but no example needed it. A desktop-first API was rejected: retrofitting static dimensions onto it would be a rewrite, not a port.

- **State dimension** is static: it is part of the model, and mismatched H/P shapes are compile errors instead of in-flight failures. A model that should run at several sizes is generic over `N`.
- **Collection sizes** (particle count, histogram cells, ensemble size) are a separate axis: storage is anything viewable as a slice, a fixed-capacity array on a microcontroller or the caller's own `Vec` on a desktop.
- **Trait-bound noise stays inside the crate.** Users see type aliases (`Ekf<X>`, `Ukf<X>`) and the derive macro.
- **Composite dimensions:** stable Rust lacks `generic_const_exprs`, so `#[derive(Manifold)]` takes a declared dimension and statically asserts it. Migrates cleanly once the feature stabilizes.
- **Linear algebra:** commits to nalgebra. faer is faster for large matrices but dynamic-only; typical state sizes (6–50) favor static nalgebra.

There are no feature flags. Serialization of beliefs and reports, behind a `serde` feature, is planned.

**Enforcement:** the crate is `#![no_std]` with no feature that turns it off. CI lints and builds it for `thumbv7em-none-eabihf` on every PR, and clippy denies `unwrap`, `expect`, `panic` and unchecked indexing in the core. Hot paths are checked with `no-panic`.

## Filter catalog and roadmap

v0.1 proves the trait design on the simplest Gaussian filters; v0.3 proves it composes. The generic Bayes filter is the trait layer itself, not an implementation — for continuous states it requires integrals you can't compute; the histogram filter is its exact discrete realization.

| Filter                       | Release | Belief                   | Model capabilities required                          | Uses manifold                   |
| ---------------------------- | ------- | ------------------------ | ---------------------------------------------------- | ------------------------------- |
| Kalman (KF / EKF / ESKF)     | v0.1    | mean, cov                | Gaussian + `LinearizeProcess` / `LinearizeMeasurement` | Yes                         |
| Unscented Kalman (UKF)       | v0.2    | mean, cov                | Gaussian                                             | Yes                             |
| Information (IF / EIF)       | v0.2    | info vector, info matrix | Gaussian + `Linearize`                             | Vector only                     |
| Particle (bootstrap, SIR)    | v0.2    | weighted particles       | `SampleProcess` + `Likelihood`                   | ⊞ for noise, ⊟ for statistics |
| Histogram / grid             | v0.2    | probability vector       | `TransitionDensity` + `Likelihood`               | No                              |
| Ensemble Kalman (EnKF)       | v0.3    | ensemble                 | `SampleProcess` + `GaussianMeasurement`          | Yes                             |
| Rao-Blackwellized PF (RBPF)  | v0.3    | particles × Gaussians   | `ConditionallyLinearProcess` + `ConditionallyLinearMeasurement` | Yes (nonlinear part)  |
| RBPF with one covariance     | next    | particles × means, cov  | `SharedLinearProcess` + `SharedLinearMeasurement`    | Yes (nonlinear part)            |

**KF, EKF and ESKF are one type**, `gaussian::KalmanFilter`; `Kf<X>` and `Ekf<X>` are aliases of it. The KF is the EKF on a linear model (`LinearProcess` / `LinearMeasurement` supply exact Jacobians), and the ESKF is the EKF on a manifold, where δ is the error state.

**RBPF is the design's acid test.** It is pure composition: `RaoBlackwellizedParticleFilter<T, N, F, S, R>` holds particles over the nonlinear part `N`, each carrying its own Gaussian filter `F` (a `Kf`) over the conditionally linear part. The per-particle work is that filter's own `predict` and `update` with `LinearProcess` / `LinearMeasurement` models built per particle, and resampling is the particle filter's.

Candidates after v0.3: IMM, cubature KF, auxiliary and regularized PFs, iterated EKF, invariant EKF.

## Verification strategy

Every filter merges only with statistical evidence that it is consistent, not just unit tests that it runs.

- **Analytic ground truth:** on linear-Gaussian problems, EKF, UKF and IF must match the KF to numerical tolerance, and the EnKF must converge to it as the ensemble grows; the histogram filter must converge to the KF as grid resolution increases.
- **Monte Carlo consistency:** NEES and NIS tests against χ² bounds over N runs, on canonical benchmarks (constant-velocity tracking, pendulum, SO(3) attitude, range-bearing localization).
- **Manifold properties:** property-based tests (`proptest`) for the ⊞/⊟ axioms and Jacobian correctness (analytic vs. finite difference) on every provided manifold.
- **Cross-validation:** reference results from FilterPy on shared benchmarks.
- **Embedded:** the `no_std` build and the panic lints from the previous section.

## Adoption

The code alone won't make it the go-to library; FilterPy owes its position largely to its companion book and examples.

- **Worked examples across domains:** target tracking, robot localization, attitude estimation, a stochastic-volatility finance model, and an SIR epidemic model. Every example uses the same traits, which is the strongest demo of the thesis.
- **Docs that show the math:** each filter's rustdoc states its equations next to the code that implements them.
- **Python bindings (`estimate-py`):** Rust filters driven from Python notebooks. Python only learns a state's size at run time, so the bindings will compile the filters for a set of dimensions and choose among them; Python users write models in Python and pay a callback cost, or use built-in Rust models for speed.
- **Licensing:** dual MIT / Apache-2.0, the Rust ecosystem norm.

## Layout

```
estimate/          core crate (no_std): manifold, model, covariance, filter, filter families
estimate-examples/ worked examples and the shared simulation harness (unpublished); firmware/ replays the
                   battery example on a Cortex-M4F, battery-monitor/ deploys it on a real board
xtask/             repository tooling (`cargo xtask doc-lint`)
docs/              user guide (MkDocs); docs/design.md records design decisions
mkdocs.yml         docs site config
```

`just doctor` lists the developer tools you have and what the missing ones are for. Preview the docs with `just serve`, or `uvx --with-requirements docs/requirements.txt mkdocs serve`.

## Running the full CI locally

To use or change `estimate`, you need [Rust](https://rustup.rs) and the linker that its installer
asks for (on Ubuntu, `sudo apt install build-essential`): `cargo build` and `cargo test` need
nothing else. The tools below are optional. With all of them, `just ci` runs every job of
[`ci.yml`](.github/workflows/ci.yml) on your computer, the embedded ones included, and each recipe
also runs alone. The commands are for Ubuntu, and the recipes need a Linux with bash and coreutils,
for `timeout` around the emulators.

| Tool | Recipes that need it | Install |
|---|---|---|
| [just](https://github.com/casey/just) | all of them | `cargo install --locked just` |
| [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) | `just deny`, `just audit` | `cargo install --locked cargo-deny` |
| [cargo-tarpaulin](https://github.com/xd009642/tarpaulin) | `just coverage` | `cargo install --locked cargo-tarpaulin` |
| [uv](https://docs.astral.sh/uv/) | `just user-guide`, `just serve` | from its site |
| [cargo-semver-checks](https://github.com/obi1kenobi/cargo-semver-checks) | `just semver` | `cargo install --locked cargo-semver-checks` |
| GNU `size` | `just bare-metal`, for the size of the firmware | `sudo apt install binutils` |
| [QEMU](https://www.qemu.org) | `just qemu`: the battery firmware on an emulated Cortex-M4F | `sudo apt install --no-install-recommends qemu-system-arm` |
| [Renode](https://renode.io) 1.17 | `just renode`: the battery monitor on an emulated Nucleo-F446RE with its sensor | below |

The ARM builds need no cross compiler: [`rust-toolchain.toml`](rust-toolchain.toml) adds the
`thumbv7em-none-eabihf` target with the first `cargo` command, and Rust's own linker links the
firmware, so there is no `arm-none-eabi-gcc` to install.

Renode isn't in the package archives. CI takes the portable archive of 1.17.1, which needs no
installation:

```bash
curl -fsSLO https://github.com/renode/renode/releases/download/v1.17.1/renode-1.17.1.linux-portable.tar.gz
mkdir -p ~/.local/opt/renode
tar -xzf renode-1.17.1.linux-portable.tar.gz -C ~/.local/opt/renode --strip-components=1
export RENODE=~/.local/opt/renode/renode   # or put that folder on the PATH
```

`just doctor` says which of these tools you have, and [CONTRIBUTING.md](CONTRIBUTING.md) what each
job checks.

## Roadmap

- **v0.1** — traits, `Manifold` (ℝⁿ, SO(2), SO(3)), KF/EKF/ESKF, examples harness, and the tracking, navigation, attitude and battery examples *(released 2026-12-08)*
- **v0.2** — UKF, information filter, particle filter, histogram filter, delayed fusion *(released 2026-12-12)*
- **v0.3** — EnKF, RBPF *(released 2026-12-14)*
- **v0.4** — covariance reset for the UKF, batched late measurements, and one `no_std` build with no features; v0.4.1 adds measurement gating, consistency statistics and health checks *(released 2026-12-22)*
- **v0.5** — reports of late measurements and times between predicts, and fixes for overflow, rounding and invalid covariances *(released 2026-12-23)*
- **Next** — the remaining worked examples ([`example` issues](https://github.com/jbrodovsky/estimate/labels/example)), then the candidates after v0.3 listed under the filter catalog

See [CHANGELOG.md](CHANGELOG.md) for what each release contains.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the code rules and
the pull request checklist. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citing

If you use estimate in research, please cite it. [CITATION.cff](CITATION.cff) has the metadata,
and GitHub's "Cite this repository" button exports it as BibTeX or APA.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
