# estimate { .crate-title }

<div class="crate-hero" markdown>

![estimate: Recursive Bayesian estimation in Rust. Written the way the math is written.](assets/brand/banner-light.svg#only-light)
![estimate: Recursive Bayesian estimation in Rust. Written the way the math is written.](assets/brand/banner-dark.svg#only-dark)

[Get started](getting-started.md){ .md-button .md-button--primary }
[API reference](https://docs.rs/estimate){ .md-button }
[crates.io](https://crates.io/crates/estimate){ .md-button }

</div>

Recursive Bayesian estimation in Rust, written the way the math is written.

Filters only ever call the model's functions: $f(x)$, $h(x)$ and the noise models. They never know
what problem they are solving. States live on manifolds ($\boxplus$ / $\boxminus$), so the same
filter code handles vectors, rotations and poses. One API runs from a desktop research notebook to
a microcontroller.

!!! alert "Status: Pre-1.0"
    `estimate` is in pre-1.0 development and is partially dependent on `nalgebra` for its public API. This project is starting with a Major Version 0. As such any minor updates (v0.X) may introduce breaking changes. Patch updates will not. Each one is listed in the [changelog](https://github.com/jbrodovsky/estimate/blob/main/CHANGELOG.md) with what to write instead, and [Versioning](https://github.com/jbrodovsky/estimate/blob/main/CONTRIBUTING.md#versioning) says what else a release may change. The crate is usable as is demonstrated in the [worked examples](examples/index.md). It may not hit v1.0 until `nalgebra` reaches v1.0.

## Bayesian Estimation

The Bayes filter is the most direct expression of recursive state estimation. It does not assume the belief is Gaussian. It does not assume the models are linear. It simply asks what probability theory says we should believe after a system input and a measurement. The belief is a probability distribution over the state $x_k$ given all measurements $z_{1:k}$ and inputs $u_{1:k}$ up to time $k$:

$$
\begin{aligned}
\text{predict:}\quad & p(x_k \mid z_{1:k-1}) = \int p(x_k \mid x_{k-1}, u_k)\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1} \\
\text{update:}\quad  & p(x_k \mid z_{1:k}) \propto p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})
\end{aligned}
$$

That makes it beautiful, general, and usually impossible to run directly for any serious system. All the following filters implemented in this package are computationally tractable simplifications of the Bayes filter that make specific simplifying assumptions that define the filter families. The filter families differ only in how they represent the belief: a Gaussian on a manifold, a set of weighted particles, an ensemble, or a histogram over a grid.

## Thesis

**estimate** is a library for recursive Bayesian estimation in Rust, written the way the math is written. Filters only ever call the model's functions — f(x), h(x), and the noise models — and never know what problem they are solving. States live on manifolds, so the same filter code handles vectors, rotations, and poses. One API runs from a desktop research notebook to a microcontroller.

**Positioning:** FilterPy's breadth, with manifold rigor and embedded deployability. No Rust crate currently occupies this niche: existing crates are single-filter (`adskalman`, `kfilter`), abandoned (`filter`, `ukf`, `eskf`), or domain-locked (`nyx-space`).

## Scope and non-goals

Scope is **recursive Bayesian estimation of state-space models**: computing p(xₖ | z₁:ₖ) one step at a time, for any domain — navigation, tracking, robotics, finance, epidemiology.

Non-goals for v1, stated up front to prevent scope creep:

- Smoothers for particle, grid and ensemble beliefs. A Kalman filter's belief can be [smoothed](filters/kalman.md#looking-back-the-smoother), and the filter traits know nothing of it
- Factor graphs and batch MAP optimization
- Parameter learning (EM, gradient-based)
- MCMC and general probabilistic programming
- Domain-specific models (INS mechanization, sensor models) — these belong in downstream crates

## Layers

Each layer depends only on the ones above it:

| Layer | Role |
|---|---|
| [Manifolds](concepts/manifolds.md) | Geometry: $\boxplus$ / $\boxminus$ |
| [Models](concepts/models.md) | What the problem is: $f$, $h$, noise, as capability traits |
| Covariance | Covariance representations for Gaussian filters (`Dense`, Joseph-form update) |
| [Filters](concepts/filters.md) | How inference is done: belief, predict, update |
| Families | [Gaussian, particle, discrete](filters/index.md) |
| Fusion | Delayed and out-of-sequence measurements, around any filter |

## Roadmap

| Milestone | Scope | Released |
|---|---|---|
| [v0.1](https://github.com/jbrodovsky/estimate/milestone/1) | Traits, `Manifold` (ℝⁿ, SO(2), SO(3)), KF, EKF/ESKF, CI | 2026-12-08 |
| [v0.2](https://github.com/jbrodovsky/estimate/milestone/2) | UKF, information filter, particle filter, histogram filter, delayed fusion | 2026-12-12 |
| [v0.3](https://github.com/jbrodovsky/estimate/milestone/3) | EnKF, RBPF | 2026-12-14 |

What each release contains is in the
[changelog](https://github.com/jbrodovsky/estimate/blob/main/CHANGELOG.md).
