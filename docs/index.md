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

!!! note "Status: v0.3.0 on crates.io, pre-1.0"
    Manifolds ($\mathbb{R}^n$, SO(2), SO(3)), the model and filter traits, every filter family
    (KF/EKF/ESKF, UKF, information, particle, histogram, EnKF and RBPF) and the
    delayed-measurement wrappers are implemented, and the code on these pages compiles. The
    [worked examples](examples/index.md) have code and results for 2-D tracking, 2-D navigation,
    attitude on SO(3), battery state of charge on a Cortex-M4F, an epidemic, machine health and
    Lorenz-96; the [coverage table](examples/index.md#coverage) shows the variants still planned.
    The API may change between minor versions before 1.0.

## The two equations

Every filter in the crate is an approximation of the same recursion:

$$
\begin{aligned}
\text{predict:}\quad & p(x_k \mid z_{1:k-1}) = \int p(x_k \mid x_{k-1}, u_k)\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1} \\
\text{update:}\quad  & p(x_k \mid z_{1:k}) \propto p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})
\end{aligned}
$$

The filter families differ only in how they represent the belief: a Gaussian on a manifold, a set
of weighted particles, an ensemble, or a histogram over a grid.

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
