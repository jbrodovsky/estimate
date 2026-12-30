# Manifolds

A state lives on an $n$-dimensional manifold $\mathcal{M}$; all of its uncertainty lives in the
tangent space $\mathbb{R}^n$. Two operators define the structure (Hertzberg et al., 2013):

$$
\begin{aligned}
\boxplus &: \mathcal{M} \times \mathbb{R}^n \to \mathcal{M}, & x \boxplus (y \boxminus x) &= y \\
\boxminus &: \mathcal{M} \times \mathcal{M} \to \mathbb{R}^n, & (x \boxplus \delta) \boxminus x &= \delta
\end{aligned}
$$

A filter written in terms of $\boxplus$ and $\boxminus$ works on any manifold. On $\mathbb{R}^n$
they are just $+$ and $-$.

## Dimensions

`Manifold` has associated types `Scalar` and `Dim`, so filter signatures read `Ekf<X>` rather
than `Ekf<T, D, X>`. `Dim` is a dimension known at compile time, `Const<N>` (`U1`, `U2`, … for
short), so everything is stack-allocated and works under `no_std`. nalgebra's run-time dimension
`Dyn` does not compile here. See
[Dimensions are part of the type](models.md#dimensions-are-part-of-the-type).

## Provided manifolds

| Manifold | Representation | Milestone |
|---|---|---|
| $\mathbb{R}^n$ | `nalgebra::OVector<T, D>` | v0.1 |
| SO(2) | `So2<T>`, a unit complex number; left and right perturbations coincide; $\boxminus \in (-\pi, \pi]$ | v0.1 |
| SO(3) | `So3<T, P>`, a unit quaternion; perturbation side `P` is `Right` or `Left` | v0.1 |
| SE(2), SE(3), SE₂(3) | | later |
| Products | [`blocks::Joined`](blocks.md) | yes |

For SO(3), the two perturbation conventions are:

$$
\begin{aligned}
\text{right (local):}\quad & x \boxplus \delta = x \cdot \operatorname{Exp}(\delta), & y \boxminus x &= \operatorname{Log}(x^{-1} y) \\
\text{left (global):}\quad & x \boxplus \delta = \operatorname{Exp}(\delta) \cdot x, & y \boxminus x &= \operatorname{Log}(y\, x^{-1})
\end{aligned}
$$

## The trait

```rust
pub type Tangent<X> = OVector<<X as Manifold>::Scalar, <X as Manifold>::Dim>;

pub trait Manifold: Clone
where
    DefaultAllocator: Allocator<Self::Dim>,
{
    type Scalar: RealField;
    type Dim: DimName;                                  // n, as Const<N>
    fn boxplus(&self, delta: &Tangent<Self>) -> Self;   // x ⊞ δ
    fn boxminus(&self, base: &Self) -> Tangent<Self>;   // y ⊟ x, called as y.boxminus(&x)
}
```

Generic code over `X: Manifold` restates `where DefaultAllocator: Allocator<X::Dim>`; Rust does
not carry that bound over from the trait.

## Testing an implementation

`estimate::manifold::axioms::check(&x, &y, &delta, tol)` checks both axioms for one sample, with
residuals

$$
r_1 = \lVert (x \boxplus \delta) \boxminus x - \delta \rVert, \qquad
r_2 = \lVert (x \boxplus (y \boxminus x)) \boxminus y \rVert .
$$

It is `no_std` and allocation-free, and returns an `AxiomViolation` naming the axiom that failed.
Drive it from `proptest` with samples from your manifold, keeping $\lVert\delta\rVert$ inside the
injectivity radius ($< \pi$ on rotations):

```rust
proptest! {
    #[test]
    fn my_manifold_axioms(x in my_state(), y in my_state(), delta in small_tangent()) {
        estimate::manifold::axioms::check(&x, &y, &delta, 1e-9)?;
    }
}
```

## Your own states

Any type can implement `Manifold`. A composite state can be [made of blocks](blocks.md), or, like a
planar pose $(p, \theta) \in \mathbb{R}^2 \times SO(2)$, implement $\boxplus$ and $\boxminus$
componentwise by hand. The [2-D navigation example](../examples/navigation.md)
does exactly this.
