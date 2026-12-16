# manifolds

Manifolds and Lie groups for `no_std` estimation, guidance and control.

States that are not vector spaces (rotations, headings, poses) get two operators, $\boxplus$ and
$\boxminus$, and all uncertainty and motion lives in the tangent space. `manifolds` provides the
`Manifold` trait, the `TangentVector` trait its tangent spaces implement, `So2`, `So3` with the
perturbation side as a type parameter, the right-perturbed `UnitQuaternion`, a weighted manifold
mean, and property-test checks of the axioms. No heap (unless `alloc` is enabled for runtime-sized
tangents), no panics, generic over `f32` and `f64`.

Extracted from [`estimate`](https://github.com/jbrodovsky/estimate) so that `estimate` and
[`orientate`](https://github.com/jbrodovsky/orientate) share one manifold layer.
