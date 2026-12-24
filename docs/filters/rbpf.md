# Rao-Blackwellized particle filter (RBPF)

## Theory

Many systems are hard in only a few dimensions. Split the state as $x = (x^n, x^l)$: a hard part
$x^n$ (a position in a map, a discrete mode) and a part $x^l$ that is linear-Gaussian once $x^n$ is
known (sensor biases, velocities given a mode). Then

$$
p(x^n_{0:k}, x^l_k \mid z_{1:k}) = p(x^l_k \mid x^n_{0:k}, z_{1:k}) \; p(x^n_{0:k} \mid z_{1:k}),
$$

and the first factor is exactly a Kalman filter. The RBPF samples only $x^n$ with particles and
gives each particle its own Kalman filter for $x^l$. By the Rao-Blackwell theorem, integrating
$x^l$ out analytically never increases the estimator's variance, so the same accuracy needs far
fewer particles than a plain particle filter on the full state.

The model is the mixed linear/nonlinear form of the marginalized particle filter (Schön,
Gustafsson and Nordlund, 2005):

$$
\begin{aligned}
x^n_{k+1} &= b(x^n_k, u_k) \oplus \left( A^n(x^n_k)\, x^l_k + w^n_k \right),
  & w^n_k &\sim \mathcal{N}(0, Q^n) \\
x^l_{k+1} &= f^l(x^n_k, x^n_{k+1}) + A^l(x^n_k, x^n_{k+1})\, x^l_k + w^l_k,
  & w^l_k &\sim \mathcal{N}(0, Q^l) \\
z_k &= h(x^n_k) \boxplus \left( C(x^n_k)\, x^l_k + e_k \right), & e_k &\sim \mathcal{N}(0, R)
\end{aligned}
$$

For each particle $i$ with filter $\mathcal{N}(\hat x^{l,i}, P^{l,i})$:

- **Predict.** Draw $b^i$ (which may be random, such as a mode jump), then the coupled increment
  $\delta^i \sim \mathcal{N}(A^n \hat x^{l,i}, A^n P^{l,i} A^{n\top} + Q^n)$, and set
  $x^{n,i} \leftarrow b^i \oplus \delta^i$. The increment is a measurement of $x^l$, so the
  particle's filter is updated with it, then predicted with $A^l$, $f^l$, $Q^l$. The increment's
  covariance may be singular: a component with neither coupling nor noise stays at zero, and
  with $Q^n = 0$ the increment tells $A^n x^l$ exactly.
- **Update.** Each filter is updated with $z \boxminus h(x^{n,i}) = C x^l + e$, and its marginal
  likelihood $\mathcal{N}(z;\, h \boxplus C \hat x^{l,i},\, C P^{l,i} C^\top + R)$ multiplies the
  particle's weight. Weights are then normalized and resampled as in the
  [particle filter](particle.md). A particle impossibly far from the measurement, whose squared
  distance overflows, gets weight zero and keeps its predicted filter.

**Assumptions:** conditionally linear-Gaussian substructure as above, with independent process
noises. Memory is $N (n_n + n_l + n_l^2)$ numbers.

## In estimate

- **Type:** `rao_blackwell::RaoBlackwellizedParticleFilter<T, N, F, S, R>`: nonlinear part `N`,
  per-particle filter `F` (normally a `Kf`), storage `S`, random number generator `R`. Each
  particle's state is a `Conditional { nonlinear, linear }`.
- **Model capabilities:** `ConditionallyLinearProcess` (returns a `NonlinearStep` and a
  `LinearStep`) and `ConditionallyLinearMeasurement` (returns a `LinearObservation`).
- **Nothing is reimplemented:** the per-particle filter's own `predict` and `update` do the
  Gaussian work and `particle::resample` does the resampling.
- **Two uses, one implementation:** continuous $x^n$ (terrain navigation, map matching), where $N$
  is a manifold and $\oplus$ is $\boxplus$; or discrete modes (jump Markov linear systems), where
  $N$ is a mode index and the coupling has dimension zero (`NonlinearStep::uncoupled`).
- **Noises:** $Q^n$ must be positive semi-definite. It may be singular or zero; an indefinite one is
  a `NotPositiveDefinite` error from `predict`.
- **Builders:** `with_resampling` and `with_resample_threshold`, as for the
  [particle filter](particle.md#in-estimate).
- **Readout:** `estimate()`; `probability(|mode| ..)` for the weight of a set of modes;
  `linear_mixture()` for the moments of $x^l$ over all particles with a weight above zero;
  `highest_weight()`.

## One covariance for all particles

The Kalman recursion for $P^l$ uses the matrices and never the mean or the measurement. So where
$A^n$, $Q^n$, $A^l$, $Q^l$, $C$ and $R$ are the same for every particle, all the $P^{l,i}$ are equal, and
`SharedCovarianceParticleFilter` computes it once. Each particle keeps only its mean:

$$
\hat x^{l,i} \leftarrow \hat x^{l,i} + K \left( z \boxminus h(x^{n,i}) - C \hat x^{l,i} \right), \qquad
P^l \leftarrow P^l - K S K^\top \ \text{once.}
$$

The estimate is the same, within rounding. A step with 1000 particles, two sampled states and a scalar
measurement took, on a desktop:

| $n_l$ | One covariance | A covariance per particle | Ratio |
|---|---|---|---|
| 2 | 65 µs | 294 µs | 4.5 |
| 6 | 84 µs | 984 µs | 12 |
| 13 | 115 µs | 3820 µs | 33 |

- **When it fits:** navigation with a map, where only $h(x^n)$ depends on the position. It does not fit
  where the coupling turns with a sampled heading, or where a sampled mode changes the noise.
- **Models:** `SharedLinearProcess` and `SharedLinearMeasurement`. The methods that return the matrices
  are not given the particle, so a model whose matrices depend on it does not compile.
- **Both filters on one model:** wrap it as `PerParticle(&model)` for `RaoBlackwellizedParticleFilter`.
- **Start:** `SharedCovarianceParticleFilter::new(particles, covariance, rng)`. The means may differ.
- **Readout:** as above, and `covariance()` for $P^l$. Memory is $N (n_n + n_l) + n_l^2$ numbers.

**Worked example:** [navigation on an anomaly map](../examples/navigation.md#navigation-on-an-anomaly-map-shared-covariance).

## Using it

Add a random number generator to your dependencies, such as `rand_pcg = "0.10"`. Any generator that
implements the `Rng` trait of `rand_core` 0.10 works.

```rust
--8<-- "estimate/tests/filters_guide.rs:rao_blackwellized"
```

**Worked examples:** [maneuvering target](../examples/tracking.md#maneuvering-target-with-the-rbpf),
[map matching with odometry biases](../examples/navigation.md#map-matching-with-odometry-biases-rbpf),
[machine health, hybrid state](../examples/machine-health.md#hybrid-state-rbpf-v03).
