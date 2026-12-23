# Particle filter (SIR)

## Theory

A particle filter represents the belief by $N$ weighted samples $\lbrace (x^i, w^i) \rbrace$ and
approximates the Bayes recursion by Monte Carlo. Nothing is assumed about the shape of the
posterior, so it can carry several modes, hard constraints, and heavy-tailed or discrete noise.
The cost is that the number of particles needed grows quickly with the state dimension.

The bootstrap (sampling importance resampling) filter samples from the process model and weights
by the measurement likelihood:

$$
\begin{aligned}
\text{predict:}\quad & x_k^i \sim p(\cdot \mid x_{k-1}^i, u_k) \\
\text{update:}\quad & \log w_k^i = \log w_{k-1}^i + \log p(z_k \mid x_k^i) - \log p(z_k \mid z_{1:k-1}) \\
\text{evidence:}\quad & \log p(z_k \mid z_{1:k-1}) = \log \textstyle\sum_i w_{k-1}^i \, p(z_k \mid x_k^i) \\
\text{resample when:}\quad & N_{\text{eff}} = 1 \big/ \textstyle\sum_i (w^i)^2 < \text{threshold} \cdot N
\end{aligned}
$$

Without resampling, the weight collapses onto a few particles (degeneracy). Resampling draws a new
equally weighted set in proportion to the weights, duplicating likely particles and dropping
unlikely ones. Doing it only when the effective sample size $N_{\text{eff}}$ falls keeps the
diversity it destroys to a minimum.

**Assumptions:** you can sample the process and evaluate the measurement likelihood; enough
particles to cover the posterior. A very precise sensor relative to the predicted spread
concentrates the weight on few particles; more particles or a broader likelihood helps.

## In estimate

- **Type:** `particle::ParticleFilter<X, S, R>` for state `X` (any manifold), particle storage `S`
  and random number generator `R`.
- **Model capabilities:** `SampleProcess` and `Likelihood`. Every Gaussian model provides both for
  free, so an EKF model runs here unchanged.
- **Storage:** a fixed-size `ParticleArray<X, N>`, or anything else that can be viewed as a slice,
  such as your own `Vec<Particle<X, f64>>` on a desktop.
- **Randomness:** the filter owns its `R: rand_core::Rng`; seed it for reproducible runs.
- **Weights** are stored as $\log w^i$ and normalized with log-sum-exp, so long runs never
  underflow. A log weight of $-\infty$ rules a particle out: resampling never selects it.

| Builder | Default | Purpose |
|---|---|---|
| `with_resampling(Resampling::..)` | `Systematic` | also `Stratified`, `Multinomial`, `Residual`; all $O(N)$ |
| `with_resample_threshold(t)` | `0.5` | resample when $N_{\text{eff}} < t N$; `0` or less never, `1` or more always, and NaN makes every update an `InvalidArgument` error |
| `with_mean_options(..)` | as the UKF | convergence of the weighted manifold mean behind `estimate()` |

`estimate()` is the weighted manifold mean; for a multimodal belief, `highest_weight_state()` is
often the better point estimate. The update report (`ParticleReport`) carries
$\log p(z_k \mid z_{1:k-1})$, $N_{\text{eff}}$, and whether it resampled.

Add a random number generator to your dependencies, such as `rand_pcg = "0.10"`. Any generator that
implements the `Rng` trait of `rand_core` 0.10 works.

```rust
--8<-- "estimate/tests/filters_guide.rs:particle"
```

**Worked example:** [global localization](../examples/navigation.md#global-localization-with-the-particle-filter).
