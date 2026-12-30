# Design decisions

This page records the decisions that shape the code.

## Resolved

1. **Jacobians:** central finite differences of F = ∂[f(x ⊞ δ, u) ⊟ f(x, u)]/∂δ by default, as a
   default trait method; override with analytic Jacobians.
2. **Manifold dimension:** associated types (`type Scalar`, `type Dim`), not trait parameters.
   Keeps filter signatures to `Ekf<X>` instead of `Ekf<T, D, X>`. `Dim: DimName` is
   `Const<N>`; `Dyn` was allowed through v0.3 (see 30).
3. **Time / delayed fusion:** the filter math stays discrete-time; time enters via the model's
   `Input`. Delayed and out-of-sequence measurements are handled in `fusion` as wrappers over
   any filter. Rollback (snapshot history + re-predict) first; delayed-horizon (EKF2-style) as an
   embedded-friendly alternative. Target v0.2. See 20.
4. **Square-root / UD forms:** a covariance-representation type parameter on Gaussian filters.
5. **Lie groups:** built in-house. `sophus_lie` 0.15 is marked `#![no_std]` but enables default
   (std) features on `sophus_autodiff`, nalgebra, rand and snafu, and pins nalgebra 0.33.
6. **Governance:** independent open-source project. Published on crates.io
   since 2026-12-08.
7. **Domain:** not registered yet. Until it is, the crate's `homepage` is the GitHub Pages site.
8. **Errors:** one non-generic `FilterError` (`Copy`, `Eq`, `#[non_exhaustive]`, payloads only
   `usize`), so signatures stay `Result<_, FilterError>`. `Gated` carries no test statistic
   and is for callers' own code: `gate::Gate` reports a rejection as a value, `GateOutcome`, which
   does carry it (decision 32). New variants (UKF mean not
   converging, measurement older than the rollback horizon) land with the issue that returns them.
8. **`Manifold` signature:** `boxplus(&self, δ) -> Self` and `boxminus(&self, base) -> Tangent<Self>`,
   with `y.boxminus(&x)` reading y ⊟ x. Both are infallible: a tangent vector's
   dimension is in its type. `Tangent<X>` aliases
   `OVector<X::Scalar, X::Dim>`. The trait carries `where DefaultAllocator: Allocator<Self::Dim>`;
   Rust does not imply that bound, so generic code restates it — one more reason users see
   `Ekf<X>` aliases rather than raw bounds. The trait requires `Clone`.
9. **Axiom harness:** `manifold::axioms` is plain `no_std`, allocation-free functions
   (`check`, `check_boxplus_boxminus`, `check_boxminus_boxplus`) returning `AxiomViolation`,
   not a proptest dependency. Implementors supply the sampling (δ inside the injectivity radius)
   and call `check` from `proptest!`; `AxiomViolation: Error`, so `?` reports it. Equality on 𝓜
   is measured through ⊟, so the harness needs nothing beyond the trait.
10. **Covariance trait:** `Covariance<T, N>` owns propagate ($FPF^\top + Q$), gain
    ($S$, $K$ by Cholesky solve, never $S^{-1}$) and update (Joseph form in `Dense`); filters
    never read or write $P$ except through it, and `dense()` is for reports only. `Gain` keeps
    the Cholesky factor of $S$ so NIS and $\log p(z_k \mid z_{1:k-1})$ need no second
    factorization. Every squared distance $e^\top \Sigma^{-1} e$ (NIS, NEES, the Gaussian
    likelihood) is $\lVert L^{-1} e \rVert^2$ from one triangular solve: it is never negative and
    overflows only if its value does (#134).
    Square-root and UD forms fit without forming $P$. For sigma-point filters
    (v0.2) the trait also has `from_dense`, `square_root` ($L L^\top = P$) and
    `update_from_gain` ($P \leftarrow P - K S K^\top$), and `Gain::from_cross_covariance`
    builds $K = P_{xz} S^{-1}$ by Cholesky solve.
    Shapes are compile-time, so nothing checks them at run time.

11. **Model traits:** `ProcessModel<X> { Input }` and `MeasurementModel<X> { Z }` put no bound on
    `X` (histogram states are not manifolds). `GaussianProcess<X: Manifold>` gives
    `transition` ($f$) and `process_noise` ($Q$); `GaussianMeasurement<X: Manifold>` requires
    `Z: Manifold<Scalar = X::Scalar>` and gives `observe` ($h$) and `measurement_noise` ($R$), so
    the innovation is $z \boxminus h(x)$. These are infallible (plain math; filters check outputs
    for non-finite values). `LinearizeProcess::transition_jacobian` ($F$) and
    `LinearizeMeasurement::observation_jacobian` ($H$) return `Result` and default to central
    differences with an absolute step $\varepsilon^{1/3}$. Names describe the quantity, not the
    symbol (James, 2026-12-08); docs give the symbol alongside.

12. **Filter traits:** `Predict<P: ProcessModel<Self::State>>` and
    `Update<H: MeasurementModel<Self::State>>` on top of `Filter`, static dispatch only, with
    requirements on the `impl`. `Update` has an associated `Report: UpdateReport`;
    `UpdateReport { type Scalar; fn log_marginal_likelihood() }` puts no `Manifold` bound on
    anything, so histogram filters fit. Gaussian filters report `gaussian::GaussianReport`
    (innovation, $S$, NIS). Contract: on `Err` the belief is unchanged, including `Gated`.
    Generic code over a filter names its state: `F: Filter<State = X> + Predict<P> + Update<H>`.
    - **RBPF check:** `Rbpf<Pf, G>` holds particles of the nonlinear substate, each carrying a
      `G: Filter` over the linear substate. `impl<P> Predict<P> for Rbpf<..>` where `P` splits
      into a `SampleProcess` for $x^n$ and a `GaussianProcess` conditioned on it, calling
      `G::predict` per particle; `Update<H>` calls `G::update` per particle and uses each
      report's `log_marginal_likelihood()` as that particle's log-weight increment. Nothing
      beyond these traits is needed.
    - **Rollback check:** `Rollback<F: Filter + Clone>` keeps `(t, F, input)` snapshots and
      implements `Predict<P>`/`Update<H>` wherever `F` does, forwarding; an out-of-sequence
      update restores the snapshot before $t$, applies it, and re-predicts. It relies on the
      unchanged-on-`Err` contract so a failed replay can restore the pre-replay filter.

13. **One Kalman filter:** `gaussian::KalmanFilter<X, C>` is the KF, EKF and ESKF. `Kf<X>` and
    `Ekf<X>` are aliases of it with `C = Dense`. There is
    no linear-only code path: `model::LinearProcess` / `LinearMeasurement` implement the
    linearization traits with their exact matrices. The covariance reset $P \leftarrow G P G^\top$
    is opt-in (`with_covariance_reset`), off by default. $G$ comes from the provided
    `Manifold::reset_jacobian` when a state knows it ($\mathbb{R}^n$ returns $I$ exactly), else
    central differences, which round away for states with very large coordinates. $G$ is taken at
    the correction read back through $\boxminus$, $x \boxminus x^-$, not at $K y$: past $\pi$ on
    $SO(3)$ the two differ, and $G$ at $K y$ is singular for a full turn (found by the attitude
    UKF example, #31, 2026-12-14). Predict and update compute into temporaries and commit last, so
    a failed step leaves the belief bit-identical. Approved by James, 2026-12-08.
14. **Naming:** functions and variables have descriptive names (`transition`, `observe`,
    `process_noise`, `measurement_noise`, `kalman_gain`, `innovation_covariance`), never bare
    math symbols. Docs give the symbol next to the name. Standing rule from James, 2026-12-08.
15. **Example plots:** examples write CSV through the harness (`estimate-examples`), and draw
    their user-guide figure in Rust with `estimate_examples::figure::Figure` (`plotters`, SVG
    backend only) when run with `--figure`. The SVG goes to `docs/examples/figures/` and is
    reproducible from the seed. `plotters` lives only in the unpublished examples crate, so the
    core's dependency tree is unchanged. Rejected: a Python plotting script (`uv` + matplotlib),
    because James wants no Python in the project until the Python bindings, 2026-12-09.
16. **Examples in CI:** every example runs on each pull request with `--runs 10 --steps 100`
    (`just examples`) and fails if its consistency checks fail. By default NEES and NIS must be
    inside their 95% bounds on at least 80% of steps. Where the estimation error is correlated
    over long stretches (navigation), or has a part shared by every run (the battery's current
    bias), the per-step NEES swings even when the filter is right on average; those examples
    check that the mean NEES is inside its bounds instead, after the filter has converged from
    its prior if that takes time (attitude, battery). The examples need `std`
    (`estimate-examples`' default feature).
17. **Docs hosting:** the user guide deploys to GitHub Pages from `.github/workflows/docs.yml` on
    every push to `main` (Pages source: GitHub Actions). The API reference is docs.rs once the
    crate is published. `estimate.rs` (decision 7) can be pointed at Pages later as a custom
    domain without changing the workflow. Chosen by James, 2026-12-08.
18. **User-guide code is compiled:** pages include code from tested sources with
    `pymdownx.snippets` (`--8<-- "path:section"`), so it cannot go stale. Getting started pulls
    from `estimate/tests/getting_started.rs`, the Models page from
    `estimate/tests/models_guide.rs`, and the filter pages from `estimate/tests/filters_guide.rs`.
19. **The embedded demonstration (#26):** the battery example's model and filter live in
    `estimate_examples::battery`, a `no_std` module generic over the scalar, compiled unchanged into the
    desktop example and into `estimate-examples/firmware`, a cortex-m-rt binary for
    `thumbv7em-none-eabihf`. The firmware takes `estimate-examples` without its default `std`
    feature, which leaves only that module. It is a workspace member that also builds for the host,
    where it replays the same recording with std, so the workspace clippy and test jobs need no
    exclusions; the `bare-metal` job lints and builds it for the target. CI's `qemu` job runs it
    on QEMU's `mps2-an386`, a Cortex-M4 with an FPU. The `lm3s6965evb` first planned is a
    Cortex-M3 without one, so it cannot run an `eabihf` binary. The job checks the target's
    estimates against the host's to $10^{-5}$; they agree exactly. Its link arguments come from
    a build script, because CI's `RUSTFLAGS` would replace a `.cargo/config.toml` `rustflags`
    entry. Its input is run 0 of the desktop example, committed as
    `estimate-examples/data/drive.bin` (86 KB) and embedded with `include_bytes!`. Cost per step
    is an instruction count under QEMU's `-icount`, since QEMU does not model cycles.
20. **Sampling and density capabilities:** `SampleProcess<X: Manifold>`, and
    `TransitionDensity<X>` / `Likelihood<X>` with an associated `type Scalar` (histogram states are
    cell indices, not manifolds). Densities are log densities. Randomness is `rand_core` 0.10
    (`default-features = false`; the trait is `rand_core::Rng`): models take
    `R: Rng + ?Sized` per call and never construct one, and filters that need randomness own
    their RNG as a type parameter. Blanket impls exist only where exact:
    `GaussianProcess → SampleProcess` ($f(x, u) \boxplus L\xi$, with an in-house Box–Muller draw
    and a Cholesky factor that tolerates a positive semi-definite $Q$) and
    `GaussianMeasurement → Likelihood` (through $z \boxminus h(x)$; a finite residual whose squared
    distance overflows has likelihood zero, $-\infty$, and does not fail the filter, #125). No blanket
    `TransitionDensity`: on a manifold it ignores the Jacobian of $\boxplus$. A consequence of the
    blanket impls is that a Gaussian model cannot supply its own `sample` or `log_likelihood`.
    The factor of $Q$ takes a pivot for zero within $16 n \varepsilon$ of its own $Q_{ii}$, that is, on
    the correlation matrix. A small variance is then never dropped because another one is large, and
    the units do not matter. The price is that a variance that is negative at all is an error, even
    one that only rounding made negative: no unit-free rule can tell the two apart (#117).
21. **Particle filter:** `particle::ParticleFilter<X, S, R>`. Storage `S` is any
    `AsRef<[Particle<X, T>]> + AsMut<…> + Clone` (`ParticleArray<X, N>`, or the
    caller's own `Vec<Particle<X, T>>`); a `Particle` is a public `(state, log_weight)` pair, reusable by the
    EnKF and RBPF. The filter **owns** its RNG `R: rand_core::Rng`, since `Predict`/`Update` take
    none; on `Err` the particles are unchanged but the RNG has advanced. Log weights stay
    normalized (log-sum-exp). Resampling is a `#[non_exhaustive]` enum, all $O(N)$ (multinomial
    via descending order statistics), and `resample` is public for reuse. It takes weights up to a
    common factor, and by construction never selects one of zero: the walk over the cumulative
    weights only stops on a particle that raises them, wherever rounding puts the points. Shared
    pieces: `manifold::weighted_mean` (bounded iteration, new `FilterError::NotConverged`) and the
    `filter::Estimate` trait (a point estimate from any belief: mean, weighted manifold mean, MAP).
    - **When the mean has converged:** the tolerance is absolute, but one rounding of a large
      coordinate is larger ($10^{-3}$ at $10^4$ in `f32`), and `Manifold` gives no way to read a state's
      size. So the mean measures it: $\delta - \big((\bar x \boxplus \delta) \boxminus \bar x\big)$ is what
      $\boxplus$ rounded away, and a next step that only makes up for that is convergence. "The step no
      longer shrinks" is not the test, because an iteration that oscillates or diverges passes it too.
      The rounding is judged per tangent component, so a far position does not excuse a heading. A step
      longer than the farthest point is never rounding: with weights of both signs, a step on a rotation
      group can settle on whole turns, which $\boxplus$ also drops.
22. **Histogram filter:** `discrete::HistogramFilter<T, S>` with state `usize` (a cell index;
    the model owns what a cell means) and belief `S: AsRef<[T]> + AsMut<[T]> + Clone` of
    normalized $\log p(j)$. Predict needs `TransitionDensity<usize> + Neighbourhood`, where
    `Neighbourhood::sources(cell, cell_count, input)` names the cells a target can be reached
    from and defaults to all of them (dense); a stencil makes predict $O(n \cdot \text{stencil})$.
    `TransitionMatrix<T, N>` covers small dense HMMs (input `()`). Marginals take a cell-to-bin
    map and a caller buffer, so nothing allocates.
23. **UKF:** `gaussian::UnscentedKalmanFilter<X, C>` (alias `Ukf<X>` with `Dense`), needing only
    `GaussianProcess`/`GaussianMeasurement`. Sigma points are $x \boxplus \pm L_i$; their images
    are stored as $g(\mathcal{X}_0)$ plus two $m \times n$ offset matrices, so `Const` states need
    no allocator and no type-level $2n + 1$. Means use `manifold::weighted_mean`
    (`NotConverged` when the bound is hit). `UnscentedParameters { spread α, distribution_correction
    β, secondary_scaling κ }`, default $\alpha = 1$, $\beta = 2$, $\kappa = 0$ (a tiny $\alpha$
    makes $w_0$ large and negative). The covariance reset after the update is opt-in
    (`with_covariance_reset`) and off by default, the same reset as the Kalman filter's (13).
    It was left out at first as second order; the attitude UKF example (#31) showed that
    without it the UKF is overconfident after large corrections on $SO(3)$.
    - **Definiteness (#121):** a step whose $P$ has no `square_root` is `NotPositiveDefinite`, singular
      ones included. That is the first thing the next step asks for, so nothing is rejected that the
      filter could have used, and it works for every `Covariance` without a new method. The cost is
      one more Cholesky factorization per step. Weights are checked at each step, since
      `UnscentedParameters::new` does not know $n$.
    - **Sigma points that come round (#122):** past $\pi$ on a rotation, $\mathcal{X}_i \boxminus x$ is
      not $\pm L_i$. $P_{xz}$ uses the offset read back through $\boxminus$, for each component that
      came round, and $\pm L_i$ otherwise: on $\mathbb{R}^n$ the read-back offset loses the digits a
      large $x$ cannot hold (most of them in `f32`), and $P - K S K^\top$ then goes negative. An
      update reads back one step that bounds them all, and each point only if that one came round. After a
      wrap the update starts from $P_\sigma + \operatorname{diag}(P - P_\sigma)$, with
      $P_\sigma = \sum_i w_i (\mathcal{X}_i \boxminus x)(\cdot)^\top$. That reads
      `dense()`, an exception to decision 10 on the rare path only. Rejected: $P$ itself, whose
      correlations contradict the points, which made the posterior indefinite in simulations of a fast
      vehicle with a poorly known heading, and $P_\sigma$ alone, which is overconfident near a full
      turn.
24. **Information filter:** `gaussian::InformationFilter<T, N>` on `OVector` states only
    ($y = Y x$ needs a vector space), needing `Gaussian` + `Linearize` models like the EKF.
    Belief `Information { vector, matrix }`, where $Y = 0$ is valid; `mean()`/`covariance()`
    return `NotPositiveDefinite` until every pivot of $Y$, scaled to a unit diagonal and factored
    largest pivot first, clears $16 n \varepsilon$, so rounding cannot invent a mean for an
    unobserved direction and units don't matter (#120). Models are linearized at the mean, or at the
    origin while there is none (exact for linear models). Predict is
    $Y^- = (I + MQ)^{-1} M$, $M = F^{-\top} Y F^{-1}$, computed on a square root $Y = A A^\top$ from
    the same factorization: $A \leftarrow F^{-\top} A$, then each column of $Q = L L^\top$ is
    rotated in by Givens rotations (any rank of $Y$ and of $Q$).
    - **Rejected (#119):** Woodbury on $Q$, which subtracts two numbers of size $M$ and leaves nothing
      once $MQ > 1/\varepsilon$; and $A (I + A^\top Q A)^{-1} A^\top$, which subtracts nothing but
      loses the $I$, and with it the Cholesky factor, when $MQ > 1/\varepsilon$ and $Q$ is singular.
    - **$F^{-1}$** is used if its residual and the cancellation in $F F^{-1}$, both free of units, say
      it has correct digits. Otherwise, or if it overflows, predict falls back to covariance form,
      which needs $Y$ positive definite. One Newton step corrects it and clears the rounding that an
      LU inverse leaves in place of zeros: a rank test without units would take that for information.
    - **Limit:** an unobserved direction that decays by $\lambda$ a step has its orientation in $Y$
      blurred by rounding that grows as $\lambda^{-k}$ until the other directions are observed again.

    An update is
    `fuse(contribution(model, z))`; `InformationContribution`s add with `combined`, for
    decentralized fusion in any order. `InformationReport::log_likelihood()` is `Option<T>`:
    `None` under an improper prior, where `log_marginal_likelihood()` returns $0$.
25. **Rollback:** `fusion::Rollback<F, M, Time, const N: usize>` wraps any `F: Clone` with a
    ring of `N` entries `(time, step)`, where a predict also holds the filter before it, so it
    never allocates. Updates hold no snapshot: an update shares its time with the step
    before it (or, as the oldest entry, with the horizon), so a late measurement always restarts
    at a predict.
    **Time** is a user type `Time: PartialOrd + Copy`. A late measurement must be stamped with a
    time the filter was at (a stored step or the horizon), unless the model can split a predict
    (35). **Models** are not stored: the user implements `fusion::Models<F>` once, with
    `Input` and `Measurement` types (an enum over sensors) and `predict`/`update` that match on
    them, so replay is static dispatch. Updates' reports reach the caller once (34). A late measurement
    restores the snapshot, updates, replays later steps and inserts itself; if the ring is full
    and it would be the oldest entry, it is folded into the snapshots and not kept. On a failed
    replay the overwritten snapshots are recomputed from the original, so `Models` must be
    deterministic (a filter's RNG is part of its snapshot). New errors: `OutsideHorizon`,
    `UnalignedTime`. `update_batch(&[(measurement, time)])` fuses several late measurements with
    one restore and one replay from the oldest, applying each as the replay passes its time
    (equal times in the order given), and ends exactly where `update` one at a time in that
    order would. It is atomic, checks every stamp before fusing any, and takes a slice
    (`Measurement: Clone`) because ordering and storing need two passes and the core never allocates.
    `==` compares the stored steps in order, not the ring's slots (#132).
26. **Delayed horizon:** `fusion::DelayedHorizon<F, M, Time, const D: usize, const K: usize>`
    runs `F` (an `Estimate` with a `Manifold` state) `D` steps behind: a `D`-slot ring of
    `(time, input, output state)` and `K` unordered measurement slots (arrival-ordered), no
    snapshots and no allocation. The output predictor needs the narrow capability
    `fusion::PropagateEstimate<F>: Models<F>`, $f(\hat x, u)$ on a point estimate. Whenever the
    delayed filter changes, $e = \hat x_{\text{delayed}} \boxminus \hat x_{\text{out}}(t - d)$
    and every stored output state (and the present one) moves by $\boxplus\, \tau e$,
    $\tau \in (0, 1]$, default 1. A measurement at the delayed time is fused on arrival (its
    error is the caller's); buffered ones that the filter rejects are dropped and counted in
    `StepReport`. New error `BufferFull`. `Rollback` and `DelayedHorizon` share a private
    `Ring<E, N>`.
    - **The output is always finite (#131).** `new`, `step` and the correction check it through
      $x \boxminus x$, because a NaN there would spread to every later output.
    - **A waiting input the filter refuses** stays first in line, since `Err` changes nothing, and
      fails every `step`. `oldest_input_mut` lets the caller repair it. Only the caller knows what
      a sane input is; dropping it inside `step` would either break the contract or hide the error,
      and leave the filter without that step's motion and noise.
    - **Equality** ignores slots and arrival numbers (#132). Waiting measurements compare in the
      order they will be fused: by time, then by arrival among equal times, because updates do not
      commute exactly.
27. **EnKF:** `ensemble::EnsembleKalmanFilter<X, S, R>` in its own `ensemble` module. Members
    are `S: AsRef<[X]> + AsMut<[X]> + Clone` (the particle filter's storage axis without
    weights: `EnsembleArray`, or the caller's own `Vec<X>`); the filter owns its RNG. `Predict` needs only
    `SampleProcess`, `Update` only `GaussianMeasurement`, and the report is `GaussianReport`
    from $\mathcal{N}(\bar z, S)$. `#[non_exhaustive] enum Analysis { PerturbedObservations,
    Adjustment }` shares predict and storage; the EAKF is serial after whitening by
    $R = L L^\top$, so a correlated $R$ is fine. Its increment is written without the division by the
    observed variance, which cancels, and is taken in the tangent space at $\bar z$ for every component:
    moving the base point between components mixes them on SO(3), where rotations do not commute. The
    perturbed-observations residual $z \boxminus h(x^i)$ turns the way $z \boxminus \bar z$ does, so an
    ensemble never splits across the cut locus (#127). $P_{xz}$ and $S$ are built by rank-one updates
    and $h$ is re-evaluated instead of cached, so nothing allocates and no $n \times n$ matrix
    is formed (`covariance()` exists for diagnostics only). Multiplicative inflation
    $\gamma \ge 1$ is applied after each predict. Localization is left for later.
28. **RBPF:** `rao_blackwell::RaoBlackwellizedParticleFilter<T, N, F, S, R>`, particles of
    `Conditional { nonlinear: N, linear: F }`. Composition, not reimplementation: each
    particle's `F` is updated with the coupled increment as a `LinearMeasurement`
    ($\delta = A^n x^l + w^n$), predicted with a `LinearProcess` ($A^l$, $f^l$, $Q^l$), and
    updated with $z \boxminus h(x^n) = C x^l + e$; its `UpdateReport` log-likelihood is the
    particle's weight increment, and resampling is `particle::resample`. Models are two traits
    on the pair $(x^n, x^l)$: `ConditionallyLinearProcess` (`nonlinear_step` draws $b$ and gives
    $A^n$, $Q^n$; `couple` applies $b \oplus \delta$; `linear_step` gives the linear dynamics
    from the old and new $x^n$) and `ConditionallyLinearMeasurement` ($h$, $C$, $R$). The
    coupling dimension is an associated type, so a discrete mode uses `U0` and the same code is
    a jump Markov linear filter. `N` needs no `Manifold` bound except for `Estimate`. The
    process noises $w^n$, $w^l$ are independent ($Q^{nl} = 0$); a correlated model can be
    decorrelated by the usual Gram-Schmidt step before it reaches the filter. The increment's
    covariance $S = A^n P^l A^{n\top} + Q^n$ may be singular (#128): a component that follows from
    the ones before it is replaced by a zero measured with unit noise and no coupling, so that the
    particle's own filter still does the update, and the posterior is that of the pseudo-inverse.
    Rejected: skipping the update when $S = 0$, which leaves out one coupled mode beside an
    uncoupled one, and adding a little noise, which has to be in someone's units.
29. **The deployable battery firmware:** `estimate-examples/battery-monitor`, beside the replay
    firmware of decision 19 rather than in place of it, which still checks the target against the
    host and measures cost. Embassy, chosen by James over Copper, 2026-12-21: one sensor read a
    second needs a timer and an I2C driver, not a task graph with a heap. The sensor driver and
    the monitor are a `no_std` library generic over `embedded_hal::i2c::I2c`, tested on the host;
    only `main.rs` names the board. The board is the Nucleo-F446RE: the core CI already targets,
    with a debug probe and serial port on board. The executor is started by hand because the output
    of `#[embassy_executor::main]` does not pass the workspace's lints. CI's `renode` job runs the
    image in Renode, since QEMU's STM32 boards have no I2C sensor to talk to. Three models in
    `renode/board.cs` are ours: the INA226, which Renode lacks, and the I2C controller and TIM2,
    whose Renode versions fail polled reads and lose simultaneous compare events (1.17.1).
30. **No `Dyn`, no Cargo features (#102):** the core is unconditionally `#![no_std]`, and every
    dimension is a `DimName`, which nalgebra's `Dyn` does not implement, so a run-time size is
    rejected by the compiler rather than by a check. Chosen by James, 2026-12-21. `Dyn` was meant
    for heap-backed research filters, but no example needed it: Lorenz-96 used it only for a
    `--dimension` flag. It cost a shape check in every filter step, the `std` and `alloc` features
    and their CI matrix, and a second version of the code in the user guide. `libm` is always on,
    since `RealField` needs float math from somewhere; if another crate turns nalgebra's `std` on,
    the platform's is used. Gone with it: `Manifold::tangent_dim` (use `X::Dim::DIM`), `EkfDyn`, and
    the `ParticleVec`, `EnsembleVec` and `HistogramVec` aliases. Storage stays generic, so a
    caller's `Vec` still works: collection sizes are not dimensions.
    `FilterError::DimensionMismatch` remains for those run-time sizes and cell indices. A model for
    several dimensions is generic over `N` (`estimate_examples::lorenz96`). The cost is
    in large states: nalgebra uses its blocked matrix product only for `Dyn` sizes, and an
    $n \times n$ matrix now needs stack. Python bindings will have to compile a set of dimensions.
31. **Consistency statistics (#105):** the `consistency` module has `nees`, `projected_nees`,
    `chi_squared_quantile`, `chi_squared_bounds` and `RunningMean`. The state is reached only through
    `Manifold`, and part of a state is the caller's matrix $J$, never a named block. Quantiles are solved
    for in the caller's scalar, for setup only: Newton's method on the logarithm of the smaller tail,
    $P$ or $Q = 1 - P$, so neither a tiny $p$ nor one next to 1 is rounded away (#130). $\ln P$ and
    $\ln Q$ are concave in $\ln q$, so starting from a bound on the quantile the steps cannot pass it,
    and need no bracket. Each tail is a continued fraction in $q - k$, which `f32` has for any $k$; a
    series in $k/2 + j$ stops advancing at $2^{24}$, and needs $\sqrt{k}$ terms, not $\sqrt[3]{k}$.
    Stirling's series gives $\Gamma$ in a form without large cancelling terms, stepped up to from a
    small $k$, so there is no change of method over $k$. Bad
    arguments return the new `FilterError::InvalidArgument`. Rejected: a `Probability` type, whose
    constructor would need the same error and which would not cover a zero count. Monte Carlo
    bookkeeping, timing and CSV stay in `estimate-examples`.
32. **Measurement gate (#106):** `gate::Gate<T, M>` is a separate object, one per measurement stream,
    that updates a clone and keeps it if the NIS is under the $\chi^2_m$ quantile. It reads only the
    `GaussianReport`, so one implementation serves every filter with a NIS, and a wrong dimension or a
    particle filter does not compile. The probability and the recovery have no defaults.
    - **Recovery** is the caller's: covariance inflation, a forced $n$-th failure, both or neither.
      Inflation is $P \leftarrow P + (\alpha - 1)\, G M^{+} G^\top$, behind the capability
      `filter::InflateObserved<H>: Update<H>`, which the KF/EKF, UKF and EnKF implement. $G$ and $M$ are
      recomputed from the model, not from $S - R$, which cancels when $R$ dominates. $M$ is singular for
      a measurement with redundant components (a direction), hence the pseudo-inverse; it is scaled to
      unit diagonal first, so units do not decide which directions count as null. A direction is null
      only if the others explain all but $16 m \varepsilon$ of its variance, since readings that nearly
      agree still observe their difference. $H P H^\top$ can lose far more digits than that when the
      filter knows $H x$ much better than $x$, so what is left after the last pivot may be negative by
      $\varepsilon^{1/4}$ before $M$ counts as indefinite (`NotPositiveDefinite`), and no direction adds
      more to a variance than $(\alpha - 1) P_{ii}$, the most it can explain (#118). The increase is
      applied with `Covariance::propagate`, so the covariance trait did not grow. The KF reads `dense()`
      to form $G$, an exception to decision 10 on the rare path only. The EnKF moves its members instead,
      $a_i \leftarrow a_i + (\sqrt{\alpha} - 1)\, G M^{+} \zeta_i$, which gives the same covariance.
    - **Replay:** the count of failures belongs to the snapshot, so the caller wraps one struct with the
      filter and its gates in `Rollback`. A rejection is `Ok` from `Models::update`, with the
      `GateOutcome` as its report (34), so a replay carries on past it and no late measurement is lost.
      An `Err`, `Gated` included, still fails the late measurement.
    - Rejected: a threshold inside each filter (one cannot suit every sensor), and a wrapper that is
      itself a `Filter` (it would tie one gate to one filter and hide the outcome).
33. **Health checks (#107):** `health` has independent pieces: `NisMonitor<T, M, W>` (one per stream),
    `UncertaintyLimits<X>` (one standard deviation per tangent component, no default) and
    `FailureCounter`. The gate counts its own rejections, and `ParticleReport` gained
    `effective_fraction`, because after resampling the filter's own $N_{\text{eff}}$ is $N$ again.
    - **No combined summary:** combining needs to know what losing each sensor means, which only the
      application does.
    - **A sliding window,** not an exponentially weighted mean: its $\chi^2_{W m}$ bounds are exact, and
      `W` scalars per stream are cheap. The sum is recomputed at each update, so a huge NIS leaves no
      rounding error behind when it drops out.
    - **Equality is about behaviour (#133):** two monitors are equal if they hold the same values in the
      same order between the same bounds, wherever those sit in the ring, so a reset monitor equals a
      new one. The sum runs oldest first, so equal monitors also round alike.
    - **A negative variance is corrupt (#133),** like a NaN, and is returned ahead of a large one.
      Rounding is not: in a filter that knows something exactly, a variance of zero often comes out
      slightly negative. The covariance has no scale to judge that by in the component's own units, but
      the limit is one, so down to $-\sqrt{\varepsilon}$ times the limit squared counts as zero. An
      unlimited component has no scale, and any negative variance there is corrupt. An infinite
      variance is not: unlimited means unlimited.
    - The checks only observe, count updates and not time, and say `Undecided` until the window is full.
      The condition number of $P$ was rejected, since it depends on units.
34. **Reports of late measurements (#112):** `fusion::Models` has an associated `Report`, returned by
    `update`, and the wrappers pass each measurement's report to the caller once, with its final value.
    It has no bound, so a `GateOutcome`, an enum over sensors or `()` all work.
    - **`Rollback` reports when final, and only then.** A replay changes the report of every update
      after the late one, so a value at first use is provisional, and counting it is the mistake to
      prevent. A caller who wants it anyway can keep the last report in the struct with the filter.
      Rejected: both with a marker, which makes every caller filter, and which is easy to overlook.
    - **Final** means that nothing can be fused before it any more. A late measurement goes after every
      step at or before its time, so that is when the predict before it leaves the history, which moves
      the horizon to its time; at once for a measurement stamped at the horizon, for one folded into the
      snapshots (25), and with `N = 0`. `flush` empties the history at the end of a run.
      `DelayedHorizon` fuses each measurement once, so its reports are final as they come.
    - **Nothing is stored.** The snapshot of the predict that leaves is run again through it and the
      updates after it, which repeats the last replay exactly because `Models` is deterministic (25). So
      the wrappers keep their size, equality and bounds, a failed replay has no reports to undo, and only
      calls that ask for reports pay: one predict and its updates per step that has any. Rejected: a
      report in each history entry. `update_batch` stores its measurements only after the replay has
      succeeded, so there is no place to keep an unlimited number of their reports without allocating.
    - **A callback, `FnMut(Report, Time)`,** in new methods beside the old ones: `predict_with`,
      `update_with`, `update_batch_with`, `step_with`, `measure_with`. It is called after everything
      that can fail, in order of time, so an `Err` has reported nothing. Rejected: a return value, since
      one batch can finalize any number of reports, and it would change every signature; a queue in the
      wrapper, which needs a capacity that a batch can exceed, and then an error or a lost report; and a
      hook on `Models`, which would put the caller's statistics inside a value that must behave the same
      on every replay. The price is a second name for each method, and that calling the plain one drops
      the reports that become final in it.
    - **`StepReport` does not count gated measurements apart.** `fused` counts every `Ok`, `rejected`
      every `Err`. Telling a gated one apart needs a trait bound on `Report`, which every model would
      pay for, and the report itself says so already. A failed update has no report, only the count.
35. **Measurements between predicts (#112):** the capability `fusion::SplitInput<F, Time>: Models<F>`
    splits the input of a step from `from` to `to` at a time `at` between them, or returns `None`
    (`UnalignedTime`). `with_split_steps()` switches it on for either wrapper. A model without it, and
    a wrapper that does not ask, behave as before and need no new code.
    - **What the model guarantees.** The two parts do what the whole step does,
      $f(f(x, u_1), u_2) = f(x, u)$ and $F_2 Q(u_1) F_2^\top + Q(u_2) = Q(u)$; a part can be split
      again, with the same result in any order; and splitting is deterministic. No wrapper can check
      the first. If it fails, the result is still that of a run split there from the start. `split` gets
      the three times and not a fraction: differences of times do not depend on the order of the splits,
      while a product of fractions does in its last bits.
    - **In `Rollback` a split predict uses a history slot.** The history is then exactly that of a run
      split from the start, so equality, later late measurements and reports (34) need no new case. In a
      full history the oldest steps fall off as for any stored step, so one such measurement can drop two.
      Rejected: one entry with the measurements inside it, which every replay would split again, and
      which has no snapshot between the parts; and an error when full, since a ring that is full is the
      normal state.
    - **In `DelayedHorizon` it uses none.** The measurement waits with its own time, and the delayed
      filter splits its predict when it gets there. `D` counts whole steps, as before. Splitting on
      arrival was rejected, because the input ring has no room for a second part. The second part can fail
      after the first has worked, so the step runs on a copy of the filter, and again to report. An input
      replaced through `oldest_input_mut` that no longer splits costs the measurement, counted as rejected,
      and not the step.
    - **A type parameter with a default** says which: `Rollback<F, M, Time, N, S = WholeSteps>`, or
      `SplitSteps`. The choice is static, and a wrapper with whole steps does not carry the code (2-state
      `f32` KF on a Cortex-M4F: 6.0 kB against 6.5 kB with splits). Rejected: a function pointer set by
      `with_split_steps`, which saves three public names but is a dynamic call and puts the code into every
      firmware; a provided method on `Models`, which cannot name the wrapper's `Time`; separate methods
      bounded by `SplitInput`, which would double the ones of (34); and an explicit `split(time)`, which
      costs a second replay and leaves the split behind if the update then fails.
36. **One covariance for all particles (#149):** `rao_blackwell::SharedCovarianceParticleFilter<T, N, L, C, S, R>`
    holds particles of `Conditional { nonlinear, linear: mean }` and one `C: Covariance<T, L>`. The gain and
    $P^l$ are computed once per step, which takes a particle's work from $O(n_l^3)$ to $O(n_l^2)$.
    - **The types say that the matrices are shared.** `SharedLinearProcess::shared_step` and
      `SharedLinearMeasurement::shared_observation` give $A^n, Q^n, A^l, Q^l$ and $C, R$ without being given
      the particle; $b$, $f^l$ and $h$ still get it. So a model whose matrices depend on it does not compile.
      Rejected: comparing the matrices at run time in the present filter, which still builds them for every
      particle and fails only once the filter runs, and a flag on the present traits, which gives a wrong
      estimate when it is wrong.
    - **`PerParticle(&model)`** makes such a model a `ConditionallyLinearProcess` or
      `ConditionallyLinearMeasurement`. Rejected: a blanket `impl`. It would refuse a generic model in a user's
      crate, `impl<T> ConditionallyLinearProcess<..> for Model<T>`, as a possible conflict.
    - **It holds a `Covariance`, not a `Filter`,** because a filter ties its covariance to one mean. The
      singular increments of (28) are handled by the same functions, and both filters draw the same random
      numbers in the same order, so a test can compare them particle by particle.
    - **One difference:** a particle ruled out as impossibly distant keeps its mean, but not its covariance,
      which goes on with the others'. Its weight is zero, so no estimate shows it.

37. **Covariance intersection (#150):** `Gaussian::intersect` fuses two beliefs whose correlation isn't known,
    and `KalmanFilter::intersect` and `UnscentedKalmanFilter::intersect` apply it to theirs.
    - **On the belief,** not a trait and not a measurement model: it needs nothing but a mean and a covariance,
      and it has no innovation covariance to report, since the correlation is unknown. `Gaussian::new` is
      public for it, so that a belief can be received.
    - **The weight minimizes $\det P$,** which has no units. Rejected: the trace, which adds metres to radians.
      With $M = \omega P_b + (1 - \omega) P_a$, $\det P = \det P_a \det P_b / \det M$, and $\ln \det M$ is concave,
      so 16 halvings find its slope's zero, always at the same cost. Any weight is safe, so the search only
      decides how tight the result is. Rejected: an eigendecomposition, whose sizes nalgebra cannot express for
      a generic `DimName`, and an argument for the weight, until someone needs it.
    - **No inverse.** $P = \omega B P_a B^\top + (1 - \omega) A P_b A^\top$ with $A = P_a M^{-1}$ and $B = P_b M^{-1}$, a
      sum of positive terms.
    - **A weight of 0 or 1 returns the better input bit for bit,** so repeated exchanges of the same estimate
      don't add rounding. Equal covariances get $1/2$, which does not depend on the order.
    - **Tangent spaces:** $P_b$ is moved to $x_a$ and the result to its own mean, always. The filters' reset is
      opt-in (13) because corrections are usually small. The distance between two filters' means need not be.
    - **Left out:** an estimate of only part of the state, which needs a weight chosen for $H$, and the
      ensemble, particle and information filters.

38. **The API for v0.x (#152):** the crate stays 0.x while nalgebra and rand_core are (James, 2026-12-25). What a
    release may change is in CONTRIBUTING.md, "Versioning". A pass over every public item left the structure as
    it was, and changed these, all in one release:
    - **A setting that can't work is refused when it is set,** not by every later update: `MeanOptions::new` and
      `with_resample_threshold` return a `Result`, as `with_inflation`, `UnscentedParameters::new` and `Gate::new`
      already did, and the error is `InvalidArgument` for all of them. On a vehicle, setup is the time to find out.
    - **`MeanOptions` has private fields** and `StepReport` is `#[non_exhaustive]`, so that a field can be added
      without a break. The other structs with public fields are the terms of an equation, which the user's model
      fills in (`LinearStep`, `Particle`, ...): these stay open on purpose, and a new term would be a break anyway.

39. **Smoothing (#151):** `Gaussian::smooth(&model, &input, &next)` is one backward step of a
    Rauch–Tung–Striebel smoother. The loop over the recording is the caller's.
    - **On the belief, in this crate.** The step needs the belief before a prediction, that prediction's model
      and input, and the later belief: nothing that a filter would have to store. So the filter traits and types
      are unchanged, and code that never calls it doesn't contain it. Rejected: a crate of its own, which would
      hold one function and need this crate's tangent-space transport made public.
    - **No trait yet.** There is one implementation. A particle or grid smoother needs a transition density and
      whole sets of samples, so a trait drawn from this one would not fit it.
    - **No container.** The core doesn't allocate, and how much to keep depends on whether it is a whole flight on a
      desktop (`Vec`) or a fixed lag on a vehicle (an array). Either is a short loop.
    - **The prediction is computed again** rather than kept, so the caller stores one belief per step and not two
      beliefs and $F$.
    - **Numerically:** the covariance is the Joseph form, a sum of positive terms, instead of the usual
      $P + G (P^s - P^-) G^\top$. $(P^-)^{-1}$ is the pseudo-inverse of (32), so a component that is known exactly
      is no error.
    - **Not for the UKF's beliefs.** The step takes the difference between the later belief and the prediction for
      what later measurements taught. The UKF predicts with sigma points, so the prediction computed here, with
      $F$, is not the one it made. For $f(x) = x + x^2$ from $\mathcal{N}(0, 1)$, the UKF predicts
      $\mathcal{N}(1, 3)$ and an EKF $\mathcal{N}(0, 1)$, and that difference alone would move the belief. An
      unscented backward step needs the UKF's parameters, and is left out until someone needs it. `Gaussian` is
      the belief of both filters, so only the docs can say this.

40. **States made of blocks (#163):** `blocks::Joined<A, B>` is the product of two manifolds, `Block<L, X>` a manifold
    with a name, and `ComposedProcess` a process model for them. The filters know nothing of it.
    - **Pairs, not tuples or a macro.** Pairs nest, so there is no largest number of blocks, and one `impl` serves
      all. Rejected: tuples, which need an `impl` per length with bounds that grow with it, and a macro that writes
      the struct, whose output nobody sees. nalgebra adds the dimensions at the type level, up to 127.
    - **A block is found by a label,** a type, at a place `P` that the compiler infers. Looking up by the block's
      own type would mix up two biases of three numbers each. A label that is missing or there twice does not compile.
      Rejected: fields, as in `state.second.first`, which change when a block is added.
    - **The label carries names and units,** checked against the dimension at compile time, so a report can name each
      row without a second list that goes stale.
    - **One base depends on everything; the other blocks only on themselves.** That is what an INS looks like: the
      mechanization uses the biases, and nothing drives a bias. The zeros in $F$ and $Q$ follow from it. Rejected:
      letting every block see the whole state, which costs a full row of Jacobians per block for a case that a joint
      block covers.
    - **A process is in a `Block` with the same label,** so that two noises of the same size can't be swapped.
    - **The reset Jacobian is by part:** exact where a block knows it, by central differences where not. One rotation then
      doesn't cost a position its exact identity, which central differences round away at large coordinates.
    - **Cost:** 6.5% more instructions than by hand for a step with 7 states and 5 blocks on x86-64, all of it copying of parts,
      which grows with $n^2$ and not with $n^3$ as the filter's step does.

41. **Considered states (#164):** `covariance::Considered<C, N>` wraps a covariance representation and marks states that an
    update doesn't estimate (Schmidt-Kalman).
    - **A covariance, not a filter.** What differs is which gain is applied and what $P$ is after it, and the covariance trait
      owns both (10). So the KF, EKF, UKF and the shared-covariance RBPF have it without code of their own, and a filter that
      doesn't use it has the size it had. Rejected: a mask in the filters, which every user would carry, and a filter type of its
      own, which would repeat both the EKF and the UKF.
    - **A `Gain` is always the optimal one.** `applied_gain` takes the considered rows out for the correction of the mean, and
      `update` and `update_from_gain` do what fits their form. The Joseph form is right for any gain, so it gets the applied
      one. $P - K S K^\top$ is right only for the optimal gain, so it gets that one, and $P_{cc}$ is put back.
    - **`with_dense`** exists because the UKF replaces $P$ as a whole in a prediction, where `from_dense` would forget the marks.
    - **`inflate` leaves considered states alone:** no measurement would ever take their variance down again.
    - **Marked at run time.** A lever arm can be estimated on one vehicle and considered on another, or considered until it
      can be observed.
42. **Error budget (#165):** `budget::ErrorBudget<T, N, SOURCES>` carries one covariance per named source beside a filter.
    - **Beside the filter, not in it.** The alternative was a covariance representation that holds the shares. But a filter gives a
      covariance the whole $Q$ and $R$, and the split of them is what a budget needs. A filter without a budget pays nothing.
    - **It takes the `KalmanFilter`, not its belief.** The filter's type says that it linearizes, so a UKF doesn't compile, and it knows
      whether the covariance reset is on. The price is a copy of the filter before each update.
    - **It computes $F$, $H$ and $K$ again** instead of having the filter report them. That costs time, but only for those who use it.
    - **The caller splits the noise.** No model says which parts its $Q$ has, and a trait for it would have to be written for every
      model. The sum isn't checked in each step, since a noise that was split elsewhere may differ by more than rounding.
      `total` is there to be compared.
    - **Names, in order of first use.** A noise with the name of another goes into the same share. The room is fixed at compile time.
43. **The real error of a wrong model (#166):** `budget::TrueCovariance<F, X, SOURCES>` for a filter with the state `F` in a world with the state `X`.
    - **An error budget of the true state.** The recursion is that of 42 with other matrices, so it shares the code, and says for free
      what each missing state costs. With only the noises wrong, `ErrorBudget` itself is enough.
    - **Blocks are matched by name, at run time.** At the type level the filter's state would have to be the first part of the true one. By
      name, the two may be put together in any order. A mismatch is an error in `new`.
    - **Only noises and missing states may differ.** If the filter's $F$ were wrong for the states it has, the error would depend on
      the state, and its covariance would need twice the rows. Nothing checks this: Jacobians at two points of a nonlinear model
      differ anyway.
    - **The missing states never move the estimate**, as in the filter, which doesn't know them. That is unlike `Considered` (41), whose
      gain allows for them.
44. **Observability (#167):** `observability::Observability` sums up the observability Gramian of a span along a trajectory that the caller gives.
    - **The information at the start of the span, without process noise or prior.** It says what the system and its sensors can give,
      and not what a certain filter makes of it. The covariance of a filter mixes the two.
    - **The caller gives scales, and there is no default.** Eigenvalues of a matrix in m⁻² and rad⁻² change with the units. With
      a prior deviation as the scale, an information of 1 has a meaning: as much as was known before.
    - **Unobserved means within rounding of zero**, $16 n \varepsilon$ of the largest eigenvalue. So beside a direction that is observed
      $10^{14}$ times better, a weak one counts as unobserved in `f64`. A square-root form would tell them apart, at more code. Rejected until
      somebody has such a span.
    - **Unobserved directions are turned to lie along components.** An eigenvector solver returns any basis of the null space, and
      "position east and north, mixed" is no answer. Pivoting on the projection gives the one closest to the axes.
    - **Eigenvalues come from nalgebra**, so `report` has a `DimSub<U1>` bound and the collecting of the span doesn't.
45. **Federated filter (#168):** `federated::Federated<X, C, LOCALS>` holds `LOCALS` filters `KalmanFilter<X, C>` and no master state.
    - **The master is a function, `fuse`, and sharing is another, `share`.** The ways of sharing that the literature names (no reset,
      at a reset, fusion reset) are then when the caller calls which, and need no mode. A stored master would be a copy to keep in step.
    - **Equal shares, $P_i = n P$ and $Q_i = n Q$, among the local filters that take part.** Carlson's general $\beta_i$ let one filter
      have more of the common information; nobody has asked, and equal ones need no argument that can be wrong (they must sum to 1).
    - **`predict` takes the model of the whole** and wraps it so that each local filter sees $n Q$. So the same model serves the
      federated filter and the central one that it is compared with.
    - **A local filter has the whole state.** Carlson's local filters may have sensor states of their own that the master doesn't
      have. That needs a projection between two state types; left out until the blocks (#163) are used for it.
    - **Taking out drops that filter's share of the common information**, and the rest keep theirs, so the master is cautious until
      the next sharing. Giving the share to the others would need the master, which may hold the fault. `put_back` does share, since
      a filter that comes back has nothing of its own.
    - **Fusion is by Cholesky factors in one tangent space**, that of the first local filter, with the transport that `intersect` uses.
      A covariance that isn't positive definite is refused. Considered states aren't kept still by the sum; documented, not solved.
    - **It doesn't find the fault.** That is #169.
46. **Fault detection and exclusion (#169):** `exclusion::FaultDetector<X, SOURCES>` compares up to `SOURCES` beliefs of one state.
    - **It takes beliefs, not a filter.** So it serves the local filters of `Federated`, by `sources()`, and any other estimates that
      don't share errors. `None` in the array is an estimate that isn't there, and the verdict's index is the place in the array.
    - **One statistic, the sum of squared distances from the fusion**, for detection and, on each rest, for exclusion. It is the sum
      of the solution separations, so the leave-one-out solutions of the literature are in it without being computed one by one.
    - **Excluded only if exactly one rest passes.** Taking the rest that agrees best left a sound source out in 1 of 100 runs of a slow
      fault, at the moment when the fault was just detectable; then the faulty one stays. Waiting until one candidate is left costs a
      little time and never did that in 700 runs.
    - **The caller states two rates**, false alarm and missed detection, per comparison. Thresholds and noncentralities for every
      number of sources are computed once in `new`, by `chi_squared_quantile` and a bisection on a noncentral $\chi^2$ (new, private,
      a Poisson sum with a fixed bound).
    - **Protection is two vectors per component**: the smallest detectable offset in each source, and the largest error that a less
      detectable one causes in the fusion, $\sqrt{\lambda^* [P_{-i} - P_A]_{kk}}$. Not a protection level: the noise isn't added, since
      how to add it (which quantile, for which integrity risk) is the caller's allocation.
    - **It doesn't act.** `check` returns a verdict, and the caller takes the source out. A detector that held the federated filter
      would decide for the caller what to do with `Unidentified`.
    - **Rates over time aren't modelled.** Successive comparisons are correlated; documented, not corrected.

## Constraints

- `no_std`, allocation-free, panic-free core. Enforced by clippy (`unwrap_used`, `expect_used`,
  `panic`, `indexing_slicing` denied) and a bare-metal CI build.
- Static dispatch only; no `dyn Filter`.
- nalgebra is public API and pinned to one minor version.
- Public docs follow one template (summary, `# Arguments`, `# Returns`, `# Errors`, a runnable
  `# Examples`), set out in AGENTS.md and enforced by `cargo xtask doc-lint` in CI.
