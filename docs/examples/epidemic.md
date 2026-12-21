# Epidemic (SEIR) with an unknown transmission rate

Track an outbreak in a closed population from noisy daily case counts, while learning the
transmission rate. Nothing here is navigation, and the measurement model is not Gaussian. The
same filters still apply, which is the point of the example.

The page assumes you have met Bayes' rule and the Kalman filter. Two things here go beyond them.
First, the Kalman filter describes its belief by a mean and a covariance, which fits a model that
is a function plus Gaussian noise. A count of new infections is not that: it is a whole number,
it cannot be negative, and its spread depends on its size. A **particle filter** drops the
Gaussian assumption. It holds the belief as a few thousand sampled states, the particles, and
needs only two things of the model: a way to simulate one day, and the probability of the data
given a state. Second, the same outbreak can also be approximated by a mean and a covariance, and
then the **unscented Kalman filter** (UKF) applies, at a small fraction of the cost. This example
writes the model both ways and runs both filters on the same data. Each section below gives the
model as equations first, and [Code](#code) then shows how each equation is written as a model.

Issues: [#32](https://github.com/jbrodovsky/estimate/issues/32) (particle filter, UKF, model comparison),
[#33](https://github.com/jbrodovsky/estimate/issues/33) (delayed reports),
[#37](https://github.com/jbrodovsky/estimate/issues/37) (EnKF)

!!! note "Illustrative, not calibrated"
    The parameters describe a generic respiratory outbreak for demonstration. They are not fitted
    to any real disease or dataset.

## System

A population of size $N$ is split into susceptible, exposed (infected, not yet infectious),
infectious and removed compartments, $N = S + E + I + R$. With transmission rate $\beta$, latent
period $1/\sigma$ and infectious period $1/\gamma$:

$$
\dot S = -\beta \frac{S I}{N}, \qquad
\dot E = \beta \frac{S I}{N} - \sigma E, \qquad
\dot I = \sigma E - \gamma I, \qquad
\dot R = \gamma I,
$$

with the basic reproduction number $\mathcal{R}_0 = \beta / \gamma$ and the effective one
$\mathcal{R}_t = \beta S / (\gamma N)$. The transmission rate is unknown and drifts (behavior,
seasonality, interventions). It is modeled as a random walk in log space and estimated by
augmenting the state with it.

The truth is simulated in discrete time, one day at a time, as a chain binomial (below): each
person moves on independently with the daily probabilities of these rates.

## Two state representations

The filters need different things, so the model provides two representations of the same system.

### Particle filter: chain binomial

A particle filter holds $N$ weighted samples of the state, $\{x^i, w^i\}$. Its two steps are the
Bayes recursion applied to each sample:

$$
\begin{aligned}
\text{predict:}\quad & x^i_k \sim p(x_k \mid x^i_{k-1}) && \text{draw each particle's next state} \\
\text{update:}\quad  & w^i_k \propto w^i_{k-1}\, p(z_k \mid x^i_k) && \text{weigh it by how well it explains the data}
\end{aligned}
$$

When the weights concentrate on a few particles (an effective sample size
$1 / \sum_i (w^i)^2$ below $N/2$), the filter resamples: it copies the heavy particles and drops
the light ones. The filter never needs a mean function, a covariance or a Jacobian. It needs a
draw from the process and the log-density of the measurement, so the model can be the exact one.

For the particle filter the model is the stochastic, integer-valued one. Over day $k$:

$$
\begin{aligned}
n^{SE}_k &\sim \operatorname{Bin}\!\left(S_k,\ 1 - e^{-\beta_k I_k / N}\right), &
S_{k+1} &= S_k - n^{SE}_k, \\
n^{EI}_k &\sim \operatorname{Bin}\!\left(E_k,\ 1 - e^{-\sigma}\right), &
E_{k+1} &= E_k + n^{SE}_k - n^{EI}_k, \\
n^{IR}_k &\sim \operatorname{Bin}\!\left(I_k,\ 1 - e^{-\gamma}\right), &
I_{k+1} &= I_k + n^{EI}_k - n^{IR}_k, \\
\varepsilon_k &\sim \mathcal{N}(0, \sigma_\beta^2), &
R_{k+1} &= R_k + n^{IR}_k, \\
& & \log\beta_{k+1} &= \log\beta_k + \varepsilon_k.
\end{aligned}
$$

Each particle also carries the day's symptom onsets, $C_{k+1} = n^{EI}_k$, which the measurement
depends on. Sampling keeps every count non-negative, so the particle state lives on plain
$\mathbb{R}^6$ (`SampleProcess`).

### Gaussian and ensemble filters: positive reals

The UKF is a Kalman filter: its belief is a mean $\hat x$ and a covariance $P$. In place of the
EKF's Jacobians it picks $2n + 1$ **sigma points** spread around the mean according to $P$, pushes
each through the model function, and takes the mean and covariance of the results. So it needs
the model as a function $f$ plus Gaussian noise of covariance $Q$, and the measurement as a
function $h$ plus Gaussian noise of covariance $R$.

A covariance describes steps of the form $x + \delta$, and a compartment of 20 people cannot take
a step of $-30$. The library handles this by letting the state be a **manifold**: a type with its
own rule $x \boxplus \delta$ for taking a step and $y \boxminus x$ for the step between two
states. The filter keeps the mean as a state and the covariance over the steps $\delta$ (the
tangent space), and uses only those two operations. [Manifolds](../concepts/manifolds.md) has the
details. Here the rule is multiplication, which cannot change a sign.

For the UKF and EnKF the state is continuous and strictly positive:

$$
x = (S, E, I, R, \beta) \in \mathbb{R}_{>0}^5, \qquad
x \boxplus \delta = x \odot e^{\delta}, \qquad
y \boxminus x = \log(y \oslash x),
$$

with elementwise operations. A Gaussian in the tangent space is a log-normal belief on the state,
and a tangent step of $0.1$ is a 10.5% change whether the compartment holds $10^6$ people or 20.
No update can produce a negative compartment, so no clamping is needed. This is a manifold that
has nothing to do with rotations. It is written in the example first (`Positive<N>`), and
promoted into the library if it proves generally useful.

Process: the compartments $c = (S, E, I, R)$ move by the chain binomial's mean over one day, and
$\log\beta$ takes the same random-walk step:

$$
x_{k+1} = \Phi(x_k) \boxplus w_k, \qquad
\Phi(x) = \left(c + B \bar n,\ \beta\right), \qquad
w_k \sim \mathcal{N}\!\left(0,\ \begin{bmatrix} D^{-1} B \operatorname{diag}(v) B^\top D^{-1} & 0 \\
  0 & \sigma_\beta^2 \end{bmatrix}\right).
$$

The flows $S \to E$, $E \to I$, $I \to R$ have means $\bar n = (S p_{SE},\ E p_{EI},\ I p_{IR})$
and variances $v_j = \bar n_j (1 - p_j)$, the stoichiometry $B$ says how each flow changes each
compartment, and $D = \operatorname{diag}(c + B \bar n)$ carries the variance into log space at the
predicted compartments. So the Gaussian model is the chain binomial to second order (the linear
noise approximation). Its noise is large in relative terms when a compartment is small, early in
the outbreak, and small when it is large, which no constant log-space variance can be.

!!! note "Why not RK4 on the ODE"
    The first version integrated the continuous ODE over each day with RK4. Its mean differs from
    the chain binomial's by 3.5% a day at high incidence (the chain binomial's daily probabilities
    use the start-of-day $E$ and $I$; the ODE lets them grow during the day), a bias the UKF would
    have absorbed into its estimate of $E$. A unit test now checks that the flow model and the
    chain binomial agree on the mean to 0.2%.

$\Phi$ conserves $S + E + I + R$ and keeps every compartment positive. The filter does not enforce
$S + E + I + R = N$: updates perturb it slightly, and its drift is reported as a diagnostic.

## What is observed

Reported cases by date of symptom onset. A fraction $\rho$ of onsets is reported, with
overdispersion $\phi$:

$$
z_k \sim \operatorname{NegBin}(\mu_k, \phi), \qquad
\operatorname{Var}(z_k) = \mu_k + \frac{\mu_k^2}{\phi},
$$

$$
p(z_k) = \frac{\Gamma(z_k + \phi)}{\Gamma(\phi)\, z_k!} \left(\frac{\phi}{\phi + \mu_k}\right)^{\phi} \left(\frac{\mu_k}{\phi + \mu_k}\right)^{z_k}.
$$

- **Particle filter:** $\mu_k = \rho\, C_k$, using the exact count likelihood (`Likelihood`), with
  $\log\Gamma$ from a Lanczos approximation.
- **UKF and EnKF:** the expected count, moment-matched to a Gaussian with state-dependent
  variance: $h(x) = \mu = \rho\, p_{EI}\, E$ with $p_{EI} = 1 - e^{-\sigma}$, and
  $R(x) = \mu + \mu^2 / \phi$ (`GaussianMeasurement`). Day $k$'s onsets are the flow out of $E$
  during day $k$, so they measure the state at the *start* of the day: these filters update with
  $z_k$ and then predict. The approximation is poor at small counts, early in the outbreak,
  which is the comparison the example makes.

## Variant: delayed and backfilled reports

Real surveillance data arrive late. A case with onset on day $k$ is reported $d$ days later with
probability $\pi_d$, for $d = 0, \dots, D$. On day $t$, the count for onset day $k$ is incomplete
and is revised upward as late reports arrive.

A filter normally fuses each measurement at the time it describes. A late report describes a day
the filter has already moved past. **Rollback** is the exact way to handle it: keep a history of
the filter's recent beliefs and of the steps taken since, and when a late measurement arrives,
restore the belief at the measurement's time, apply it there, and repeat the later steps. The
result is the belief the filter would have had if the report had come on time.
[Filters](../concepts/filters.md#time) describes the wrapper.

The delay variant uses a Poisson observation, because Poisson thinning makes the report
increments independent:

$$
\Delta z_{k,d} \sim \operatorname{Poisson}\!\left(\rho\, \pi_d\, C_k\right), \qquad d = 0, \dots, D,
$$

with all increments mutually independent given $C_k$. Each increment is a separate measurement of
the state on day $k$ that arrives on day $k + d$. The rollback wrapper restores the belief at day
$k$, applies $\Delta z_{k,d}$ and re-predicts to the present, which is exact. The increments
arriving on one day share one restore and one replay.

**Why not the negative binomial.** The negative binomial of the main example is a Poisson count
whose rate $\lambda_k \sim \operatorname{Gamma}(\phi, \mu_k / \phi)$ is drawn once per day and
shared by every report for that day. Split by delay, the increments are Poisson given
$\lambda_k$, but $\lambda_k$ is not part of the state. Integrated out, it couples them: a high
early increment means a high $\lambda_k$, so the later ones will be high too. The likelihood of
$\Delta z_{k,d}$ given $x_k$ then depends on the increments already in for day $k$, so it is not a
separate measurement of $x_k$, and a filter cannot apply the increments one at a time. Poisson
thinning avoids this. If the day's reports are $\operatorname{Poisson}(\rho\, C_k)$ and each
report is delayed independently, the increments are independent
$\operatorname{Poisson}(\rho\, \pi_d\, C_k)$, and their likelihoods multiply to the complete
count's, up to a constant. Keeping the overdispersion would mean putting $\lambda_k$ in the
state. The price of Poisson is a sharper likelihood, which the
[results](#nowcasting-from-delayed-reports-33) show the particle filter feels.

Four strategies see the same reports:

- **As reported** treats each recent day's count so far as complete: the naive reading of a
  surveillance dashboard.
- **Complete days** fuses only the days whose reports are complete, $t - D$ and earlier, and
  forecasts the last $D$ days with no reports.
- **Rollback** fuses every increment exactly, as it arrives.
- **Oracle** gets every report for day $k$ on day $k$. That is the unattainable best case.

## Variant: model comparison

Each update reports $\log p(z_k \mid z_{1:k-1})$. Summing gives the log marginal likelihood of the
model,

$$
\log p(z_{1:K} \mid \mathcal{M}) = \sum_{k=1}^{K} \log p(z_k \mid z_{1:k-1}, \mathcal{M}),
$$

so running an SIR model (no $E$) and the SEIR model on the same data yields a log Bayes factor,
$\log p(z_{1:K} \mid \mathrm{SEIR}) - \log p(z_{1:K} \mid \mathrm{SIR})$. For the particle filter
this is the standard unbiased likelihood estimator.

The SIR models are the same constructions without the latent compartment: $(S, I, R, \beta)$ on
$\mathbb{R}_{>0}^4$ for the UKF, and $(S, I, R, \beta, C)$ on $\mathbb{R}^5$ for the particle filter,
where the day's new infections are its onsets. They share the prior, with the exposed counted as
infectious, and the measurement model.

## Variant: ensemble forecasting (EnKF, v0.3)

An ensemble Kalman filter (EnKF) sits between the two filters above. Like a particle filter it
holds the belief as samples, the $N$ **members**, and predicts by simulating each one. Like a
Kalman filter it updates with a gain $K = P_{xz} S^{-1}$, but computes the covariances from the
members instead of storing a matrix:

$$
P_{xz} = \frac{1}{N - 1} \sum_i \left(x^i \boxminus \bar x\right) \left(h(x^i) - \bar z\right)^\top, \qquad
S = \frac{1}{N - 1} \sum_i \left(h(x^i) - \bar z\right) \left(h(x^i) - \bar z\right)^\top + R .
$$

Each member's offset from the ensemble mean, $x^i \boxminus \bar x$, is called its anomaly. The
members are moved, not reweighted, so a small ensemble does not degenerate the way a small set of
particles does. The price is the Gaussian update.

The ensemble lives in the positive-reals tangent space, so anomalies are log-ratios about the
ensemble mean. Both the stochastic EnKF and the EAKF (serial, deterministic, one observation at a
time) are run. After the last observation, the ensemble is propagated without updates to give
forecast intervals for incidence and peak timing, scored against the truth.

Two choices follow common practice. A 50-member ensemble underestimates its own spread, so the
filters inflate it by 1% after each predict while assimilating
($x^i \leftarrow \bar x \boxplus 1.01\,(x^i \boxminus \bar x)$), and not while forecasting, where
inflation would compound. And the forecast holds each member's $\beta$: the random walk on
$\log\beta$ is how a filter learns $\beta$ from data, and with no data there is nothing to learn, as
in Shaman and Karspeck (2012). Both are parameters of the same model code (`with_inflation`,
`transmission_walk`).

## Scenario

| Quantity | Symbol | Value |
|---|---|---|
| Population | $N$ | $10^6$ |
| Latent period | $1/\sigma$ | 5 days |
| Infectious period | $1/\gamma$ | 7 days |
| Reproduction number | $\mathcal{R}_0 = \beta_0/\gamma$ | 2.5, dropping to 1.4 on day 70 (an intervention) |
| Log-$\beta$ random walk (filters) | $\sigma_\beta$ | 0.05 per day |
| Reporting fraction | $\rho$ | 0.3 |
| Overdispersion | $\phi$ | 10 |
| Initial state (medians) | $E_0, I_0, R_0$ | 20, 10, 5, log-normal with $\sigma = 0.3$ |
| Initial transmission rate | $\beta_0$ | $2.5\,\gamma$, log-normal with $\sigma = 0.05$ |
| Reporting delay (#33) | $\pi_d$ | discretized gamma, mean 4 days, $D = 14$: shape 2 and scale 2 days, rounded to whole days and truncated (mean 3.9 days) |
| Particles / ensemble | | 2000 particles; 50 members (and 50 particles to compare); 500 particles for delayed reports |
| Runs, days | | 20 runs of 180 days; 10 runs for delayed reports |

Each run's truth is a draw from the prior, run through the chain binomial with $\beta$ constant
except for the intervention, which the filters are not told about. The first plan was an
intervention on day 40 down to $\mathcal{R}_0 = 1.2$. That leaves the outbreak on a flat plateau
with no peak for months, so the forecasting variant would have nothing to forecast. A later,
milder intervention gives a peak between about days 100 and 160, depending on the run. $R_0 = 5$
already removed keeps every compartment of the truth inside $\mathbb{R}_{>0}$ from day 0.

## Metrics

- Error in $\mathcal{R}_t = \beta_k S_k / (\gamma N)$, with 95% interval coverage, by phase of the
  outbreak
- NEES of the full state in log space (the particle filter's cloud is summarized by its geometric
  mean and log-space covariance), and the UKF's NIS
- The one-step-ahead log predictive score, $\log p(z_k \mid z_{1:k-1})$, by phase
- Log marginal likelihood for the model comparison
- Nowcast error over the last $D$ days in the delay variant, and the rollback's runtime and
  memory
- Forecast: interval coverage and error of the reported cases, peak timing and peak height error,
  and peak interval coverage

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| Counts, parameter learning | Particle filter | `SampleProcess`, `Likelihood` | v0.2 |
| Gaussian approximation | UKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |
| SIR vs. SEIR | any, via `UpdateReport` | | v0.2 |
| Delayed reports | Rollback over the particle filter | as the particle filter | v0.2 |
| Forecasting | EnKF, EAKF | `SampleProcess` (blanket impl), `GaussianMeasurement` | v0.3 |

## Code

!!! note "Fixed size only"
    The compartments are a fixed set, so every state here is fixed-size: `Positive<N>` holds $N$
    positive reals in a stack-allocated vector, with $N$ part of its type. Particle and ensemble
    storage is a separate choice from the state dimension, and uses a `Vec` here. See [Fixed and
    dynamic dimensions](../concepts/models.md#fixed-and-dynamic-dimensions) for when a dynamic
    state is the right choice.

The examples are `estimate-examples/examples/epidemic.rs` (#32),
`estimate-examples/examples/epidemic_delayed.rs` (#33) and
`estimate-examples/examples/epidemic_enkf.rs` (#37). The models are in the
`estimate_examples::epidemic` module, and every variant imports them unchanged.

```sh
cargo run -p estimate-examples --example epidemic -- --figure
cargo run --release -p estimate-examples --example epidemic_delayed -- --figure
cargo run -p estimate-examples --example epidemic_enkf -- --figure
```

Each model is a struct holding its parameters, a base trait that names its types, and one
capability trait per thing a filter may ask of it. [Models](../concepts/models.md) explains why
they are layered that way. This page is the worked case for the second layer: the same outbreak
is written once with the sampling and density capabilities and once with the Gaussian ones.

| Model | Base trait (what it is) | Capability (what it can compute) | Filter that asks for it |
|---|---|---|---|
| `SeirChain` | `ProcessModel<Vector6<f64>>`, no input | `SampleProcess`: a draw of the next state | particle filter |
| `CaseCounts` | `MeasurementModel<Vector6<f64>>`, `Z = f64` | `Likelihood`: $\log p(z \mid x)$ | particle filter |
| `SeirFlow` | `ProcessModel<Positive<5>>`, no input | `GaussianProcess`: $f$ and $Q$ | UKF, EnKF, EAKF |
| `ExpectedCases` | `MeasurementModel<Positive<5>>`, `Z = Vector1<f64>` | `GaussianMeasurement`: $h$ and $R$ | UKF, EnKF, EAKF |
| `DelayedReports` | `MeasurementModel<Vector6<f64>>`, `Z = Reports` | `Likelihood`: $\log p(z \mid x)$ | particle filter under rollback |

None of the models has a Jacobian (`LinearizeProcess`, `LinearizeMeasurement`), because no filter
here is an EKF.

### The state space: the positive reals

The Gaussian models need a state type first. `Positive<N>` is a struct around a vector, and
implementing `Manifold` for it is what lets a filter use it as a state. `boxplus` is
$x \boxplus \delta = x \odot e^\delta$ and `boxminus` is $y \boxminus x = \log(y \oslash x)$, from
[the positive reals above](#gaussian-and-ensemble-filters-positive-reals). `Scalar` and `Dim` give
the number type and the size of the tangent space:

```rust
--8<-- "estimate-examples/src/epidemic.rs:positive"
```

`reset_jacobian` is optional. It tells a Kalman filter how the covariance changes when the mean
moves, and for this manifold it is exactly $I$. The filters call `boxplus` to place sigma points
and ensemble members around the mean and to apply a correction, and `boxminus` to measure a
spread about the mean. No filter code knows the state is a set of compartments.

A hand-written manifold must satisfy a few identities, such as
$x \boxplus (y \boxminus x) = y$. The library ships a checker for them, and the module runs it in
a property test, for values from $10^{-2}$ to past $10^6$:

```rust
--8<-- "estimate-examples/src/epidemic.rs:axioms"
```

The particle filter's state needs none of this. Its state is a plain `Vector6<f64>` of counts,
which nalgebra already provides and which is never stepped by a tangent vector.

### Two models of one system

The [two state representations](#two-state-representations) become two pairs of models. They
describe the same outbreak. They differ in which capability traits they implement, and that
decides which filters accept them.

#### The exact model: a sample and a log-density

The chain binomial is not a function plus Gaussian noise, so it has no $Q$ to return and
`GaussianProcess` does not apply. What it can do is simulate a day. That is `SampleProcess`, whose
one method `sample` returns a random draw $x_{k+1} \sim p(\cdot \mid x_k)$, using the random
number generator the filter hands it:

```rust
--8<-- "estimate-examples/src/epidemic.rs:chain"
```

`ProcessModel` is the base trait. It names the state, `Vector6<f64>`, and the input, `()`: a day
is the fixed time step and there is no control. `sample` is the
[chain binomial above](#particle-filter-chain-binomial), line for line: three binomial draws, the
new compartments, and a random-walk step of $\log\beta$. The particle filter's `predict` calls it
once per particle. It returns a `Result` because a draw can fail, for example on a NaN state.

The reported count has no covariance $R$ that describes it either, so `GaussianMeasurement` does
not apply. Its density is known exactly, and that is `Likelihood`, whose one method
`log_likelihood` returns $\log p(z_k \mid x_k)$:

```rust
--8<-- "estimate-examples/src/epidemic.rs:counts"
```

`MeasurementModel` names the measurement type, here a plain `f64` count. A `Likelihood` asks
nothing of that type: no filter subtracts two measurements, so it need not be a vector or a
manifold. The particle filter's `update` calls `log_likelihood` once per particle and adds the
result to that particle's log weight. The density itself is the
[negative binomial above](#what-is-observed), in log space:

```rust
--8<-- "estimate-examples/src/epidemic.rs:negative_binomial"
```

Densities are always returned as logs, because a product of many small probabilities underflows.

#### The Gaussian model: a mean and a covariance

The second pair approximates the same system by its first two moments. `GaussianProcess` has two
methods. `transition` is the noise-free function $f(x) = \Phi(x)$, the compartments moved by the
mean flows. `process_noise` is the covariance $Q(x)$ of the noise around it, the flows' binomial
variance carried into log space, from
[the positive-reals model above](#gaussian-and-ensemble-filters-positive-reals):

```rust
--8<-- "estimate-examples/src/epidemic.rs:flow"
```

The base trait now names `Positive<5>` as the state. `transition` returns the mean and never adds
noise; the filter adds $Q$ to its covariance. $Q$ depends on the state, which the trait allows:
it is large in relative terms when a compartment is small. The UKF's `predict` calls `transition`
at each sigma point and `process_noise` at the mean.

`GaussianMeasurement` has the same shape. `observe` is $h(x) = \rho\, p_{EI}\, E$, the expected
count, and `measurement_noise` is $R(x) = \mu + \mu^2/\phi$, the negative binomial's variance at
that mean:

```rust
--8<-- "estimate-examples/src/epidemic.rs:expected"
```

The measurement type is a `Vector1<f64>`, not an `f64`. A Gaussian filter computes the innovation
$z \boxminus h(x)$ and a gain matrix, so its measurement must be a manifold; a 1-vector is the
simplest one. The UKF's `update` calls `observe` at each sigma point and `measurement_noise` at
the mean.

#### What the split buys

| | Exact model | Gaussian model |
|---|---|---|
| Process | `SeirChain`: `SampleProcess` | `SeirFlow`: `GaussianProcess` |
| Measurement | `CaseCounts`: `Likelihood` | `ExpectedCases`: `GaussianMeasurement` |
| State | `Vector6<f64>`, integer counts | `Positive<5>`, a manifold |
| Says about the noise | everything: the full distribution | its covariance |
| Runs in | particle filter | UKF, EnKF, EAKF, and a particle filter |

The last row is not symmetric. The library derives the sampling and density capabilities from the
Gaussian ones: every `GaussianProcess` is a `SampleProcess` that draws $f(x) \boxplus L\xi$ with
$L L^\top = Q$, and every `GaussianMeasurement` is a `Likelihood` with a Gaussian density. That is
how the [ensemble filters below](#ensemble-forecasting-37) sample `SeirFlow` without any new
code. Nothing goes the other way. A mean and a covariance cannot be recovered from a sampler, so
handing `SeirChain` to the UKF does not compile. The model says what is true of it, and the
compiler checks it against what the filter needs.

With a single trait holding every method, `SeirChain` would have had to return some $Q$ and
`CaseCounts` some $R$, both wrong. [Models](../concepts/models.md#why-split-it-this-way) gives the
general argument; the [results](#where-the-gaussian-approximation-degrades) show what the
approximation costs here.

#### One struct, two state types

The model comparison needs each model again for the SIR system, whose state has one compartment
fewer. The state is the base trait's type parameter, so the same struct can implement the traits
a second time for a second state type. `ExpectedCases` is also a measurement model of
`Positive<4>`:

```rust
--8<-- "estimate-examples/src/epidemic.rs:expected_sir"
```

and `CaseCounts` of the five-component count state:

```rust
--8<-- "estimate-examples/src/epidemic.rs:counts_sir"
```

The SIR processes are separate structs, `SirFlow` and `SirChain`, written like the SEIR ones.

### Particle filter, UKF and model comparison (#32)

The example builds every model once. Each is a small struct over the shared parameters:

```rust
--8<-- "estimate-examples/examples/epidemic.rs:models"
```

Every filter has the same two calls: `predict(&process_model, &input)` and
`update(&measurement_model, &measurement)`. Each day, the particle filter predicts and then
weighs by the count. The UKF's measurement is of the start-of-day state, so it updates first and
predicts afterwards, in a second method the example calls once the day has been scored:

```rust
--8<-- "estimate-examples/examples/epidemic.rs:filters"
```

The same code runs the SIR filters, with the SIR process models and the same two measurement
models.

Every `update` returns a report, and every report carries
$\log p(z_k \mid z_{1:k-1})$, whichever filter produced it. The model comparison is the sum of
those over the days:

```rust
--8<-- "estimate-examples/examples/epidemic.rs:evidence"
```

### Delayed and backfilled reports (#33)

The delay variant keeps the process model, `SeirChain`, and replaces the measurement model. The
reporting delay $\pi_d$ is a parameter of the new model, a discretized gamma truncated at $D$
days:

```rust
--8<-- "estimate-examples/src/epidemic.rs:delay"
```

It also simulates the data, drawing each onset day's increments by thinning:

```rust
--8<-- "estimate-examples/src/epidemic.rs:delay_draw"
```

A measurement is the count for one onset day over a range of delays: one increment
$\Delta z_{k,d}$, or everything reported so far. That is more than a number, so the measurement
type is a struct:

```rust
--8<-- "estimate-examples/src/epidemic.rs:reports_type"
```

The measurement model names it as `Z` in the base trait and implements `Likelihood` for it. The
density is Poisson, with the mean scaled by the share of reports in that range of delays:

```rust
--8<-- "estimate-examples/src/epidemic.rs:reports"
```

This is the case a Gaussian model could not cover at all: the measurement is not a vector, and
nothing needs it to be.

The rollback wrapper has to repeat the filter's steps, so it must be told what a step is.
`fusion::Models` is that description: how to predict the wrapped filter and how to update it.
Here both are the calls the #32 example makes directly, with no rollback logic inside:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:models"
```

Each run draws every increment from the delay distribution and files it under the day it
arrives. The increments arriving on one day come in a random order, so a report for an old
onset day often follows one for a newer day:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:simulate"
```

All four strategies start from the same particles, random number generator included:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:strategies"
```

Each day, the oracle gets the day's reports in order of delay. Rollback predicts to the present,
then takes the day's reports as one batch, each stamped with its onset day. `update_batch`
(unreleased: on `main`, not in 0.3.0) rolls the filter back to the oldest of those days and
replays the steps since once, applying each report at its onset day:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:daily"
```

The two strategies that ignore the delay share one filter, which fuses each day once its reports
are complete. From there, one forecasts the last $D$ days and the other updates on their counts
so far:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:naive"
```

The history must reach back to the oldest day that can still get a report. On day $t$, that is
the state just after day $t - D$, and every predict and increment since then has to be held:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:sizing"
```

Rollback's snapshots are its own, so the nowcast of each recent day comes from a re-filter: the
complete-days filter, carried forward with the increments in by today. It replays the same
steps, and the example checks that its present is rollback's, bit for bit:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:refilter"
```

After the last day the example delivers the remaining $D$ days of reports, and checks that
rollback ends where the oracle does:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:backfill"
```

### Ensemble forecasting (#37)

No model is written for this variant. An ensemble filter's `predict` asks for `SampleProcess` and
its `update` for `GaussianMeasurement`. `SeirFlow` has the first through the library's blanket
impl and `ExpectedCases` has the second, so the UKF's models are passed as they are, beside the
particle filter's:

```rust
--8<-- "estimate-examples/examples/epidemic_enkf.rs:models"
```

The ensemble filters start from the same 50 prior draws as the particle filter they are compared
with. They differ only in the analysis, the rule `update` uses to move the members:

```rust
--8<-- "estimate-examples/examples/epidemic_enkf.rs:ensembles"
```

`PerturbedObservations` is the stochastic EnKF: each member is updated toward its own noisy copy
of the count. `Adjustment` is the EAKF: the members are shifted and rescaled deterministically,
one observation at a time.

In `predict`, each member moves to $\Phi(x^i) \boxplus L\xi$ with $L L^\top = Q(x^i)$, and its
anomaly about the mean, $x^i \boxminus \bar x$, is a vector of log-ratios. In `update`, `observe`
is called on every member and `measurement_noise` at the ensemble mean. Assimilation is the UKF's
loop with the filter swapped:

```rust
--8<-- "estimate-examples/examples/epidemic_enkf.rs:assimilate"
```

After day 100 nothing is updated. Each member is propagated and its expected cases recorded:

```rust
--8<-- "estimate-examples/examples/epidemic_enkf.rs:forecast"
```

The forecast intervals add the negative binomial's noise to each member's expected cases, by
drawing 20 counts per member and day.

## Results

All numbers are from the defaults (seed 42, 20 runs of 180 days, except for delayed reports) and
reproduce exactly. Timings are from a `--release` build.

### Particle filter and UKF (#32)

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
PF SEIR          0.2609   4.638 [3.711, 6.478]  32.8%       -                                  660.13
UKF SEIR         0.2555   5.613 [3.711, 6.478]  22.8%        0.973 [0.480, 1.708]  92.2%       0.44
```

Both filters are scored on the same footing: in log space, where the UKF's covariance lives, with
the particle cloud summarized by its geometric mean and log-space covariance. The RMSE is in
log-ratios, so 0.26 is about a 26% typical error, dominated by the small, poorly observed
compartments early on. Both mean NEES values are inside their bounds ($n = 5$), and the UKF's NIS
is right at 1. The share of steps inside the per-step bounds is low because the error is
correlated over weeks and every run shares the intervention, so, as for navigation and the
battery, the check is on the mean NEES (decision 16 in `docs/design.md`). The UKF is 1500 times
cheaper.

$\mathcal{R}_t$ in run 0:

![R_t: the truth, and the PF's and UKF's medians and 95% intervals, through the day-70 intervention](figures/epidemic_rt.svg)

Both filters track $\mathcal{R}_t$ through the intervention without being told about it, by
learning $\beta$ through the random walk. They take about two weeks to follow the drop:

```text
R_t by phase: 95% interval coverage (95% if calibrated) and RMS error of log R_t; mean NEES (5 if consistent) and NIS (1)
  phase                   days  PF cover  PF err  UKF cover  UKF err   PF NEES  UKF NEES  UKF NIS
  early (days 1-30)        600    100.0%   0.081      99.8%    0.086      3.97      3.37     1.06
  growth (31-69)           780    100.0%   0.087     100.0%    0.090      3.58      3.06     0.94
  intervention (70-90)     420     60.5%   0.327      61.0%    0.306     13.72     16.02     1.06
  late (91+)              1800    100.0%   0.083     100.0%    0.085      3.20      5.04     0.94
  all days                3600     95.4%   0.137      95.4%    0.132      4.64      5.61     0.97
```

Outside the intervention the intervals are too wide (coverage near 100%, NEES below 5): the
filters' $\beta$ random walks, while the true $\beta$ is constant. In the three weeks after the
intervention they are too narrow: the truth jumped, which a random walk with $\sigma_\beta = 0.05$
per day does not describe. Overall both cover 95.4% of days. The example fails if the particle
filter's coverage drops below 85%.

### Where the Gaussian approximation degrades

On $\mathcal{R}_t$ the UKF is as good as the particle filter. The difference is in how well each
predicts the next count. The particle filter's $\log p(z_k \mid z_{1:k-1})$ is the exact
probability of the integer count. The UKF's is its Gaussian density at the count, which is the
probability of a unit-width bin around it:

```text
  phase                   PF score  UKF score  UKF - PF
  early (days 1-30)         -2.216     -2.343    -0.128
  growth (31-69)            -4.862     -4.922    -0.061
  intervention (70-90)      -6.968     -7.060    -0.092
  late (91+)                -7.471     -7.515    -0.044
  all days                  -5.971     -6.038    -0.067
```

The UKF loses most in the first month, when the daily count is a handful of cases (0 to 24 in
run 0), and a symmetric Gaussian puts mass on negative counts and too little on the long right
tail. By the late phase, at hundreds of cases a day, the negative binomial is close to Gaussian and
the gap is a third as large. Averaged over runs, day by day:

![The UKF's log predictive score minus the PF's, averaged over runs: most negative in the first weeks](figures/epidemic_score.svg)

The expected cases each filter predicted in run 0:

![Reported cases with each filter's expected cases](figures/epidemic_cases.svg)

### Positivity without clamping

```text
UKF on the positive reals: smallest compartment estimate 5.000 (never clamped); largest |S + E + I + R - N| / N = 6.67e-3
```

The smallest compartment the UKF ever estimates is $R$ on day 0, 5 people with a log-normal
spread, and nothing goes negative over any step of any run, because $\boxplus$ multiplies. The total
$S + E + I + R$ drifts from $N$ by at most 0.67%, all of it from updates: $\Phi$ conserves it.

### SIR against SEIR

```text
Model comparison: log p(z_1:K | model), summed from each update's log_marginal_likelihood()
  filter   log p(z | SEIR)   log p(z | SIR)   log Bayes factor (mean ± sd)   runs favoring SEIR
  PF              -1074.8          -1085.5           10.7 ± 1.9            20 of 20
  UKF             -1086.9          -1102.2           15.3 ± 3.8            20 of 20
```

The data favor the true model, SEIR, in every run, by a log Bayes factor of about 11 (odds of
40000 to 1). The SIR model can match the early growth rate by choosing a smaller $\beta$, but not
the latent delay, which shows when the intervention bends the curve. The UKF gives the same
verdict from Gaussian densities. The example fails if the particle filter's mean log Bayes factor
is not positive.

### Nowcasting from delayed reports (#33)

The delayed-reports numbers are from its defaults: seed 33, 10 runs of 180 days, with 500
particles. The delay has mean 3.9 days. Only 2.7% of cases are reported on the day of onset,
53% within 3 days and 89% within a week, so the last week's counts are mostly incomplete:

```text
reporting delay: mean 3.92 days, 2.7% reported on the day of onset, 53% within 3 days, 89% within 7; D = 14
24159 of 27000 report increments arrived after a report for a later onset day (89%)
```

Run 0 on day 60, in the growth phase. The grey dots are the counts reported by day 60, which
fall away over the last week. Rollback's nowcast follows the true onsets, scaled by $\rho$,
almost as closely as the oracle's:

![Run 0 on day 60: reported counts falling off over the last week, and each strategy's nowcast of the onsets against the truth](figures/epidemic_delayed_nowcast.svg)

```text
Nowcast of the onsets C_k over the last D = 14 days, by days before the present: mean log error (bias), RMS log error and 95% interval coverage
  days before present               as reported           complete days                rollback                  oracle
  0                      -0.576 0.633   2.2%  +0.066 0.266  92.0%  +0.004 0.112  94.0%  +0.007 0.086  91.3%
  1                      -0.498 0.540   4.2%  +0.061 0.252  92.3%  +0.002 0.105  93.8%  +0.007 0.088  91.3%
  3                      -0.331 0.360  12.8%  +0.049 0.225  92.7%  +0.003 0.103  92.7%  +0.007 0.093  91.4%
  7                      -0.072 0.136  39.6%  +0.031 0.191  93.1%  +0.007 0.112  92.1%  +0.008 0.111  91.5%
  13                     +0.010 0.157  91.8%  +0.015 0.189  92.7%  +0.011 0.157  91.5%  +0.011 0.157  91.6%
  all                    -0.178 0.305  45.0%  +0.036 0.207  93.0%  +0.007 0.121  92.4%  +0.008 0.115  91.4%
```

The example prints every lag; the figure shows them all:

![RMS log error of the onset nowcast by days before the present, for each strategy](figures/epidemic_delayed_lag.svg)

Read as complete, the latest day's count is about 44% low (log error −0.58), and the error only
fades once the reports are nearly in, after about ten days. Complete days is unbiased but
uncertain over the whole window, since it forecasts two weeks blind (RMS 0.21). Rollback is
within 0.03 of the oracle on the latest day and matches it from a week back. Over the window
it is 0.121 against the oracle's 0.115.

$\mathcal{R}_t$ at the present tells the same story:

![R_t in run 0: the truth, and each strategy's median, with rollback's 95% interval](figures/epidemic_delayed_rt.svg)

```text
R_t at the present by phase: mean log error (bias), RMS log error and 95% interval coverage
  phase                             as reported           complete days                rollback                  oracle
  early (days 1-30)      -0.138 0.209  88.7%  +0.027 0.071 100.0%  +0.029 0.078 100.0%  +0.030 0.082 100.0%
  growth (31-69)         -0.487 0.505   3.6%  +0.007 0.081 100.0%  -0.011 0.076 100.0%  -0.003 0.067 100.0%
  intervention (70-90)   -0.118 0.291  12.4%  +0.483 0.507  23.8%  +0.132 0.267  68.1%  +0.085 0.223  65.7%
  late (91+)             -0.522 0.540   0.0%  -0.012 0.052 100.0%  -0.010 0.051  99.9%  -0.005 0.046 100.0%
  all days               -0.403 0.467  17.0%  +0.056 0.183  91.1%  +0.013 0.109  96.2%  +0.012 0.095  96.0%
```

The two naive strategies fail in opposite ways. As reported sees a decline that isn't there: in
the growth phase it puts $\mathcal{R}_t$ 40% low (log error −0.49) and covers the truth on 4% of
days. Its cloud also collapses onto a single state on 647 of the 1800 days. Complete days is
right while $\mathcal{R}_t$ is steady, but two weeks late when it changes: through the three
weeks after the intervention it is 60% high and covers the truth on 24% of days. Rollback is as
good as the oracle everywhere except in those three weeks, where it lags a little, because the
reports that would show the drop are still coming in.

**Rollback ends on the oracle exactly.** Once the last reports are in, rollback holds every
increment at its onset day, in order of delay: the oracle's sequence of steps. It ends every run
on the oracle's particles to the last bit, and on every day it equals the re-filter of the last
$D$ days:

```text
rollback equals the re-filter of the last D days on every day: largest difference 0.0e0
rollback ends every run on the oracle's particles: largest difference 0.0e0
  for scale, an oracle with another random number generator ends 0.015 away in log R_t (RMS over runs)
```

The acceptance criterion was a match to Monte Carlo tolerance, and the reseeded oracle shows that
scale: 0.015 in log $\mathcal{R}_t$. The match is exact instead because the particle filter owns
its random number generator, so a snapshot carries the generator's state, and a replay draws the
same numbers for its predicts and resampling. `StdRng` is not `Clone`, so the filter uses
xoshiro256++. The example fails if either difference is not exactly zero.

**Why NEES isn't the check.** Here is the harness table, in log space as for #32:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
as reported      0.8484  70202518524395601920.000 [3.236, 7.142]  11.3% -                                  2229.10
complete days    0.4118  11.879 [3.236, 7.142]  11.1%       -                                  2291.61
rollback         0.1981  69.794 [3.236, 7.142]  12.8%       -                                  3477.16
oracle           0.1719  1642.137 [3.236, 7.142]  15.6%     -                                  357.84
  as reported: particles collapsed onto one state on 647 days, left out of the NEES and RMSE
```

No strategy is consistent. The cause is the Poisson likelihood, not the delay or rollback.
Without overdispersion each count is sharp, so the weights concentrate on a few particles, and
after resampling the cloud is too narrow in the compartments. The more complete and timely a
strategy's data, the sharper its cloud. So among the three whose cloud survives, the oracle scores
worst and complete days, which forecasts its last two weeks, scores best. Trial runs of the oracle
alone show the effect:

- With more particles the NEES falls, but slowly: about 40 at 1000 and 2000 particles, and 15 at
  4000, still well above 5.
- Fusing each day as one complete count, instead of as 15 increments, is no better (about 100 at
  1000 particles).
- The negative binomial of #32 at 1000 particles gives 4.5.
- At 1000 particles the transmission rate $\beta$ is calibrated: its normalized squared error is
  0.7, against about 1.5 to 5 for the compartments.

So the example checks what the particle filter does get right: rollback's $\mathcal{R}_t$ and
nowcast intervals must cover at least 80% of days (they cover 96% and 92%). Rollback's nowcast
error must also be below both naive strategies', and as reported must underestimate
$\mathcal{R}_t$ in the growth phase.

**What rollback costs.** Being exact is not free:

```text
rollback: history N = 119 steps (longest held: 119), D = 14 of them predicts with a snapshot; 15 particle sets of 500 × 56 B = 0.42 MB, and 11.7 kB of wrapper; a plain filter holds one set, 28.0 kB
rollback: 3477 µs a day against the oracle's 358 µs (10×), replaying 13.4 predicts a day on average
```

The history holds $N = D(D + 3)/2 = 119$ steps: the $D$ predicts since day $t - D$ and the
increments in since then. Only the predicts keep a snapshot of the particle set, because a late
report always restarts at a predict. So the memory is $D + 1 = 15$ copies of what a plain filter
holds, counting the filter itself. The time is the replay. A chain-binomial predict costs about
0.4 ms per 1000 particles, against 0.03 ms for an update, so the predicts are the cost. One batch
a day replays the predicts since the oldest onset day among the day's reports, 13 on average and
at most $D = 14$: 3.5 ms a day, ten times the oracle's one predict and 15 updates. Fused one at a
time with `update`, each report for day $k$ arriving on day $t$ replays the $t - k$ predicts since
on its own. That is about 99 predicts a day, 20 ms a day (60× the oracle) on the same machine, and
the same results to the last bit.

The memory is computed from the types:

```rust
--8<-- "estimate-examples/examples/epidemic_delayed.rs:memory"
```

CI runs 10 runs of 100 days in the dev profile, which takes about 13 seconds.

### Ensemble forecasting (#37)

The ensemble filters assimilate days 1 to 100 with 50 members each, the particle filter with 50
particles, from the same 50 prior draws:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EnKF             0.3168   5.693 [3.711, 6.478]  34.0%        1.004 [0.480, 1.708]  90.0%       7.42
EAKF             0.3171   4.851 [3.711, 6.478]  28.0%        1.001 [0.480, 1.708]  92.0%       8.86
PF               0.3626  647.487 [3.711, 6.478]  24.0%      -                                  18.11

Assimilation (days 1-100): R_t 95% interval coverage and RMS error of log R_t
  EnKF  coverage  91.5%   log error 0.164
  EAKF  coverage  92.5%   log error 0.162
  PF    coverage  87.6%   log error 0.184
```

Both ensemble filters are consistent: mean NEES inside the bounds, NIS at 1, and $\mathcal{R}_t$
coverage near 92%. The particle filter with 50 particles is not. Its NEES of 650 means the cloud
has collapsed to a few distinct states in five dimensions, though its median still tracks
$\mathcal{R}_t$. At equal ensemble size, the EnKF's Gaussian update beats importance sampling. The
particle filter needs its 2000 particles.

After day 100, a month after the intervention, each filter forecasts the remaining 80 days with no
updates. Run 0:

![Reported cases, true expected cases, and the EAKF's 90% forecast interval with each filter's forecast median](figures/epidemic_forecast.svg)

```text
Forecast (days 101-180, no updates): reported cases, 90% intervals with negative-binomial noise
  filter  coverage  log error   runs with peak in window   peak day error   peak height log error   peak intervals cover (day, height)
  EnKF      95.1%      0.400                         20        -7.2 ± 7.9          -0.070 ± 0.213       85%, 100%
  EAKF      95.7%      0.380                         20        -5.4 ± 6.2          -0.048 ± 0.190       90%, 100%
  PF        86.5%      0.515                         20       -12.9 ± 13.0         -0.100 ± 0.271       45%,  90%
  (peak errors: mean signed error ± mean absolute error, over runs whose true peak is inside the window)
```

The ensemble filters' 90% forecast intervals cover 95–96% of the future daily counts, slightly
conservative. Their median forecast of the peak is within a week of the truth on average, though
mostly early, and the peak-day interval covers the true peak in 85–90% of runs. The deterministic
EAKF is a little better than the stochastic EnKF on every forecast measure. That fits why it is
the variant used in influenza forecasting: with only 50 members, the perturbed observations add
sampling noise. The 50-particle filter's forecast is overconfident: its peak-day interval covers
the truth in only 45% of runs.

The forecast peaks are early for all three filters, the particle filter on the exact model
included. So the bias is in the information, not in the ensemble approximation. A month after the
intervention, $\mathcal{R}_t$ is known to only about 16% (log error 0.16), because the
overdispersed counts ($\phi = 10$) carry little information each. Small errors in $\mathcal{R}_t$
near 1 move a flat peak by days.

The example fails if either ensemble filter's mean NEES leaves its bounds, or its $\mathcal{R}_t$
intervals cover fewer than 80% of assimilated days, or its forecast intervals cover fewer than 70%
of forecast days. CI runs 100 days, so it moves the forecast origin to day 86 to keep a 14-day
forecast.

## References

- W. O. Kermack, A. G. McKendrick. "A contribution to the mathematical theory of epidemics."
  *Proc. R. Soc. Lond. A* 115, 1927.
- J. Shaman, A. Karspeck. "Forecasting seasonal outbreaks of influenza." *PNAS* 109(50), 2012.
- J. L. Anderson. "An ensemble adjustment Kalman filter for data assimilation." *Monthly Weather
  Review* 129(12), 2001.
- A. A. King, D. Nguyen, E. L. Ionides. "Statistical inference for partially observed Markov
  processes via the R package pomp." *Journal of Statistical Software* 69(12), 2016.
- C. Lanczos. "A precision approximation of the gamma function." *SIAM Journal on Numerical
  Analysis* B1, 1964.
