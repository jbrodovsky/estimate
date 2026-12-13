# Epidemic (SEIR) with an unknown transmission rate

Track an outbreak in a closed population from noisy daily case counts, while learning the
transmission rate. Nothing here is navigation, and the measurement model is not Gaussian. The
same filters still apply, which is the point of the example.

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

The delay variant uses a Poisson observation, because Poisson thinning makes the report
increments independent:

$$
\Delta z_{k,d} \sim \operatorname{Poisson}\!\left(\rho\, \pi_d\, C_k\right), \qquad d = 0, \dots, D,
$$

with all increments mutually independent given $C_k$. Each increment is a separate measurement of
the state on day $k$ that arrives on day $k + d$. The rollback wrapper restores the belief at day
$k$, applies $\Delta z_{k,d}$ and re-predicts to the present, which is exact. Negative-binomial
increments are not independent, which is why this variant switches to Poisson.

Baselines: ignoring the incomplete recent days (no nowcast), and a filter fed the complete data in
order (the unattainable best case).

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
| Reporting delay (#33) | $\pi_d$ | discretized gamma, mean 4 days, $D = 14$ |
| Particles / ensemble | | 2000 particles; 50 members (and 50 particles to compare) |
| Runs, days | | 20 runs of 180 days |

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
- Nowcast error over the last $D$ days in the delay variant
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

The examples are `estimate-examples/examples/epidemic.rs` (#32) and
`estimate-examples/examples/epidemic_enkf.rs` (#37). The models are in the
`estimate_examples::epidemic` module, so the delayed-reports variant
([#33](https://github.com/jbrodovsky/estimate/issues/33)) can import them unchanged.

```sh
cargo run -p estimate-examples --example epidemic -- --figure
cargo run -p estimate-examples --example epidemic_enkf -- --figure
```

### The positive reals

The manifold is a few lines. The tangent space is in log-ratios, and the covariance-reset Jacobian
is exactly $I$:

```rust
--8<-- "estimate-examples/src/epidemic.rs:positive"
```

It passes the library's axiom harness in a property test, for values from $10^{-2}$ to past $10^6$:

```rust
--8<-- "estimate-examples/src/epidemic.rs:axioms"
```

### Two models of one system

The chain binomial implements `SampleProcess` directly, and the exact count likelihood implements
`Likelihood`. These two are all the particle filter needs:

```rust
--8<-- "estimate-examples/src/epidemic.rs:chain"
```

```rust
--8<-- "estimate-examples/src/epidemic.rs:counts"
```

The positive-reals model implements `GaussianProcess` and `GaussianMeasurement`, for the UKF and
the ensemble filters:

```rust
--8<-- "estimate-examples/src/epidemic.rs:flow"
```

```rust
--8<-- "estimate-examples/src/epidemic.rs:expected"
```

### Particle filter, UKF and model comparison (#32)

Every model is a small struct over the shared parameters:

```rust
--8<-- "estimate-examples/examples/epidemic.rs:models"
```

Each day, the particle filter predicts and then weighs by the count; the UKF, whose measurement is
of the start-of-day state, updates and then predicts (its predict comes at the end of the loop):

```rust
--8<-- "estimate-examples/examples/epidemic.rs:filters"
```

The model comparison is a sum over the reports every update returns:

```rust
--8<-- "estimate-examples/examples/epidemic.rs:evidence"
```

### Ensemble forecasting (#37)

The ensemble filters take the same models, and start from the same 50 prior draws as the particle
filter they are compared with. They differ only in the analysis:

```rust
--8<-- "estimate-examples/examples/epidemic_enkf.rs:ensembles"
```

The predict goes through `SampleProcess`'s blanket impl for `GaussianProcess`: each member moves to
$\Phi(x^i) \boxplus L\xi$ with $L L^\top = Q(x^i)$, and its anomaly about the mean,
$x^i \boxminus \bar x$, is a vector of log-ratios. Assimilation is the UKF's loop with the filter
swapped:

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

All numbers are from the defaults (seed 42, 20 runs of 180 days) and reproduce exactly. Timings
are from a `--release` build.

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
