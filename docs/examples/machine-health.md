# Machine health monitoring

Infer the hidden condition of a machine from vibration readings, and decide when to call for
maintenance. The first version has a purely discrete state, filtered exactly. The second adds a
continuous trend whose dynamics switch with the hidden condition, the setting the RBPF is built for.

The page assumes you know Bayes' rule and the Kalman filter. It does not assume hidden Markov
models, the histogram filter or the Rao-Blackwellized particle filter (RBPF); each is recapped
where it is first used. The sections below give the two models as equations, and [Code](#code)
then shows how each equation is written as a model. This is the example to read for a model that
has no Gaussian description at all.

Issues: [#36](https://github.com/jbrodovsky/estimate/issues/36) (histogram),
[#40](https://github.com/jbrodovsky/estimate/issues/40) (RBPF)

## Discrete state (histogram filter)

### State

$$
m_k \in \{\mathrm{H}, \mathrm{W}, \mathrm{F}\} \quad \text{(healthy, worn, faulty)}.
$$

### Process model

One step is one inspection interval. Without intervention a machine only degrades; a repair
(input $u_k$) returns it to healthy. With $\Pi_{ij}(u) = p(m_{k+1} = j \mid m_k = i, u_k = u)$:

$$
\Pi(\text{run}) = \begin{bmatrix}
1 - p_{\mathrm{HW}} - p_{\mathrm{HF}} & p_{\mathrm{HW}} & p_{\mathrm{HF}} \\
0 & 1 - p_{\mathrm{WF}} & p_{\mathrm{WF}} \\
0 & 0 & 1
\end{bmatrix},
\qquad
\Pi(\text{repair}) = \begin{bmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 0 & 0 \end{bmatrix}.
$$

$p_{\mathrm{HF}}$ allows sudden failures that skip the worn state. The model provides
`TransitionDensity`, $\log \Pi_{ij}(u)$.

### What is observed

The RMS vibration amplitude $z_k > 0$, log-normal with a condition-dependent level:

$$
\log z_k \mid m_k \sim \mathcal{N}\!\left(\mu_{m_k}, s_{m_k}^2\right), \qquad \mu_{\mathrm{H}} < \mu_{\mathrm{W}} < \mu_{\mathrm{F}}.
$$

The levels overlap, so a single reading is ambiguous and evidence has to accumulate over time.

### Filter

A state that takes one of finitely many values, moves by a transition matrix, and is seen only
through noisy readings is a hidden Markov model (HMM). This model is one. For an HMM the Bayes
recursion needs no approximation. The belief is one probability per value. The predict step's
integral over the previous state becomes a sum, and the update multiplies each probability by the
likelihood of the reading and normalizes. The histogram filter is that recursion for a finite set
of cells, here the three modes. (The HMM literature calls it the forward algorithm.)

The histogram filter is exact here: the belief is a vector of three probabilities $\alpha_k$:

$$
\alpha_k(j) \propto p(z_k \mid m_k = j) \sum_i \Pi_{ij}(u_k)\, \alpha_{k-1}(i).
$$

It is the same filter as [grid localization](navigation.md#variant-grid-localization-histogram-filter)
with a different `TransitionDensity` and `Likelihood`.

### Decision

Raise an alarm when $\alpha_k(\mathrm{F}) > \tau$. Sweeping $\tau$ traces the trade-off between
detection delay and false-alarm rate. Optionally, a cost-based rule repairs when the expected cost
of running exceeds the cost of repair, $c_{\mathrm{F}}\, \alpha_k(\mathrm{F}) > c_{\mathrm{repair}}$.

## Hybrid state (RBPF, v0.3)

Real degradation is gradual: a worn bearing's vibration level drifts upward before failure. Add a
continuous trend whose dynamics depend on the hidden condition.

### State

$$
m_k \in \{\mathrm{H}, \mathrm{W}, \mathrm{F}\}, \qquad
\xi_k = (\ell_k, d_k) \in \mathbb{R}^2,
$$

where $\ell_k$ is the log vibration level and $d_k$ its drift rate.

### Process model

The mode follows $\Pi$ as above. Given the mode, the trend is linear and Gaussian:

$$
\ell_{k+1} = \ell_k + d_k\, \Delta t + w^{\ell}_k, \qquad
d_{k+1} = a\, d_k + (1 - a)\, \bar d_{m_{k+1}} + w^{d}_k,
$$

that is,

$$
\xi_{k+1} = A\, \xi_k + b(m_{k+1}) + w_k, \qquad
w_k \sim \mathcal{N}\!\left(0, Q(m_{k+1})\right),
$$

$$
A = \begin{bmatrix} 1 & \Delta t \\ 0 & a \end{bmatrix}, \qquad
b(m) = \begin{bmatrix} 0 \\ (1 - a)\, \bar d_m \end{bmatrix},
$$

with mean drift $\bar d_{\mathrm{H}} = 0 < \bar d_{\mathrm{W}} < \bar d_{\mathrm{F}}$. The drift
relaxes toward the current mode's mean at rate $1 - a$.

### What is observed

$$
z_k = \log(\text{RMS vibration}_k) = C \xi_k + v_k, \qquad C = \begin{bmatrix} 1 & 0 \end{bmatrix}, \qquad v_k \sim \mathcal{N}(0, r).
$$

### Filter

This is a jump Markov linear system. The exact posterior is a mixture of $3^k$ Gaussians, one per
mode history, so it has to be approximated.

A particle filter approximates a belief by $N$ weighted samples of the state, the particles. Each
step it moves every particle by a random draw from the process model, multiplies its weight by
the likelihood of the reading, and resamples when a few particles hold most of the weight. It
handles any model, but it needs many particles for every dimension it samples.
Rao-Blackwellization samples only the part of the state that has to be sampled. Here that is the
mode. Given a whole mode history, the trend is an ordinary linear-Gaussian system, and a Kalman
filter gives its distribution exactly. So each particle carries a mode and a Kalman filter on the
trend, in place of a sampled trend, and its weight is updated by how well its Kalman filter
predicted the reading.

The RBPF samples mode histories and runs one KF per particle on $\xi$:

$$
\begin{aligned}
m^{(i)}_k &\sim q(\cdot \mid m^{(i)}_{k-1}, z_k), \\
\log w^{(i)}_k &\mathrel{+}= \log \mathcal{N}\!\left(z_k;\ C \hat\xi^{(i)-}_k,\ C P^{(i)-}_k C^\top + r\right) + \log \frac{\Pi_{m_{k-1} m_k}}{q(m_k \mid m_{k-1}, z_k)}.
\end{aligned}
$$

With only three modes, the optimal proposal $q(m_k \mid m_{k-1}, z_k) \propto \Pi_{m_{k-1} m_k}\, p(z_k \mid m_k, \cdot)$
can be computed exactly, by running each particle's KF prediction for all three modes. That is a
cheap variance reduction over the prior proposal $q = \Pi$, for which the weight correction
$\Pi / q$ is one. The library's RBPF draws the mode in its predict step, before the measurement is
known, so for now it supports only the prior proposal; the example uses that and reports its
variance. [Proposals](#proposals) below says what the optimal one would need.

The interacting multiple model (IMM) filter is the classic deterministic alternative. It is not in
the library, but it is mentioned for comparison.

## Scenario

| Quantity | Symbol | Value |
|---|---|---|
| Inspection interval | $\Delta t$ | 1 hour |
| Degradation probabilities per hour | $p_{\mathrm{HW}}, p_{\mathrm{WF}}, p_{\mathrm{HF}}$ | $10^{-3}$, $5 \times 10^{-3}$, $10^{-5}$ |
| Log-RMS levels (discrete model) | $\mu_{\mathrm{H}}, \mu_{\mathrm{W}}, \mu_{\mathrm{F}}$ | 0.0, 0.4, 1.0, with $s_m = 0.25$ |
| Drift means (hybrid model) | $\bar d_{\mathrm{H}}, \bar d_{\mathrm{W}}, \bar d_{\mathrm{F}}$ | 0, 0.005, 0.05 per hour |
| Drift relaxation | $a$ | 0.95 |
| Process noise (hybrid model) | $Q(m) = \operatorname{diag}(q_\ell, q_{d,m})$ | $q_\ell = 0.002^2$; $q_{d,m} = (10^{-4})^2, (2 \times 10^{-4})^2, (10^{-3})^2$ |
| Measurement noise | $r$ | 0.05² |
| New or repaired machine (hybrid model) | $\xi_0$ | $\mathcal{N}\!\left(0, \operatorname{diag}(0.05^2, (10^{-4})^2)\right)$ |
| Run | | run-to-failure histories of 5000 hours each; a faulty machine breaks down after 48 hours and is repaired |
| Particles | | 200 |

A machine spends about 1000 hours healthy, 200 worn and 48 faulty, so a 5000-hour run sees about
four faults. Every machine starts new and certainly healthy. The repair is a known input to the
filters, and the alarm never triggers it, so one simulated history serves every threshold $\tau$.

## Metrics

- Detection delay (true onset of F to alarm) against false alarms per 1000 hours, as $\tau$ varies
- Mode classification accuracy and the calibration of $\alpha_k$
- RBPF: detection delay against the discrete-only model, and estimator variance with the prior
  proposal

The mode is discrete, so the harness's NEES and NIS do not apply to it. Two checks that do apply
take their place. **Calibration:** pooled over modes and steps, the events a filter gives
probability $p$ should happen a fraction $p$ of the time. The example bins the probabilities in
tenths and reports the expected calibration error,
$\text{ECE} = \sum_b \frac{n_b}{n} \lvert \bar o_b - \bar p_b \rvert$, the Brier score and the
reliability table. **Detection:** a false alarm is the alarm switching on while the machine is not
faulty, counted per 1000 hours of not being faulty. The delay of a fault is the time from its
first faulty hour to the first alarm; a fault never detected before the breakdown counts with its
full 48 hours. The RBPF's trend $\xi = (\ell, d)$ is continuous, so it gets the harness's RMSE
and NEES, from the mixture mean and covariance over particles. Each example fails if its
calibration error or accuracy is out of bounds, and the RBPF example also if its trend NEES is.

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| Discrete condition | Histogram (exact) | `TransitionDensity`, `Likelihood` (`machine_health`) | v0.2 |
| Condition plus trend | RBPF | `ConditionallyLinearProcess`, `ConditionallyLinearMeasurement` (`machine_health_rbpf`) | v0.3 |

## Code

!!! note "Fixed size only"
    The hidden state is one of three conditions, held in a fixed-size array of three
    probabilities, and the trend in the hybrid variant is a `Vector2`. Nothing here has a size
    chosen at run time, and both filters run without an allocator. See [Fixed and dynamic
    dimensions](../concepts/models.md#fixed-and-dynamic-dimensions) for when a dynamic state is
    the right choice.

The models live in `estimate_examples::machine_health`, shared by both examples:
`estimate-examples/src/machine_health.rs`. Each model is a struct holding its parameters, a base
trait that names its types, and one capability trait per thing a filter may ask of it.
[Models](../concepts/models.md) explains why they are layered that way; this section is the code
for each.

### Discrete state (histogram filter)

The example is `estimate-examples/examples/machine_health.rs`.

```sh
cargo run --release -p estimate-examples --example machine_health -- --figure
```

#### A model with no Gaussian description

Most examples in this guide describe a model by a mean and a covariance: $f$ and $Q$ for the
process, $h$ and $R$ for the sensor. This one cannot. The state is one of three modes. Modes have
no mean, the difference of two modes is not a vector, and a function of a mode has no derivative.
So there is nothing correct to return from `transition`, `process_noise` or a Jacobian, and the
models implement none of `GaussianProcess`, `GaussianMeasurement` or the linearization traits.

What the models do have is their densities, the two terms of the Bayes recursion themselves. The
transition density $p(m_{k+1} \mid m_k, u_k)$ is an entry of $\Pi$, and the likelihood
$p(y_k \mid m_k)$ is a Gaussian density in $y$. Those are the capabilities `TransitionDensity`
and `Likelihood`, and they are all the histogram filter asks for.

This is the case the two layers exist for (see
[why split it this way](../concepts/models.md#why-split-it-this-way)). The base traits say what
the model is and put no demands on the state, so a mode index is as good a state as a vector. The
capability traits say what the model can compute, and a model implements only the ones that are
true of it. A Gaussian capability does require the state to be a manifold, which `usize` is not.
Handing these models to a Kalman filter is therefore a compile error, not a wrong answer at run
time.

| Math | In the code | Called by |
|---|---|---|
| The state $m_k$ | `usize`, a cell index: `HEALTHY`, `WORN` or `FAULTY` | |
| The input $u_k$ | `ProcessModel<usize>`, `type Input = Maintenance` | |
| $\log \Pi_{ij}(u)$ | `TransitionDensity<usize>`, `log_transition(next, mode, input)` | `HistogramFilter::predict`, once for every pair of cells |
| The reading $y_k = \log z_k$ | `MeasurementModel<usize>`, `type Z = f64` | |
| $\log p(y_k \mid m_k)$ | `Likelihood<usize>`, `log_likelihood(mode, reading)` | `HistogramFilter::update`, once for every cell |

Both densities are returned as logarithms, because a product of many small probabilities
underflows. An impossible transition is $\log 0 = -\infty$.

#### The process model

The input is whether the machine is repaired this hour. An input can be any type; here it is an
enum:

```rust
--8<-- "estimate-examples/src/machine_health.rs:maintenance"
```

The struct holds the three degradation probabilities of
[the process model above](#process-model):

```rust
--8<-- "estimate-examples/src/machine_health.rs:degradation"
```

The transition matrix $\Pi(u)$ is written one row per current mode, as a `match` on the input and
the mode:

```rust
--8<-- "estimate-examples/src/machine_health.rs:row"
```

The trait impls are short. `ProcessModel<usize>` says the state is a cell index and names the
input type. `TransitionDensity<usize>` has one method, `log_transition`, which returns
$\log \Pi_{ij}(u)$ from that matrix. `Neighbourhood` belongs to the histogram filter: it tells
`predict` which cells to sum over for each destination. The empty impl keeps the default, every
cell, since three cells need no stencil:

```rust
--8<-- "estimate-examples/src/machine_health.rs:transition"
```

There is no `sample` method among the traits. The histogram filter never draws a random number,
so the model does not need `SampleProcess`. `Degradation` does have an inherent `sample` function,
which the example's simulator uses to draw the true mode.

#### The measurement model

The sensor holds a mean and a standard deviation of the log reading for each mode.
`MeasurementModel<usize>` names the measurement type, a plain `f64`: without the Gaussian
capability the measurement need not be a manifold either. `Likelihood<usize>` has one method,
`log_likelihood`, which returns $\log \mathcal{N}(y; \mu_m, s_m^2)$ for the given mode:

```rust
--8<-- "estimate-examples/src/machine_health.rs:likelihood"
```

The reading's noise is Gaussian, but that does not make this a `GaussianMeasurement`. That
capability is for filters that keep a mean state and a covariance, and it requires the state to be
a manifold so that both exist. A mode index is not one. `Likelihood` asks for less: one number
for each mode, which is what the histogram filter multiplies its cells by.

#### Building the models

The example builds the two models from the [scenario](#scenario)'s values:

```rust
--8<-- "estimate-examples/examples/machine_health.rs:models"
```

#### The filter

The filter is `HistogramFilter<f64, HistogramArray<f64, 3>>`: three cells of $\log \alpha_k(j)$ in
a fixed-size array, so it runs without an allocator. It is the same type as
[grid localization](navigation.md#variant-grid-localization-histogram-filter) uses, with a
different `TransitionDensity` and `Likelihood` and, there, a `Vec` of grid cells. Its two steps
are the two halves of the recursion in [Filter](#filter):

$$
\begin{aligned}
\text{predict:}\quad & \alpha_k^-(j) = \sum_i \Pi_{ij}(u_k)\, \alpha_{k-1}(i) \\
\text{update:}\quad & \alpha_k(j) \propto p(y_k \mid m_k = j)\, \alpha_k^-(j)
\end{aligned}
$$

`predict` takes the process model and the maintenance input, and calls `log_transition` for each
pair $(i, j)$. `update` takes the measurement model and the reading, calls `log_likelihood` for
each $j$, and normalizes. Each hour the example makes the two calls and reads the three
probabilities and the most probable mode back out:

```rust
--8<-- "estimate-examples/examples/machine_health.rs:filter"
```

### Hybrid state (RBPF)

The example is `estimate-examples/examples/machine_health_rbpf.rs`.

```sh
cargo run --release -p estimate-examples --example machine_health_rbpf -- --figure
```

The hybrid state has two parts, and neither the Gaussian nor the density capabilities describe
the pair. The mode still has no mean or covariance. The trend has both, but only once the mode
is known. The RBPF's own capability traits, `ConditionallyLinearProcess` and
`ConditionallyLinearMeasurement`, say exactly that: how to draw the sampled part, and what the
linear-Gaussian model of the other part is given that draw. The base traits are the same two as
always, now on the pair `(usize, Vector2<f64>)`.

| Math | In the code | Called by |
|---|---|---|
| The state $(m_k, \xi_k)$ | `(usize, Vector2<f64>)`: the sampled part $x^n$ and the linear part $x^l$ | |
| $m_{k+1} \sim \Pi_{m_k \cdot}(u)$ | `ConditionallyLinearProcess`, `nonlinear_step(mode, input, rng)` | `RaoBlackwellizedParticleFilter::predict`, once per particle |
| $A$, $b(m_{k+1})$, $Q(m_{k+1})$ | `ConditionallyLinearProcess`, `linear_step(previous, next, input)`, returning a `LinearStep` | `predict`, for each particle's Kalman filter |
| $C$, $r$ | `ConditionallyLinearMeasurement`, `linear_observation(mode)`, returning a `LinearObservation` | `RaoBlackwellizedParticleFilter::update`, for each particle's Kalman filter |

#### The process model

The struct holds the mode dynamics, which is the `Degradation` above, and the trend's parameters
from [the hybrid process model](#process-model_1):

```rust
--8<-- "estimate-examples/src/machine_health.rs:switching_trend"
```

Given the new mode, the trend's step is linear and Gaussian. `LinearStep` holds its three parts:
`transition` is $A$, `offset` is $b(m)$ and `noise` is $Q(m)$. A repair resets the trend to a new
machine's prior, which is the same form with $A = 0$:

```rust
--8<-- "estimate-examples/src/machine_health.rs:dynamics"
```

`ProcessModel` names the pair as the state. `ConditionallyLinearProcess<usize, f64, U2>` names
the sampled part, the scalar and the dimension of the linear part, and has three methods.
`nonlinear_step` draws the next mode from $\Pi$, the prior proposal, with the random number
generator the filter hands it. `linear_step` returns the trend's dynamics into that mode. `couple`
and the `Coupling` dimension are for models whose sampled part is driven by the linear part; the
mode is not, so the coupling has dimension zero (`U0`) and `couple` returns the mode unchanged:

```rust
--8<-- "estimate-examples/src/machine_health.rs:trend"
```

#### The measurement model

The sensor is the same for every mode, $y_k = C \xi_k + v_k$. `LinearObservation` holds `offset`,
the reading when $\xi = 0$, `matrix`, which is $C$, and `noise`, which is $r$:

```rust
--8<-- "estimate-examples/src/machine_health.rs:sensor"
```

#### Building the models

The example builds both filters' models; the histogram's are the discrete example's, unchanged:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:models"
```

#### The filters

Each particle carries a mode and a `Kf<Vector2<f64>>` over the trend, 200 of them in a fixed-size
array. A new machine is healthy with the reset prior on its trend:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:filter"
```

Both filters see the same readings and the same maintenance inputs. The calls are the same
`predict` and `update` as for every other filter; only the models handed to them differ:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:step"
```

`hybrid_estimate` reads $p(m_k = j)$ as `probability(|mode| *mode == j)`, the summed weight of
the particles in mode $j$, and the trend's mean and covariance from `linear_mixture`:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:estimate"
```

## Results

### Discrete state (histogram filter)

With the defaults (seed 36, 50 runs of 5000 hours) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
histogram             -  -                                  -                                  0.32
(RMSE, NEES and NIS do not apply to a discrete mode; calibration and detection below)

mode probabilities over 50 runs of 5000 hours:
  accuracy 99.48%, expected calibration error 0.0003, Brier score 0.0089
  confusion (rows: true mode, columns: MAP mode, % of the row)
    H    201670 steps   99.93%    0.07%    0.00%
    W     39189 steps    2.07%   97.73%    0.20%
    F      9141 steps    0.03%    2.98%   96.99%

detection of F: 192 fault episodes, alarm when p(F) > threshold
  threshold   false alarms / 1000 h   mean delay (h)   missed
       0.05                    3.40              0.6     0.0%
        0.1                    1.82              0.8     0.0%
        0.2                    0.80              1.0     0.0%
        0.5                    0.23              1.4     0.0%
        0.9                    0.03              2.1     0.0%
       0.99                    0.01              3.0     0.0%
      0.999                    0.00              3.8     0.0%
     0.9999                    0.00              4.6     0.0%
    0.99999                    0.00              5.4     0.0%
fastest detection at <= 1 false alarm per 1000 h: threshold 0.2, mean delay 1.0 h, 0.80 false alarms per 1000 h
```

The run also prints the reliability table and run 0's belief every two hours around its first
fault, with the MAP mode and the alarm at $\tau = 0.9$:

```text
run 0 around its first fault (onset at 1883 h), alarm when p(F) > 0.9:
  time (h)  log RMS   p(H)    p(W)    p(F)   MAP  true  alarm
      1881    0.193  0.000  1.000  0.000    W     W
      1883    1.258  0.000  0.483  0.517    F     F
      1885    1.014  0.000  0.003  0.997    F     F  ALARM
      ...
      1930    1.237  0.000  0.000  1.000    F     F  ALARM
      1931   -0.537  1.000  0.000  0.000    H     H
```

#### Readings and belief

![Run 0 around its first fault: log RMS readings, the true mode's level and the MAP mode's level](figures/machine_health_readings.svg)

![Run 0 around its first fault: the posterior probability of each mode, with the faulty period shaded](figures/machine_health_belief.svg)

A single reading cannot tell the modes apart: the healthy and worn levels are 1.6 standard
deviations apart, and many healthy readings sit at the worn level. The filter waits for evidence
to pile up. It switches to worn a few hours after the true change, once several readings in a
row agree, and the brief blips of $p(\mathrm{W})$ before that never reach one half. The faulty
level is 2.4 standard deviations above worn, so the switch to faulty is fast: one reading takes
$p(\mathrm{F})$ to one half, the next to 0.997. After the repair, a known input, the belief is
certainly healthy at once.

#### Detection delay against false alarms

![Mean detection delay against false alarms per 1000 hours as the threshold varies](figures/machine_health_tradeoff.svg)

Lowering $\tau$ buys speed with false alarms. At $\tau = 0.5$ the filter raises 0.23 false alarms
per 1000 hours and detects faults 1.4 hours after onset on average; at $\tau = 0.99$, 0.01 false
alarms and 3 hours. No fault goes undetected at any threshold. The cost-based rule
$c_{\mathrm{F}}\, \alpha_k(\mathrm{F}) > c_{\mathrm{repair}}$ is the same alarm with
$\tau = c_{\mathrm{repair}} / c_{\mathrm{F}}$, so this curve is also the menu of cost ratios: if
a fault left running costs twenty repairs, $\tau = 0.05$, and the operator accepts 3.4 false
alarms per 1000 hours for a mean delay of 0.6 hours.

#### Calibration

![Reliability diagram: observed frequency against predicted probability](figures/machine_health_calibration.svg)

The filter is exact for this model, so its probabilities mean what they say: the expected
calibration error is 0.0003, and every bin of the reliability diagram sits on the diagonal
within its sampling noise. Most predictions are near 0 or 1, and the 99.5% accuracy is the MAP
mode lagging each true change by an hour or a few. That lag is not an error the filter could
avoid: right after a change, the evidence still favours the old mode.

### Hybrid state (RBPF)

With the defaults (seed 40, 20 runs of 5000 hours) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
RBPF trend       0.0136   2.585 [1.222, 2.967]  62.2%       -                                  29.37
histogram             -  -                                  -                                  0.25
(the RBPF's NEES is for the trend (level, drift) from its mixture moments; the histogram has no continuous state; mean effective sample size 150.2 of 200)

RBPF mode probabilities over 20 runs of 5000 hours:
  accuracy 96.11%, expected calibration error 0.0030, Brier score 0.0703
  confusion (rows: true mode, columns: MAP mode, % of the row)
    H     78208 steps   99.78%    0.22%    0.00%
    W     17424 steps   15.63%   83.98%    0.39%
    F      4368 steps    1.95%   19.37%   78.69%

histogram mode probabilities over 20 runs of 5000 hours:
  accuracy 81.06%, expected calibration error 0.1222, Brier score 0.3706
  confusion (rows: true mode, columns: MAP mode, % of the row)
    H     78208 steps   93.80%    6.20%    0.00%
    W     17424 steps   31.02%   26.41%   42.57%
    F      4368 steps    8.33%   20.83%   70.83%

RBPF detection of F: 91 fault episodes, alarm when p(F) > threshold
  threshold   false alarms / 1000 h   mean delay (h)   missed
       0.05                   15.42              3.6     0.0%
        0.1                    6.17              6.2     0.0%
        0.2                    2.18              8.5     0.0%
        0.5                    0.53             10.0     0.0%
        0.9                    0.06             11.5     0.0%
       0.99                    0.00             13.0     0.0%
      0.999                    0.00             13.8     0.0%
     0.9999                    0.00             14.3     0.0%
    0.99999                    0.00             15.0     0.0%

histogram detection of F: 91 fault episodes, alarm when p(F) > threshold
  threshold   false alarms / 1000 h   mean delay (h)   missed
       0.05                    0.56             12.5     0.0%
        0.1                    0.48             13.0     0.0%
        0.2                    0.45             13.3     0.0%
        0.5                    0.42             14.0     0.0%
        0.9                    0.39             14.8     0.0%
       0.99                    0.37             15.6     0.0%
      0.999                    0.36             16.2     0.0%
     0.9999                    0.35             16.7     0.0%
    0.99999                    0.33             17.3     0.0%

fastest detection at <= 1 false alarm per 1000 h, same data:
  RBPF       threshold 0.5      mean delay  10.0 h, 0.53 false alarms per 1000 h, 0.0% missed
  histogram  threshold 0.05     mean delay  12.5 h, 0.56 false alarms per 1000 h, 0.0% missed

spread of the RBPF (prior proposal) over 9 filter seeds on run 0: standard deviation of p(F) 0.0070 on average, 0.2585 at most; of the level 0.00072 on average
```

The histogram filter here is the discrete example's model, unchanged, running on data from the
hybrid model, which it does not describe.

#### The trend

![Run 0 around its first fault: readings, the true level and the RBPF's level with its 2-sigma band](figures/machine_health_rbpf_trend.svg)

The RBPF tracks the level to within the reading noise and its band covers the truth, through the
slow climb while worn, the sharp one once faulty, and the reset at the repair. Its trend RMSE is
0.014 in log level, against readings with noise 0.05.

#### Detecting the fault

![Run 0 around its first fault: the RBPF's p(W) and p(F), and the histogram's p(F), with the faulty period shaded](figures/machine_health_rbpf_belief.svg)

This run shows the two filters' failure and success in one fault. While the machine is worn its
level climbs past the discrete model's faulty level of 1.0, and the histogram filter, which sees
only level, calls a fault some 60 hours early and stays there. That alarm is false: the machine
is only worn, and it runs for another two days before the fault starts. The RBPF sees the
level climbing at the worn rate and holds $p(\mathrm{W})$ near one. When the drift picks up, it
moves to faulty, about 14 hours after onset in this run.

![Mean detection delay against false alarms per 1000 hours, for the RBPF and the histogram filter on the same data](figures/machine_health_rbpf_tradeoff.svg)

On all 91 faults, at about 0.5 false alarms per 1000 hours, the RBPF detects a fault 10.0 hours
after onset on average, and the histogram filter 12.5 hours after. The RBPF's curve also reaches
where the histogram's cannot: at $\tau = 0.9$ it raises 0.06 false alarms per 1000 hours and
detects in 11.5 hours, and from $\tau = 0.99$ fewer than 0.005. The histogram's false alarms never
drop below 0.33 per 1000 hours, whatever $\tau$, because they are not marginal calls: a worn
machine whose level has drifted past 1.0 is faulty beyond doubt under the discrete model. Its
mean delay of 12.5 hours also flatters it, since a fault that follows such a false alarm counts
as detected at onset, with no delay.

The RBPF's delay has a floor too. The drift relaxes toward the faulty rate with a time constant
of $1 / (1 - a) = 20$ hours, so for the first few hours of a fault the level climbs barely faster
than while worn, and the readings cannot tell the two apart. That part of the delay is in the data, not
in the filter.

#### Calibration and the trend NEES

The RBPF's mode probabilities are calibrated (expected calibration error 0.003), and the
histogram's are not (0.12): on these data, when it is certain of a mode, it is right only 82% of
the time. The RBPF's accuracy is lower than the discrete example's for a good
reason: a newly worn machine drifts so slowly that, for a day or so, it looks healthy, and the
RBPF correctly says so.

![Run-averaged trend NEES on a log scale, against its 95% bounds](figures/machine_health_rbpf_nees.svg)

The trend's mean NEES is 2.59, close to $n = 2$, but only 62% of steps have their run average
inside the bounds, against about 95% for a consistent Kalman filter. The posterior over the trend
is a Gaussian mixture, one component per particle, so its NEES is not $\chi^2$-distributed and
the bounds do not strictly apply. The spikes above 30 sit at fault onsets, where the prior
proposal is at its weakest: particles move to faulty only at the rate $\Pi$ allows, so after a
short worn period the faulty particles start hours late, their drift lags, and the level estimate
falls several standard deviations behind a fast climb for a few hours. The example checks that
the mean NEES lies between 0.5 and 10 and that half the steps lie inside the bounds, which catches
a broken model without failing on these spikes.

#### Proposals

With the prior proposal, the RBPF's estimates vary with its own random draws. Over 9 filter seeds
on run 0's readings, the standard deviation of $p(\mathrm{F})$ is 0.007 on average but 0.26 at
its worst, at a fault onset; the level's is $7 \times 10^{-4}$, small next to its 0.014 RMSE. The
mean effective sample size is 150 of 200.

The optimal proposal would put faulty particles where the reading says they belong, and shrink
both the onset spikes and that spread. With three modes it is cheap to compute exactly, but the
library's RBPF cannot express it yet: `ConditionallyLinearProcess::nonlinear_step` draws the mode
in the predict step, without the measurement or the particle's trend belief, and the RBPF has no
way to add the weight correction $\log \Pi / q$. It is left as a follow-up. The interacting
multiple model (IMM) filter, which merges the per-mode Kalman filters deterministically instead
of sampling mode histories, is the classic alternative; it is not in the library.

## References

- L. R. Rabiner. "A tutorial on hidden Markov models and selected applications in speech
  recognition." *Proc. IEEE* 77(2), 1989.
- A. Doucet, N. de Freitas, K. Murphy, S. Russell. "Rao-Blackwellised particle filtering for
  dynamic Bayesian networks." *UAI*, 2000.
- A. Doucet, S. Godsill, C. Andrieu. "On sequential Monte Carlo sampling methods for Bayesian
  filtering." *Statistics and Computing* 10(3), 2000.
