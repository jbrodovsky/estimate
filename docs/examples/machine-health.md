# Machine health monitoring

Infer the hidden condition of a machine from vibration readings, and decide when to call for
maintenance. The first version has a purely discrete state, filtered exactly. The second adds a
continuous trend whose dynamics switch with the hidden condition, the setting the RBPF is built for.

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
mode history, so it has to be approximated. The RBPF samples mode histories and runs one KF per
particle on $\xi$:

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

The models live in `estimate_examples::machine_health`, shared by both examples:
`estimate-examples/src/machine_health.rs`.

### Discrete state (histogram filter)

The transition matrix, one row per current mode:

```rust
--8<-- "estimate-examples/src/machine_health.rs:row"
```

The model provides only the capability the histogram filter asks for, `TransitionDensity<usize>`,
as $\log \Pi_{ij}(u)$. `Neighbourhood` keeps its default, every cell, since three cells need no
stencil:

```rust
--8<-- "estimate-examples/src/machine_health.rs:transition"
```

The sensor provides `Likelihood<usize>` on the log reading $y_k = \log z_k$:

```rust
--8<-- "estimate-examples/src/machine_health.rs:likelihood"
```

The example builds the two models from the scenario's values:

```rust
--8<-- "estimate-examples/examples/machine_health.rs:models"
```

The filter is `HistogramFilter<f64, HistogramArray<f64, 3>>`: three cells of $\log \alpha_k(j)$ in
a fixed-size array, so it runs without an allocator. It is the same type as
[grid localization](navigation.md#variant-grid-localization-histogram-filter) uses, with a
different `TransitionDensity` and `Likelihood` and, there, a `Vec` of grid cells. Each hour it
predicts with the maintenance input and updates with the reading:

```rust
--8<-- "estimate-examples/examples/machine_health.rs:filter"
```

```sh
cargo run --release -p estimate-examples --example machine_health -- --figure
```

### Hybrid state (RBPF)

Given the new mode, the trend's step is linear and Gaussian, and a repair resets it to a new
machine's prior:

```rust
--8<-- "estimate-examples/src/machine_health.rs:dynamics"
```

The model implements `ConditionallyLinearProcess` with a mode index for $x^n$ and a coupling of
dimension zero (`U0`), since the mode does not depend on the trend. `nonlinear_step` draws the
next mode from $\Pi$, the prior proposal; `linear_step` hands the RBPF the trend's dynamics into
that mode:

```rust
--8<-- "estimate-examples/src/machine_health.rs:trend"
```

The sensor is the same for every mode, $y_k = C \xi_k + v_k$:

```rust
--8<-- "estimate-examples/src/machine_health.rs:sensor"
```

The example builds both filters' models; the histogram's are the discrete example's, unchanged:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:models"
```

Each particle carries a mode and a `Kf<Vector2<f64>>` over the trend, 200 of them in a fixed-size
array. A new machine is healthy with the reset prior on its trend:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:filter"
```

Both filters see the same readings and the same maintenance inputs:

```rust
--8<-- "estimate-examples/examples/machine_health_rbpf.rs:step"
```

`hybrid_estimate` reads $p(m_k = j)$ as `probability(|mode| *mode == j)`, the summed weight of
the particles in mode $j$, and the trend's mean and covariance from `linear_mixture`.

```sh
cargo run --release -p estimate-examples --example machine_health_rbpf -- --figure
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
