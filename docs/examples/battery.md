# Battery state of charge on a microcontroller

Estimate a lithium-ion cell's state of charge (SoC) from current and terminal voltage, using an
equivalent-circuit model. This is the **notebook-to-microcontroller** demonstration: the same model
and filter code runs on the desktop with plots and metrics, and on a Cortex-M4F
(`thumbv7em-none-eabihf`) with `f32`, `Const` dimensions, no allocation and no panics.

Issues: [#26](https://github.com/jbrodovsky/estimate/issues/26) (EKF on the MCU),
[#34](https://github.com/jbrodovsky/estimate/issues/34) (UKF, parameter tracking)

## System

A first-order Thevenin model: an open-circuit voltage source $\operatorname{OCV}(\text{SoC})$, a series
resistance $R_0$, and one RC pair $(R_1, C_1)$ for the polarization dynamics. The current $I$ is
positive on discharge, $C_{\mathrm{cap}}$ is the capacity in ampere-seconds, and $\eta$ is the coulombic efficiency.

$$
\frac{d\,\text{SoC}}{dt} = -\frac{\eta\, I}{C_{\mathrm{cap}}}, \qquad
\frac{dV_1}{dt} = -\frac{V_1}{R_1 C_1} + \frac{I}{C_1}, \qquad
V = \operatorname{OCV}(\text{SoC}) - V_1 - R_0 I.
$$

## State

$$
x = (\text{SoC}, V_1) \in \mathbb{R}^2.
$$

## Process model

Holding the measured current $\tilde I_k$ constant over the sample period $\Delta t$ (zero-order
hold) discretizes the model exactly:

$$
x_{k+1} = A x_k + B \tilde I_k + w_k, \qquad
A = \begin{bmatrix} 1 & 0 \\ 0 & a \end{bmatrix}, \qquad
B = \begin{bmatrix} -\eta\, \Delta t / C_{\mathrm{cap}} \\ R_1 (1 - a) \end{bmatrix}, \qquad
a = e^{-\Delta t / (R_1 C_1)}.
$$

The process is linear. Current-sensor noise $\sigma_I$ enters through $B$:
$Q_k = \sigma_I^2 B B^\top + Q_0$, where $Q_0$ covers model error. Integrating the SoC alone is
coulomb counting, which drifts with any current bias. The voltage measurement is what corrects
that drift. The truth here has one model error, a current bias the filter does not know about,
and [the results](#the-bias-and-q0) show how $Q_0$ has to be sized for it.

## What is observed

The terminal voltage:

$$
z_k = \operatorname{OCV}(\text{SoC}_k) - V_{1,k} - R_0 \tilde I_k + v_k, \qquad
H = \begin{bmatrix} \operatorname{OCV}'(\text{SoC}_k) & -1 \end{bmatrix}, \qquad
R = \sigma_V^2 + R_0^2 \sigma_I^2.
$$

The model uses the measured current $\tilde I_k$, so the current sensor's noise reaches the voltage
through $R_0$, and $R$ carries it along with the voltage sensor's $\sigma_V$.

The only nonlinearity is the OCV curve. It is tabulated (a monotone piecewise-cubic fit through
measured points) with its derivative available analytically, so the Jacobian is exact. Outside
$[0, 1]$ the curve is extended linearly. The filter treats SoC as a real number, and saturation is
not imposed.

The OCV curve of common chemistries has a **flat region** in mid-SoC where
$\operatorname{OCV}' \approx 0$. There, the voltage barely constrains SoC, the SoC variance grows as
in coulomb counting, and linearization error dominates. That is where the UKF comparison in v0.2
is made.

## Variant: parameter tracking (v0.2)

Capacity fades and resistance grows as the cell ages. Augment the state with $R_0$ and the inverse
capacity $c = 1/C_{\mathrm{cap}}$, both as slow random walks:

$$
x = (\text{SoC}, V_1, R_0, c),
$$

$$
\text{SoC}_{k+1} = \text{SoC}_k - \eta\, \Delta t\, c_k\, \tilde I_k, \qquad
R_{0,k+1} = R_{0,k} + w^{R}_k, \qquad
c_{k+1} = c_k + w^{c}_k.
$$

Using $c$ instead of $C_{\mathrm{cap}}$ keeps the SoC update bilinear rather than rational. $R_0$ is observable
from the instantaneous voltage step when the current changes. $c$ is observable over long
excursions in SoC, where the OCV curve has slope. The simulated cell loses 20 % of its capacity
and gains 50 % in $R_0$ over the run.

## The embedded target

- `no_std`, `f32`, `Const<2>` dimensions, no allocation; every step returns a `Result`
- The model and filter live in one `no_std` crate, `estimate-battery`, compiled into both the
  desktop example and a bare-metal binary, `estimate-battery/firmware`
- The binary runs under QEMU on an Arm MPS2 AN386 board, a Cortex-M4 with an FPU, with
  semihosting, so that CI can check its estimates against the same code on the host, on the same
  recording. (The `lm3s6965evb` first planned is a Cortex-M3 without an FPU, which cannot run a
  `thumbv7em-none-eabihf` binary.)
- Reported: flash and RAM size, and instructions per filter step

The `f32` desktop run is compared against an `f64` run to quantify the precision loss.

## Scenario

| Quantity | Symbol | Value |
|---|---|---|
| Sample period | $\Delta t$ | 1 s |
| Capacity | $C_{\mathrm{cap}}$ | 3.0 Ah $= 10{,}800$ A·s |
| Series resistance | $R_0$ | 30 mΩ |
| RC pair | $R_1, C_1$ | 15 mΩ, 2000 F ($\tau = 30$ s) |
| Coulombic efficiency | $\eta$ | 1.0 |
| OCV | | 11 points, 3.00 V empty to 4.18 V full; flattest between 30% and 50%, at 0.4 V per unit SoC |
| Current noise, bias | $\sigma_I$ | 10 mA, plus a 20 mA bias the filter does not model |
| Voltage noise | $\sigma_V$ | 5 mV |
| Model error | $Q_0$ | $\operatorname{diag}(3 \times 10^{-8}, 10^{-8})$ per step |
| Current profile | | 40 min of HPPC-style pulses, then 80 min of a drive cycle; SoC falls from 0.90 to 0.19 |
| Initial state | | true $(0.90, 0)$; filter $(0.60, 0)$ with deviations $(0.30, 2\ \text{mV})$ |
| Monte Carlo | | seed 26, 100 runs of 7200 samples (2 h) |

The pulse phase has four 600 s blocks: a 10 s 1C (3 A) discharge pulse, 40 s of rest, a 10 s 0.75C
charge pulse, 40 s of rest, 6 minutes at 1C (10% of the charge), and rest. The drive cycle is
three sinusoids on a 0.7 A mean, from 3.1 A of regeneration to 4.5 A of discharge.

## Metrics

- SoC error and $\pm 3\sigma$ envelope over time, compared with coulomb counting
- Convergence time from the wrong initial SoC
- NEES
- `f32` vs. `f64` difference
- On target: flash, RAM, instructions per step

## Variants

| Variant | Filter | Model capabilities | Milestone |
|---|---|---|---|
| SoC, desktop and MCU | EKF | `GaussianProcess`, `GaussianMeasurement`, linearization (analytic) | v0.1 |
| Flat OCV region | UKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |
| Capacity fade, $R_0$ growth | EKF / UKF on the augmented state | as above | v0.2 |

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $(\text{SoC}, V_1) \in \mathbb{R}^2$ | `nalgebra::Vector2<T>`, with `T` = `f32` on the microcontroller and `f64` for the comparison |
| $\operatorname{OCV}$ and $\operatorname{OCV}'$ | `estimate_battery::Ocv`: a monotone piecewise cubic through the table, with its exact derivative, linear outside it |
| Linear process $A$, $B$, $Q_k$ | `model::LinearProcess<T, U2, U1>`, built by `estimate_battery::process`, with the measured current as its one-element input |
| Terminal voltage $h(x)$, $H$, $R$ | `estimate_battery::TerminalVoltage`, implementing `GaussianMeasurement` (`Z = Vector1<T>`) and `LinearizeMeasurement` with the analytic $H$ |
| Filter | `gaussian::Ekf<Vector2<T>>`, inside `estimate_battery::SocEstimator<T>` |
| `no_std` build | `estimate = { default-features = false, features = ["libm"] }`, `Const` dimensions only, no allocation, every step returns `Result` and never panics |

## Code

### The model

The process is the exact discretization above. `LinearProcess` already implements
`GaussianProcess` and its linearization, so there is no Jacobian to write:

```rust
--8<-- "estimate-battery/src/lib.rs:process"
```

The terminal voltage depends on the current at the same instant, so the measurement model holds
it. The Jacobian comes straight from the OCV curve's derivative:

```rust
--8<-- "estimate-battery/src/lib.rs:terminal_voltage"
```

`SocEstimator` wraps the filter: per sample, update on the voltage, then predict to the next
sample with the current held. The update works on a copy, so a failed step leaves the filter as it
was. This is the code that runs on the microcontroller:

```rust
--8<-- "estimate-battery/src/lib.rs:estimator"
```

The OCV curve is a monotone piecewise cubic with Fritsch–Butland slopes (PCHIP). Its source, in
`estimate-battery/src/lib.rs`, has the details.

### The desktop example

The simulated sensors read the truth, with the bias on the current:

```rust
--8<-- "estimate-examples/examples/battery.rs:sensors"
```

Three estimators run on every simulated drive: the `f64` filter, its `f32` twin, and the `f64`
filter with no allowance for model error in $Q_0$:

```rust
--8<-- "estimate-examples/examples/battery.rs:estimators"
```

```rust
--8<-- "estimate-examples/examples/battery.rs:step"
```

Coulomb counting, the baseline, integrates the measured current:

```rust
--8<-- "estimate-examples/examples/battery.rs:counting"
```

`--figure` also writes run 0's measured current, measured voltage and true SoC, in `f32`, to
`estimate-battery/data/drive.bin`. That is the firmware's input.

### The firmware

The firmware embeds the recording with `include_bytes!` and replays it through the same
`SocEstimator<f32>`, timing each step:

```rust
--8<-- "estimate-battery/firmware/src/main.rs:replay"
```

On the target, `main` sets up SysTick, runs the replay, and converts the time spent into an
instruction count:

```rust
--8<-- "estimate-battery/firmware/src/main.rs:target"
```

Built for the host, the same binary replays the recording with std, and `--compare FILE` checks a
target run's rows against its own. Locally, `just qemu` runs both and compares them; it needs
`qemu-system-arm`.

## Results

### On the desktop

With the defaults (seed 26, 100 runs, 7200 samples) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF f64          0.0021   2.164 [1.627, 2.411]  51.2%        1.000 [0.742, 1.296]  94.7%       0.10
EKF f32          0.0021   2.164 [1.627, 2.411]  51.2%        1.000 [0.742, 1.296]  94.7%       0.08
  no bias in Q0   0.0040  1372.781 [1.627, 2.411]   0.1%      1.389 [0.742, 1.296]  57.6%       -
after 30 s:
  EKF f64          NEES  2.109 (51.4% in), NIS 0.985 (94.8% in), SoC RMSE 0.183%, largest 0.644%
  EKF f32          NEES  2.109 (51.4% in), NIS 0.985 (94.8% in), SoC RMSE 0.183%, largest 0.644%
    no bias in Q0  NEES 1378.451 ( 0.1% in), NIS 1.375 (57.6% in), SoC RMSE 0.385%, largest 0.611%
within 1% of the true SoC for good after 2 s (median over runs), 4 s at worst; coulomb counting from the true SoC drifts 1.358% at most
f32 and f64 SoC estimates differ by at most 7.00e-7 (5.76e-7 after 30 s)
```

The harness's RMSE column mixes SoC with $V_1$ in volts; the lines below it give the SoC error
alone, from 30 s on.

#### Convergence from a wrong guess

![Run 0: the true SoC, the EKF and coulomb counting from the guess](figures/battery_soc.svg)

The filter starts at 0.60, 0.30 below the truth, and is within 1% of it for good after 4 s in every
run. The first update moves it almost all the way, to about 0.97: it is linearized at 0.60, where
the OCV curve is flatter than at 0.90, so it overshoots. The next updates bring it back. The
$V_1$ prior is what makes this quick. A rested cell has $V_1 \approx 0$, and its 2 mV deviation
leaves the first update's linearization error nowhere to go but SoC, which every update observes.
With a 10 mV prior, part of the error lands in $V_1$ instead and decays with $R_1 C_1 = 30$ s, and
convergence takes up to 43 s.

Coulomb counting from the same guess never corrects its 30% error, and by the end it reads a
negative state of charge.

#### Against coulomb counting

![Run 0: SoC error of the EKF with its 3σ envelope, and of coulomb counting from the true SoC](figures/battery_error.svg)

Even started from the true SoC, coulomb counting drifts with the 20 mA bias: 1.36% in two hours,
and it keeps going. The EKF's error stays inside its $\pm 3\sigma$ envelope. The envelope is
widest in the flat part of the OCV curve, from 40 to 90 minutes, where the voltage says least
about SoC.

#### The bias and $Q_0$

The filter's model has no bias. It shows up twice: as a SoC drift through $B$, and as a voltage
offset of $(R_0 + R_1) b \approx 0.9$ mV through the measurement model. That is small next to the
5 mV voltage noise, but the noise averages out over many updates and the offset does not. So the
filter needs a $Q_0$ large enough that its covariance covers what the bias does.

![Run-averaged NEES, with and without an allowance for the bias in Q0](figures/battery_nees.svg)

With $Q_0 = 0$, the filter believes its coulomb counting to within the current noise alone. Its SoC
variance collapses, it stops listening to the voltage, and it drifts with the bias, more slowly
than coulomb counting but without bound: NEES 1378 and a SoC RMSE of 0.39%. With
$Q_0 = \operatorname{diag}(3 \times 10^{-8}, 10^{-8})$ the mean NEES after settling is 2.11, inside
its bounds, and the RMSE is 0.18%. Sizing $Q_0$ for the model error makes the filter both honest
and more accurate.

Only about half of the steps have their run-averaged NEES inside the bounds. The bias is the same
in every run, so its effect does not average out over runs. The NEES sits above the band in the
flat region and below it elsewhere, and only its mean is right. The example checks the mean. The
voltage NIS stays white and right-sized, at 0.985 with 95% of steps inside: the bias hides in
the state, where the innovations cannot see it. A better fix than inflating $Q_0$ is to estimate
the bias, by augmenting the state as the parameter-tracking variant does with $R_0$ and the
capacity ([#34](https://github.com/jbrodovsky/estimate/issues/34)).

#### `f32` against `f64`

Over 100 runs of 7200 samples, the `f32` and `f64` estimates never differ by more than
$7 \times 10^{-7}$ in SoC, a thousandth of the filter's own standard deviation, and their NEES
agree to three decimals. Single precision costs this filter nothing measurable. The state is two
numbers near 1 and a covariance near $10^{-6}$, all well inside `f32`'s range, and the Joseph-form
covariance update keeps $P$ symmetric and positive.

### On the microcontroller

The firmware, built with `--profile firmware` (`opt-level = "s"`, fat LTO), on QEMU's MPS2 AN386
in CI:

```text
estimate-battery firmware: SoC EKF in f32 on a Cortex-M4F
row 0 0.9745041 0.007221371
row 60 0.89950776 0.0009969762
...
row 7140 0.18428928 0.0011029842
samples 7200
settled from sample 30: SoC RMSE 0.1724%, largest error 0.4359%
final SoC 0.1869 +/- 0.0011, true 0.1861
estimator state 248 bytes
SysTick: 244465 ticks for 7200 steps, 500000 for the delay loop
instructions per step (QEMU -icount): 679
```

and the host's replay of the same recording, compared row by row:

```text
target matches host on 120 rows: SoC within 0.0e0, deviation within 0.0e0 (tolerance 1e-5)
```

The Cortex-M4F and the desktop agree exactly. Both do IEEE single-precision arithmetic, Rust does
not fuse or reorder floating-point operations, and with `estimate` built without std both use the
same `libm` for `exp` and `sqrt`. The CI job's tolerance of $10^{-5}$ leaves room for a different
math library, but none is used here. The RMSE is a little lower than the Monte Carlo's 0.18%,
because this is one run, run 0, rather than an average over 100.

#### Footprint

| | Bytes | |
|---|---|---|
| Flash | 120,236 | `.vector_table` 1,024 + `.text` 27,944 + `.rodata` 91,268 |
| of which the recording | 86,400 | 7200 samples of three `f32` |
| RAM, static | 4 | `.bss`: no `.data`, no heap |
| Estimator state | 248 | on the stack: the cell and its OCV table, the process matrices and the filter's mean and covariance |

Without the recording, the binary is 34 KB of flash. Most of the code is the report rather than the
filter. Float-to-decimal formatting is about 14 KB, other formatting 3.5 KB, and software `f64` for
the summary statistics 4 KB. The filter, the replay loop and their math, `libm`'s `exp` and `sqrt`
among it, are about 6 KB. A product would log the estimate as a fixed-point integer, not print it
with `{}`, and would lose most of the rest.

#### Cost per step

QEMU does not model the Cortex-M4's pipeline, so it cannot count cycles. With `-icount shift=0`,
though, its clock advances by a fixed amount per instruction executed. The firmware times the
whole replay with SysTick, then times `cortex_m::asm::delay(10_000_000)`, a loop of known length.
The ratio gives **679 instructions per filter step**: one update, one prediction, and the copy of
the filter that makes a failed step leave it unchanged. Most Cortex-M4 instructions take one or two
cycles, so on hardware that is on the order of a thousand cycles. At typical clock rates that is a
few microseconds per step, against a one-second sample period. On hardware the same SysTick
measurement counts cycles, but the delay loop no longer runs at one instruction per cycle, so its
calibration would need replacing.

## References

- G. L. Plett. "Extended Kalman filtering for battery management systems of LiPB-based HEV
  battery packs. Part 2: Modeling and identification." *Journal of Power Sources* 134(2), 2004.
- G. L. Plett. *Battery Management Systems, Volume II: Equivalent-Circuit Methods.* Artech House,
  2015.
