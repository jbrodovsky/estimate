# Battery state of charge on a microcontroller

Estimate a lithium-ion cell's state of charge (SoC) from current and terminal voltage, using an
equivalent-circuit model. This is the **notebook-to-microcontroller** demonstration: the same model
and filter code runs on the desktop with plots and metrics, and on a Cortex-M4F
(`thumbv7em-none-eabihf`) with `f32`, `Const` dimensions, no allocation and no panics.

The page assumes you know the Kalman filter, and nothing about batteries. In brief: the extended
Kalman filter (EKF) handles a nonlinear model by replacing it with its tangent line at the current
estimate, which takes the model's Jacobian. The unscented Kalman filter (UKF) instead pushes a
small set of sample points, the sigma points, through the model itself, and needs no Jacobian.
Here the process is linear and the only nonlinearity is one curve in the measurement. Each section
below gives the model as equations first, and [Code](#code) then shows how each equation is
written as a model.

Issues: [#26](https://github.com/jbrodovsky/estimate/issues/26) (EKF on the MCU),
[#34](https://github.com/jbrodovsky/estimate/issues/34) (UKF, parameter tracking)

## System

The state of charge is the fraction of the cell's capacity still in it: 1 when full, 0 when
empty. It cannot be measured directly. What can be measured is the current through the cell and
the voltage across its terminals, and an equivalent-circuit model relates the three by describing
the cell as a small electrical circuit.

A first-order Thevenin model: an open-circuit voltage source $\operatorname{OCV}(\text{SoC})$, a series
resistance $R_0$, and one RC pair $(R_1, C_1)$ for the polarization dynamics. The current $I$ is
positive on discharge, $C_{\mathrm{cap}}$ is the capacity in ampere-seconds, and $\eta$ is the coulombic efficiency.

The open-circuit voltage (OCV) is the voltage of a rested cell with no current flowing. It rises
with the state of charge along a curve fixed by the cell's chemistry, and that curve is what
makes the voltage informative about SoC. Under load the terminal voltage differs from the OCV in
two ways. The series resistance $R_0$ drops it at once, in proportion to the current. The RC pair
adds the polarization voltage $V_1$, which builds up and relaxes over tens of seconds.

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
and [the results](#the-bias-and-q_0) show how $Q_0$ has to be sized for it.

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
in coulomb counting, and linearization error dominates. That is where
[the UKF comparison](#the-ukf-in-the-flat-region) is made.

## Variant: parameter tracking (v0.2)

Capacity fades and resistance grows as the cell ages. A filter can estimate a model parameter
along with the state by state augmentation: the parameter is appended to the state vector and
given a process model of its own, usually a random walk whose noise says how fast it may change.
The filter then estimates it like any other state, from the effect it has on the measurements.
Augment the state with $R_0$ and the inverse capacity $c = 1/C_{\mathrm{cap}}$, both as slow
random walks:

$$
x = (\text{SoC}, V_1, R_0, c),
$$

$$
\text{SoC}_{k+1} = \text{SoC}_k - \eta\, \Delta t\, c_k\, \tilde I_k, \qquad
R_{0,k+1} = R_{0,k} + w^{R}_k, \qquad
c_{k+1} = c_k + w^{c}_k.
$$

$V_1$ moves as before. Using $c$ instead of $C_{\mathrm{cap}}$ keeps the SoC update bilinear rather
than rational. The process is no longer linear, since $c_k \tilde I_k$ is a product of a state and
the input, so `AgingProcess` implements `GaussianProcess` and its Jacobian directly:

$$
F = \begin{bmatrix}
  1 & 0 & 0 & -\eta\, \Delta t\, \tilde I_k \\
  0 & a & 0 & 0 \\
  0 & 0 & 1 & 0 \\
  0 & 0 & 0 & 1
\end{bmatrix}, \qquad
Q_k = \sigma_I^2\, b b^\top + \operatorname{diag}(Q_0, \sigma_R^2, \sigma_c^2), \qquad
b = \begin{bmatrix} -\eta\, \Delta t\, c_k \\ R_1 (1 - a) \\ 0 \\ 0 \end{bmatrix}.
$$

The terminal voltage now reads $R_0$ from the state, and so does its noise:

$$
z_k = \operatorname{OCV}(\text{SoC}_k) - V_{1,k} - R_{0,k} \tilde I_k + v_k, \qquad
H = \begin{bmatrix} \operatorname{OCV}'(\text{SoC}_k) & -1 & -\tilde I_k & 0 \end{bmatrix}, \qquad
R = \sigma_V^2 + R_{0,k}^2 \sigma_I^2.
$$

$R_0$ is observable from the instantaneous voltage step when the current changes. $c$ is
observable over long excursions in SoC, where the OCV curve has slope. The simulated cell loses
20 % of its capacity and gains 50 % in $R_0$ over 17 hours of cycling. A real cell takes hundreds
of cycles to wear that far. The aging is compressed so that one run shows all of it, and the random
walks are sized for that rate: over an hour they let $R_0$ move by 0.6 mΩ and the capacity by
1.3 %, one standard deviation. For a real cell they would be far smaller, and the estimates
steadier.

## The embedded target

- `no_std`, `f32`, `Const<2>` and `Const<4>` dimensions, no allocation; every step returns a
  `Result`
- The model and filter live in one `no_std` module, `estimate_examples::battery`, compiled into both the
  desktop example and a bare-metal binary, `estimate-examples/firmware`
- The binary runs under QEMU on an Arm MPS2 AN386 board, a Cortex-M4 with an FPU, with
  semihosting, so that CI can check its estimates against the same code on the host, on the same
  recording. (The `lm3s6965evb` first planned is a Cortex-M3 without an FPU, which cannot run a
  `thumbv7em-none-eabihf` binary.)
- Reported for the EKF, the UKF and both on the augmented state: flash and RAM size, and
  instructions per filter step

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

The v0.2 examples keep the cell, the sensors' noise and the sample period, and change the rest.

The UKF comparison, `battery_ukf`, stays in the flat region:

| Quantity | Value |
|---|---|
| Current profile | a charge-sustaining hybrid cycle: a 40-minute swing of 8% SoC either way about 40%, with the drive cycle's sinusoids on top at zero mean; about 6 A peak each way. The true SoC stays between 31.3% and 48.0% |
| Initial state | true $(0.40, 0)$; filter $(0.60, 0)$ with deviations $(0.30, 2\ \text{mV})$ |
| Current bias, $Q_0$ | none, and $Q_0 = 0$: the linearization is the filters' only approximation |
| Monte Carlo | seed 34, 100 runs of 7200 samples (2 h) |

The parameter-tracking run, `battery_aging`, cycles the cell as it wears:

| Quantity | Value |
|---|---|
| Current profile | a cycler: the drive cycle on a 3 A mean down to 20%, 10 minutes of rest, a 1C (3 A) charge to 90%, 10 minutes of rest. It switches on the true SoC, so the cycles shorten as the capacity fades: 12 of them in run 0 |
| Aging | the capacity falls 20% and $R_0$ rises 50%, linearly over 17 hours |
| The cell | each run's initial $R_0$ and capacity are drawn from the filter's prior, about the datasheet's 30 mΩ and 3 Ah |
| Initial state | true SoC 0.90; filter $(0.60, 0, 30\ \text{m}\Omega, 1/(3\ \text{Ah}))$ with deviations $(0.30, 2\ \text{mV}, 5\ \text{m}\Omega, 5\%\ \text{of}\ c)$ |
| Random walks | $\sigma_R = 10\ \mu\Omega$, $\sigma_c = 2 \times 10^{-8}\ (\text{A·s})^{-1}$ per sample |
| Current bias, $Q_0$ | as in v0.1: a 20 mA bias, and $Q_0 = \operatorname{diag}(3 \times 10^{-8}, 10^{-8})$ for SoC and $V_1$ |
| Monte Carlo | seed 34, 100 runs of 61,200 samples (17 h) |

## Metrics

- SoC error and $\pm 3\sigma$ envelope over time, compared with coulomb counting
- Convergence time from the wrong initial SoC
- NEES and NIS
- With parameter tracking: the error in $R_0$ and the capacity, and its $\pm 3\sigma$ envelope
- `f32` vs. `f64` difference
- On target: flash, RAM, instructions per step

## Variants

| Variant | Example | Filter | Model capabilities | Milestone |
|---|---|---|---|---|
| SoC, desktop and MCU | `battery` | EKF | `GaussianProcess`, `GaussianMeasurement`, linearization (analytic) | v0.1 |
| Flat OCV region | `battery_ukf` | UKF beside the EKF | `GaussianProcess`, `GaussianMeasurement` | v0.2 |
| Capacity fade, $R_0$ growth | `battery_aging` | EKF and UKF on the augmented state | as above, with the Jacobians for the EKF | v0.2 |

The filters of all three run on the microcontroller: the firmware replays one recording through
four estimators, the EKF and the UKF with and without the parameters.

## Building blocks

How the model above maps onto the crate.

| Math | In `estimate` |
|---|---|
| State $(\text{SoC}, V_1) \in \mathbb{R}^2$ | `nalgebra::Vector2<T>`, with `T` = `f32` on the microcontroller and `f64` for the comparison |
| $\operatorname{OCV}$ and $\operatorname{OCV}'$ | `estimate_examples::battery::Ocv`: a monotone piecewise cubic through the table, with its exact derivative, linear outside it |
| Linear process $A$, $B$, $Q_k$ | `model::LinearProcess<T, U2, U1>`, built by `estimate_examples::battery::process`, with the measured current as its one-element input |
| Terminal voltage $h(x)$, $H$, $R$ | `estimate_examples::battery::TerminalVoltage`, implementing `GaussianMeasurement` (`Z = Vector1<T>`) and `LinearizeMeasurement` with the analytic $H$ |
| Filter | `gaussian::Ekf<Vector2<T>>` or `gaussian::Ukf<Vector2<T>>`, the `F` in `estimate_examples::battery::SocEstimator<T, F>`, which defaults to the EKF. Both implement `estimate_examples::battery::GaussianFilter`, which starts a filter from a mean and covariance |
| Augmented state $(\text{SoC}, V_1, R_0, c) \in \mathbb{R}^4$ | `nalgebra::Vector4<T>` |
| Augmented process $f(x, \tilde I)$, $F$, $Q_k$ | `estimate_examples::battery::AgingProcess`, implementing `GaussianProcess` and `LinearizeProcess` |
| Augmented terminal voltage $h(x)$, $H$, $R$ | `estimate_examples::battery::AgingVoltage`, implementing `GaussianMeasurement` and `LinearizeMeasurement` |
| Augmented filter | `estimate_examples::battery::AgingEstimator<T, F>`, with `F` = `Ekf<Vector4<T>>` by default or `Ukf<Vector4<T>>` |
| `no_std` build | `estimate = { default-features = false, features = ["libm"] }`, `Const` dimensions only, no allocation, every step returns `Result` and never panics |

## Code

!!! note "Fixed size only"
    This example targets a microcontroller, so everything is fixed-size (`Vector2`, `Vector4`)
    and nothing is allocated: the same code compiles for the desktop and for `no_std` firmware.
    A dynamically sized version would not run there. See [Fixed and dynamic
    dimensions](../concepts/models.md#fixed-and-dynamic-dimensions) for when a dynamic state is
    the right choice.

Each model is a struct holding its parameters, a base trait that names its types, and one
capability trait per thing a filter may ask of it. [Models](../concepts/models.md) explains why
they are layered that way; this section is the code for each. The models and the estimators are
in `estimate-examples/src/battery.rs`. They are generic over the scalar `T`, so the same `impl`s run in
`f64` on the desktop and in `f32` on the microcontroller.

| Math | In the code | Called by |
|---|---|---|
| The state $(\text{SoC}, V_1)$ | `Vector2<T>`, the type parameter of every trait below | |
| The input $\tilde I_k$ | `ProcessModel`, `type Input = Vector1<T>` | |
| $f(x, \tilde I) = A x + B \tilde I$ | `GaussianProcess::transition` | `predict`, EKF and UKF |
| $Q_k$ | `GaussianProcess::process_noise` | `predict`, EKF and UKF |
| $F = A$ | `LinearizeProcess::transition_jacobian` | `predict`, EKF only |
| The reading $z_k$ | `MeasurementModel`, `type Z = Vector1<T>` | |
| $h(x)$ | `GaussianMeasurement::observe` | `update`, EKF and UKF |
| $R$ | `GaussianMeasurement::measurement_noise` | `update`, EKF and UKF |
| $H$ | `LinearizeMeasurement::observation_jacobian` | `update`, EKF only |

### The parameters

`Cell` holds the quantities of the [system](#system) and the OCV curve. It is a plain struct with
no traits: the models below are built from it.

```rust
--8<-- "estimate-examples/src/battery.rs:cell"
```

`Sensors` holds the sample period $\Delta t$, the noise of the two sensors, $\sigma_I$ and
$\sigma_V$, and the model error $Q_0$. The OCV curve, `Ocv`, is a monotone piecewise cubic with
Fritsch–Butland slopes (PCHIP). It has two methods, `voltage` for $\operatorname{OCV}$ and `slope`
for $\operatorname{OCV}'$; its source has the details.

### The process model

The process is the exact discretization [above](#process-model). It is linear with fixed
matrices, so no trait is written by hand. `model::LinearProcess` implements all three process
traits from $A$, $B$ and $Q$: `transition` returns $A x + B u$, `process_noise` returns $Q$ and
`transition_jacobian` returns $A$. Its input is a vector, here the one-element measured current:

```rust
--8<-- "estimate-examples/src/battery.rs:process"
```

`transition` returns the noise-free prediction. The current sensor's noise is not added to the
input; it is described by the $\sigma_I^2 B B^\top$ term of $Q$, which `predict` adds to the
filter's covariance.

### The measurement model

The terminal voltage is nonlinear in the state, through the OCV curve, so its traits are written
by hand. A measurement model has no input of its own: `observe` is handed the state and nothing
else. The voltage also depends on the current at the same instant, so the struct holds it, and a
new `TerminalVoltage` is built for each sample. It borrows the cell and the sensors.

`MeasurementModel` names the measurement type, one voltage in a 1-vector. `GaussianMeasurement`
is the model itself: `observe` is $h(x)$ and `measurement_noise` is $R$, both from
[what is observed](#what-is-observed). `LinearizeMeasurement` is the Jacobian $H$, which comes
straight from the OCV curve's derivative:

```rust
--8<-- "estimate-examples/src/battery.rs:terminal_voltage"
```

The EKF calls all three impls. The UKF calls only the first two: it evaluates `observe` at each
sigma point and never asks for $H$. Leaving the `LinearizeMeasurement` impl empty would give the
EKF a finite-difference Jacobian instead of the exact one.

### The estimator

`SocEstimator` owns the cell, the process and a filter:

```rust
--8<-- "estimate-examples/src/battery.rs:estimator"
```

It is generic over its filter `F`, which defaults to the EKF. Its `impl` asks three things of
`F`: that it can start from a prior mean and covariance (`estimate_examples::battery::GaussianFilter`),
that it can predict through the process (`Predict<LinearProcess<T, U2, U1>>`), and that it can
update on the terminal voltage (`Update<TerminalVoltage<'_, T>>`). Both `Ekf` and `Ukf` can,
because the two models implement what each filter needs. Choosing the UKF is a type parameter, as
in `SocEstimator<f32, Ukf<Vector2<f32>>>`.

One step takes one sample. Recall the two halves of a Kalman filter step: the update corrects the
belief with a reading, and the prediction moves it forward in time. The estimator updates first,
on the voltage read at this sample, and then predicts to the next sample with this sample's
current held. The estimate it returns is the one after the update. Both calls work on a copy of
the filter, so a failed step leaves the estimator as it was. This is the code that runs on the
microcontroller:

```rust
--8<-- "estimate-examples/src/battery.rs:estimator_step"
```

### The augmented model

With $c$ in the state, the SoC update multiplies two estimated quantities, so the process is no
longer a `LinearProcess` and its traits are written by hand. The struct holds the constants of
[the parameter-tracking variant](#variant-parameter-tracking-v02), computed once from the cell
and the sensors:

```rust
--8<-- "estimate-examples/src/battery.rs:aging_process_struct"
```

`ProcessModel` names the input, the measured current. `GaussianProcess` is the model:
`transition` is $f(x, \tilde I)$ and `process_noise` is $Q_k$. Unlike the two-state $Q$, this one
depends on the state, because the current noise reaches the SoC through $c$; the method is handed
the state for that reason. `LinearizeProcess` is $F$:

```rust
--8<-- "estimate-examples/src/battery.rs:aging_process"
```

`AgingVoltage` is `TerminalVoltage` with $R_0$ taken from the state. The voltage depends on $R_0$
through the current, so $H$ has $-\tilde I_k$ in its $R_0$ column, and the current noise that
reaches the voltage is scaled by the estimated $R_0$:

```rust
--8<-- "estimate-examples/src/battery.rs:aging_voltage"
```

`AgingEstimator` is the same loop as `SocEstimator`, over four states. It starts from the
datasheet's $R_0$ and capacity, with the uncertainty that `Aging` gives them:

```rust
--8<-- "estimate-examples/src/battery.rs:aging_estimator_new"
```

### The v0.1 desktop example

`estimate-examples/examples/battery.rs` builds the cell, its sensors and the process once. The
example uses the process itself only to advance the simulated truth; each estimator builds its
own from the same cell:

```rust
--8<-- "estimate-examples/examples/battery.rs:models"
```

The simulated sensors read the truth, with the bias on the current:

```rust
--8<-- "estimate-examples/examples/battery.rs:sensors"
```

Three estimators run on every simulated drive: the `f64` filter, its `f32` twin, and the `f64`
filter with no allowance for model error in $Q_0$:

```rust
--8<-- "estimate-examples/examples/battery.rs:estimators"
```

Each sample, all three are given the same reading:

```rust
--8<-- "estimate-examples/examples/battery.rs:step"
```

Coulomb counting, the baseline, integrates the measured current. It is the SoC row of the process
model run on its own, with no voltage update to correct it:

```rust
--8<-- "estimate-examples/examples/battery.rs:counting"
```

`--figure` also writes run 0's measured current, measured voltage and true SoC, in `f32`, to
`estimate-examples/data/drive.bin`. That is the firmware's input.

### The flat-region example

`battery_ukf` drives the cell around 40% SoC:

```rust
--8<-- "estimate-examples/examples/battery_ukf.rs:profile"
```

Its sensors have no bias, and its filters no $Q_0$:

```rust
--8<-- "estimate-examples/examples/battery_ukf.rs:models"
```

The two filters are the same `SocEstimator` with the same cell and sensors, so they share the
process and measurement `impl`s. Only the filter type differs. A third runs the UKF in `f32`:

```rust
--8<-- "estimate-examples/examples/battery_ukf.rs:estimators"
```

The step is the same call on each:

```rust
--8<-- "estimate-examples/examples/battery_ukf.rs:step"
```

### The aging example

`battery_aging` cycles the cell between 20% and 90%, as a battery tester does:

```rust
--8<-- "estimate-examples/examples/battery_aging.rs:profile"
```

and wears it as it goes:

```rust
--8<-- "estimate-examples/examples/battery_aging.rs:aging"
```

Each run's cell starts away from the datasheet by the spread the filters assume. `AgingProcess`
moves its SoC and $V_1$ with the true current, and `aged` sets its $R_0$ and $c$:

```rust
--8<-- "estimate-examples/examples/battery_aging.rs:truth"
```

```rust
--8<-- "estimate-examples/examples/battery_aging.rs:advance"
```

The augmented state runs under the EKF and the UKF, and the UKF again in `f32`. The v0.1 estimator
runs beside them on the same data. It believes the datasheet's capacity and $R_0$:

```rust
--8<-- "estimate-examples/examples/battery_aging.rs:estimators"
```

### The firmware

The firmware embeds the recording with `include_bytes!` and replays it through each estimator in
turn, all in `f32`:

```rust
--8<-- "estimate-examples/firmware/src/main.rs:estimators"
```

Each replay times the filter step alone:

```rust
--8<-- "estimate-examples/firmware/src/main.rs:replay"
```

On the target, `main` sets up SysTick, runs the replays, and converts the time spent into
instruction counts:

```rust
--8<-- "estimate-examples/firmware/src/main.rs:target"
```

Built for the host, the same binary replays the recording with std, and `--compare FILE` checks a
target run's rows against its own. Locally, `just qemu` runs both and compares them; it needs
`qemu-system-arm`. Built with `ESTIMATE_BATTERY_FILTER` set to `ekf`, `ukf`, `aging-ekf` or
`aging-ukf`, the binary holds that estimator alone. `just firmware-footprint` builds each one that
way and sizes it.

## Deploy it

The firmware above is a bench test: it replays a recording, reports over a debugger and stops.
`estimate-examples/battery-monitor` is the same estimator as firmware you would leave running. Once
a second it measures the battery, steps the filter, and prints the state of charge on a serial port.

!!! warning "Not yet run on a board"
    CI runs the firmware on an emulated board and sensor. It has not run on hardware, and an
    emulator does not check wiring, electrical noise, clock accuracy or power use. It estimates
    charge and protects nothing: a lithium cell also needs a protection circuit.

### What it is built from

| Part | Choice | Why |
|---|---|---|
| Board | Nucleo-F446RE | A Cortex-M4 with an FPU, and a debug probe and USB serial port on board |
| Sensor | INA226 | Measures the shunt's voltage and the battery's together, over I2C |
| Framework | [Embassy](https://embassy.dev) | Maintained drivers for every STM32, a timer that sleeps between samples, no heap |
| Filter | The UKF, in `f32` | The charge is unknown at power-on, where [the UKF does better](#the-ukf-in-the-flat-region) |

It has no operating system. A larger runtime such as [Copper](https://github.com/copper-project/copper-rs)
earns its place when many sensors and tasks share a schedule. Here there is one of each. For a
product that runs from the battery it measures, a low-power chip such as an STM32L4 would suit
better.

### The sensor

The driver asks for any bus that implements [`embedded-hal`](https://docs.rs/embedded-hal)'s `I2c`
trait, so the same code runs on the chip and in a test on your computer:

```rust
--8<-- "estimate-examples/battery-monitor/src/lib.rs:sensor"
```

It takes each measurement once, and starts over after a failure, because a chip that lost power
comes back with its default settings.

### When the sensor does not answer

A loose wire must not stop the estimate, or leave it falsely confident. `SocEstimator::coast`
predicts without an update. The caller says how well it knows the current, and that goes into $Q$:

```rust
--8<-- "estimate-examples/src/battery.rs:estimator_coast"
```

The monitor assumes that the last current continues, give or take 2 A, until readings return:

```rust
--8<-- "estimate-examples/battery-monitor/src/lib.rs:monitor"
```

### The firmware's main loop

Only this part knows about the board:

```rust
--8<-- "estimate-examples/battery-monitor/src/main.rs:firmware"
```

The watchdog restarts the chip unless a second completes at least every 4 s, so a hung bus or a
failed filter leads to a fresh start rather than a silent monitor.

### Try it without a board

The same binary built for your computer runs the monitor over the recorded drive, with a simulated
INA226 that rounds to the real one's resolution:

```bash
cargo run --release -p estimate-battery-monitor
```

`--silent 3000 3060` disconnects the sensor for a minute:

```text
soc 0.4595 +/- 0.0016 nis 0.33
soc 0.4593 +/- 0.0016 nis 0.02
soc 0.4592 +/- 0.0016 no reading for 1 s
soc 0.4591 +/- 0.0016 no reading for 2 s
...
soc 0.4537 +/- 0.0025 no reading for 60 s
soc 0.4536 +/- 0.0025 no reading for 61 s
soc 0.4523 +/- 0.0023 nis 1.43
soc 0.4516 +/- 0.0022 nis 0.57
```

To run the firmware image itself, use [Renode](https://renode.io), which emulates the chip:

```bash
just renode
```

It boots the same file that you would flash, with an emulated INA226 on the I2C bus, and checks
three things:

```text
drive: the firmware matches the host on all 7200 seconds
silent: the firmware matches the host on all 400 seconds
watchdog: the firmware restarted and reported again
```

The first is the whole recorded drive, two hours in about ten seconds. In the second the sensor
stops answering for a minute. In the third the chip's timer stops, so the monitor never wakes, and
the watchdog restarts it.

### Wire it

| INA226 | Connect to |
|---|---|
| VCC, GND | 3V3 and GND on the Nucleo |
| SCL, SDA | D15 and D14 (PB8 and PB9), with pull-up resistors, which most breakout boards include |
| A0, A1 | GND, for address `0x40` |
| IN+ | The battery's positive terminal |
| IN− | The load's positive terminal, with the 10 mΩ shunt between IN+ and IN− |
| VBUS | The battery's positive terminal |

The battery's negative terminal joins the load's and the Nucleo's GND. Discharge then reads as
positive, as the model expects. Many breakout boards come with a 100 mΩ shunt, which reads only up
to 0.8 A: replace it, or change `SHUNT_RESISTANCE` to match.

### Build and flash it

1. Install [probe-rs](https://probe.rs/docs/getting-started/installation), and on Linux its
   [udev rules](https://probe.rs/docs/getting-started/probe-setup). `just doctor` lists the tools
   you have. Connect the board and check that its probe is listed:

    ```bash
    probe-rs list
    ```

2. Build:

    ```bash
    cargo build --profile firmware -p estimate-battery-monitor --target thumbv7em-none-eabihf
    ```

3. Flash. This replaces whatever program is on the board:

    ```bash
    probe-rs download --chip STM32F446RETx target/thumbv7em-none-eabihf/firmware/estimate-battery-monitor
    ```

    ```bash
    probe-rs reset --chip STM32F446RETx
    ```

4. Open the board's serial port at 115200 baud. On Linux it is usually `/dev/ttyACM0`:

    ```bash
    stty -F /dev/ttyACM0 115200 raw && cat /dev/ttyACM0
    ```

    You should see one `soc` line a second. `no reading` means that the sensor does not answer:
    check SCL, SDA and the address. A NIS that stays far above 1 means that the model does not fit
    your battery.

The firmware takes 31 KB of flash and 496 bytes of static RAM. The filter lives in that RAM, inside
Embassy's task.

### Make it yours

- **Your cell:** `Cell::nmc_3ah` describes this example's cell. Measure your own OCV curve,
  resistances and capacity, or the estimate will be confidently wrong.
- **Your shunt:** `SHUNT_RESISTANCE`. Its tolerance scales the current directly.
- **Another STM32:** its feature name in `Cargo.toml`, its memory in `memory.x`, and its pins in
  `main.rs`. The driver and the monitor stay as they are.
- **Next steps:** save the estimate before power-off, sleep more deeply between samples, or track
  the cell's aging with [the augmented model](#the-augmented-model).

## Results

### The EKF on the desktop (v0.1)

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
the bias, by augmenting the state as [the parameter-tracking variant](#parameter-tracking) does
with $R_0$ and the capacity.

#### `f32` against `f64`

Over 100 runs of 7200 samples, the `f32` and `f64` estimates never differ by more than
$7 \times 10^{-7}$ in SoC, a thousandth of the filter's own standard deviation, and their NEES
agree to three decimals. Single precision costs this filter nothing measurable. The state is two
numbers near 1 and a covariance near $10^{-6}$, all well inside `f32`'s range, and the Joseph-form
covariance update keeps $P$ symmetric and positive.

### The UKF in the flat region

With the defaults (seed 34, 100 runs, 7200 samples) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF              0.0016   1.954 [1.627, 2.411]  93.1%        1.006 [0.742, 1.296]  94.5%       0.11
UKF              0.0006   1.828 [1.627, 2.411]  91.9%        0.998 [0.742, 1.296]  94.9%       0.20
UKF f32          0.0006   1.827 [1.627, 2.411]  91.6%        0.998 [0.742, 1.296]  94.9%       0.21
true SoC between 31.3% and 48.0%; the flat region is 30% to 50%
first 60 s:
  EKF      NEES   12.374 (  0.0% in)
  UKF      NEES    1.081 (  0.0% in)
  UKF f32  NEES    1.081 (  0.0% in)
after 60 s:
  EKF      NEES    1.866 ( 93.8% in), NIS 0.998 (94.9% in), SoC RMSE 0.036%, largest 0.713%
  UKF      NEES    1.835 ( 92.7% in), NIS 0.998 (94.9% in), SoC RMSE 0.033%, largest 0.480%
  UKF f32  NEES    1.833 ( 92.3% in), NIS 0.998 (94.9% in), SoC RMSE 0.033%, largest 0.480%
EKF after 180 s: NEES 1.850 (94.7% in)
within 1% of the true SoC for good after:
  EKF      25 s (median over runs), 43 s at worst
  UKF      2 s (median over runs), 15 s at worst
  UKF f32  2 s (median over runs), 15 s at worst
f32 and f64 UKF SoC estimates differ by at most 1.53e-5
```

![Run 0: the true SoC, the EKF and the UKF over the hybrid cycle](figures/battery_ukf_soc.svg)

Once they have converged, the two filters cannot be told apart. After the first minute their mean
NEES is 1.87 and 1.84, both inside the bounds, and their SoC RMSE is 0.036% and 0.033%. With the
SoC known to a tenth of a percent, the OCV curve is a straight line across the UKF's sigma points,
and the unscented transform gives what the linearization does. The flat region costs both filters
the same: the voltage says little about SoC there, for either of them.

![Run 0: SoC error of both filters, with their 3σ envelopes, after the first minute](figures/battery_ukf_error.svg)

The difference is in the first seconds, while the guess is 20% off:

![Run 0: SoC error and 3σ envelope of both filters over the first two minutes](figures/battery_ukf_convergence.svg)

The EKF linearizes the OCV curve at its guess of 60%, where the curve is steeper than at the true
40%. It takes the slope there for the slope everywhere, so it believes the first voltage reading
pins the SoC down: in run 0 its first update lands at 45.8% with a standard deviation of 0.72%, 5.8%
off, eight of its own standard deviations. It then creeps in over tens of seconds, and its NIS of 16
on the next readings flags what is wrong. The UKF's first sigma points lie 42% either side of the
guess, across most of the curve, so it sees the slope averaged over everything it thinks possible.
Its first update lands at 42.7% with a standard deviation of 10.3%, 2.7% off, and the second at
39.3%, 0.7% off. Over the 100 runs the UKF is within 1% of the truth for good after 2 s at the
median and 15 s at worst, and the EKF after 25 s and 43 s.

![Run-averaged NEES of both filters over the first ten minutes](figures/battery_ukf_nees.svg)

The NEES shows the same thing over all the runs. Over the first minute the EKF's mean NEES is 12.4:
it is overconfident until about two and a half minutes in, when it rejoins the bounds. The UKF's is
1.08, below the bounds: it is cautious while it converges, and joins the bounds from below. Being
cautious is the safe side to err on. The example checks the UKF's mean NEES over the whole run and
the EKF's from three minutes on.

The UKF costs about twice the EKF's time per step on the desktop, and three and a half times its
instructions on the microcontroller. The `f32` UKF stays within $1.5 \times 10^{-5}$ of the `f64`
one. That is more than the v0.1 EKF's $7 \times 10^{-7}$, but well below the filter's own standard
deviation.

### Parameter tracking

With the defaults (seed 34, 100 runs, 61,200 samples) and `--release`:

```text
filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step
EKF aug.         0.0024   4.107 [3.465, 4.573]  51.8%        0.986 [0.742, 1.296]  94.9%       0.19
UKF aug.         0.0021   4.065 [3.465, 4.573]  52.0%        0.985 [0.742, 1.296]  95.0%       0.40
UKF aug. f32     0.0021   4.064 [3.465, 4.573]  52.0%        0.985 [0.742, 1.296]  95.0%       0.32
EKF datasheet    0.0429  1260.523 [1.627, 2.411]   0.1%      5.355 [0.742, 1.296]  12.0%       0.11
run 0: 12 cycles in 17.0 h; capacity 2.892 Ah to 2.313 Ah, R0 27.7 mΩ to 41.5 mΩ
after 60 s:
  EKF aug.       NEES  4.065 (51.8% in), NIS 0.985 (95.0% in), RMSE: SoC 0.203%, R0 0.248 mΩ, capacity 1.22%
  UKF aug.       NEES  4.066 (52.0% in), NIS 0.984 (95.0% in), RMSE: SoC 0.203%, R0 0.247 mΩ, capacity 1.23%
  UKF aug. f32   NEES  4.066 (52.0% in), NIS 0.984 (95.0% in), RMSE: SoC 0.203%, R0 0.247 mΩ, capacity 1.23%
  EKF datasheet  NEES 1261.5 ( 0.1% in), NIS 5.356 (12.0% in), RMSE: SoC 4.287%, largest 25.880%
at the end of the run, RMS over runs:
  EKF aug.       capacity 1.38%, R0 0.241 mΩ
  UKF aug.       capacity 1.39%, R0 0.241 mΩ
  UKF aug. f32   capacity 1.39%, R0 0.241 mΩ
f32 and f64 augmented UKF differ by at most 3.04e-6 in SoC and 1.49e-5 in capacity
```

The harness rows judge each filter against its own state: four dimensions for the augmented
filters, two for the datasheet one.

![Run 0: estimated capacity with its 3σ envelope, against the truth and the datasheet](figures/battery_aging_capacity.svg)

![Run 0: estimated R0 with its 3σ envelope, against the truth and the datasheet](figures/battery_aging_resistance.svg)

Run 0's cell starts at 2.89 Ah and 27.7 mΩ, off the datasheet's 3 Ah and 30 mΩ, and ends at 2.31 Ah
and 41.5 mΩ. The augmented filters find $R_0$ within minutes and the capacity within the first
cycle, and follow both as they move. After the first minute their RMS error over all runs is 1.2% in
the capacity and 0.25 mΩ in $R_0$, under 1% of it. At the end of the run it is 1.4% and 0.24 mΩ.

![Run 0: capacity and R0 error, as a percentage of the true value, with their 3σ envelopes](figures/battery_aging_error.svg)

In run 0 the capacity estimate trails the fade by about 1%. A random walk expects no change, so a
filter built on one lags a steady trend, by an amount set by how far the walk lets the parameter
move per step against how much each cycle reveals about it. The lag stays inside the $\pm 3\sigma$
envelope. The $R_0$ envelope is a sawtooth. It widens through the constant-current charge and the
rests, when the current does not change and nothing separates $R_0$ from the OCV, and snaps back on
the drive cycle, whose every change of current is a step in voltage of $R_0 \Delta I$.

![Run 0: SoC error of the augmented UKF and of the EKF that believes the datasheet](figures/battery_aging_soc.svg)

The v0.1 filter, which believes the datasheet, is the baseline. Its model of the cell is wrong from
the start and grows worse every hour. With the capacity too large, it under-counts how far each half
cycle moves the SoC. The voltage, read through the wrong $R_0$, pulls it back only part of the way.
Its SoC error swings with the cycles and grows with the wear, to 8% in run 0 and 26% in the worst
run, and its NEES is above 1000. Its NIS shows the trouble without the truth: 5.4 on average, inside
the bounds on 12% of steps. The augmented filters keep the SoC within 0.2% RMS, close to the 0.18%
of the v0.1 example, where the parameters are known.

The augmented filters' NEES is inside its bounds on average, but on only half of the steps, for the
same reason as in v0.1: the 20 mA bias is the same in every run, so its effect does not average
out over the runs ([the bias and $Q_0$](#the-bias-and-q_0)). The NIS stays at 0.985, with 95% of
steps inside.

The EKF and the UKF agree closely on the augmented state as well. The process is bilinear and the
OCV curve is close to linear across the sigma points once the SoC has converged, so the UKF has
nothing to add. It costs twice the time on the desktop and 2.4 times the instructions on the
microcontroller. The `f32` UKF stays within $3 \times 10^{-6}$ of the `f64` one in SoC and $1.5
\times 10^{-5}$ in relative capacity, although $c$ is near $10^{-4}$ and its variance near
$10^{-12}$: both are well inside `f32`'s range.

### On the microcontroller

The firmware, built with `--profile firmware` (`opt-level = "s"`, fat LTO), on QEMU's MPS2 AN386
in CI, replays run 0 of the v0.1 desktop example through all four estimators:

```text
estimate-battery firmware: SoC estimators in f32 on a Cortex-M4F
row ekf 0 0.9745041 0.007221371
row ekf 60 0.89950776 0.0009969762
...
row ekf 7140 0.18428928 0.0011029842
ekf: samples 7200
ekf: settled from sample 30: SoC RMSE 0.1724%, largest error 0.4359%
ekf: final SoC 0.1869 +/- 0.0011, true 0.1861
ekf: estimator state 248 bytes
row ukf 0 0.85209 0.10292851
row ukf 60 0.90036297 0.0009987598
...
row ukf 7140 0.18428738 0.0011029058
ukf: samples 7200
ukf: settled from sample 30: SoC RMSE 0.1725%, largest error 0.4364%
ukf: final SoC 0.1869 +/- 0.0011, true 0.1861
ukf: estimator state 264 bytes
row aging-ekf 0 0.9728153 0.02139561 0.029581672 3
row aging-ekf 60 0.90022385 0.0010881204 0.029112063 2.9696774
...
row aging-ekf 7140 0.18438265 0.0011625865 0.030034112 3.0121012
aging-ekf: samples 7200
aging-ekf: settled from sample 30: SoC RMSE 0.1767%, largest error 0.4525%
aging-ekf: final SoC 0.1869 +/- 0.0011, true 0.1861; R0 30.02 mOhm, capacity 3.013 Ah
aging-ekf: estimator state 344 bytes
row aging-ukf 0 0.84164155 0.026738832 0.02983129 3
row aging-ukf 60 0.8999097 0.0010830894 0.03062149 2.9914749
...
row aging-ukf 7140 0.18438059 0.0011624065 0.03003412 3.0120685
aging-ukf: samples 7200
aging-ukf: settled from sample 30: SoC RMSE 0.1813%, largest error 0.4529%
aging-ukf: final SoC 0.1869 +/- 0.0011, true 0.1861; R0 30.02 mOhm, capacity 3.013 Ah
aging-ukf: estimator state 360 bytes
SysTick: 500000 ticks for the delay loop
ekf: 254021 ticks for 7200 steps, instructions per step (QEMU -icount): 1411
ukf: 887207 ticks for 7200 steps, instructions per step (QEMU -icount): 4929
aging-ekf: 1407295 ticks for 7200 steps, instructions per step (QEMU -icount): 7818
aging-ukf: 3404382 ticks for 7200 steps, instructions per step (QEMU -icount): 18913
```

and the host's replay of the same recording, compared row by row:

```text
target matches host on 480 rows: largest difference 0.0e0 (tolerance 1e-5)
```

The Cortex-M4F and the desktop agree exactly, for every estimator. Both do IEEE single-precision
arithmetic, Rust does not fuse or reorder floating-point operations, and with `estimate` built
without std both use the same `libm` for `exp` and `sqrt`. The CI job's tolerance of $10^{-5}$,
relative where a value exceeds 1, leaves room for a different math library, but none is used here.
The EKF's RMSE is a little lower than the Monte Carlo's 0.18%, because this is one run, run 0,
rather than an average over 100.

The recording starts at 90% from a guess of 60%. The first row shows the flat-region story again
from the other side: the EKF's first update overshoots to 97.5% with a standard deviation of
0.7%, and the UKF's lands at 85.2% with 10.3%. By the second row, a minute in, all four are within
0.2% of the truth. This cell does not age, and the augmented filters end at 30.02 mΩ and
3.013 Ah, against the true 30 mΩ and 3 Ah. Estimating two more quantities costs them a little SoC
accuracy: an RMSE of 0.177% and 0.181%, against 0.172%.

#### Footprint

Each estimator built alone with `just firmware-footprint`, and all four as CI builds them:

| Build | Flash | `.text` | `.rodata` | Estimator state |
|---|---|---|---|---|
| EKF | 121,160 | 28,588 | 91,548 | 248 |
| UKF | 123,656 | 30,748 | 91,884 | 264 |
| Augmented EKF | 130,432 | 37,516 | 91,892 | 344 |
| Augmented UKF | 130,400 | 37,484 | 91,892 | 360 |
| All four (CI) | 139,640 | 46,724 | 91,892 | |

Sizes are in bytes. Flash is `.vector_table` (1,024) + `.text` + `.rodata`, with no `.data`, and
includes the 86,400-byte recording: 7200 samples of three `f32`. Static RAM is the 4 bytes of
`.bss` in every build, with no heap. The estimator lives on the stack: the cell and its OCV table,
the process, and the filter's mean and covariance.

The UKF adds 2.2 KB of code to the EKF's. The augmented state adds about 9 KB under either filter,
and the augmented UKF is no bigger than the augmented EKF. The UKF needs no Jacobians, and the EKF
on four states needs no sigma points or Cholesky factor, so each leaves out code the other carries.

Without the recording, the EKF's build is 35 KB of flash. Most of the code is the report rather
than the filter. Float-to-decimal formatting is about 14 KB, other formatting 3.5 KB, and software
`f64` for the summary statistics 4 KB. The filter, the replay loop and their math, `libm`'s `exp`
and `sqrt` among it, are about 6 KB. A product would log the estimate as a fixed-point integer, not
print it with `{}`, and would lose most of the rest.

#### Cost per step

QEMU does not model the Cortex-M4's pipeline, so it cannot count cycles. With `-icount shift=0`,
though, its clock advances by a fixed amount per instruction executed. The firmware times each
replay with SysTick, then times `cortex_m::asm::delay(10_000_000)`, a loop of 10 million iterations
of two instructions. The ratio gives instructions per filter step: one update, one prediction, and
the copy of the filter that makes a failed step leave it unchanged.

| Estimator | Instructions per step | Against the EKF |
|---|---|---|
| EKF | 1,411 | 1 |
| UKF | 4,929 | 3.5 |
| Augmented EKF | 7,818 | 5.5 |
| Augmented UKF | 18,913 | 13.4 |

The UKF pushes five sigma points (nine on the augmented state) through the process and the
measurement, and factors the covariance to make them; the EKF evaluates each model and its
Jacobian once. v0.1's binary, which held the EKF alone, measured 1,358 instructions for the same
step code. SysTick ticks once per 40 instructions here, and the replay around the step compiles
differently in a binary that holds four estimators.

Most Cortex-M4 instructions take one or two cycles, so even the augmented UKF should take about
20,000 to 40,000 cycles per step on hardware: one or two milliseconds at 20 MHz, against a
one-second sample period. On hardware the same SysTick measurement counts cycles, but the delay
loop no longer runs at one instruction per cycle, so its calibration would need replacing.

## References

- G. L. Plett. "Extended Kalman filtering for battery management systems of LiPB-based HEV
  battery packs. Part 2: Modeling and identification." *Journal of Power Sources* 134(2), 2004.
- G. L. Plett. "Extended Kalman filtering for battery management systems of LiPB-based HEV
  battery packs. Part 3: State and parameter estimation." *Journal of Power Sources* 134(2), 2004.
- G. L. Plett. "Sigma-point Kalman filtering for battery management systems of LiPB-based HEV
  battery packs. Part 1: Introduction and state estimation." *Journal of Power Sources* 161(2),
  2006.
- G. L. Plett. *Battery Management Systems, Volume II: Equivalent-Circuit Methods.* Artech House,
  2015.
