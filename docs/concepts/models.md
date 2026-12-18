# Models

A model is your description of the problem: how the state moves, what the sensors read, and how
noisy each is. A filter is an algorithm that turns models and measurements into an estimate. In
`estimate` the two are separate. You write the models once, and every filter that can use them
will.

This page explains what a model is made of, why it is declared in two layers, and shows the code
for each piece. The code is compiled and tested in CI (`estimate/tests/models_guide.rs` and
`models_guide_dynamic.rs`), so it is always current.

## What a filter needs to be told

Every estimation problem in this crate has the same two parts. A **process model** says how the
state $x$ gets from one step to the next, given an input $u$ and some random disturbance $w$. A
**measurement model** says what a sensor reads, $z$, when the state is $x$, with its own noise $v$:

$$
x_k = f(x_{k-1}, u_k) + w_k, \qquad z_k = h(x_k) + v_k .
$$

Written as probabilities, those are the transition density $p(x_k \mid x_{k-1}, u_k)$ and the
likelihood $p(z_k \mid x_k)$, and they are exactly the two terms in the
[Bayes recursion](bayesian-estimation.md):

$$
\begin{aligned}
\text{predict:}\quad & p(x_k \mid z_{1:k-1}) = \int \underbrace{p(x_k \mid x_{k-1}, u_k)}_{\text{process model}}\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1} \\
\text{update:}\quad  & p(x_k \mid z_{1:k}) \propto \underbrace{p(z_k \mid x_k)}_{\text{measurement model}}\, p(x_k \mid z_{1:k-1})
\end{aligned}
$$

No filter evaluates those densities in full. Each one asks a narrower question:

| Filter | What it asks the process model | What it asks the measurement model |
|---|---|---|
| Kalman filter (KF, EKF) | the mean $f(x, u)$, the covariance $Q$, and the slope $F$ | the mean $h(x)$, the covariance $R$, and the slope $H$ |
| Unscented KF | $f(x, u)$ and $Q$ | $h(x)$ and $R$ |
| Particle filter | one random draw of $x_k$ | the number $\log p(z_k \mid x_k)$ |
| Histogram filter | the number $\log p(x_k \mid x_{k-1}, u_k)$ | the number $\log p(z_k \mid x_k)$ |

That table is the design of the model traits.

## Two layers

A model is declared in two layers, each a set of traits you implement for your own struct.

**Layer 1, the base trait, says what the model is.** `ProcessModel<X>` names the state type `X`
and the input type. `MeasurementModel<X>` names the state type and the measurement type. Neither
has any methods:

```rust
--8<-- "estimate/tests/models_guide.rs:process_base"
```

The struct holds the model's parameters. The state is the trait's type parameter, here a
`Vector2<f64>` of angle and angular rate. Time is not special: a model that needs $\Delta t$ takes
it as its `Input`, and a model with a control input takes that instead (or a struct of both).

**Layer 2, the capability traits, says what the model can compute.** Each capability answers one
of the questions in the table above:

| Capability             | Answers                                             | Asked by               |
|------------------------|-----------------------------------------------------|------------------------|
| `GaussianProcess`      | $f(x, u)$ and $Q(x, u)$                             | KF, EKF, UKF, IF       |
| `LinearizeProcess`     | $F = \partial f / \partial\delta$                   | EKF, IF                |
| `SampleProcess`        | a draw $x' \sim p(\cdot \mid x, u)$                 | PF, RBPF, EnKF         |
| `TransitionDensity`    | $\log p(x' \mid x, u)$                              | Histogram              |
| `GaussianMeasurement`  | $h(x)$ and $R(x)$                                   | KF, EKF, UKF, IF, EnKF |
| `LinearizeMeasurement` | $H = \partial h / \partial\delta$                   | EKF, IF                |
| `Likelihood`           | $\log p(z \mid x)$                                  | PF, Histogram, RBPF    |

You implement the capabilities your problem has, and each filter's `predict` and `update` accept
any model with the capabilities that filter needs.

### Why split it this way

The obvious alternative is one big `Model` trait with every method on it. That does not work,
because the capabilities are not all available for every problem:

- **Some models have no $Q$ or $R$.** A count of new infections is binomial, and a sensor that
  sometimes returns garbage has a two-part density. Neither is "a mean plus Gaussian noise", so
  there is nothing correct to return from `process_noise` or `measurement_noise`. Such a model
  can still say how to draw a sample, or what its density is.
- **Some models have no Jacobian.** A state that is one of three machine conditions cannot be
  differentiated.
- **Some densities are hard to write down.** Drawing a sample from a simulator is easy; its
  transition density may have no closed form.

With one trait, those models would have to fill in methods with placeholders that fail at run
time. With capabilities, a model implements only what is true of it, and handing it to a filter
that needs more is a compile error.

The base traits are kept apart from the capabilities for three reasons:

- **Every capability must agree on the types.** `Input` and `Z` are declared once, and
  `GaussianProcess`, `SampleProcess` and the rest all inherit them. A model cannot be Gaussian in
  one measurement type and have a likelihood in another by accident.
- **The filter traits need something to name.** `Predict<P>` and `Update<H>` are written against
  `ProcessModel` and `MeasurementModel`; each filter then adds the capability it needs. That is
  how one `predict` method name serves every filter family.
- **The base traits put no demands on the state.** A Gaussian filter needs the state to be a
  [manifold](manifolds.md); a histogram filter's state is a cell index, which is not one. The
  requirement comes in with the capability, not before.

The state is a type parameter (`ProcessModel<X>`, not an associated type) so that one model struct
can serve several state types. The [navigation example](../examples/navigation.md) uses this to
run the same odometry model on a pose with a proper heading and on a plain 3-vector.

## A Gaussian model

From here on, code that depends on how the state is stored is shown twice. The **Fixed size** tab
is the default, with stack-allocated `Vector2<f64>` states that work under `no_std`. The
**Dynamic** tab is the same model on heap-allocated `DVector<f64>` states.
[Fixed and dynamic dimensions](#fixed-and-dynamic-dimensions) says when to choose which.

Most models are a function plus Gaussian noise. For those, implement `GaussianProcess`: the
function $f$ as `transition` and the noise covariance $Q$ as `process_noise`. The pendulum's
motion over a short step $\Delta t$ is

$$
\begin{bmatrix} \theta \\ \omega \end{bmatrix}_k =
\begin{bmatrix} \theta + \omega\, \Delta t \\ \omega - \tfrac{g}{L} \sin\theta\, \Delta t \end{bmatrix}_{k-1} + w_k,
\qquad w_k \sim \mathcal{N}(0, Q),
$$

and the code is the equation:

=== "Fixed size (embedded)"

    ```rust
    --8<-- "estimate/tests/models_guide.rs:gaussian_process"
    ```

=== "Dynamic (OS)"

    ```rust
    --8<-- "estimate/tests/models_guide_dynamic.rs:gaussian_process"
    ```

The measurement side has the same shape. Layer 1 names the measurement type; layer 2,
`GaussianMeasurement`, gives $h$ as `observe` and $R$ as `measurement_noise`:

=== "Fixed size (embedded)"

    ```rust
    --8<-- "estimate/tests/models_guide.rs:gaussian_measurement"
    ```

=== "Dynamic (OS)"

    ```rust
    --8<-- "estimate/tests/models_guide_dynamic.rs:gaussian_measurement"
    ```

Things to notice:

- **The model never adds the noise.** `transition` and `observe` return the noise-free value, and
  the noise is described by its covariance. The filter decides what to do with it.
- **The methods return plain values**, not `Result`. Filters check what comes back for NaN and
  $\pm\infty$ and report `FilterError::NonFinite`.
- **$Q$ and $R$ may depend on the state and input.** Here $Q$ grows with $\Delta t$.
- **The measurement type is a manifold too.** The innovation is computed as $z \boxminus h(x)$, so
  a bearing measured as an `So2` wraps correctly. For a vector, $\boxminus$ is subtraction. The
  [tracking example](../examples/tracking.md) shows a range and bearing.

For a model whose $F$, $B$, $Q$ (or $H$, $R$) are fixed matrices, `model::LinearProcess` and
`model::LinearMeasurement` implement all of this for you from the matrices.

## Jacobians for the EKF

The EKF linearizes: it needs $F$ and $H$, the slopes of $f$ and $h$ at the current estimate.
Those are separate capabilities, `LinearizeProcess` and `LinearizeMeasurement`, because the UKF
and the particle filter never ask for them. Each has one method with a default, so an empty impl
is enough to get a working EKF:

```rust
--8<-- "estimate/tests/models_guide.rs:linearize_process"
```

The default takes central finite differences. When the derivative is easy, override the method
with the exact one:

=== "Fixed size (embedded)"

    ```rust
    --8<-- "estimate/tests/models_guide.rs:linearize_measurement"
    ```

=== "Dynamic (OS)"

    ```rust
    --8<-- "estimate/tests/models_guide_dynamic.rs:linearize_measurement"
    ```

Only linearization returns `Result`, so a model that breaks at the evaluation points is reported
as `FilterError::NonFinite` rather than producing a NaN Jacobian.

Jacobians are taken with respect to the tangent perturbation at zero:

$$
F = \left.\frac{\partial \left[ f(x \boxplus \delta, u) \boxminus f(x, u) \right]}{\partial \delta}\right|_{\delta = 0},
\qquad
H = \left.\frac{\partial \left[ h(x \boxplus \delta) \boxminus h(x) \right]}{\partial \delta}\right|_{\delta = 0}
$$

For vector states and measurements, that is the ordinary $\partial f / \partial x$ and
$\partial h / \partial x$. The default uses an absolute tangent step $\epsilon = \varepsilon^{1/3}$
($6 \times 10^{-6}$ in `f64`), so supply an analytic Jacobian for states whose tangent coordinates
are far from order one. A good habit is to keep the default around in a test and check your
analytic Jacobian against it.

## One model, several filters

The pendulum and its sensor now run in several filters without another line of model code:

=== "Fixed size (embedded)"

    ```rust
    --8<-- "estimate/tests/models_guide.rs:three_filters"
    ```

=== "Dynamic (OS)"

    ```rust
    --8<-- "estimate/tests/models_guide_dynamic.rs:filters"
    ```

The EKF and UKF take the models because they are Gaussian. The particle filter takes them because
Gaussian models get the sampling and likelihood capabilities for free:

- every `GaussianProcess` is a `SampleProcess`: $x' = f(x, u) \boxplus L \xi$ with
  $L L^\top = Q$ and $\xi \sim \mathcal{N}(0, I)$ ($Q$ may be rank-deficient);
- every `GaussianMeasurement` is a `Likelihood`, through the residual $r = z \boxminus h(x)$:
  $\log p(z \mid x) = -\tfrac{1}{2}\left(r^\top R^{-1} r + \log \lvert 2\pi R \rvert\right)$.

So the usual path is to write the Gaussian capabilities and let the library derive the others.
Swapping the filter is then a change of one type, which is what the
[examples](../examples/index.md) do to compare filters on the same problem.

## When the noise is not Gaussian

Now give the sensor a fault: one reading in twenty is garbage, uniform over the sensor's span.
No covariance $R$ describes that. The density is still easy to write, so the model implements
`Likelihood` directly:

```rust
--8<-- "estimate/tests/models_guide.rs:likelihood"
```

The same goes for the process. A pendulum that is occasionally bumped has no $Q$, but drawing its
next state is a few lines. `sample` takes the caller's random number generator
(`rand_core::Rng`, re-exported as `estimate::rand_core`); the core never constructs one, so it
stays `no_std` and runs are reproducible from a seed:

```rust
--8<-- "estimate/tests/models_guide.rs:sample"
```

These two models run in a particle filter, which needs exactly `SampleProcess` and `Likelihood`:

```rust
--8<-- "estimate/tests/models_guide.rs:non_gaussian"
```

The third direct capability is `TransitionDensity`, $\log p(x' \mid x, u)$, which the histogram
filter needs because it sums over every pair of cells. There is no blanket `TransitionDensity` for
Gaussian models: on a manifold, the tangent Gaussian at $x' \boxminus f(x, u)$ ignores the Jacobian
of $\boxplus$, so it is only an approximation of the density. The
[machine health example](../examples/machine-health.md) writes one for a three-state machine.

Densities are always in log space, because products of many small likelihoods underflow.

## Fixed and dynamic dimensions

The **Fixed size** tabs are the default to reach for. The state is a `Vector2<f64>`, its
covariance a `Matrix2<f64>`, and both live on the stack. The sizes are part of the types, so a
matrix of the wrong shape does not compile, nothing is allocated while the filter runs, and the
code works under `no_std` on a microcontroller. Every worked example has a fixed-size version
except where its size is a run-time option.

The **Dynamic** tabs use nalgebra's `DVector<f64>` and `DMatrix<f64>`, which are heap-allocated
and need the `alloc` feature (on by default). Nothing about the traits changes: the state type
parameter is `DVector<f64>`, and the model sizes what it returns at run time.

| | Fixed (`Const<N>`) | Dynamic (`Dyn`) |
|---|---|---|
| State and covariance types | `SVector<f64, N>` (`Vector2`, `Vector4`, ...), `SMatrix<f64, N, N>` | `DVector<f64>`, `DMatrix<f64>` |
| Filter type | `Ekf<Vector2<f64>>`, `Ukf<Vector2<f64>>` | `EkfDyn`, `Ukf<DVector<f64>>` |
| Size is known | at compile time | when the prior is built |
| Storage | stack | heap; needs `alloc` |
| Reading a component | `state.x`, `state.y` | a slice pattern or a matrix product |
| A wrongly sized vector or matrix | does not compile | an error at run time (`FilterError::DimensionMismatch`, or `NonFinite` from a model that returns NaN) |
| Runs without an allocator (`no_std`) | yes | no |

For the pendulum, the dynamic version buys nothing: its state always has two entries, and the
dynamic model has to check that for itself. Dynamic sizes earn their place when the size really is
a run-time value: the number of coefficients in a fit, the number of landmarks in a map, a grid
whose resolution is a command-line option. Here the state is the coefficients of a polynomial
whose degree the caller chooses, and each measurement is one sample of it:

```rust
--8<-- "estimate/tests/models_guide.rs:dynamic_models"
```

The prior fixes the size, and the same code fits a quadratic or a cubic:

```rust
--8<-- "estimate/tests/models_guide.rs:dynamic_filter"
```

The two can be mixed, as above: a dynamic state with a fixed-size measurement. A state of your own
can be dynamic too, by implementing [`Manifold`](manifolds.md) with `type Dim = Dyn` and returning
the size from `tangent_dim`.

A stream of different sensors does not need dynamic sizes. Call `update` once per reading, each
with its own fixed-size measurement model, as the
[navigation example](../examples/navigation.md) does with GNSS and a compass.

The [Lorenz-96 example](../examples/lorenz96.md) is the worked dynamic case: its dimension is a
command-line option, and it runs at 20, 40, 80 and 160 variables with the same model.

## Which traits do I write?

1. Write a struct holding the model's parameters.
2. Implement the base trait: `ProcessModel<X>` with `type Input`, or `MeasurementModel<X>` with
   `type Z`.
3. Add capabilities:

| Your model is | Implement | It then runs in |
|---|---|---|
| linear with fixed matrices | nothing: use `LinearProcess` / `LinearMeasurement` | every Gaussian and sampling filter |
| a function plus Gaussian noise | `GaussianProcess` / `GaussianMeasurement` | UKF, PF, EnKF |
| the same, and you want the EKF | plus `LinearizeProcess` / `LinearizeMeasurement` (empty, or with an analytic Jacobian) | KF/EKF, information filter |
| not Gaussian, but you can simulate it | `SampleProcess` | PF, EnKF |
| not Gaussian, but you know its density | `Likelihood` (measurement), `TransitionDensity` (process) | PF, histogram |
| on a grid or a finite set of states | `TransitionDensity` and `Likelihood` | histogram |

The worked [examples](../examples/index.md) each show their models' `impl` blocks in full.
