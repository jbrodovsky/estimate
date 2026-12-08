# Models

Models own $f$, $h$ and the noise; they never see a filter. Base traits carry only types, with the
state as a type parameter (`ProcessModel<X> { type Input }`, `MeasurementModel<X> { type Z }`), so
one model type can serve several state types. Capabilities layer on top, and each filter's `impl`
names only the ones it needs, so a model works with every filter whose requirements it meets.

Time enters through `Input`: a model that needs $\Delta t$ takes it there. The measurement `Z` of a
Gaussian measurement is itself a manifold, so the innovation is $z \boxminus h(x)$ and a bearing on
SO(2) wraps correctly.

```rust
impl ProcessModel<Vector2<f64>> for ConstantVelocity { type Input = f64; } // Δt
impl GaussianProcess<Vector2<f64>> for ConstantVelocity {
    fn transition(&self, state: &Vector2<f64>, dt: &f64) -> Vector2<f64> { /* x' = [p + v Δt, v] */ }
    fn process_noise(&self, state: &Vector2<f64>, dt: &f64) -> Matrix2<f64> { /* Q(Δt) */ }
}
impl LinearizeProcess<Vector2<f64>> for ConstantVelocity {} // finite-difference F
```

`transition` ($f$), `observe` ($h$), `process_noise` ($Q$) and `measurement_noise` ($R$) return
plain values; filters check them for NaN and $\pm\infty$. Only
linearization returns `Result`, so a model that breaks at the evaluation points is reported as
`FilterError::NonFinite` rather than producing a NaN Jacobian.

| Capability             | Provides                          | Required by          |
|------------------------|-----------------------------------|----------------------|
| `GaussianProcess`      | $f(x, u)$, $Q(x, u)$              | KF, EKF, UKF, IF     |
| `SampleProcess`        | $x' \sim p(\cdot \mid x, u)$      | PF, RBPF, EnKF       |
| `TransitionDensity`    | $\log p(x' \mid x, u)$            | Histogram            |
| `GaussianMeasurement`  | $h(x)$, $R(x)$                    | KF, EKF, UKF, IF, EnKF |
| `Likelihood`           | $\log p(z \mid x)$                | PF, Histogram, RBPF  |
| `LinearizeProcess`     | $F = \partial f / \partial\delta$ | EKF, IF              |
| `LinearizeMeasurement` | $H = \partial h / \partial\delta$ | EKF, IF              |

Gaussian models get the sampling and likelihood capabilities for free, so a model written for the
EKF runs unchanged in a particle filter:

- every `GaussianProcess` is a `SampleProcess`: $x' = f(x, u) \boxplus L \xi$ with
  $L L^\top = Q$ and $\xi \sim \mathcal{N}(0, I)$ ($Q$ may be rank-deficient);
- every `GaussianMeasurement` is a `Likelihood`, through the residual $r = z \boxminus h(x)$:
  $\log p(z \mid x) = -\tfrac{1}{2}\left(r^\top R^{-1} r + \log \lvert 2\pi R \rvert\right)$.

There is no blanket `TransitionDensity`: on a manifold, the tangent Gaussian at
$x' \boxminus f(x, u)$ ignores the Jacobian of $\boxplus$, so it is only an approximation of the
density. A non-Gaussian model (counts, discrete modes, heavy tails) implements `SampleProcess`,
`TransitionDensity` and `Likelihood` directly. Densities are always in log space.

Sampling takes the caller's random number generator (`rand_core::Rng`, re-exported as
`estimate::rand_core`); the core never constructs one, so it stays `no_std` and runs are
reproducible from a seed.

## Jacobians

Jacobians are taken with respect to the tangent perturbation at zero:

$$
F = \left.\frac{\partial \left[ f(x \boxplus \delta, u) \boxminus f(x, u) \right]}{\partial \delta}\right|_{\delta = 0}
$$

The linearization traits default to central finite differences of this definition, with an
absolute tangent step $\epsilon = \varepsilon^{1/3}$ ($6 \times 10^{-6}$ in `f64`). Override
`transition_jacobian` ($F$) / `observation_jacobian` ($H$) to supply an analytic Jacobian, which you should do for states whose
tangent coordinates are far from order one.
