# Filters

Every filter in `estimate` approximates the same recursion, the Bayes filter (see
[Bayesian estimation](../concepts/bayesian-estimation.md)):

$$
\begin{aligned}
\text{predict:}\quad & p(x_k \mid z_{1:k-1}) = \int p(x_k \mid x_{k-1}, u_k)\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1} \\
\text{update:}\quad  & p(x_k \mid z_{1:k}) \propto p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})
\end{aligned}
$$

They differ in how they represent the belief and what they assume about the models. Each page
starts with that theory, then shows the implementation. Its code is compiled and tested in CI
(`estimate/tests/filters_guide.rs`), and is the body of a function that returns
`Result<(), FilterError>`.

| Filter | Belief | Assumes | Model capabilities |
|---|---|---|---|
| [Kalman filter (KF / EKF / ESKF)](kalman.md) | mean on $\mathcal{M}$, covariance in tangent space | Gaussian noise; linear or linearizable | `GaussianProcess` + `LinearizeProcess`, `GaussianMeasurement` + `LinearizeMeasurement` |
| [Unscented KF (UKF)](ukf.md) | mean and covariance, via sigma points | Gaussian noise; no Jacobians | `GaussianProcess`, `GaussianMeasurement` |
| [Information filter (IF / EIF)](information.md) | $Y = P^{-1}$, $y = P^{-1}x$ | as the KF, on $\mathbb{R}^n$ | as the KF |
| [Federated filter](federated.md) | a KF per group of sensors, and a master that sums them | as the KF | as the KF |
| [Particle filter (SIR)](particle.md) | weighted samples | can sample and evaluate a likelihood | `SampleProcess`, `Likelihood` |
| [Histogram / grid filter](histogram.md) | probability per cell | finite state set | `TransitionDensity`, `Likelihood` |
| [Ensemble KF (EnKF)](enkf.md) | ensemble of members | Gaussian update, large state | `SampleProcess`, `GaussianMeasurement` |
| [Rao-Blackwellized PF](rbpf.md) | particles, each with a KF | conditionally linear substructure | `ConditionallyLinearProcess`, `ConditionallyLinearMeasurement` |
| [RBPF with one covariance](rbpf.md#one-covariance-for-all-particles) | particles, each with a mean, and one covariance | the same, with matrices that do not depend on the particle | `SharedLinearProcess`, `SharedLinearMeasurement` |
| [Delayed measurements](fusion.md) | wraps any filter | measurements stamped with a past step | `fusion::Models` |

## Choosing one

- **Linear, Gaussian:** the [KF](kalman.md). It is exact.
- **Mildly nonlinear, Gaussian:** the [EKF](kalman.md) if Jacobians are easy, the [UKF](ukf.md) if
  not or if the EKF is overconfident. Both run on manifolds such as SO(3).
- **No prior, or many independent sensors to fuse:** the [information filter](information.md).
- **Sensors that can fail, and must not spoil the others:** the [federated filter](federated.md), with a
  [detector](federated.md#finding-the-faulty-one) that finds the one that has.
- **Estimates from other filters, which may share errors with yours:** [covariance
  intersection](kalman.md#estimates-from-another-filter), in the KF, EKF and UKF.
- **A recording that is over, or an answer that may come late:** the [smoother](kalman.md#looking-back-the-smoother),
  after a KF or EKF.
- **Multimodal or non-Gaussian, low dimension:** the [particle filter](particle.md), or the
  [histogram filter](histogram.md) if the state is discrete or fits on a grid.
- **Large state (hundreds or more), nonlinear dynamics:** the [EnKF](enkf.md).
- **A few hard dimensions plus a linear-Gaussian rest:** the [RBPF](rbpf.md).
- **Late or out-of-order measurements:** wrap any of the above with [Rollback or the delayed
  horizon](fusion.md).

Because models declare capabilities rather than target a filter, one model usually runs in several
filters unchanged: every Gaussian model is also a sampler and a likelihood. See
[Models](../concepts/models.md) and, for the shared `Predict` / `Update` traits and error handling,
[The filter interface](../concepts/filters.md).
