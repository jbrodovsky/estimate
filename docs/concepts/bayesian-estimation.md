# Bayesian State Estimation

Bayesian state estimation is an extrapolation of Bayes' theorem. Bayes' theorem provides a way to update the probability of a hypothesis given new evidence. In the context of state estimation, the hypothesis corresponds to the state of a system, and the evidence corresponds to measurements or observations.

Formally, let \(x\) represent the state of the system and \(z\) represent the measurements. Bayes' theorem states:

\[
P(x \mid z) = \frac{P(z \mid x) P(x)}{P(z)}
\]

Here:
- \(P(x \mid z)\) is the posterior probability of the state given the measurements.
- \(P(z \mid x)\) is the likelihood of the measurements given the state.
- \(P(x)\) is the prior probability of the state.
- \(P(z)\) is the marginal likelihood of the measurements.

Bayesian state estimation recursively updates the belief about the system's state as new measurements become available, combining prior knowledge with observed data to produce an updated posterior distribution.

In practice, this often involves two steps:
1. **Prediction:** Use a model of the system's dynamics to predict the state at the next time step, forming the prior for the next update.
2. **Update:** Incorporate the new measurements to update the prior and obtain the posterior distribution.

This recursive process allows for continuous estimation of the system's state over time, even in the presence of uncertainty and noise.