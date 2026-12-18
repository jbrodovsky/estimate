# Bayesian State Estimation

State estimation answers one question: given everything the sensors have reported so far, what is
the system doing now? The answer is never a single number, because sensors are noisy and models
are imperfect. It is a probability distribution over the state, called the **belief**. This page
restates the theory the rest of the guide leans on; the [Models](models.md) and
[Filters](filters.md) pages show how each piece appears in code.

## Bayes' theorem

Let $x$ be the state of the system and $z$ a measurement. Bayes' theorem says how a measurement
changes what we believe about the state:

$$
p(x \mid z) = \frac{p(z \mid x)\, p(x)}{p(z)}
$$

- $p(x)$ is the **prior**: the belief before the measurement.
- $p(z \mid x)$ is the **likelihood**: how probable this reading is if the state were $x$.
- $p(x \mid z)$ is the **posterior**: the belief after the measurement.
- $p(z)$ is the **marginal likelihood** (or evidence): how probable the reading was at all. It
  does not depend on $x$, so it only normalizes the posterior, but it is useful for spotting
  outliers and for comparing models.

## The recursion

A filter applies Bayes' theorem repeatedly as time moves on. Two assumptions make that cheap: the
state at step $k$ depends only on the state at step $k-1$ and the input $u_k$ (the Markov
property), and a measurement depends only on the state at the time it was taken. Then the belief
after $k$ measurements can be computed from the belief after $k-1$, without revisiting old data,
in two steps:

$$
\begin{aligned}
\text{predict:}\quad & p(x_k \mid z_{1:k-1}) = \int p(x_k \mid x_{k-1}, u_k)\, p(x_{k-1} \mid z_{1:k-1})\, dx_{k-1} \\
\text{update:}\quad  & p(x_k \mid z_{1:k}) = \frac{p(z_k \mid x_k)\, p(x_k \mid z_{1:k-1})}{p(z_k \mid z_{1:k-1})}
\end{aligned}
$$

1. **Predict** moves the belief forward in time through the **process model**
   $p(x_k \mid x_{k-1}, u_k)$. Uncertainty grows, because the model is not perfect.
2. **Update** conditions the belief on the new reading through the **measurement model**
   $p(z_k \mid x_k)$. Uncertainty shrinks, because the reading carries information.

The predicted belief is the prior for the update, and the updated belief is the starting point for
the next prediction.

## What you supply, and what the filter does

The recursion has three ingredients, and they map onto the crate one to one:

| Ingredient | Who provides it | In `estimate` |
|---|---|---|
| The process model $p(x_k \mid x_{k-1}, u_k)$ | you | a [`ProcessModel`](models.md) |
| The measurement model $p(z_k \mid x_k)$ | you | a [`MeasurementModel`](models.md) |
| The belief and the two steps | the filter | `Predict::predict` and `Update::update` on a [filter](filters.md) |

The integral in the predict step and the product in the update step have a closed form only in
special cases, the best known being linear models with Gaussian noise, where the belief stays
Gaussian and the recursion is the Kalman filter. Every other filter is an approximation, and the
filter families differ in how they represent the belief:

| Belief | Filters | Good for |
|---|---|---|
| A Gaussian: a mean and a covariance | KF, EKF, UKF, information filter | one clear peak, mild nonlinearity; cheapest |
| Weighted samples (particles) | particle filter, RBPF | several peaks, strong nonlinearity, non-Gaussian noise |
| An ensemble of equally weighted samples | EnKF | very large states |
| A probability per cell | histogram filter | small discrete or gridded states; exact on a finite set |

Because the models are written separately from the filters, the same problem description can be
handed to more than one of these. The [worked examples](../examples/index.md) do exactly that.
