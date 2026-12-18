# Histogram / grid filter

## Theory

When the state takes one of finitely many values (cells of a grid, operating modes, rooms), the
Bayes recursion is a sum and a product, with no Gaussian or sampling approximation. The belief is a
probability $p(j)$ for every cell $j$:

$$
\begin{aligned}
\text{predict:}\quad & p^-(j) = \textstyle\sum_i p(x_k = j \mid x_{k-1} = i, u_k) \, p(i) \\
\text{update:}\quad & p(j) \propto p(z_k \mid j) \, p^-(j) \\
\text{evidence:}\quad & \log p(z_k \mid z_{1:k-1}) = \log \textstyle\sum_j p(z_k \mid j) \, p^-(j)
\end{aligned}
$$

It is exact for a genuinely discrete state. For a continuous state discretized onto a grid it is
exact up to the grid resolution, carries any shape of belief, and is the natural choice for global
localization in a small space. The catch is the cell count, which grows exponentially with the
dimension, so it suits low-dimensional states.

**Assumptions:** a finite state set; a transition probability between cells and a likelihood per
cell. The grid must be fine enough that the belief does not fall between cells.

## In estimate

- **Type:** `discrete::HistogramFilter<T, S>`. The state is a cell index (`usize`), and the model
  owns what a cell means: a grid cell centre, a health mode, a door in a corridor.
- **Model capabilities:** `TransitionDensity<usize>` for predict and `Likelihood<usize>` for update,
  the same capabilities a particle filter uses. `discrete::TransitionMatrix` is a ready-made
  dense transition model (column $i$ holds $p(\cdot \mid i)$).
- **Sparse transitions:** predict visits only the source cells that `Neighbourhood::sources` names
  for each target cell. The default is every cell; a grid model returning a stencil drops the cost
  from $O(n^2)$ to $O(n \cdot \text{stencil})$.
- **Log space:** the filter stores $\log p(j)$, so long runs never underflow. `new` takes log
  probabilities (use $-\infty$ for impossible cells).
- **Storage:** a fixed-size `HistogramArray<T, N>` with no allocator, or `HistogramVec<T>` with
  `alloc`.
- **Readout:** `estimate()` and `most_probable_cell()` give the mode, `probability(cell)` one cell,
  and `marginal(bin, &mut out)` sums cells into bins (for example, one axis of a 2-D grid).

```rust
use estimate::discrete::{HistogramFilter, TransitionMatrix};
use estimate::filter::{Estimate, Predict, Update};

// healthy -> worn -> failed; column i holds p(next | i).
let wear = TransitionMatrix::new(Matrix3::new(0.95, 0.0, 0.0, 0.05, 0.9, 0.0, 0.0, 0.1, 1.0))?;
let mut filter = HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])?;
filter.predict(&wear, &())?;
filter.update(&alarm_model, &true)?;
let most_likely_mode = filter.estimate()?;
```

**Worked examples:** [machine health](../examples/machine-health.md),
[grid localization](../examples/navigation.md#grid-localization-with-the-histogram-filter).
