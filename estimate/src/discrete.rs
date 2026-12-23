//! Discrete-state filters: the histogram / grid filter, the exact discrete Bayes filter.
//!
//! Over a finite set of cells the Bayes recursion is a sum and a product, with no Gaussian or
//! sampling approximation:
//!
//! ```math
//! \begin{aligned}
//! \text{predict:}\quad & p^-(j) = \textstyle\sum_i p(x_k = j \mid x_{k-1} = i, u_k) \, p(i) \\
//! \text{update:}\quad & p(j) \propto p(z_k \mid j) \, p^-(j) \\
//! \text{evidence:}\quad & \log p(z_k \mid z_{1:k-1}) = \log \textstyle\sum_j p(z_k \mid j) \, p^-(j)
//! \end{aligned}
//! ```
//!
//! - **The state is a cell index** (`usize`). The model owns what a cell means: a grid cell
//!   centre, a health mode, a door in a corridor. Predict needs a
//!   [`TransitionDensity<usize>`](TransitionDensity) and update a
//!   [`Likelihood<usize>`](Likelihood), the same capabilities a particle filter uses.
//! - **Log space.** The filter stores $\log p(j)$; predict is a log-sum-exp over source cells and
//!   update adds $\log p(z_k \mid j)$ and renormalizes, so long runs never underflow.
//! - **Sparse transitions.** Predict visits only the cells [`Neighbourhood::sources`] names for
//!   each target cell. The default is every cell (dense); a grid model that only moves to nearby
//!   cells returns a stencil and the cost drops from $O(n^2)$ to $O(n \cdot \text{stencil})$.
//! - **Storage** is any `AsRef<[T]> + AsMut<[T]> + Clone`: a fixed-size array
//!   ([`HistogramArray`]) with no allocator, or, on a desktop, the caller's own `Vec`.
//!
//! # Examples
//!
//! A machine that is healthy, worn or failed, observed through a vibration alarm:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::discrete::{HistogramFilter, TransitionMatrix};
//! use estimate::filter::{Estimate, Predict, Update};
//! use estimate::model::{Likelihood, MeasurementModel};
//! use nalgebra::Matrix3;
//!
//! // Column i holds p(next | i): healthy → worn → failed, failed is absorbing.
//! let wear = TransitionMatrix::new(Matrix3::new(
//!     0.95, 0.0, 0.0, //
//!     0.05, 0.9, 0.0, //
//!     0.0, 0.1, 1.0,
//! ))?;
//!
//! /// p(alarm | mode).
//! struct Alarm;
//! impl MeasurementModel<usize> for Alarm {
//!     type Z = bool;
//! }
//! impl Likelihood<usize> for Alarm {
//!     type Scalar = f64;
//!     fn log_likelihood(&self, mode: &usize, alarm: &bool) -> Result<f64, FilterError> {
//!         let probability: f64 = [0.05, 0.6, 0.95].get(*mode).copied().ok_or(FilterError::Degenerate)?;
//!         Ok(if *alarm { probability } else { 1.0 - probability }.ln())
//!     }
//! }
//!
//! // Certainly healthy at the start.
//! let mut filter = HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])?;
//! for alarm in [false, true, true, true] {
//!     filter.predict(&wear, &())?;
//!     filter.update(&Alarm, &alarm)?;
//! }
//! assert_eq!(filter.estimate()?, 1); // most likely worn
//! # Ok::<(), FilterError>(())
//! ```

use core::marker::PhantomData;

use nalgebra::allocator::Allocator;
use nalgebra::{DefaultAllocator, DimName, OMatrix, RealField};

use crate::FilterError;
use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
use crate::model::{Likelihood, ProcessModel, TransitionDensity};

/// Fixed-capacity histogram storage: $\log p$ for `N` cells, with no allocator.
///
/// # Examples
///
/// ```
/// use estimate::discrete::HistogramArray;
///
/// let uniform: HistogramArray<f64, 4> = [0.0; 4]; // normalized by `HistogramFilter::new`
/// assert_eq!(uniform.len(), 4);
/// ```
pub type HistogramArray<T, const N: usize> = [T; N];

/// The cells a transition can come from: the support of $p(j \mid \cdot, u)$, cell by cell.
///
/// The histogram filter's predict sums over the cells `sources` returns for each target cell
/// $j$. The default is every cell, which is exact for any model; override it with a stencil
/// when a cell can only be reached from its neighbours, and the predict step only visits those.
/// Leaving out a cell whose transition probability is not zero drops that mass.
///
/// # Examples
///
/// A walk on a line of cells that moves at most one cell per step:
///
/// ```
/// use estimate::FilterError;
/// use estimate::discrete::Neighbourhood;
/// use estimate::model::{ProcessModel, TransitionDensity};
///
/// struct Shuffle;
/// impl ProcessModel<usize> for Shuffle {
///     type Input = ();
/// }
/// impl TransitionDensity<usize> for Shuffle {
///     type Scalar = f64;
///     fn log_transition(&self, next: &usize, cell: &usize, _input: &()) -> Result<f64, FilterError> {
///         Ok(if next.abs_diff(*cell) <= 1 { (1.0_f64 / 3.0).ln() } else { f64::NEG_INFINITY })
///     }
/// }
/// impl Neighbourhood for Shuffle {
///     fn sources(&self, cell: usize, cell_count: usize, _input: &()) -> impl Iterator<Item = usize> {
///         cell.saturating_sub(1)..(cell + 2).min(cell_count)
///     }
/// }
///
/// assert_eq!(Shuffle.sources(0, 10, &()).collect::<Vec<_>>(), [0, 1]);
/// assert_eq!(Shuffle.sources(5, 10, &()).collect::<Vec<_>>(), [4, 5, 6]);
/// ```
pub trait Neighbourhood: ProcessModel<usize> {
    /// The source cells $i$ with $p(j \mid i, u) > 0$ for a target cell $j$.
    ///
    /// # Arguments
    ///
    /// * `cell` - The target cell $j$.
    /// * `cell_count` - The number of cells $n$; sources must be below it.
    /// * `input` - The input $u$.
    ///
    /// # Returns
    ///
    /// The source cells, each once. The default is $0, \dots, n - 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::discrete::{Neighbourhood, TransitionMatrix};
    /// use nalgebra::Matrix2;
    ///
    /// // A dense matrix uses the default: every cell.
    /// let flip = TransitionMatrix::new(Matrix2::new(0.9, 0.1, 0.1, 0.9))?;
    /// assert_eq!(flip.sources(0, 2, &()).count(), 2);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    fn sources(&self, cell: usize, cell_count: usize, input: &Self::Input) -> impl Iterator<Item = usize> {
        let _ = (cell, input);
        0..cell_count
    }
}

/// A dense transition matrix $T_{ji} = p(x_k = j \mid x_{k-1} = i)$ for a small discrete system.
///
/// Column $i$ is the distribution of the next cell given cell $i$, so each column sums to one.
/// [`new`](Self::new) normalizes the columns and stores $\log T_{ji}$. It implements
/// [`TransitionDensity<usize>`](TransitionDensity) and the dense [`Neighbourhood`], with input
/// `()`; a system whose transitions depend on an input implements those traits itself.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::discrete::TransitionMatrix;
/// use estimate::model::TransitionDensity;
/// use nalgebra::Matrix2;
///
/// // Unnormalized counts are fine: columns are normalized.
/// let flip = TransitionMatrix::new(Matrix2::new(9.0, 1.0, 1.0, 9.0))?;
/// assert!((flip.log_transition(&1, &0, &())? - 0.1_f64.ln()).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransitionMatrix<T: RealField, N: DimName>
where
    DefaultAllocator: Allocator<N, N>,
{
    log_probabilities: OMatrix<T, N, N>,
}

impl<T: RealField, N: DimName> TransitionMatrix<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    /// A transition matrix from (possibly unnormalized) column distributions.
    ///
    /// # Arguments
    ///
    /// * `probabilities` - $T_{ji} \ge 0$: row $j$ is the next cell, column $i$ the current one.
    ///
    /// # Returns
    ///
    /// The matrix, with each column normalized to sum to one.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] for a negative, NaN or infinite entry, and
    /// [`FilterError::Degenerate`] for a column that sums to zero (a cell with nowhere to go).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::discrete::TransitionMatrix;
    /// use nalgebra::Matrix2;
    ///
    /// assert!(TransitionMatrix::new(Matrix2::new(1.0, 0.0, 0.0, 1.0)).is_ok());
    /// assert_eq!(TransitionMatrix::new(Matrix2::new(1.0, 0.0, 0.0, 0.0)), Err(FilterError::Degenerate));
    /// assert_eq!(TransitionMatrix::new(Matrix2::new(1.0, -1.0, 0.0, 2.0)), Err(FilterError::NonFinite));
    /// ```
    pub fn new(probabilities: OMatrix<T, N, N>) -> Result<Self, FilterError> {
        if !probabilities
            .iter()
            .all(|probability| probability.is_finite() && *probability >= T::zero())
        {
            return Err(FilterError::NonFinite);
        }
        let mut log_probabilities = probabilities;
        for mut column in log_probabilities.column_iter_mut() {
            // log T_{ji} = (log a_{ji} − log m) − log Σ_k a_{ki} / m, with m = max_k a_{ki}. The scaled
            // sum is in [1, n], so it cannot overflow.
            let largest = column
                .iter()
                .fold(T::zero(), |largest, entry| largest.max(entry.clone()));
            if largest <= T::zero() {
                return Err(FilterError::Degenerate);
            }
            let scaled_sum = column
                .iter()
                .fold(T::zero(), |sum, entry| sum + entry.clone() / largest.clone());
            let (log_largest, log_scaled_sum) = (largest.ln(), scaled_sum.ln());
            column.apply(|entry| *entry = (entry.clone().ln() - log_largest.clone()) - log_scaled_sum.clone());
        }
        Ok(Self { log_probabilities })
    }

    /// The number of cells $n$.
    ///
    /// # Returns
    ///
    /// The side length of the matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::discrete::TransitionMatrix;
    /// use nalgebra::Matrix3;
    ///
    /// assert_eq!(TransitionMatrix::new(Matrix3::<f64>::identity())?.cell_count(), 3);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn cell_count(&self) -> usize {
        self.log_probabilities.nrows()
    }
}

impl<T: RealField, N: DimName> ProcessModel<usize> for TransitionMatrix<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    type Input = ();
}

impl<T: RealField, N: DimName> TransitionDensity<usize> for TransitionMatrix<T, N>
where
    DefaultAllocator: Allocator<N, N>,
{
    type Scalar = T;

    /// log T_{ji}, with j = next and i = cell.
    fn log_transition(&self, next: &usize, cell: &usize, _input: &()) -> Result<T, FilterError> {
        self.log_probabilities
            .get((*next, *cell))
            .cloned()
            .ok_or_else(|| FilterError::DimensionMismatch {
                expected: self.cell_count(),
                found: (*next).max(*cell),
            })
    }
}

impl<T: RealField, N: DimName> Neighbourhood for TransitionMatrix<T, N> where DefaultAllocator: Allocator<N, N> {}

/// What a histogram filter update reports: $\log p(z_k \mid z_{1:k-1})$.
///
/// ```math
/// \log p(z_k \mid z_{1:k-1}) = \log \textstyle\sum_j p(z_k \mid j) \, p^-(j)
/// ```
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::discrete::HistogramFilter;
/// use estimate::filter::{Update, UpdateReport};
/// use estimate::model::{Likelihood, MeasurementModel};
///
/// /// Observes the cell exactly.
/// struct Exact;
/// impl MeasurementModel<usize> for Exact {
///     type Z = usize;
/// }
/// impl Likelihood<usize> for Exact {
///     type Scalar = f64;
///     fn log_likelihood(&self, cell: &usize, z: &usize) -> Result<f64, FilterError> {
///         Ok(if cell == z { 0.0 } else { f64::NEG_INFINITY })
///     }
/// }
///
/// let mut filter = HistogramFilter::new([0.0; 4])?;
/// // p(z = 2) = 1/4 under the uniform prior.
/// let report = filter.update(&Exact, &2)?;
/// assert!((report.log_marginal_likelihood() - 0.25_f64.ln()).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistogramReport<T> {
    log_likelihood: T,
}

impl<T: RealField> UpdateReport for HistogramReport<T> {
    type Scalar = T;

    fn log_marginal_likelihood(&self) -> T {
        self.log_likelihood.clone()
    }
}

/// The histogram / grid filter: an exact Bayes filter over a finite set of cells.
///
/// `T` is the scalar type and `S` holds $\log p(j)$ for every cell: [`HistogramArray`], `Vec<T>`, or any
/// `AsRef<[T]> + AsMut<[T]> + Clone`. It implements [`Predict<P>`](Predict) for every
/// `P: TransitionDensity<usize> + Neighbourhood` and [`Update<H>`](Update) for every
/// `H: Likelihood<usize>`. The belief is the log-probability vector, normalized after every step.
///
/// Predict and update compute into a copy and commit last, so on `Err` the belief is unchanged.
///
/// # Examples
///
/// A door detector in a corridor of five cells, two of which have doors:
///
/// ```
/// use estimate::FilterError;
/// use estimate::discrete::HistogramFilter;
/// use estimate::filter::Update;
/// use estimate::model::{Likelihood, MeasurementModel};
///
/// struct DoorSensor;
/// impl MeasurementModel<usize> for DoorSensor {
///     type Z = bool;
/// }
/// impl Likelihood<usize> for DoorSensor {
///     type Scalar = f64;
///     fn log_likelihood(&self, cell: &usize, door_seen: &bool) -> Result<f64, FilterError> {
///         let door = matches!(cell, 1 | 3);
///         Ok(if door == *door_seen { 0.9_f64 } else { 0.1 }.ln())
///     }
/// }
///
/// let mut filter = HistogramFilter::new([0.0; 5])?;
/// filter.update(&DoorSensor, &true)?;
/// assert!((filter.probability(1)? - filter.probability(3)?).abs() < 1e-12);
/// assert!(filter.probability(1)? > 0.4);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistogramFilter<T, S> {
    log_probabilities: S,
    scalar: PhantomData<fn() -> T>,
}

impl<T, S> HistogramFilter<T, S>
where
    T: RealField,
    S: AsRef<[T]> + AsMut<[T]> + Clone,
{
    /// A histogram filter from initial log-probabilities, normalized here.
    ///
    /// Pass all zeros for a uniform prior, and $-\infty$ for a cell known to be impossible.
    ///
    /// # Arguments
    ///
    /// * `log_probabilities` - $\log p(j)$ for every cell, up to a constant; at least one cell.
    ///
    /// # Returns
    ///
    /// The filter, with $\sum_j p(j) = 1$.
    ///
    /// # Errors
    ///
    /// [`FilterError::Degenerate`] if there are no cells or every cell is $-\infty$, and
    /// [`FilterError::NonFinite`] for a NaN or $+\infty$ entry.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate::discrete::HistogramFilter;
    ///
    /// let filter = HistogramFilter::new([0.0_f64; 4])?;
    /// assert!((filter.probability(0)? - 0.25).abs() < 1e-12);
    /// assert_eq!(HistogramFilter::new([f64::NEG_INFINITY; 2]), Err(FilterError::Degenerate));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(mut log_probabilities: S) -> Result<Self, FilterError> {
        normalize(log_probabilities.as_mut())?;
        Ok(Self {
            log_probabilities,
            scalar: PhantomData,
        })
    }

    /// The number of cells $n$.
    ///
    /// # Returns
    ///
    /// The length of the log-probability vector.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::discrete::HistogramFilter;
    /// assert_eq!(HistogramFilter::new([0.0; 7])?.cell_count(), 7);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn cell_count(&self) -> usize {
        self.log_probabilities.as_ref().len()
    }

    /// The probability $p(j)$ of one cell.
    ///
    /// # Arguments
    ///
    /// * `cell` - The cell $j$.
    ///
    /// # Returns
    ///
    /// $p(j) \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if `cell` is not below [`cell_count`](Self::cell_count).
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::discrete::HistogramFilter;
    /// let filter = HistogramFilter::new([0.0, 1.0_f64.ln()])?; // [1, 1] → [0.5, 0.5]
    /// assert!((filter.probability(1)? - 0.5).abs() < 1e-12);
    /// assert!(filter.probability(2).is_err());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn probability(&self, cell: usize) -> Result<T, FilterError> {
        self.log_probabilities
            .as_ref()
            .get(cell)
            .map(|log_probability| log_probability.clone().exp())
            .ok_or_else(|| FilterError::DimensionMismatch {
                expected: self.cell_count(),
                found: cell,
            })
    }

    /// The most probable cell: the MAP state $\arg\max_j p(j)$.
    ///
    /// # Returns
    ///
    /// The cell with the highest probability; the lowest index on a tie.
    ///
    /// # Examples
    ///
    /// ```
    /// # use estimate::discrete::HistogramFilter;
    /// let filter = HistogramFilter::new([0.0, 2.0, 1.0])?;
    /// assert_eq!(filter.most_probable_cell(), 1);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn most_probable_cell(&self) -> usize {
        let mut best: Option<(usize, &T)> = None;
        for (cell, log_probability) in self.log_probabilities.as_ref().iter().enumerate() {
            best = match best {
                Some((_, best_log_probability)) if best_log_probability >= log_probability => best,
                _ => Some((cell, log_probability)),
            };
        }
        best.map_or(0, |(cell, _)| cell)
    }

    /// A marginal distribution: the probability mass of the cells in each bin.
    ///
    /// ```math
    /// p(b) = \textstyle\sum_{j \,:\, \operatorname{bin}(j) = b} p(j)
    /// ```
    ///
    /// For a product grid, such as $(x, y, \theta)$ flattened to one index, `bin` maps a cell to
    /// its coordinate on one axis; the result is that axis's marginal. Nothing is allocated: the
    /// caller provides the output.
    ///
    /// # Arguments
    ///
    /// * `bin` - Maps a cell $j$ to its bin $b$.
    /// * `marginal` - The output, one entry per bin; overwritten.
    ///
    /// # Returns
    ///
    /// `Ok(())` once `marginal` holds $p(b)$ for every bin.
    ///
    /// # Errors
    ///
    /// [`FilterError::DimensionMismatch`] if `bin` returns an index not below `marginal.len()`.
    /// `marginal` is then partly written.
    ///
    /// # Examples
    ///
    /// A 2 × 3 grid flattened row by row ($j = 3 r + c$):
    ///
    /// ```
    /// # use estimate::FilterError;
    /// # use estimate::discrete::HistogramFilter;
    /// let filter = HistogramFilter::new([0.0_f64; 6])?;
    /// let mut columns = [0.0; 3];
    /// filter.marginal(|cell| cell % 3, &mut columns)?;
    /// assert!(columns.iter().all(|probability| (probability - 1.0 / 3.0).abs() < 1e-12));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn marginal(&self, bin: impl Fn(usize) -> usize, marginal: &mut [T]) -> Result<(), FilterError> {
        marginal.fill(T::zero());
        let bin_count = marginal.len();
        for (cell, log_probability) in self.log_probabilities.as_ref().iter().enumerate() {
            let index = bin(cell);
            let entry = marginal.get_mut(index).ok_or(FilterError::DimensionMismatch {
                expected: bin_count,
                found: index,
            })?;
            *entry += log_probability.clone().exp();
        }
        Ok(())
    }
}

impl<T, S> Filter for HistogramFilter<T, S> {
    type State = usize;
    type Belief = S;

    fn belief(&self) -> &S {
        &self.log_probabilities
    }
}

impl<T, S> Estimate for HistogramFilter<T, S>
where
    T: RealField,
    S: AsRef<[T]> + AsMut<[T]> + Clone,
{
    /// x̂ = arg max_j p(j).
    fn estimate(&self) -> Result<usize, FilterError> {
        Ok(self.most_probable_cell())
    }
}

impl<T, S, P> Predict<P> for HistogramFilter<T, S>
where
    T: RealField,
    S: AsRef<[T]> + AsMut<[T]> + Clone,
    P: TransitionDensity<usize, Scalar = T> + Neighbourhood,
{
    /// log p⁻(j) = log Σᵢ exp(log p(j | i, u) + log p(i)), over the sources of j.
    fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
        let prior = self.log_probabilities.as_ref();
        let cell_count = prior.len();
        let mut predicted = self.log_probabilities.clone();
        for (cell, entry) in predicted.as_mut().iter_mut().enumerate() {
            let mut sum = LogSumExp::default();
            for source in model.sources(cell, cell_count, input) {
                let log_prior = prior.get(source).ok_or(FilterError::DimensionMismatch {
                    expected: cell_count,
                    found: source,
                })?;
                if !log_prior.is_finite() {
                    continue; // p(i) = 0 contributes nothing.
                }
                let log_transition = model.log_transition(&cell, &source, input)?;
                if is_nan_or_positive_infinity(&log_transition) {
                    return Err(FilterError::NonFinite);
                }
                sum.add(log_transition + log_prior.clone());
            }
            *entry = sum.total();
        }
        // Normalizing absorbs mass lost to rounding or to a stencil that drops small terms.
        normalize(predicted.as_mut())?;
        self.log_probabilities = predicted;
        Ok(())
    }
}

impl<T, S, H> Update<H> for HistogramFilter<T, S>
where
    T: RealField,
    S: AsRef<[T]> + AsMut<[T]> + Clone,
    H: Likelihood<usize, Scalar = T>,
{
    type Report = HistogramReport<T>;

    /// log p(j) = log p⁻(j) + log p(z | j) − log p(z | z_{1:k−1}).
    fn update(&mut self, model: &H, measurement: &H::Z) -> Result<HistogramReport<T>, FilterError> {
        let mut posterior = self.log_probabilities.clone();
        for (cell, entry) in posterior.as_mut().iter_mut().enumerate() {
            if !entry.is_finite() {
                continue; // p⁻(j) = 0 stays 0, whatever the likelihood.
            }
            let log_likelihood = model.log_likelihood(&cell, measurement)?;
            if is_nan_or_positive_infinity(&log_likelihood) {
                return Err(FilterError::NonFinite);
            }
            *entry += log_likelihood;
        }
        let log_likelihood = normalize(posterior.as_mut())?;
        self.log_probabilities = posterior;
        Ok(HistogramReport { log_likelihood })
    }
}

/// A running $\log \sum_i e^{a_i}$ in one pass: the sum is kept relative to the largest term
/// seen so far, so no term overflows or underflows.
struct LogSumExp<T> {
    largest: Option<T>,
    scaled_sum: T,
}

impl<T: RealField> Default for LogSumExp<T> {
    fn default() -> Self {
        Self {
            largest: None,
            scaled_sum: T::zero(),
        }
    }
}

impl<T: RealField> LogSumExp<T> {
    fn add(&mut self, term: T) {
        if !term.is_finite() {
            return; // e^{−∞} = 0.
        }
        match &self.largest {
            Some(largest) if *largest >= term => {
                self.scaled_sum += (term - largest.clone()).exp();
            }
            Some(largest) => {
                self.scaled_sum = self.scaled_sum.clone() * (largest.clone() - term.clone()).exp() + T::one();
                self.largest = Some(term);
            }
            None => {
                self.scaled_sum = T::one();
                self.largest = Some(term);
            }
        }
    }

    /// $\log \sum_i e^{a_i}$; $-\infty$ for an empty or all-zero sum.
    fn total(self) -> T {
        // ln 0 = −∞.
        self.largest
            .map_or_else(|| T::zero().ln(), |largest| largest + self.scaled_sum.ln())
    }
}

/// Normalizes log-probabilities in place and returns $\log \sum_j p(j)$.
///
/// ```math
/// \log p(j) \leftarrow (\log p(j) - m) - \log \textstyle\sum_i e^{\log p(i) - m}, \qquad m = \max_i \log p(i)
/// ```
///
/// $m$ is subtracted first, on its own. Next to a large $m$ the log of the sum rounds away, and the
/// probabilities would each become one.
fn normalize<T: RealField>(log_probabilities: &mut [T]) -> Result<T, FilterError> {
    let mut sum = LogSumExp::default();
    for log_probability in log_probabilities.iter() {
        if is_nan_or_positive_infinity(log_probability) {
            return Err(FilterError::NonFinite);
        }
        sum.add(log_probability.clone());
    }
    // None: there are no cells, or the measurement is impossible under every cell.
    let largest = sum.largest.ok_or(FilterError::Degenerate)?;
    let log_scaled_sum = sum.scaled_sum.ln();
    for log_probability in log_probabilities.iter_mut() {
        *log_probability = (log_probability.clone() - largest.clone()) - log_scaled_sum.clone();
    }
    Ok(largest + log_scaled_sum)
}

/// NaN or $+\infty$: not a usable log-probability ($-\infty$ is, as probability zero).
fn is_nan_or_positive_infinity<T: RealField>(log_probability: &T) -> bool {
    !log_probability.is_finite() && log_probability.partial_cmp(&T::zero()) != Some(core::cmp::Ordering::Less)
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::{Matrix1, Matrix2, Vector1};

    use super::{HistogramFilter, Neighbourhood, TransitionMatrix};
    use crate::FilterError;
    use crate::covariance::{Covariance, Dense};
    use crate::filter::{Estimate, Filter, Predict, Update, UpdateReport};
    use crate::gaussian::Kf;
    use crate::model::{
        Likelihood, LinearMeasurement, LinearProcess, MeasurementModel, ProcessModel, TransitionDensity,
    };

    /// p(z = true | 0) = 0.9, p(z = true | 1) = 0.2.
    struct Emission;
    impl MeasurementModel<usize> for Emission {
        type Z = bool;
    }
    impl Likelihood<usize> for Emission {
        type Scalar = f64;
        fn log_likelihood(&self, cell: &usize, z: &bool) -> Result<f64, FilterError> {
            let probability_true = if *cell == 0 { 0.9 } else { 0.2 };
            Ok(f64::ln(if *z { probability_true } else { 1.0 - probability_true }))
        }
    }

    #[test]
    fn matches_the_forward_algorithm_on_a_small_hmm() {
        let transition = [[0.7, 0.3], [0.4, 0.6]]; // transition[i][j] = p(j | i)
        let emission = |cell: usize, z: bool| {
            let probability_true = if cell == 0 { 0.9 } else { 0.2 };
            if z { probability_true } else { 1.0 - probability_true }
        };
        let matrix = TransitionMatrix::new(Matrix2::new(
            transition[0][0],
            transition[1][0],
            transition[0][1],
            transition[1][1],
        ))
        .unwrap();
        let mut filter = HistogramFilter::new([0.0, 0.0]).unwrap();
        let mut forward = [0.5, 0.5];
        let mut log_evidence_filter = 0.0;
        let mut log_evidence_forward = 0.0;
        for z in [true, true, false, true, false, false] {
            // α_k(j) = p(z | j) Σ_i p(j | i) α_{k−1}(i), normalized.
            let predicted: Vec<f64> = (0..2)
                .map(|j| (0..2).map(|i| transition[i][j] * forward[i]).sum())
                .collect();
            let unnormalized: Vec<f64> = (0..2).map(|j| emission(j, z) * predicted[j]).collect();
            let evidence: f64 = unnormalized.iter().sum();
            forward = [unnormalized[0] / evidence, unnormalized[1] / evidence];
            log_evidence_forward += evidence.ln();

            filter.predict(&matrix, &()).unwrap();
            log_evidence_filter += filter.update(&Emission, &z).unwrap().log_marginal_likelihood();
            for (cell, expected) in forward.iter().enumerate() {
                assert!((filter.probability(cell).unwrap() - expected).abs() < 1e-14);
            }
        }
        assert!((log_evidence_filter - log_evidence_forward).abs() < 1e-12);
    }

    #[test]
    fn ten_thousand_steps_without_underflow() {
        let matrix = TransitionMatrix::new(Matrix2::new(0.99, 0.01, 0.01, 0.99)).unwrap();
        let mut filter = HistogramFilter::new([0.0, 0.0]).unwrap();
        for step in 0..10_000 {
            filter.predict(&matrix, &()).unwrap();
            filter.update(&Emission, &(step % 7 != 0)).unwrap();
        }
        let total: f64 = filter
            .belief()
            .iter()
            .map(|log_probability| log_probability.exp())
            .sum();
        assert!(
            filter
                .belief()
                .iter()
                .all(|log_probability| log_probability.is_finite())
        );
        assert!((total - 1.0).abs() < 1e-12);
    }

    fn as_f64(count: usize) -> f64 {
        f64::from(u32::try_from(count).unwrap())
    }

    /// A walk on a line of cells, x' = x + w with w ~ N(0, q), discretized at spacing h.
    struct GridWalk {
        cell_count: usize,
        spacing: f64,
        variance: f64,
        /// Only visit sources within this many cells.
        stencil: Option<usize>,
    }
    impl GridWalk {
        fn centre(&self, cell: usize) -> f64 {
            (as_f64(cell) - (as_f64(self.cell_count) - 1.0) / 2.0) * self.spacing
        }
    }
    impl ProcessModel<usize> for GridWalk {
        type Input = ();
    }
    impl TransitionDensity<usize> for GridWalk {
        type Scalar = f64;
        /// log N(x_j; x_i, q) + log h.
        fn log_transition(&self, next: &usize, cell: &usize, _input: &()) -> Result<f64, FilterError> {
            let step = self.centre(*next) - self.centre(*cell);
            Ok(
                -0.5 * step * step / self.variance - 0.5 * (2.0 * core::f64::consts::PI * self.variance).ln()
                    + self.spacing.ln(),
            )
        }
    }
    impl Neighbourhood for GridWalk {
        fn sources(&self, cell: usize, cell_count: usize, _input: &()) -> impl Iterator<Item = usize> {
            let reach = self.stencil.unwrap_or(cell_count);
            cell.saturating_sub(reach)..cell.saturating_add(reach).saturating_add(1).min(cell_count)
        }
    }

    /// z = x + v, v ~ N(0, r), on the grid.
    struct GridSensor<'a> {
        grid: &'a GridWalk,
        variance: f64,
    }
    impl MeasurementModel<usize> for GridSensor<'_> {
        type Z = f64;
    }
    impl Likelihood<usize> for GridSensor<'_> {
        type Scalar = f64;
        fn log_likelihood(&self, cell: &usize, z: &f64) -> Result<f64, FilterError> {
            let residual = z - self.grid.centre(*cell);
            Ok(-0.5 * residual * residual / self.variance - 0.5 * (2.0 * core::f64::consts::PI * self.variance).ln())
        }
    }

    #[test]
    fn a_stencil_matches_dense_evaluation() {
        let dense = GridWalk {
            cell_count: 31,
            spacing: 0.5,
            variance: 0.04,
            stencil: None,
        };
        // 0.04 = (0.2)²: mass beyond 6 cells (3 m, 15σ) is far below rounding.
        let banded = GridWalk {
            stencil: Some(6),
            ..dense
        };
        let mut prior = [f64::NEG_INFINITY; 31];
        prior[10] = 0.0;
        prior[20] = 0.0;
        let mut dense_filter = HistogramFilter::new(prior).unwrap();
        let mut banded_filter = HistogramFilter::new(prior).unwrap();
        for _ in 0..5 {
            dense_filter.predict(&dense, &()).unwrap();
            banded_filter.predict(&banded, &()).unwrap();
        }
        for cell in 0..31 {
            let (a, b) = (
                dense_filter.probability(cell).unwrap(),
                banded_filter.probability(cell).unwrap(),
            );
            assert!((a - b).abs() < 1e-12, "cell {cell}: {a} vs {b}");
        }
    }

    /// (mean, variance) of the histogram after the same run as the KF.
    fn grid_run(cell_count: usize) -> (f64, f64) {
        let grid = GridWalk {
            cell_count,
            spacing: 16.0 / (as_f64(cell_count) - 1.0),
            variance: 0.5,
            stencil: None,
        };
        let sensor = GridSensor {
            grid: &grid,
            variance: 1.0,
        };
        // Prior N(0, 2), evaluated on the grid.
        let prior: Vec<f64> = (0..cell_count).map(|cell| -0.25 * grid.centre(cell).powi(2)).collect();
        let mut filter = HistogramFilter::new(prior).unwrap();
        for z in [0.8, 1.5, 1.1, 2.0] {
            filter.predict(&grid, &()).unwrap();
            filter.update(&sensor, &z).unwrap();
        }
        let mean: f64 = (0..cell_count)
            .map(|cell| filter.probability(cell).unwrap() * grid.centre(cell))
            .sum();
        let variance: f64 = (0..cell_count)
            .map(|cell| filter.probability(cell).unwrap() * (grid.centre(cell) - mean).powi(2))
            .sum();
        (mean, variance)
    }

    #[test]
    fn converges_to_the_kalman_filter_as_the_grid_is_refined() {
        let motion = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.5)).unwrap();
        let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0)).unwrap();
        let mut kalman = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(2.0)).unwrap()).unwrap();
        for z in [0.8, 1.5, 1.1, 2.0] {
            kalman.predict(&motion, &Vector1::zeros()).unwrap();
            kalman.update(&sensor, &Vector1::new(z)).unwrap();
        }
        let (mean, variance) = (kalman.belief().mean().x, kalman.belief().covariance().dense().x);
        let errors: Vec<(f64, f64)> = [17, 33, 129]
            .into_iter()
            .map(|cell_count| {
                let (grid_mean, grid_variance) = grid_run(cell_count);
                ((grid_mean - mean).abs(), (grid_variance - variance).abs())
            })
            .collect();
        std::println!("{errors:?}");
        assert!(errors[2].0 < errors[0].0 && errors[2].1 < errors[0].1);
        assert!(errors[2].0 < 1e-6 && errors[2].1 < 1e-4, "{errors:?}");
    }

    /// Rules out every cell, or returns NaN for cell 1.
    struct Bad {
        nan: bool,
    }
    impl MeasurementModel<usize> for Bad {
        type Z = ();
    }
    impl Likelihood<usize> for Bad {
        type Scalar = f64;
        fn log_likelihood(&self, cell: &usize, _z: &()) -> Result<f64, FilterError> {
            Ok(if self.nan && *cell == 1 {
                f64::NAN
            } else {
                f64::NEG_INFINITY
            })
        }
    }

    #[test]
    fn failures_leave_the_belief_unchanged() {
        let mut filter = HistogramFilter::new([0.0, 1.0, 2.0]).unwrap();
        let before = *filter.belief();
        assert_eq!(filter.update(&Bad { nan: false }, &()), Err(FilterError::Degenerate));
        assert_eq!(*filter.belief(), before);
        assert_eq!(filter.update(&Bad { nan: true }, &()), Err(FilterError::NonFinite));
        assert_eq!(*filter.belief(), before);
        // A 2 × 2 matrix on a 3-cell filter: cell 2 is out of range.
        let small = TransitionMatrix::new(Matrix2::new(1.0, 0.0, 0.0, 1.0)).unwrap();
        assert!(matches!(
            filter.predict(&small, &()),
            Err(FilterError::DimensionMismatch { .. })
        ));
        assert_eq!(*filter.belief(), before);
    }

    #[test]
    fn outputs() {
        let filter = HistogramFilter::new([0.0, 3.0_f64.ln(), 0.0, 1.0_f64.ln()]).unwrap();
        assert_eq!(filter.estimate(), Ok(1));
        assert_eq!(filter.most_probable_cell(), 1);
        let mut halves = [0.0; 2];
        filter.marginal(|cell| cell / 2, &mut halves).unwrap();
        assert!((halves[0] - 4.0 / 6.0).abs() < 1e-12 && (halves[1] - 2.0 / 6.0).abs() < 1e-12);
        let mut too_small = [0.0; 1];
        assert_eq!(
            filter.marginal(|cell| cell / 2, &mut too_small),
            Err(FilterError::DimensionMismatch { expected: 1, found: 1 })
        );
        assert_eq!(
            filter.probability(4),
            Err(FilterError::DimensionMismatch { expected: 4, found: 4 })
        );
        let empty: [f64; 0] = [];
        assert_eq!(HistogramFilter::new(empty), Err(FilterError::Degenerate));
        assert_eq!(HistogramFilter::new([f64::NAN]), Err(FilterError::NonFinite));
    }

    #[test]
    fn equal_cells_stay_equal_at_any_magnitude() {
        // ln 4 is lost next to these: neighbouring floats are 8, 16 and 1.5e284 apart.
        for magnitude in [-1e8_f32, 1e8] {
            let filter = HistogramFilter::new([magnitude; 4]).unwrap();
            for cell in 0..4 {
                assert!((filter.probability(cell).unwrap() - 0.25).abs() < 1e-7, "{filter:?}");
            }
        }
        for magnitude in [-1e17_f64, 1e300] {
            let filter = HistogramFilter::new([magnitude, f64::NEG_INFINITY, magnitude]).unwrap();
            assert!((filter.probability(0).unwrap() - 0.5).abs() < 1e-15, "{filter:?}");
            assert_eq!(filter.probability(1), Ok(0.0));
        }
    }

    /// The same log-likelihood in every cell.
    struct Constant(f32);
    impl MeasurementModel<usize> for Constant {
        type Z = ();
    }
    impl Likelihood<usize> for Constant {
        type Scalar = f32;
        fn log_likelihood(&self, _cell: &usize, _z: &()) -> Result<f32, FilterError> {
            Ok(self.0)
        }
    }

    #[test]
    fn a_very_unlikely_measurement_keeps_the_probabilities_normalized() {
        let mut filter = HistogramFilter::new([0.0_f32; 4]).unwrap();
        let report = filter.update(&Constant(-1e8), &()).unwrap();
        assert!((report.log_marginal_likelihood() + 1e8).abs() <= 8.0, "{report:?}");
        for cell in 0..4 {
            assert!((filter.probability(cell).unwrap() - 0.25).abs() < 1e-7, "{filter:?}");
        }
    }

    #[test]
    fn transition_columns_are_normalized_at_any_scale() {
        // The f64 sum of the first column overflows, and so does the f32 one.
        let matrix = TransitionMatrix::new(Matrix2::new(1e308_f64, 1.0, 1e308, 0.0)).unwrap();
        assert!((matrix.log_transition(&0, &0, &()).unwrap() - 0.5_f64.ln()).abs() < 1e-15);
        assert!((matrix.log_transition(&1, &0, &()).unwrap() - 0.5_f64.ln()).abs() < 1e-15);
        assert_eq!(matrix.log_transition(&0, &1, &()), Ok(0.0));
        assert_eq!(matrix.log_transition(&1, &1, &()), Ok(f64::NEG_INFINITY));
        let matrix = TransitionMatrix::new(Matrix2::new(f32::MAX, 0.0, f32::MAX, 1.0)).unwrap();
        assert!((matrix.log_transition(&0, &0, &()).unwrap() - 0.5_f32.ln()).abs() < 1e-7);

        // Down to the smallest subnormal, whose reciprocal overflows.
        for scale in [5e-324, 1e-300, 1e-10, 1.0, 1e10, 2e307] {
            let matrix = TransitionMatrix::new(Matrix2::new(scale, 3.0 * scale, 3.0 * scale, scale)).unwrap();
            for (next, cell, probability) in [(0, 0, 0.25_f64), (1, 0, 0.75), (0, 1, 0.75), (1, 1, 0.25)] {
                let log_transition = matrix.log_transition(&next, &cell, &()).unwrap();
                assert!(
                    (log_transition - probability.ln()).abs() < 1e-12,
                    "{scale}: {log_transition}"
                );
            }
        }

        // A ratio below the smallest float still has a finite logarithm.
        let matrix = TransitionMatrix::new(Matrix2::new(1e300, 0.0, 1e-300, 1.0)).unwrap();
        let log_ratio = matrix.log_transition(&1, &0, &()).unwrap();
        assert!((log_ratio + 600.0 * 10.0_f64.ln()).abs() < 1e-9, "{log_ratio}");
        assert_eq!(
            TransitionMatrix::new(Matrix2::new(0.0, 1.0, 0.0, 1.0)),
            Err(FilterError::Degenerate)
        );
    }
}
