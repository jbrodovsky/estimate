//! The shared harness for `estimate`'s worked examples.
//!
//! It provides a seeded truth simulator, consistency metrics and CSV output.
//!
//! Every example uses the same pieces, so comparisons between filters and between examples are
//! like for like:
//!
//! - [`Options`] — `--seed`, `--runs` and `--steps` from the command line, with fixed defaults
//! - [`Simulator`] — draws the truth: $x_k = f(x_{k-1}, u_k) \boxplus w_k$ and
//!   $z_k = h(x_k) \boxplus v_k$, from a seeded generator
//! - [`MonteCarlo`] — RMSE, NEES and NIS over runs, against two-sided $\chi^2$ bounds
//! - [`Csv`] — one file per run, for the plotting script in `docs/scripts/`
//!
//! The metrics, with the error taken through $\boxminus$ so manifold states work unchanged:
//!
//! ```math
//! \begin{aligned}
//! e_k &= \hat x_k \boxminus x_k, &
//! \text{RMSE} &= \sqrt{\tfrac{1}{K} \textstyle\sum_k \lVert e_k \rVert^2} \\
//! \text{NEES}_k &= e_k^\top P_k^{-1} e_k, &
//! \text{NIS}_k &= y_k^\top S_k^{-1} y_k
//! \end{aligned}
//! ```
//!
//! For a consistent filter, the NEES averaged over $N$ runs at step $k$ is $\chi^2_{Nn} / N$
//! distributed (and the NIS $\chi^2_{Nm} / N$). [`MonteCarlo`] checks each step against the
//! two-sided 95% bounds and reports the fraction of steps inside them, which should be close to
//! 95%.
//!
//! # Examples
//!
//! A 1-D random walk tracked by a Kalman filter, over 20 runs:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::{Covariance, Dense};
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Kf;
//! use estimate::model::{LinearMeasurement, LinearProcess};
//! use estimate::nalgebra::{Matrix1, SMatrix, SVector, Vector1};
//! use estimate_examples::{MonteCarlo, Simulator};
//!
//! let walk = LinearProcess::new(Matrix1::new(1.0), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.1))?;
//! let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
//! let mut simulator = Simulator::new(42);
//! let mut metrics = MonteCarlo::new(20, 50);
//! for _ in 0..20 {
//!     let truth = simulator.simulate(&walk, &sensor, Vector1::new(0.0), &vec![SVector::<f64, 0>::zeros(); 50])?;
//!     let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(0.0))?)?;
//!     for (step, record) in truth.iter().enumerate() {
//!         filter.predict(&walk, &record.input)?;
//!         let report = filter.update(&sensor, &record.measurement)?;
//!         let belief = filter.belief();
//!         metrics.record(step, belief.mean(), &belief.covariance().dense(), &record.truth, &report)?;
//!     }
//! }
//! let summary = metrics.summary("random walk");
//! assert!(summary.nees.fraction_inside > 0.8);
//! # Ok::<(), FilterError>(())
//! ```

use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use estimate::FilterError;
use estimate::gaussian::GaussianReport;
use estimate::manifold::{Manifold, Tangent};
use estimate::model::{GaussianMeasurement, GaussianProcess, MeasurementModel, ProcessModel, StateMatrix};
use estimate::nalgebra::allocator::Allocator;
use estimate::nalgebra::{Cholesky, DefaultAllocator, Dim, OMatrix, OVector};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

/// Command-line options shared by every example: `--seed`, `--runs` and `--steps`.
///
/// Each defaults to the value the example passes, so a bare `cargo run --example <name>` is
/// reproducible. The seed can also come from the `ESTIMATE_SEED` environment variable.
///
/// # Examples
///
/// ```
/// use estimate_examples::Options;
///
/// let options = Options::parse_from(["--runs", "5"], Options { seed: 1, runs: 50, steps: 100 })?;
/// assert_eq!(options, Options { seed: 1, runs: 5, steps: 100 });
/// # Ok::<(), String>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Seed for the truth simulator.
    pub seed: u64,
    /// Number of Monte Carlo runs $N$.
    pub runs: u32,
    /// Number of steps $K$ per run.
    pub steps: u32,
}

impl Options {
    /// Reads options from the process arguments and `ESTIMATE_SEED`, over the given defaults.
    ///
    /// # Arguments
    ///
    /// * `defaults` - The example's defaults, used for any option not given.
    ///
    /// # Returns
    ///
    /// The options to run with.
    ///
    /// # Errors
    ///
    /// A message naming the bad argument, if one is unknown or not a number.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::Options;
    ///
    /// let defaults = Options { seed: 7, runs: 10, steps: 20 };
    /// // Under `cargo test` there are no example arguments to read.
    /// # let options = defaults;
    /// assert_eq!(options.seed, 7);
    /// ```
    pub fn from_env(defaults: Self) -> Result<Self, String> {
        let mut options = Self::parse_from(std::env::args().skip(1), defaults)?;
        if let Ok(seed) = std::env::var("ESTIMATE_SEED") {
            options.seed = seed.parse().map_err(|_| format!("ESTIMATE_SEED={seed} is not a u64"))?;
        }
        Ok(options)
    }

    /// Parses `--seed N`, `--runs N` and `--steps N` from a list of arguments.
    ///
    /// # Arguments
    ///
    /// * `arguments` - The arguments, without the program name.
    /// * `defaults` - The values for any option not given.
    ///
    /// # Returns
    ///
    /// The parsed options.
    ///
    /// # Errors
    ///
    /// A message naming the bad argument, if one is unknown, missing its value or not a number.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::Options;
    ///
    /// let defaults = Options { seed: 1, runs: 50, steps: 100 };
    /// assert!(Options::parse_from(["--speed", "3"], defaults).is_err());
    /// ```
    pub fn parse_from<I, S>(arguments: I, defaults: Self) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut options = defaults;
        let mut arguments = arguments.into_iter();
        while let Some(flag) = arguments.next() {
            let flag = flag.as_ref().to_owned();
            let value = arguments.next().ok_or_else(|| format!("{flag} needs a value"))?;
            let value = value.as_ref();
            let bad = || format!("{flag} {value}: not a number");
            match flag.as_str() {
                "--seed" => options.seed = value.parse().map_err(|_| bad())?,
                "--runs" => options.runs = value.parse().map_err(|_| bad())?,
                "--steps" => options.steps = value.parse().map_err(|_| bad())?,
                _ => return Err(format!("unknown option {flag} (expected --seed, --runs or --steps)")),
            }
        }
        Ok(options)
    }
}

/// One step of a simulated truth trajectory: time, true state, input and measurement.
///
/// # Examples
///
/// ```
/// use estimate_examples::Record;
///
/// let record = Record { time: 0.5, truth: 1.0, input: (), measurement: 1.1 };
/// assert_eq!(record.time, 0.5);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Record<X, U, Z> {
    /// Step index $k$ times the time step, or whatever time the example uses.
    pub time: f64,
    /// The true state $x_k$.
    pub truth: X,
    /// The input $u_k$ that moved the state from $x_{k-1}$ to $x_k$.
    pub input: U,
    /// The measurement $z_k$ of $x_k$.
    pub measurement: Z,
}

/// A simulated run: one [`Record`] per step, for process `P` and sensor `H` on state `X`.
///
/// # Examples
///
/// ```
/// use estimate::model::{LinearMeasurement, LinearProcess};
/// use estimate::nalgebra::{Matrix1, SMatrix, SVector, Vector1};
/// use estimate_examples::{Simulator, Trajectory};
///
/// type Walk = LinearProcess<f64, estimate::nalgebra::U1, estimate::nalgebra::U0>;
/// type Sensor = LinearMeasurement<f64, estimate::nalgebra::U1, estimate::nalgebra::U1>;
///
/// let walk: Walk = LinearProcess::new(Matrix1::new(1.0), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.1))?;
/// let sensor: Sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
/// let inputs = vec![SVector::<f64, 0>::zeros(); 3];
/// let run: Trajectory<Vector1<f64>, Walk, Sensor> =
///     Simulator::new(1).simulate(&walk, &sensor, Vector1::new(0.0), &inputs)?;
/// assert_eq!(run.len(), 3);
/// # Ok::<(), estimate::FilterError>(())
/// ```
pub type Trajectory<X, P, H> = Vec<Record<X, <P as ProcessModel<X>>::Input, <H as MeasurementModel<X>>::Z>>;

/// A seeded truth simulator.
///
/// Draws Gaussian noise in the tangent space and applies it with $\boxplus$, so it simulates any
/// [`GaussianProcess`] and [`GaussianMeasurement`], on any manifold:
///
/// ```math
/// x_k = f(x_{k-1}, u_k) \boxplus w_k, \quad w_k \sim \mathcal{N}(0, Q), \qquad
/// z_k = h(x_k) \boxplus v_k, \quad v_k \sim \mathcal{N}(0, R)
/// ```
///
/// The same seed gives the same draws on every platform (`StdRng`, pinned by `Cargo.lock`).
///
/// # Examples
///
/// ```
/// use estimate_examples::Simulator;
/// use estimate::nalgebra::{Matrix2, Vector2};
///
/// let draw = |seed| Simulator::new(seed).tangent_noise(&Vector2::<f64>::zeros(), &Matrix2::identity());
/// assert_eq!(draw(3)?, draw(3)?);
/// # Ok::<(), estimate::FilterError>(())
/// ```
#[derive(Debug)]
pub struct Simulator {
    /// The seeded generator.
    generator: StdRng,
}

impl Simulator {
    /// A simulator seeded with `seed`.
    ///
    /// # Arguments
    ///
    /// * `seed` - The seed; the same seed reproduces the same trajectory.
    ///
    /// # Returns
    ///
    /// The simulator.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::Simulator;
    ///
    /// let simulator = Simulator::new(42);
    /// # let _ = simulator;
    /// ```
    pub fn new(seed: u64) -> Self {
        Self {
            generator: StdRng::seed_from_u64(seed),
        }
    }

    /// A draw of standard normal noise, one value.
    ///
    /// # Returns
    ///
    /// A sample of $\mathcal{N}(0, 1)$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::Simulator;
    ///
    /// let mut simulator = Simulator::new(1);
    /// assert!(simulator.standard_normal().is_finite());
    /// ```
    pub fn standard_normal(&mut self) -> f64 {
        StandardNormal.sample(&mut self.generator)
    }

    /// A draw of Gaussian noise in the tangent space of `state`.
    ///
    /// ```math
    /// w = L \xi, \qquad L L^\top = \Sigma, \qquad \xi \sim \mathcal{N}(0, I)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - A state whose tangent space the noise lives in (for its dimension).
    /// * `covariance` - The covariance $\Sigma$, $n \times n$, positive semi-definite.
    ///
    /// # Returns
    ///
    /// A sample $w \sim \mathcal{N}(0, \Sigma)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NotPositiveDefinite`] if $\Sigma$ cannot be factored even after a tiny
    /// diagonal jitter (which admits semi-definite $\Sigma$), and
    /// [`FilterError::DimensionMismatch`] if $\Sigma$ is not $n \times n$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::Simulator;
    /// use estimate::nalgebra::{Matrix2, Vector2};
    ///
    /// let mut simulator = Simulator::new(5);
    /// // Zero variance in the second component: its noise is zero.
    /// let noise = simulator.tangent_noise(&Vector2::<f64>::zeros(), &Matrix2::new(1.0, 0.0, 0.0, 0.0))?;
    /// assert!(noise.y.abs() < 1e-6);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn tangent_noise<X>(&mut self, state: &X, covariance: &StateMatrix<X>) -> Result<Tangent<X>, FilterError>
    where
        X: Manifold<Scalar = f64>,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        let zero = state.boxminus(state);
        self.gaussian(&zero, covariance)
    }

    /// A sample of $\mathcal{N}(0, \Sigma)$ shaped like `zero`.
    fn gaussian<D: Dim>(
        &mut self,
        zero: &OVector<f64, D>,
        covariance: &OMatrix<f64, D, D>,
    ) -> Result<OVector<f64, D>, FilterError>
    where
        DefaultAllocator: Allocator<D> + Allocator<D, D>,
    {
        let dimension = zero.nrows();
        if covariance.shape() != (dimension, dimension) {
            return Err(FilterError::DimensionMismatch {
                expected: dimension,
                found: covariance.nrows(),
            });
        }
        // A jitter of 1e-12 (relative) lets semi-definite noise, such as a constant-velocity Q, factor.
        let jitter = 1e-12 * covariance.diagonal().amax().max(1.0);
        let (rows, columns) = covariance.shape_generic();
        let identity = OMatrix::<f64, D, D>::identity_generic(rows, columns);
        let shifted = covariance.zip_map(&identity, |entry, unit| jitter.mul_add(unit, entry));
        let factor = Cholesky::new(shifted).ok_or(FilterError::NotPositiveDefinite)?;
        let standard = zero.map(|_| self.standard_normal());
        let mut sample = zero.clone_owned();
        sample.gemv(1.0, &factor.l(), &standard, 0.0);
        Ok(sample)
    }

    /// Advances a true state one step: the transition plus a draw of process noise.
    ///
    /// ```math
    /// x_k = f(x_{k-1}, u_k) \boxplus w_k, \qquad w_k \sim \mathcal{N}(0, Q(x_{k-1}, u_k))
    /// ```
    ///
    /// # Arguments
    ///
    /// * `process` - The process model.
    /// * `state` - The true state $x_{k-1}$.
    /// * `input` - The input $u_k$.
    ///
    /// # Returns
    ///
    /// The next true state $x_k$.
    ///
    /// # Errors
    ///
    /// As for [`tangent_noise`](Simulator::tangent_noise), with $Q$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::model::LinearProcess;
    /// use estimate::nalgebra::{Matrix1, SMatrix, SVector, Vector1};
    /// use estimate_examples::Simulator;
    ///
    /// let still = LinearProcess::new(Matrix1::new(1.0), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.0))?;
    /// let next = Simulator::new(1).advance(&still, &Vector1::new(2.0), &SVector::<f64, 0>::zeros())?;
    /// assert!((next.x - 2.0).abs() < 1e-5);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn advance<X, P>(&mut self, process: &P, state: &X, input: &P::Input) -> Result<X, FilterError>
    where
        X: Manifold<Scalar = f64>,
        P: GaussianProcess<X>,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
    {
        let predicted = process.transition(state, input);
        let noise = self.tangent_noise(&predicted, &process.process_noise(state, input))?;
        Ok(predicted.boxplus(&noise))
    }

    /// Measures a true state: the observation plus a draw of measurement noise.
    ///
    /// ```math
    /// z_k = h(x_k) \boxplus v_k, \qquad v_k \sim \mathcal{N}(0, R(x_k))
    /// ```
    ///
    /// # Arguments
    ///
    /// * `sensor` - The measurement model.
    /// * `state` - The true state $x_k$.
    ///
    /// # Returns
    ///
    /// The measurement $z_k$.
    ///
    /// # Errors
    ///
    /// As for [`tangent_noise`](Simulator::tangent_noise), with $R$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::model::LinearMeasurement;
    /// use estimate::nalgebra::{Matrix1, Vector1};
    /// use estimate_examples::Simulator;
    ///
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01))?;
    /// let measurement = Simulator::new(1).measure(&sensor, &Vector1::new(2.0))?;
    /// assert!((measurement.x - 2.0).abs() < 0.5);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn measure<X, H>(&mut self, sensor: &H, state: &X) -> Result<H::Z, FilterError>
    where
        X: Manifold<Scalar = f64>,
        H: GaussianMeasurement<X>,
        DefaultAllocator: Allocator<X::Dim>
            + Allocator<<H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
    {
        let predicted = sensor.observe(state);
        let zero = predicted.boxminus(&predicted);
        let noise = self.gaussian(&zero, &sensor.measurement_noise(state))?;
        Ok(predicted.boxplus(&noise))
    }

    /// Simulates a trajectory: one [`Record`] per input, advancing then measuring.
    ///
    /// Time is the step index, starting at 1; examples with a physical time step scale it.
    ///
    /// # Arguments
    ///
    /// * `process` - The process model.
    /// * `sensor` - The measurement model.
    /// * `initial` - The true initial state $x_0$.
    /// * `inputs` - The inputs $u_1, \dots, u_K$, one per step.
    ///
    /// # Returns
    ///
    /// $K$ records $(k, x_k, u_k, z_k)$.
    ///
    /// # Errors
    ///
    /// As for [`advance`](Simulator::advance) and [`measure`](Simulator::measure).
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::model::{LinearMeasurement, LinearProcess};
    /// use estimate::nalgebra::{Matrix1, SMatrix, SVector, Vector1};
    /// use estimate_examples::Simulator;
    ///
    /// let walk = LinearProcess::new(Matrix1::new(1.0), SMatrix::<f64, 1, 0>::zeros(), Matrix1::new(0.1))?;
    /// let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(1.0))?;
    /// let inputs = vec![SVector::<f64, 0>::zeros(); 10];
    /// let first = Simulator::new(9).simulate(&walk, &sensor, Vector1::new(0.0), &inputs)?;
    /// let second = Simulator::new(9).simulate(&walk, &sensor, Vector1::new(0.0), &inputs)?;
    /// assert_eq!(first, second);
    /// assert_eq!(first.len(), 10);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn simulate<X, P, H>(
        &mut self,
        process: &P,
        sensor: &H,
        initial: X,
        inputs: &[P::Input],
    ) -> Result<Trajectory<X, P, H>, FilterError>
    where
        X: Manifold<Scalar = f64>,
        P: GaussianProcess<X>,
        P::Input: Clone,
        H: GaussianMeasurement<X>,
        DefaultAllocator: Allocator<X::Dim>
            + Allocator<X::Dim, X::Dim>
            + Allocator<<H::Z as Manifold>::Dim>
            + Allocator<<H::Z as Manifold>::Dim, <H::Z as Manifold>::Dim>,
    {
        let mut state = initial;
        let mut records = Vec::with_capacity(inputs.len());
        let mut time = 0.0;
        for input in inputs {
            time += 1.0;
            state = self.advance(process, &state, input)?;
            let measurement = self.measure(sensor, &state)?;
            records.push(Record {
                time,
                truth: state.clone(),
                input: input.clone(),
                measurement,
            });
        }
        Ok(records)
    }
}

/// The normalized estimation error squared of one estimate.
///
/// ```math
/// e = \hat x \boxminus x, \qquad \text{NEES} = e^\top P^{-1} e
/// ```
///
/// # Arguments
///
/// * `estimate` - The estimate $\hat x$.
/// * `covariance` - Its covariance $P$, in the tangent space at $\hat x$.
/// * `truth` - The true state $x$.
///
/// # Returns
///
/// The NEES, $\chi^2_n$-distributed for a consistent filter.
///
/// # Errors
///
/// [`FilterError::NotPositiveDefinite`] if $P$ cannot be Cholesky-factored, and
/// [`FilterError::DimensionMismatch`] if $P$ is not $n \times n$.
///
/// # Examples
///
/// ```
/// use estimate::nalgebra::{Matrix2, Vector2};
/// use estimate_examples::nees;
///
/// let value = nees(&Vector2::new(1.0, 0.0), &(Matrix2::identity() * 4.0), &Vector2::zeros())?;
/// assert_eq!(value, 0.25);
/// # Ok::<(), estimate::FilterError>(())
/// ```
pub fn nees<X>(estimate: &X, covariance: &StateMatrix<X>, truth: &X) -> Result<f64, FilterError>
where
    X: Manifold<Scalar = f64>,
    DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim>,
{
    let error = estimate.boxminus(truth);
    let dimension = error.nrows();
    if covariance.shape() != (dimension, dimension) {
        return Err(FilterError::DimensionMismatch {
            expected: dimension,
            found: covariance.nrows(),
        });
    }
    let factor = Cholesky::new(covariance.clone()).ok_or(FilterError::NotPositiveDefinite)?;
    Ok(error.dot(&factor.solve(&error)))
}

/// Two-sided 95% $\chi^2$ bounds on an average of $N$ samples.
///
/// Each sample is $\chi^2$ with `dof` degrees of freedom. The average is $\chi^2_{N \cdot \text{dof}} / N$. Quantiles use the Wilson–Hilferty
/// approximation, accurate to well under 1% for $N \cdot \text{dof} \ge 10$:
///
/// ```math
/// \chi^2_k(p) \approx k \left( 1 - \frac{2}{9k} + z_p \sqrt{\frac{2}{9k}} \right)^3
/// ```
///
/// # Arguments
///
/// * `samples` - The number of samples $N$ averaged.
/// * `dof` - Degrees of freedom of each sample: $n$ for NEES, $m$ for NIS.
///
/// # Returns
///
/// `(lower, upper)` for the average.
///
/// # Examples
///
/// ```
/// use estimate_examples::chi_squared_bounds;
///
/// // 50 runs of a 2-state filter: the average NEES should lie in about [1.48, 2.59].
/// let (lower, upper) = chi_squared_bounds(50, 2);
/// assert!((lower - 1.48).abs() < 0.01 && (upper - 2.59).abs() < 0.01);
/// ```
pub fn chi_squared_bounds(samples: u32, dof: u32) -> (f64, f64) {
    /// $z_{0.975}$, the standard normal quantile for a two-sided 95% interval.
    const NORMAL_QUANTILE: f64 = 1.959_963_984_540_054;
    let runs = f64::from(samples.max(1));
    let total_dof = runs * f64::from(dof.max(1));
    let quantile = |normal_quantile: f64| {
        let spread = 2.0 / (9.0 * total_dof);
        total_dof * (1.0 - spread + normal_quantile * spread.sqrt()).powi(3)
    };
    (quantile(-NORMAL_QUANTILE) / runs, quantile(NORMAL_QUANTILE) / runs)
}

/// One consistency statistic (NEES or NIS) over $N$ runs and $K$ steps.
///
/// # Examples
///
/// ```
/// use estimate_examples::MonteCarlo;
///
/// let summary = MonteCarlo::new(10, 5).summary("empty");
/// assert_eq!(summary.nees.steps_checked, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Consistency {
    /// The mean over every run and step.
    pub mean: f64,
    /// Degrees of freedom of one sample ($n$ or $m$).
    pub dof: u32,
    /// The 95% bounds on the per-step average over runs.
    pub bounds: (f64, f64),
    /// The fraction of steps whose run-average lies inside the bounds.
    ///
    /// About 0.95 when the filter is consistent.
    pub fraction_inside: f64,
    /// The number of steps that had a sample from every run.
    pub steps_checked: u32,
}

impl Consistency {
    /// Builds the statistic from per-step sums over runs.
    fn from_sums(sums: &[(f64, u32)], runs: u32, dof: u32) -> Self {
        let bounds = chi_squared_bounds(runs, dof);
        let (mut total, mut count, mut inside, mut checked) = (0.0, 0.0, 0.0, 0_u32);
        for &(sum, samples) in sums {
            total += sum;
            count += f64::from(samples);
            if samples == runs && runs > 0 {
                checked = checked.saturating_add(1);
                let average = sum / f64::from(runs);
                if bounds.0 <= average && average <= bounds.1 {
                    inside += 1.0;
                }
            }
        }
        Self {
            mean: if count > 0.0 { total / count } else { f64::NAN },
            dof,
            bounds,
            fraction_inside: if checked > 0 {
                inside / f64::from(checked)
            } else {
                f64::NAN
            },
            steps_checked: checked,
        }
    }
}

/// Accumulates RMSE, NEES, NIS and runtime over Monte Carlo runs.
///
/// Record each step with [`record`](MonteCarlo::record) (and time it with
/// [`time`](MonteCarlo::time) if wanted), then read the [`Summary`].
///
/// # Examples
///
/// See the [crate example](crate).
///
/// ```
/// use estimate_examples::MonteCarlo;
///
/// let metrics = MonteCarlo::new(100, 50);
/// assert_eq!(metrics.summary("none").rmse, 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct MonteCarlo {
    /// $N$.
    runs: u32,
    /// Per step: sum of NEES over runs, and how many runs contributed.
    nees: Vec<(f64, u32)>,
    /// Per step: sum of NIS over runs, and how many runs contributed.
    nis: Vec<(f64, u32)>,
    /// Sum of $\lVert e \rVert^2$ and the count.
    squared_error: (f64, f64),
    /// State and measurement degrees of freedom, from the first record.
    dof: (u32, u32),
    /// Total time measured and the number of steps timed.
    runtime: (Duration, u32),
}

impl MonteCarlo {
    /// An empty accumulator for `runs` runs of `steps` steps.
    ///
    /// # Arguments
    ///
    /// * `runs` - The number of runs $N$.
    /// * `steps` - The number of steps $K$ per run.
    ///
    /// # Returns
    ///
    /// The accumulator.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::MonteCarlo;
    ///
    /// let metrics = MonteCarlo::new(50, 100);
    /// # let _ = metrics;
    /// ```
    pub fn new(runs: u32, steps: u32) -> Self {
        let steps = usize::try_from(steps).unwrap_or(0);
        Self {
            runs,
            nees: vec![(0.0, 0); steps],
            nis: vec![(0.0, 0); steps],
            squared_error: (0.0, 0.0),
            dof: (0, 0),
            runtime: (Duration::ZERO, 0),
        }
    }

    /// Records one step of one run: the posterior against the truth, and the update's report.
    ///
    /// # Arguments
    ///
    /// * `step` - The step index $k$, from 0.
    /// * `estimate` - The posterior mean $\hat x_k$.
    /// * `covariance` - The posterior covariance $P_k$.
    /// * `truth` - The true state $x_k$.
    /// * `report` - The update's report, for the NIS.
    ///
    /// # Returns
    ///
    /// `Ok(())` once recorded. Steps past the `steps` given to [`new`](MonteCarlo::new) count
    /// toward the RMSE and means but not the per-step bounds.
    ///
    /// # Errors
    ///
    /// As for [`nees`].
    ///
    /// # Examples
    ///
    /// See the [crate example](crate).
    ///
    /// ```
    /// # use estimate::covariance::{Covariance, Dense};
    /// # use estimate::gaussian::GaussianReport;
    /// # use estimate::nalgebra::{Matrix1, Vector1};
    /// use estimate_examples::MonteCarlo;
    ///
    /// # let gain = Dense::new(Matrix1::new(1.0))?.gain(&Matrix1::new(1.0), &Matrix1::new(1.0))?;
    /// # let report = GaussianReport::new(&gain, Vector1::new(0.0))?;
    /// let mut metrics = MonteCarlo::new(1, 1);
    /// metrics.record(0, &Vector1::new(1.0), &Matrix1::new(1.0), &Vector1::new(0.0), &report)?;
    /// assert_eq!(metrics.summary("one").rmse, 1.0);
    /// # Ok::<(), estimate::FilterError>(())
    /// ```
    pub fn record<X, M>(
        &mut self,
        step: usize,
        estimate: &X,
        covariance: &StateMatrix<X>,
        truth: &X,
        report: &GaussianReport<f64, M>,
    ) -> Result<(), FilterError>
    where
        X: Manifold<Scalar = f64>,
        M: Dim,
        DefaultAllocator: Allocator<X::Dim> + Allocator<X::Dim, X::Dim> + Allocator<M> + Allocator<M, M>,
    {
        let value = nees(estimate, covariance, truth)?;
        let error = estimate.boxminus(truth);
        self.squared_error.0 += error.norm_squared();
        self.squared_error.1 += 1.0;
        let state_dof = u32::try_from(error.nrows()).unwrap_or(u32::MAX);
        let measurement_dof = u32::try_from(report.innovation().nrows()).unwrap_or(u32::MAX);
        self.dof = (state_dof, measurement_dof);
        if let Some(slot) = self.nees.get_mut(step) {
            slot.0 += value;
            slot.1 = slot.1.saturating_add(1);
        }
        if let Some(slot) = self.nis.get_mut(step) {
            slot.0 += report.nis();
            slot.1 = slot.1.saturating_add(1);
        }
        Ok(())
    }

    /// Runs `work` and adds its wall-clock time to the per-step runtime.
    ///
    /// # Arguments
    ///
    /// * `work` - One filter step (predict and update).
    ///
    /// # Returns
    ///
    /// Whatever `work` returns.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::MonteCarlo;
    ///
    /// let mut metrics = MonteCarlo::new(1, 1);
    /// let answer = metrics.time(|| 6 * 7);
    /// assert_eq!(answer, 42);
    /// assert!(metrics.summary("timed").runtime_per_step.is_some());
    /// ```
    pub fn time<R>(&mut self, work: impl FnOnce() -> R) -> R {
        let start = Instant::now();
        let result = work();
        self.runtime.0 = self.runtime.0.saturating_add(start.elapsed());
        self.runtime.1 = self.runtime.1.saturating_add(1);
        result
    }

    /// The summary of everything recorded.
    ///
    /// # Arguments
    ///
    /// * `name` - A label for the printed table, usually the filter's name.
    ///
    /// # Returns
    ///
    /// RMSE, NEES and NIS against their bounds, and the runtime per step.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::MonteCarlo;
    ///
    /// let summary = MonteCarlo::new(10, 10).summary("KF");
    /// assert_eq!(summary.name, "KF");
    /// ```
    pub fn summary(&self, name: &str) -> Summary {
        let rmse = if self.squared_error.1 > 0.0 {
            (self.squared_error.0 / self.squared_error.1).sqrt()
        } else {
            0.0
        };
        Summary {
            name: name.to_owned(),
            rmse,
            nees: Consistency::from_sums(&self.nees, self.runs, self.dof.0),
            nis: Consistency::from_sums(&self.nis, self.runs, self.dof.1),
            runtime_per_step: self.runtime.0.checked_div(self.runtime.1),
        }
    }
}

/// The result of a Monte Carlo evaluation, printed as one row of a table.
///
/// # Examples
///
/// ```
/// use estimate_examples::{MonteCarlo, Summary};
///
/// let summary = MonteCarlo::new(1, 1).summary("KF");
/// println!("{}", Summary::HEADER);
/// println!("{summary}");
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// The label, usually the filter's name.
    pub name: String,
    /// Root mean squared error over every run and step.
    pub rmse: f64,
    /// NEES statistics.
    pub nees: Consistency,
    /// NIS statistics.
    pub nis: Consistency,
    /// Mean wall-clock time per timed step, if any step was timed.
    pub runtime_per_step: Option<Duration>,
}

impl Summary {
    /// The table header matching [`Summary`]'s `Display`.
    pub const HEADER: &str =
        "filter          RMSE      NEES (95% bounds, % steps in)      NIS (95% bounds, % steps in)       µs/step";
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let consistency = |statistic: &Consistency| {
            format!(
                "{:6.3} [{:5.3}, {:5.3}] {:5.1}%",
                statistic.mean,
                statistic.bounds.0,
                statistic.bounds.1,
                100.0 * statistic.fraction_inside
            )
        };
        let micros = self.runtime_per_step.map_or_else(
            || "-".to_owned(),
            |duration| format!("{:.2}", duration.as_secs_f64() * 1e6),
        );
        write!(
            f,
            "{:<14} {:8.4}  {:<34} {:<34} {}",
            self.name,
            self.rmse,
            consistency(&self.nees),
            consistency(&self.nis),
            micros
        )
    }
}

/// A CSV file with a fixed header, one row of numbers per step.
///
/// Files go under `target/examples/<example>/` (or `$ESTIMATE_OUTPUT/<example>/`), named by the
/// caller, usually `run-<i>.csv`. The plotting script `docs/scripts/plot.py` reads them.
///
/// # Examples
///
/// ```no_run
/// use estimate_examples::Csv;
///
/// let mut csv = Csv::create("random_walk", "run-0.csv", &["time", "truth", "estimate"])?;
/// csv.row(&[1.0, 0.1, 0.05])?;
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug)]
pub struct Csv {
    /// The buffered file.
    writer: BufWriter<File>,
    /// Where it is.
    path: PathBuf,
}

impl Csv {
    /// Creates (or truncates) a CSV file and writes its header.
    ///
    /// # Arguments
    ///
    /// * `example` - The example's name: the subdirectory.
    /// * `file` - The file name.
    /// * `header` - The column names.
    ///
    /// # Returns
    ///
    /// The open file.
    ///
    /// # Errors
    ///
    /// Any I/O error creating the directory or file.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use estimate_examples::Csv;
    ///
    /// let csv = Csv::create("random_walk", "run-0.csv", &["time", "truth"])?;
    /// println!("writing {}", csv.path().display());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn create(example: &str, file: &str, header: &[&str]) -> io::Result<Self> {
        let directory = output_directory().join(example);
        fs::create_dir_all(&directory)?;
        let path = directory.join(file);
        let mut writer = BufWriter::new(File::create(&path)?);
        writeln!(writer, "{}", header.join(","))?;
        Ok(Self { writer, path })
    }

    /// Appends one row.
    ///
    /// Values are written with Rust's shortest round-trip formatting, so the same numbers give the
    /// same bytes on every platform.
    ///
    /// # Arguments
    ///
    /// * `values` - One number per column.
    ///
    /// # Returns
    ///
    /// `Ok(())` once written to the buffer.
    ///
    /// # Errors
    ///
    /// Any I/O error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use estimate_examples::Csv;
    /// let mut csv = Csv::create("random_walk", "run-0.csv", &["time", "truth"])?;
    /// csv.row(&[1.0, 0.25])?;
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn row(&mut self, values: &[f64]) -> io::Result<()> {
        let line: Vec<String> = values.iter().map(f64::to_string).collect();
        writeln!(self.writer, "{}", line.join(","))
    }

    /// The file's path.
    ///
    /// # Returns
    ///
    /// Where the file is being written.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use estimate_examples::Csv;
    /// let csv = Csv::create("random_walk", "run-0.csv", &["time"])?;
    /// assert!(csv.path().ends_with("random_walk/run-0.csv"));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// `$ESTIMATE_OUTPUT`, or `target/examples` in the workspace.
fn output_directory() -> PathBuf {
    std::env::var_os("ESTIMATE_OUTPUT").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("target")
                .join("examples")
        },
        PathBuf::from,
    )
}

#[cfg(test)]
mod tests {
    use super::{MonteCarlo, Options, chi_squared_bounds};

    /// Wilson–Hilferty against tabulated $\chi^2$ quantiles.
    #[test]
    fn chi_squared_bounds_match_tables() {
        // χ²_100(0.025) = 74.222, χ²_100(0.975) = 129.561.
        let (lower, upper) = chi_squared_bounds(1, 100);
        assert!((lower - 74.222).abs() < 0.05, "{lower}");
        assert!((upper - 129.561).abs() < 0.05, "{upper}");
    }

    #[test]
    fn options_parse() {
        let defaults = Options {
            seed: 1,
            runs: 2,
            steps: 3,
        };
        let parsed = Options::parse_from(["--seed", "9", "--steps", "4"], defaults).unwrap();
        assert_eq!(
            parsed,
            Options {
                seed: 9,
                runs: 2,
                steps: 4
            }
        );
        assert!(Options::parse_from(["--runs"], defaults).is_err());
        assert!(Options::parse_from(["--runs", "x"], defaults).is_err());
    }

    #[test]
    fn empty_summary_is_nan_not_panic() {
        let summary = MonteCarlo::new(0, 0).summary("empty");
        assert!(summary.nees.mean.is_nan());
        assert_eq!(summary.nees.steps_checked, 0);
    }
}
