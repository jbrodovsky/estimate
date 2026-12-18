//! Models for Lorenz-96 data assimilation: a chaotic ring of $n$ variables, half of them observed.
//!
//! The state is $x \in \mathbb{R}^n$ with $n$ chosen at run time (`DVector<f64>`, nalgebra's `Dyn`
//! dimension), so the same models run at $n = 20$ or $n = 160$. The models are shared by the
//! Lorenz-96 examples: the EKF and UKF baselines (#35) and the EnKF with $N < n$ members (#38).
//!
//! | Item | What it is |
//! |---|---|
//! | [`Lorenz96`] | the process: the RK4 flow map $\Phi_{\Delta t}$, plus $\mathcal{N}(0, qI)$ model error; finite-difference $F$ |
//! | [`TangentLinear`] | the same process, with $F$ from the tangent-linear model instead |
//! | [`Sampled`] | the same process for sampling filters, drawing its isotropic noise in $O(n)$ |
//! | [`EveryOther`] | the measurement $z = H x + v$ of $x_1, x_3, \dots$ (0-based indices $0, 2, \dots$) |
//! | [`Climatology`] | spun-up initial truths and the climatological mean and covariance |
//! | [`Skill`] | time-averaged RMSE over all and over the unobserved variables, and the spread |
//!
//! # Examples
//!
//! One assimilation cycle of an EKF with the analytic Jacobian, at $n = 40$:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Filter, Predict, Update};
//! use estimate::gaussian::Ekf;
//! use estimate::model::GaussianMeasurement;
//! use estimate_examples::Simulator;
//! use estimate_examples::lorenz96::{Climatology, EveryOther, Lorenz96, TangentLinear};
//!
//! let model = Lorenz96::standard(0.0);
//! let sensor = EveryOther { deviation: 1.0 };
//! let mut simulator = Simulator::new(1);
//! let climatology = Climatology::new(&model, 40, 1, &mut simulator)?;
//! let truth = climatology.starts.first().cloned().ok_or(FilterError::Degenerate)?;
//! let mut filter = Ekf::new(climatology.mean.clone(), Dense::new(climatology.covariance.clone())?)?;
//!
//! let truth = model.flow(&truth);
//! let measurement = simulator.measure(&sensor, &truth)?;
//! filter.predict(&TangentLinear(Lorenz96::standard(0.1)), &())?;
//! let report = filter.update(&sensor, &measurement)?;
//! assert_eq!(report.innovation().len(), 20);
//! assert_eq!(filter.belief().mean().len(), 40);
//! # Ok::<(), FilterError>(())
//! ```

use estimate::FilterError;
use estimate::model::{
    GaussianMeasurement, GaussianProcess, LinearizeMeasurement, LinearizeProcess, MeasurementModel, ProcessModel,
    SampleProcess,
};
use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use rand::Rng;

use crate::Simulator;

/// Cycles of free run from a random state before anything is kept, so the state is on the
/// attractor.
const SPIN_UP_CYCLES: u32 = 1000;
/// Cycles between successive initial truths: 5 time units, about 12 error-doubling times, so the
/// runs are independent.
const CYCLES_BETWEEN_STARTS: u32 = 100;
/// The fewest free-run cycles the climatology averages, so its covariance is full rank up to
/// $n$ in the thousands.
const MINIMUM_CLIMATOLOGY_CYCLES: u32 = 2000;

/// One variable and its neighbours on the ring: $x_{i-2}$, $x_{i-1}$, $x_i$ and $x_{i+1}$.
#[derive(Clone, Copy, Debug)]
struct Stencil {
    /// $x_{i-2}$.
    second_previous: f64,
    /// $x_{i-1}$.
    previous: f64,
    /// $x_i$.
    current: f64,
    /// $x_{i+1}$.
    next: f64,
}

/// Each variable of a ring with its neighbours, indices taken cyclically.
///
/// The ring is unrolled once, $(x_{n-2}, x_{n-1}, x_0, \dots, x_{n-1}, x_0)$, so window $i$ of
/// four is $(x_{i-2}, x_{i-1}, x_i, x_{i+1})$. For fewer than three variables the neighbours wrap
/// onto the variable itself.
fn stencils(values: &[f64]) -> Vec<Stencil> {
    let count = values.len();
    let unrolled: Vec<f64> = values
        .iter()
        .cycle()
        .skip(count.saturating_mul(2).saturating_sub(2))
        .take(count.saturating_add(3))
        .copied()
        .collect();
    unrolled
        .windows(4)
        .filter_map(|window| match *window {
            [second_previous, previous, current, next] => Some(Stencil {
                second_previous,
                previous,
                current,
                next,
            }),
            _ => None,
        })
        .collect()
}

/// The Lorenz-96 process: the flow map over one observation interval, with additive model error.
///
/// ```math
/// \frac{dx_i}{dt} = (x_{i+1} - x_{i-2})\, x_{i-1} - x_i + F, \qquad
/// x_{k+1} = \Phi_{\Delta t}(x_k) + w_k, \quad w_k \sim \mathcal{N}(0, q I_n)
/// ```
///
/// with cyclic indices. $\Phi_{\Delta t}$ is `substeps` classical Runge–Kutta (RK4) steps of
/// $h$ = `time_step`, so $\Delta t = $ `substeps` $\cdot h$. The dimension $n$ is the state's, so
/// one model serves every $n$.
///
/// [`LinearizeProcess`] keeps its default here: $F$ by central differences, $2n$ extra flow
/// evaluations. [`TangentLinear`] is the same process with the analytic $F$.
///
/// # Examples
///
/// ```
/// use estimate::model::GaussianProcess;
/// use estimate_examples::lorenz96::Lorenz96;
/// use nalgebra::DVector;
///
/// let model = Lorenz96::standard(0.0);
/// // x_i = F for every i is a fixed point.
/// let still = DVector::from_element(40, 8.0);
/// assert!((model.transition(&still, &()) - &still).amax() < 1e-12);
/// ```
// --8<-- [start:model]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lorenz96 {
    /// The forcing $F$; the system is chaotic for $F = 8$.
    pub forcing: f64,
    /// The RK4 substep $h$, in model time units.
    pub time_step: f64,
    /// The number of substeps per observation interval, $\Delta t / h$.
    pub substeps: u32,
    /// The model error variance $q$ added to every variable once per observation interval.
    pub model_error: f64,
}
// --8<-- [end:model]

impl Lorenz96 {
    /// The standard benchmark: $F = 8$, $\Delta t = 0.05$ in five RK4 substeps of $h = 0.01$.
    ///
    /// # Arguments
    ///
    /// * `model_error` - The variance $q$ of the additive model error per observation interval;
    ///   $0$ is the perfect model.
    ///
    /// # Returns
    ///
    /// The model.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Lorenz96;
    ///
    /// let model = Lorenz96::standard(0.0);
    /// assert!((model.observation_interval() - 0.05).abs() < 1e-15);
    /// ```
    pub const fn standard(model_error: f64) -> Self {
        Self {
            forcing: 8.0,
            time_step: 0.01,
            substeps: 5,
            model_error,
        }
    }

    /// The observation interval $\Delta t$ = `substeps` $\cdot h$.
    ///
    /// # Returns
    ///
    /// $\Delta t$, in model time units.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Lorenz96;
    ///
    /// let model = Lorenz96 { substeps: 10, ..Lorenz96::standard(0.0) };
    /// assert!((model.observation_interval() - 0.1).abs() < 1e-15);
    /// ```
    pub fn observation_interval(&self) -> f64 {
        f64::from(self.substeps) * self.time_step
    }

    // --8<-- [start:derivative]
    /// The time derivative $\dot x$.
    ///
    /// ```math
    /// \dot x_i = (x_{i+1} - x_{i-2})\, x_{i-1} - x_i + F
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x$, any length; indices wrap around.
    ///
    /// # Returns
    ///
    /// $\dot x$, the same length as $x$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Lorenz96;
    /// use nalgebra::DVector;
    ///
    /// let model = Lorenz96::standard(0.0);
    /// let mut state = DVector::from_element(5, 8.0);
    /// state[0] = 9.0;
    /// let rate = model.derivative(&state);
    /// // ẋ₀ = (x₁ − x₃) x₄ − x₀ + F = (8 − 8)·8 − 9 + 8.
    /// assert_eq!(rate[0], -1.0);
    /// // ẋ₁ = (x₂ − x₄) x₀ − x₁ + F = 0; ẋ₂ = (x₃ − x₀) x₁ − x₂ + F = −8.
    /// assert_eq!((rate[1], rate[2]), (0.0, -8.0));
    /// ```
    pub fn derivative(&self, state: &DVector<f64>) -> DVector<f64> {
        DVector::from_vec(
            stencils(state.as_slice())
                .iter()
                .map(|x| (x.next - x.second_previous) * x.previous - x.current + self.forcing)
                .collect(),
        )
    }
    // --8<-- [end:derivative]

    /// The tangent-linear model: the derivative's Jacobian $J(x)$ applied to a perturbation.
    ///
    /// $J$ has four non-zero entries per row, so $J \delta$ costs $O(n)$:
    ///
    /// ```math
    /// (J \delta)_i = -x_{i-1}\, \delta_{i-2} + (x_{i+1} - x_{i-2})\, \delta_{i-1} - \delta_i
    ///   + x_{i-1}\, \delta_{i+1}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x$ the derivative is linearized at.
    /// * `perturbation` - The perturbation $\delta$, the same length as $x$.
    ///
    /// # Returns
    ///
    /// $J(x) \delta$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Lorenz96;
    /// use nalgebra::DVector;
    ///
    /// let model = Lorenz96::standard(0.0);
    /// let state = DVector::from_fn(6, |index, _| index as f64);
    /// let perturbation = DVector::from_fn(6, |index, _| if index == 2 { 1e-6 } else { 0.0 });
    /// // J δ matches the change in ẋ to first order.
    /// let change = model.derivative(&(&state + &perturbation)) - model.derivative(&state);
    /// assert!((model.tangent_linear(&state, &perturbation) - change).amax() < 1e-12);
    /// ```
    pub fn tangent_linear(&self, state: &DVector<f64>, perturbation: &DVector<f64>) -> DVector<f64> {
        let mut product = Vec::with_capacity(state.len());
        apply_tangent_linear(&coefficients(state), perturbation.as_slice(), &mut product);
        DVector::from_vec(product)
    }

    /// The flow map $\Phi_{\Delta t}$: `substeps` RK4 steps of $h$.
    ///
    /// ```math
    /// \begin{aligned}
    /// k_1 &= \dot x(x), & k_2 &= \dot x(x + \tfrac{h}{2} k_1), &
    /// k_3 &= \dot x(x + \tfrac{h}{2} k_2), & k_4 &= \dot x(x + h k_3), \\
    /// x &\leftarrow x + \tfrac{h}{6} (k_1 + 2 k_2 + 2 k_3 + k_4)
    /// \end{aligned}
    /// ```
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x_k$.
    ///
    /// # Returns
    ///
    /// $\Phi_{\Delta t}(x_k)$, without model error.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Lorenz96;
    /// use nalgebra::DVector;
    ///
    /// let coarse = Lorenz96::standard(0.0);
    /// let fine = Lorenz96 { time_step: 0.001, substeps: 50, ..coarse };
    /// let state = DVector::from_fn(40, |index, _| 8.0 + if index == 0 { 0.5 } else { 0.0 });
    /// // RK4 at h = 0.01 is accurate to well below the observation noise.
    /// assert!((coarse.flow(&state) - fine.flow(&state)).amax() < 1e-6);
    /// ```
    // --8<-- [start:flow]
    pub fn flow(&self, state: &DVector<f64>) -> DVector<f64> {
        let step = self.time_step;
        let mut state = state.clone();
        for _ in 0..self.substeps {
            let first = self.derivative(&state);
            let second = self.derivative(&(&state + &first * (step / 2.0)));
            let third = self.derivative(&(&state + &second * (step / 2.0)));
            let fourth = self.derivative(&(&state + &third * step));
            state += (first + second * 2.0 + third * 2.0 + fourth) * (step / 6.0);
        }
        state
    }
    // --8<-- [end:flow]

    /// The flow map and its Jacobian $M = \partial \Phi_{\Delta t} / \partial x$, integrated together.
    ///
    /// Each RK4 stage of the state is matched by the same stage of the tangent-linear model
    /// $\dot M = J(x) M$, linearized at that stage's state, starting from $M = I$:
    ///
    /// ```math
    /// \begin{aligned}
    /// K_1 &= J(x) M, & K_2 &= J(x + \tfrac{h}{2} k_1) (M + \tfrac{h}{2} K_1), \\
    /// K_3 &= J(x + \tfrac{h}{2} k_2) (M + \tfrac{h}{2} K_2), & K_4 &= J(x + h k_3) (M + h K_3), \\
    /// M &\leftarrow M + \tfrac{h}{6} (K_1 + 2 K_2 + 2 K_3 + K_4)
    /// \end{aligned}
    /// ```
    ///
    /// That is the exact derivative of the discrete RK4 map, not an approximation of the
    /// continuous one, so it agrees with central differences of [`flow`](Self::flow) to their
    /// truncation error. It costs about $n$ flow evaluations, against $2n$ for central
    /// differences, and needs no step size.
    ///
    /// # Arguments
    ///
    /// * `state` - The state $x_k$.
    ///
    /// # Returns
    ///
    /// $\Phi_{\Delta t}(x_k)$ and $M$, $n \times n$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Lorenz96;
    /// use nalgebra::DVector;
    ///
    /// let model = Lorenz96::standard(0.0);
    /// let state = DVector::from_fn(40, |index, _| 8.0 + (index as f64).sin());
    /// let (next, jacobian) = model.flow_and_jacobian(&state);
    /// assert_eq!(next, model.flow(&state));
    /// assert_eq!(jacobian.shape(), (40, 40));
    /// ```
    pub fn flow_and_jacobian(&self, state: &DVector<f64>) -> (DVector<f64>, DMatrix<f64>) {
        let step = self.time_step;
        let mut state = state.clone();
        let mut jacobian = DMatrix::identity(state.len(), state.len());
        for _ in 0..self.substeps {
            let first = self.derivative(&state);
            let first_tangent = tangent_linear_columns(&state, &jacobian);
            let second_state = &state + &first * (step / 2.0);
            let second = self.derivative(&second_state);
            let second_tangent = tangent_linear_columns(&second_state, &(&jacobian + &first_tangent * (step / 2.0)));
            let third_state = &state + &second * (step / 2.0);
            let third = self.derivative(&third_state);
            let third_tangent = tangent_linear_columns(&third_state, &(&jacobian + &second_tangent * (step / 2.0)));
            let fourth_state = &state + &third * step;
            let fourth = self.derivative(&fourth_state);
            let fourth_tangent = tangent_linear_columns(&fourth_state, &(&jacobian + &third_tangent * step));
            state += (first + second * 2.0 + third * 2.0 + fourth) * (step / 6.0);
            jacobian += (first_tangent + second_tangent * 2.0 + third_tangent * 2.0 + fourth_tangent) * (step / 6.0);
        }
        (state, jacobian)
    }
}

/// $J(x) M$, the tangent-linear model applied to each column of $M$.
fn tangent_linear_columns(state: &DVector<f64>, tangents: &DMatrix<f64>) -> DMatrix<f64> {
    let coefficients = coefficients(state);
    let mut entries = Vec::with_capacity(tangents.len());
    // Column-major storage: each chunk of n entries is one column of M.
    for column in tangents.as_slice().chunks(state.len().max(1)) {
        apply_tangent_linear(&coefficients, column, &mut entries);
    }
    DMatrix::from_vec(tangents.nrows(), tangents.ncols(), entries)
}

/// The non-constant entries of each row of $J(x)$: $x_{i-1}$ and $x_{i+1} - x_{i-2}$.
fn coefficients(state: &DVector<f64>) -> Vec<(f64, f64)> {
    stencils(state.as_slice())
        .iter()
        .map(|x| (x.previous, x.next - x.second_previous))
        .collect()
}

/// Appends $J \delta$ to `product`, with $J$ given by its [`coefficients`]:
/// $(J \delta)_i = x_{i-1} (\delta_{i+1} - \delta_{i-2}) + (x_{i+1} - x_{i-2})\, \delta_{i-1} - \delta_i$.
fn apply_tangent_linear(coefficients: &[(f64, f64)], perturbation: &[f64], product: &mut Vec<f64>) {
    product.extend(
        coefficients
            .iter()
            .zip(&stencils(perturbation))
            .map(|(&(previous, difference), delta)| {
                previous * (delta.next - delta.second_previous) + difference * delta.previous - delta.current
            }),
    );
}

// --8<-- [start:process]
// Layer 1, what the model is: a process on a state whose length is set at run time. The
// observation interval is fixed and nothing drives the system, so there is no input.
impl ProcessModel<DVector<f64>> for Lorenz96 {
    type Input = ();
}

// Layer 2, what it can compute: the mean f(x) and the covariance Q. The EKF and the UKF call
// both in `predict`; the UKF calls `transition` once per sigma point.
impl GaussianProcess<DVector<f64>> for Lorenz96 {
    /// $f(x) = \Phi_{\Delta t}(x)$.
    fn transition(&self, state: &DVector<f64>, _input: &()) -> DVector<f64> {
        self.flow(state)
    }

    /// $Q = q I_n$.
    fn process_noise(&self, state: &DVector<f64>, _input: &()) -> DMatrix<f64> {
        DMatrix::identity(state.len(), state.len()) * self.model_error
    }
}

// What the EKF also needs: the Jacobian F. The impl is empty, so `transition_jacobian` keeps
// its default: central differences of `transition`, 2n extra flow evaluations per predict.
impl LinearizeProcess<DVector<f64>> for Lorenz96 {}
// --8<-- [end:process]

// The same model on a fixed-size state, for any dimension N known at compile time. The state is
// a stack-allocated `SVector<f64, N>`, nothing is allocated, and a state of the wrong length
// does not compile. This is the "Fixed size" tab on the Lorenz-96 page; the examples run the
// dynamic impls above, because their dimension is a command-line option.
// --8<-- [start:process_fixed]
impl<const N: usize> ProcessModel<SVector<f64, N>> for Lorenz96 {
    type Input = ();
}

impl<const N: usize> GaussianProcess<SVector<f64, N>> for Lorenz96 {
    /// $f(x) = \Phi_{\Delta t}(x)$: the same RK4 substeps, on stack vectors.
    fn transition(&self, state: &SVector<f64, N>, _input: &()) -> SVector<f64, N> {
        let step = self.time_step;
        let mut state = *state;
        for _ in 0..self.substeps {
            let first = self.fixed_derivative(&state);
            let second = self.fixed_derivative(&(state + first * (step / 2.0)));
            let third = self.fixed_derivative(&(state + second * (step / 2.0)));
            let fourth = self.fixed_derivative(&(state + third * step));
            state += (first + second * 2.0 + third * 2.0 + fourth) * (step / 6.0);
        }
        state
    }

    /// $Q = q I_n$. The size comes from the type, not from the state.
    fn process_noise(&self, _state: &SVector<f64, N>, _input: &()) -> SMatrix<f64, N, N> {
        SMatrix::identity() * self.model_error
    }
}

impl<const N: usize> LinearizeProcess<SVector<f64, N>> for Lorenz96 {}

impl Lorenz96 {
    /// $\dot x_i = (x_{i+1} - x_{i-2})\, x_{i-1} - x_i + F$ on a fixed-size state.
    fn fixed_derivative<const N: usize>(&self, state: &SVector<f64, N>) -> SVector<f64, N> {
        // The ring, started `shift` places on: `ring(1)` yields x_{i+1} where `ring(0)` yields x_i.
        let ring = |shift: usize| state.iter().copied().cycle().skip(shift);
        let rates = ring(N.saturating_sub(2))
            .zip(ring(N.saturating_sub(1)))
            .zip(ring(0))
            .zip(ring(1))
            .map(|(((second_previous, previous), current), next)| {
                (next - second_previous) * previous - current + self.forcing
            });
        SVector::from_iterator(rates)
    }
}
// --8<-- [end:process_fixed]

/// The Lorenz-96 process with the analytic Jacobian.
///
/// The tangent-linear model replaces finite differences. The same $f$ and $Q$ as the
/// [`Lorenz96`] it wraps; only [`LinearizeProcess`] is overridden, with $F = M$ from
/// [`Lorenz96::flow_and_jacobian`].
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::LinearizeProcess;
/// use estimate_examples::lorenz96::{Lorenz96, TangentLinear};
/// use nalgebra::DVector;
///
/// let model = Lorenz96::standard(0.0);
/// let state = DVector::from_fn(40, |index, _| 8.0 + (index as f64).cos());
/// let analytic = TangentLinear(model).transition_jacobian(&state, &())?;
/// let finite_differences = model.transition_jacobian(&state, &())?;
/// assert!((analytic - finite_differences).amax() < 1e-6);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:tangent_linear]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangentLinear(pub Lorenz96);

// Layer 1: the same state and input as the model it wraps.
impl ProcessModel<DVector<f64>> for TangentLinear {
    type Input = ();
}

// Layer 2: the same f and Q, passed straight through.
impl GaussianProcess<DVector<f64>> for TangentLinear {
    /// $f(x) = \Phi_{\Delta t}(x)$, from the wrapped model.
    fn transition(&self, state: &DVector<f64>, input: &()) -> DVector<f64> {
        self.0.transition(state, input)
    }

    /// $Q = q I_n$, from the wrapped model.
    fn process_noise(&self, state: &DVector<f64>, input: &()) -> DMatrix<f64> {
        self.0.process_noise(state, input)
    }
}

// The one capability that differs: the EKF's `predict` gets the analytic Jacobian. A model
// may return an error here, and the filter passes it on.
impl LinearizeProcess<DVector<f64>> for TangentLinear {
    /// $F = M = \partial \Phi_{\Delta t} / \partial x$, integrated alongside the state.
    fn transition_jacobian(&self, state: &DVector<f64>, _input: &()) -> Result<DMatrix<f64>, FilterError> {
        let (_, jacobian) = self.0.flow_and_jacobian(state);
        if jacobian.iter().all(|entry| entry.is_finite()) {
            Ok(jacobian)
        } else {
            Err(FilterError::NonFinite)
        }
    }
}
// --8<-- [end:tangent_linear]

/// The Lorenz-96 process for sampling filters, drawing its model error one variable at a time.
///
/// Every [`GaussianProcess`] is already a [`SampleProcess`], but that blanket impl factors $Q$
/// on every draw, $O(n^3)$ per ensemble member. $Q = q I$ needs no factor:
///
/// ```math
/// x' = \Phi_{\Delta t}(x) + \sqrt{q}\, \xi, \qquad \xi \sim \mathcal{N}(0, I_n)
/// ```
///
/// so a draw costs one flow evaluation and $n$ normal draws.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::SampleProcess;
/// use estimate_examples::lorenz96::{Lorenz96, Sampled};
/// use nalgebra::DVector;
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
///
/// let state = DVector::from_fn(40, |index, _| 8.0 + (index as f64).sin());
/// let mut rng = StdRng::seed_from_u64(1);
/// // With q = 0 a draw is the flow map itself.
/// let perfect = Sampled(Lorenz96::standard(0.0)).sample(&state, &(), &mut rng)?;
/// assert_eq!(perfect, Lorenz96::standard(0.0).flow(&state));
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:sampled]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampled(pub Lorenz96);

// Layer 1: the same state and input as the model it wraps.
impl ProcessModel<DVector<f64>> for Sampled {
    type Input = ();
}

// Layer 2: one random draw of the next state, written directly. The EnKF calls `sample` once
// per member in `predict`, with its own generator. `Sampled` has no `GaussianProcess` impl; if
// it had one, the library's blanket `SampleProcess` would conflict with this one.
impl SampleProcess<DVector<f64>> for Sampled {
    /// A draw $x' = \Phi_{\Delta t}(x) + \sqrt{q}\, \xi$.
    fn sample<R: rand::Rng + ?Sized>(
        &self,
        state: &DVector<f64>,
        _input: &(),
        rng: &mut R,
    ) -> Result<DVector<f64>, FilterError> {
        let mut next = self.0.flow(state);
        if self.0.model_error > 0.0 {
            let deviation = self.0.model_error.sqrt();
            for entry in &mut next {
                *entry += deviation * standard_normal(rng);
            }
        }
        if next.iter().all(|entry| entry.is_finite()) {
            Ok(next)
        } else {
            Err(FilterError::NonFinite)
        }
    }
}
// --8<-- [end:sampled]

/// A standard normal draw by the Box–Muller transform.
fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let uniform = |rng: &mut R| (f64::from(rng.next_u32()) + 0.5) / 4_294_967_296.0;
    let radius = (-2.0 * uniform(rng).ln()).sqrt();
    radius * (std::f64::consts::TAU * uniform(rng)).cos()
}

/// The measurement of every other variable, $x_1, x_3, \dots, x_{n-1}$, with independent noise.
///
/// In 0-based indices the observed variables are $0, 2, 4, \dots$; the odd ones are recovered
/// only through the dynamics' coupling.
///
/// ```math
/// z = H x + v, \qquad
/// H = \begin{bmatrix} e_1 & e_3 & \cdots & e_{n-1} \end{bmatrix}^\top \in \mathbb{R}^{m \times n},
/// \qquad v \sim \mathcal{N}(0, \sigma_o^2 I_m), \qquad m = \lceil n / 2 \rceil
/// ```
///
/// The model is linear, but $h$ is written as the selection it is rather than as a product with
/// the dense $H$: $O(m)$ instead of $O(mn)$. That matters to the serial ensemble adjustment
/// filter, which evaluates $h$ on every member once per observed component. The EKF's
/// [`LinearizeMeasurement`] gets the exact $H$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::{GaussianMeasurement, LinearizeMeasurement};
/// use estimate_examples::lorenz96::EveryOther;
/// use nalgebra::DVector;
///
/// let sensor = EveryOther { deviation: 1.0 };
/// let state = DVector::from_vec(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
/// assert_eq!(sensor.observe(&state), DVector::from_vec(vec![0.0, 2.0, 4.0]));
/// assert_eq!(sensor.observation_jacobian(&state)? * &state, sensor.observe(&state));
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:every_other]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EveryOther {
    /// The observation noise $\sigma_o$.
    pub deviation: f64,
}

// Layer 1, what the model is: a measurement of a run-time-sized state, itself a vector whose
// length (half the state's) is set at run time.
impl MeasurementModel<DVector<f64>> for EveryOther {
    type Z = DVector<f64>;
}

// Layer 2, what it can compute: the mean h(x) and the covariance R. Every filter here calls
// both in `update`: the EKF, the UKF and the EnKF.
impl GaussianMeasurement<DVector<f64>> for EveryOther {
    /// $h(x) = (x_0, x_2, x_4, \dots)$.
    fn observe(&self, state: &DVector<f64>) -> DVector<f64> {
        DVector::from_vec(state.iter().step_by(2).copied().collect())
    }

    /// $R = \sigma_o^2 I_m$.
    fn measurement_noise(&self, state: &DVector<f64>) -> DMatrix<f64> {
        let observed = state.len().div_ceil(2);
        DMatrix::identity(observed, observed) * self.deviation.powi(2)
    }
}

// What the EKF also needs: the Jacobian H, here exact and constant.
impl LinearizeMeasurement<DVector<f64>> for EveryOther {
    /// $H$: row $j$ is $e_{2j}^\top$ (0-based).
    fn observation_jacobian(&self, state: &DVector<f64>) -> Result<DMatrix<f64>, FilterError> {
        let dimension = state.len();
        Ok(DMatrix::from_fn(dimension.div_ceil(2), dimension, |row, column| {
            if column.checked_sub(row) == Some(row) { 1.0 } else { 0.0 }
        }))
    }
}
// --8<-- [end:every_other]

/// Whether [`EveryOther`] observes the variable at a 0-based index: the even ones.
///
/// # Arguments
///
/// * `index` - The 0-based index $i$ of the variable.
///
/// # Returns
///
/// `true` for even $i$.
///
/// # Examples
///
/// ```
/// use estimate_examples::lorenz96::is_observed;
///
/// assert!(is_observed(0) && !is_observed(1) && is_observed(38));
/// ```
pub const fn is_observed(index: usize) -> bool {
    index.is_multiple_of(2)
}

/// Initial truths on the attractor, and the climatology: the attractor's mean and covariance.
///
/// A free run starts from $F + \mathcal{N}(0, 1)$ in every variable, is spun up for 1000 cycles
/// (50 time units) and discarded, then keeps one initial truth every 100 cycles. The mean and
/// covariance are over every cycle after the spin-up, at least 2000 of them. They are the
/// natural prior when the state is unknown: an estimate no better than a random state on the
/// attractor.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::Simulator;
/// use estimate_examples::lorenz96::{Climatology, Lorenz96};
///
/// let climatology = Climatology::new(&Lorenz96::standard(0.0), 40, 3, &mut Simulator::new(5))?;
/// assert_eq!(climatology.starts.len(), 3);
/// // At F = 8 each variable has mean about 2.3 and standard deviation about 3.6.
/// assert!((climatology.mean.mean() - 2.3).abs() < 0.3);
/// assert!((climatology.covariance.diagonal().mean().sqrt() - 3.6).abs() < 0.3);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Climatology {
    /// One initial truth per run, each 100 cycles after the last.
    pub starts: Vec<DVector<f64>>,
    /// The time-averaged state.
    pub mean: DVector<f64>,
    /// The time-averaged covariance about the mean, $n \times n$.
    pub covariance: DMatrix<f64>,
}

impl Climatology {
    /// Runs the model freely, keeping initial truths and averaging the climatology.
    ///
    /// The free run uses the flow map without model error.
    ///
    /// # Arguments
    ///
    /// * `model` - The process; only its flow map is used.
    /// * `dimension` - The state dimension $n$.
    /// * `runs` - How many initial truths to keep.
    /// * `simulator` - The random stream for the free run's random start.
    ///
    /// # Returns
    ///
    /// The initial truths and the climatological mean and covariance.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if the free run blows up, as it does for a time step too large
    /// for RK4.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::Simulator;
    /// use estimate_examples::lorenz96::{Climatology, Lorenz96};
    ///
    /// let climatology = Climatology::new(&Lorenz96::standard(0.0), 20, 2, &mut Simulator::new(5))?;
    /// assert_eq!(climatology.covariance.shape(), (20, 20));
    /// let blown_up = Lorenz96 { time_step: 2.0, ..Lorenz96::standard(0.0) };
    /// assert_eq!(Climatology::new(&blown_up, 20, 2, &mut Simulator::new(5)), Err(FilterError::NonFinite));
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn new(model: &Lorenz96, dimension: usize, runs: u32, simulator: &mut Simulator) -> Result<Self, FilterError> {
        let mut state = DVector::from_fn(dimension, |_, _| model.forcing + simulator.standard_normal());
        for _ in 0..SPIN_UP_CYCLES {
            state = model.flow(&state);
        }
        let cycles = runs
            .saturating_mul(CYCLES_BETWEEN_STARTS)
            .max(MINIMUM_CLIMATOLOGY_CYCLES);
        let mut starts = Vec::new();
        let mut sum = DVector::zeros(dimension);
        let mut sum_of_products = DMatrix::zeros(dimension, dimension);
        for cycle in 1..=cycles {
            state = model.flow(&state);
            if !state.iter().all(|entry| entry.is_finite()) {
                return Err(FilterError::NonFinite);
            }
            sum += &state;
            sum_of_products.ger(1.0, &state, &state, 1.0);
            if cycle.is_multiple_of(CYCLES_BETWEEN_STARTS) && starts.len() < usize::try_from(runs).unwrap_or(usize::MAX)
            {
                starts.push(state.clone());
            }
        }
        let count = f64::from(cycles);
        let mean = sum / count;
        // Σ = E[x xᵀ] − x̄ x̄ᵀ, with the unbiased 1/(K − 1).
        let mut covariance = sum_of_products / (count - 1.0);
        covariance.ger(-count / (count - 1.0), &mean, &mean, 1.0);
        Ok(Self {
            starts,
            mean,
            covariance,
        })
    }
}

/// Time-averaged skill of one filter: RMSE over all and over the unobserved variables, and spread.
///
/// Each recorded step adds its per-variable mean squared error and mean variance:
///
/// ```math
/// \text{RMSE} = \sqrt{\frac{1}{K} \sum_k \frac{1}{n} \lVert x_k - \hat x_k \rVert^2}, \qquad
/// \text{spread} = \sqrt{\frac{1}{K} \sum_k \frac{1}{n} \operatorname{tr} P_k}, \qquad
/// \text{spread-skill ratio} = \frac{\text{spread}}{\text{RMSE}}
/// ```
///
/// and the same RMSE over the unobserved (odd, 0-based) variables alone. A filter whose
/// covariance matches its error has a spread-skill ratio near 1; below 1 it is overconfident.
///
/// # Examples
///
/// ```
/// use estimate_examples::lorenz96::Skill;
/// use nalgebra::DVector;
///
/// let mut skill = Skill::default();
/// // Error 1 in the observed variables, 3 in the unobserved; variance 5 per variable.
/// skill.record(&DVector::from_vec(vec![1.0, 3.0, 1.0, 3.0]), 20.0);
/// assert_eq!(skill.rmse(), 5.0_f64.sqrt());
/// assert_eq!(skill.unobserved_rmse(), 3.0);
/// assert_eq!(skill.spread_skill_ratio(), 1.0);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Skill {
    /// The sum over steps of $\frac{1}{n} \lVert e_k \rVert^2$.
    squared_error: f64,
    /// The sum over steps of the mean squared error of the unobserved variables.
    unobserved_squared_error: f64,
    /// The sum over steps of $\frac{1}{n} \operatorname{tr} P_k$.
    variance: f64,
    /// The number of steps recorded.
    steps: u32,
}

impl Skill {
    /// Records one step's error and covariance trace.
    ///
    /// # Arguments
    ///
    /// * `error` - The error $e_k = x_k - \hat x_k$.
    /// * `covariance_trace` - $\operatorname{tr} P_k$, the sum of the variances.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Skill;
    /// use nalgebra::DVector;
    ///
    /// let mut skill = Skill::default();
    /// skill.record(&DVector::from_vec(vec![2.0, 0.0]), 2.0);
    /// skill.record(&DVector::from_vec(vec![0.0, 0.0]), 2.0);
    /// assert_eq!(skill.rmse(), 1.0);
    /// assert_eq!(skill.spread(), 1.0);
    /// ```
    pub fn record(&mut self, error: &DVector<f64>, covariance_trace: f64) {
        let dimension = f64::from(u32::try_from(error.len()).unwrap_or(u32::MAX));
        let (unobserved_sum, unobserved_count) = error
            .iter()
            .enumerate()
            .filter(|&(index, _)| !is_observed(index))
            .fold((0.0, 0.0), |(sum, count), (_, value)| {
                (sum + value.powi(2), count + 1.0)
            });
        self.squared_error += error.norm_squared() / dimension;
        self.unobserved_squared_error += unobserved_sum / unobserved_count;
        self.variance += covariance_trace / dimension;
        self.steps = self.steps.saturating_add(1);
    }

    /// The time-averaged RMSE over every variable.
    ///
    /// # Returns
    ///
    /// The RMSE, or NaN if nothing was recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Skill;
    ///
    /// assert!(Skill::default().rmse().is_nan());
    /// ```
    pub fn rmse(&self) -> f64 {
        (self.squared_error / f64::from(self.steps)).sqrt()
    }

    /// The time-averaged RMSE over the unobserved variables.
    ///
    /// # Returns
    ///
    /// The RMSE of the odd (0-based) variables, or NaN if nothing was recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Skill;
    /// use nalgebra::DVector;
    ///
    /// let mut skill = Skill::default();
    /// skill.record(&DVector::from_vec(vec![5.0, 2.0]), 1.0);
    /// assert_eq!(skill.unobserved_rmse(), 2.0);
    /// ```
    pub fn unobserved_rmse(&self) -> f64 {
        (self.unobserved_squared_error / f64::from(self.steps)).sqrt()
    }

    /// The time-averaged spread, the root mean variance.
    ///
    /// # Returns
    ///
    /// The spread, or NaN if nothing was recorded.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Skill;
    /// use nalgebra::DVector;
    ///
    /// let mut skill = Skill::default();
    /// skill.record(&DVector::zeros(4), 16.0);
    /// assert_eq!(skill.spread(), 2.0);
    /// ```
    pub fn spread(&self) -> f64 {
        (self.variance / f64::from(self.steps)).sqrt()
    }

    /// The spread-skill ratio: spread over RMSE, ideally 1.
    ///
    /// # Returns
    ///
    /// The ratio; below 1 the filter is overconfident.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::lorenz96::Skill;
    /// use nalgebra::DVector;
    ///
    /// let mut skill = Skill::default();
    /// skill.record(&DVector::from_vec(vec![2.0, 2.0]), 2.0);
    /// assert_eq!(skill.spread_skill_ratio(), 0.5);
    /// ```
    pub fn spread_skill_ratio(&self) -> f64 {
        self.spread() / self.rmse()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A state on the attractor.
    fn on_attractor(dimension: usize, seed: u64) -> DVector<f64> {
        let model = Lorenz96::standard(0.0);
        let climatology = Climatology::new(&model, dimension, 1, &mut Simulator::new(seed)).unwrap();
        climatology.starts.into_iter().next().unwrap()
    }

    #[test]
    fn the_fixed_size_model_matches_the_dynamic_one() {
        let model = Lorenz96::standard(0.1);
        let dynamic = DVector::from_iterator(40, (0..40_u32).map(|index| 8.0 + f64::from(index).sin()));
        let fixed = SVector::<f64, 40>::from_column_slice(dynamic.as_slice());
        let (next_dynamic, next_fixed) = (model.transition(&dynamic, &()), model.transition(&fixed, &()));
        assert_eq!(next_dynamic.as_slice(), next_fixed.as_slice());
        assert_eq!(
            model.process_noise(&dynamic, &()).as_slice(),
            model.process_noise(&fixed, &()).as_slice()
        );
        // Both linearize by the same central differences.
        let jacobian_dynamic = model.transition_jacobian(&dynamic, &()).unwrap();
        let jacobian_fixed = model.transition_jacobian(&fixed, &()).unwrap();
        assert_eq!(jacobian_dynamic.as_slice(), jacobian_fixed.as_slice());
    }

    // --8<-- [start:jacobian_test]
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(16))]

        /// The tangent-linear Jacobian matches the library's central differences, at states on
        /// the attractor and at every dimension the examples use.
        #[test]
        fn tangent_linear_matches_finite_differences(seed in 0_u64..1000, dimension in prop::sample::select(vec![4_usize, 20, 40, 80])) {
            let model = Lorenz96::standard(0.0);
            let state = on_attractor(dimension, seed);
            let analytic = TangentLinear(model).transition_jacobian(&state, &()).unwrap();
            let finite_differences = model.transition_jacobian(&state, &()).unwrap();
            let difference = (&analytic - &finite_differences).amax();
            prop_assert!(difference < 1e-7 * analytic.amax(), "largest difference {difference:e}");
        }
    }
    // --8<-- [end:jacobian_test]

    /// The joint integration gives the same state as the plain flow, bit for bit.
    #[test]
    fn flow_and_jacobian_agrees_with_flow() {
        let model = Lorenz96::standard(0.0);
        let state = on_attractor(40, 3);
        assert_eq!(model.flow_and_jacobian(&state).0, model.flow(&state));
    }

    /// The sampled model's noise has variance q in every variable.
    #[test]
    fn sampled_noise_has_variance_q() {
        let model = Lorenz96::standard(0.25);
        let state = on_attractor(40, 4);
        let flow = model.flow(&state);
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(9);
        let draws = 2000;
        let mut sum_of_squares = 0.0;
        for _ in 0..draws {
            let next = Sampled(model).sample(&state, &(), &mut rng).unwrap();
            sum_of_squares += (next - &flow).norm_squared();
        }
        let variance = sum_of_squares / (f64::from(draws) * 40.0);
        assert!((variance - 0.25).abs() < 0.01, "variance {variance}");
    }

    /// Model error that is not finite is reported, not propagated.
    #[test]
    fn non_finite_samples_are_errors() {
        let model = Lorenz96 {
            model_error: f64::INFINITY,
            ..Lorenz96::standard(0.0)
        };
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(1);
        let state = DVector::from_element(8, 8.0);
        assert_eq!(
            Sampled(model).sample(&state, &(), &mut rng),
            Err(FilterError::NonFinite)
        );
        assert!(
            TangentLinear(model)
                .transition_jacobian(&DVector::from_element(8, f64::NAN), &())
                .is_err()
        );
    }
}
