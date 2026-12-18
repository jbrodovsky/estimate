//! Models for an SEIR outbreak with an unknown transmission rate, in two representations.
//!
//! A closed population of $N$ people is split into susceptible, exposed, infectious and removed
//! compartments, and the transmission rate $\beta$ is learned online by augmenting the state with
//! it. Daily reported cases are negative-binomial counts. The filters need different things from
//! the model, so this module gives the same system twice:
//!
//! | Model | State | Capability | Filters |
//! |---|---|---|---|
//! | [`SeirFlow`], [`SirFlow`] | [`Positive`]: $(S, E, I, R, \beta)$ on $\mathbb{R}_{>0}^n$ | [`GaussianProcess`] | UKF, EnKF, EAKF |
//! | [`ExpectedCases`] | the same | [`GaussianMeasurement`], moment-matched | UKF, EnKF, EAKF |
//! | [`SeirChain`], [`SirChain`] | $(S, E, I, R, \beta, C)$ on $\mathbb{R}^6$ (SIR: $\mathbb{R}^5$) | [`SampleProcess`] | particle filter |
//! | [`CaseCounts`] | the same | [`Likelihood`], the exact negative binomial | particle filter |
//! | [`DelayedReports`] | the same | [`Likelihood`], Poisson report increments by delay | particle filter under rollback |
//!
//! [`Positive`] is the positive-reals manifold, $x \boxplus \delta = x \odot e^{\delta}$: no
//! update can make a compartment negative, so nothing is clamped. [`Scenario`] draws the truth
//! from the chain-binomial model and is shared by every epidemic example: the particle filter,
//! UKF and model comparison (#32), the delayed-reports variant (#33), whose reporting delay is a
//! [`ReportingDelay`], and the EnKF forecasting variant (#37).
//!
//! # Examples
//!
//! One day of the particle filter and of the UKF, on the same simulated outbreak:
//!
//! ```
//! use estimate::FilterError;
//! use estimate::covariance::Dense;
//! use estimate::filter::{Predict, Update};
//! use estimate::gaussian::Ukf;
//! use estimate::particle::{Particle, ParticleFilter};
//! use estimate_examples::epidemic::{CaseCounts, ExpectedCases, Parameters, Scenario, SeirChain, SeirFlow};
//! use nalgebra::Vector1;
//! use rand::SeedableRng;
//! use rand::rngs::StdRng;
//!
//! let parameters = Parameters::NOMINAL;
//! let scenario = Scenario::NOMINAL;
//! let mut rng = StdRng::seed_from_u64(1);
//! let outbreak = scenario.simulate(&parameters, 3, &mut rng)?;
//!
//! // Particle filter: predict through day 1, then weigh by the exact count likelihood.
//! let particles = (0..200)
//!     .map(|_| scenario.draw_initial(&parameters, &mut rng).map(Particle::new))
//!     .collect::<Result<Vec<_>, _>>()?;
//! let mut particle_filter = ParticleFilter::new(particles, StdRng::seed_from_u64(2))?;
//! particle_filter.predict(&SeirChain { parameters }, &())?;
//! particle_filter.update(&CaseCounts { parameters }, &outbreak.days[0].cases)?;
//!
//! // UKF: day 1's onsets measure the state at the start of day 1, so update, then predict.
//! let mut ukf = Ukf::new(scenario.prior_mean(&parameters)?, Dense::new(scenario.prior_covariance())?)?;
//! ukf.update(&ExpectedCases { parameters }, &Vector1::new(outbreak.days[0].cases))?;
//! ukf.predict(&SeirFlow { parameters }, &())?;
//! # Ok::<(), FilterError>(())
//! ```

use core::f64::consts::PI;

use estimate::FilterError;
use estimate::manifold::{Manifold, MeanOptions, weighted_mean};
use estimate::model::{
    GaussianMeasurement, GaussianProcess, Likelihood, MeasurementModel, ProcessModel, SampleProcess,
};
use nalgebra::{Const, Matrix1, Matrix4, Matrix5, OMatrix, SMatrix, SVector, Vector1, Vector4, Vector5, Vector6};
use num_traits::ToPrimitive;
use rand::Rng;
use rand_distr::{Binomial, Distribution, Gamma, Poisson, StandardNormal};

/// One day, $\Delta t = 1$: the time step of every model here.
const DAY: f64 = 1.0;

/// A point of the positive reals $\mathbb{R}_{>0}^n$, with elementwise $\boxplus$ and $\boxminus$.
///
/// ```math
/// x \boxplus \delta = x \odot e^{\delta}, \qquad y \boxminus x = \log(y \oslash x)
/// ```
///
/// The tangent space is $\mathbb{R}^n$ in log-ratios, so a Gaussian in the tangent space is a
/// log-normal belief, and a step of $\delta_i = 0.1$ is a 10.5% change at any scale: $S = 10^6$ and
/// $E = 20$ are moved by the same rule. Every component stays positive under $\boxplus$, so a
/// filter on this manifold cannot produce a negative compartment.
///
/// # Invariant
///
/// Every component is finite and strictly positive, checked by [`Positive::new`].
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::manifold::Manifold;
/// use estimate_examples::epidemic::Positive;
/// use nalgebra::Vector2;
///
/// let state = Positive::new(Vector2::new(1e6, 20.0))?;
/// // A large negative step shrinks a component, but never past zero.
/// let moved = state.boxplus(&Vector2::new(0.0, -10.0));
/// assert!(moved.values().y > 0.0);
/// assert!((moved.boxminus(&state).y + 10.0).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:positive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Positive<const N: usize> {
    /// The components $x_i > 0$.
    values: SVector<f64, N>,
}

// A state type of your own needs one trait, `Manifold`: how to move a point along a tangent
// vector (⊞) and how to take the tangent vector between two points (⊟). Gaussian and ensemble
// filters keep the mean as a `Positive` and the covariance in the tangent space, and touch the
// state only through these two methods.
impl<const N: usize> Manifold for Positive<N> {
    type Scalar = f64;
    type Dim = Const<N>;

    fn tangent_dim(&self) -> usize {
        N
    }

    /// $x \boxplus \delta = x \odot e^{\delta}$.
    fn boxplus(&self, delta: &SVector<f64, N>) -> Self {
        Self {
            values: self.values.component_mul(&delta.map(f64::exp)),
        }
    }

    /// $y \boxminus x = \log(y \oslash x)$.
    fn boxminus(&self, base: &Self) -> SVector<f64, N> {
        self.values.component_div(&base.values).map(f64::ln)
    }

    /// $G = I$: $(x \odot e^{c + \delta}) \boxminus (x \odot e^{c}) = \delta$ exactly.
    fn reset_jacobian(&self, _correction: &SVector<f64, N>) -> Option<OMatrix<f64, Const<N>, Const<N>>> {
        Some(SMatrix::identity())
    }
}
// --8<-- [end:positive]

impl<const N: usize> Positive<N> {
    /// A point of $\mathbb{R}_{>0}^n$.
    ///
    /// # Arguments
    ///
    /// * `values` - The components $x_i$, each finite and strictly positive.
    ///
    /// # Returns
    ///
    /// The point $x$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a component is zero, negative, NaN or $\pm\infty$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::Positive;
    /// use nalgebra::Vector2;
    ///
    /// assert!(Positive::new(Vector2::new(1.0, 2.0)).is_ok());
    /// assert_eq!(Positive::new(Vector2::new(1.0, 0.0)), Err(FilterError::NonFinite));
    /// ```
    pub fn new(values: SVector<f64, N>) -> Result<Self, FilterError> {
        if values.iter().all(|value| value.is_finite() && *value > 0.0) {
            Ok(Self { values })
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The components $x_i$.
    ///
    /// # Returns
    ///
    /// The components, each strictly positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::Positive;
    /// use nalgebra::Vector2;
    ///
    /// let state = Positive::new(Vector2::new(1.0, 2.0))?;
    /// assert_eq!(state.values().y, 2.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn values(&self) -> &SVector<f64, N> {
        &self.values
    }

    /// The point whose components are `values`, or NaN in every component if one is not positive.
    ///
    /// For model outputs, which return a state rather than a `Result`: a filter checks each state
    /// it is given and reports the NaN as [`FilterError::NonFinite`].
    fn or_nan(values: SVector<f64, N>) -> Self {
        Self::new(values).unwrap_or_else(|_| Self {
            values: SVector::repeat(f64::NAN),
        })
    }
}

/// The disease and reporting parameters, known to every filter.
///
/// Rates are per day. The transmission rate $\beta$ is not here: it is part of the state.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::Parameters;
///
/// let parameters = Parameters::NOMINAL;
/// // A 5-day latent period and a 7-day infectious period.
/// assert!((1.0 / parameters.latency_rate - 5.0).abs() < 1e-12);
/// assert!((1.0 / parameters.recovery_rate - 7.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    /// The population $N = S + E + I + R$.
    pub population: f64,
    /// The rate $\sigma$ at which the exposed become infectious, per day: one over the latent period.
    pub latency_rate: f64,
    /// The rate $\gamma$ at which the infectious are removed, per day: one over the infectious period.
    pub recovery_rate: f64,
    /// The fraction $\rho$ of symptom onsets that are reported.
    pub reporting_fraction: f64,
    /// The negative-binomial overdispersion $\phi$: $\operatorname{Var}(z) = \mu + \mu^2 / \phi$.
    pub overdispersion: f64,
    /// The standard deviation $\sigma_\beta$ of the daily random walk on $\log\beta$.
    pub transmission_walk: f64,
}

impl Parameters {
    /// The values on the example's page.
    ///
    /// $N = 10^6$, latent 5 days, infectious 7 days, $\rho = 0.3$, $\phi = 10$, $\sigma_\beta = 0.05$ per day.
    pub const NOMINAL: Self = Self {
        population: 1e6,
        latency_rate: 1.0 / 5.0,
        recovery_rate: 1.0 / 7.0,
        reporting_fraction: 0.3,
        overdispersion: 10.0,
        transmission_walk: 0.05,
    };

    /// The probability that one exposed person becomes infectious during a day,
    /// $p_{EI} = 1 - e^{-\sigma \Delta t}$.
    fn onset_probability(&self) -> f64 {
        1.0 - (-self.latency_rate * DAY).exp()
    }

    /// The probability that one infectious person is removed during a day,
    /// $p_{IR} = 1 - e^{-\gamma \Delta t}$.
    fn removal_probability(&self) -> f64 {
        1.0 - (-self.recovery_rate * DAY).exp()
    }

    /// The probability that one susceptible person is infected during a day,
    /// $p_{SE} = 1 - e^{-\beta I \Delta t / N}$.
    fn infection_probability(&self, transmission_rate: f64, infectious: f64) -> f64 {
        1.0 - (-transmission_rate * infectious * DAY / self.population).exp()
    }

    /// The effective reproduction number, $\mathcal{R}_t = \beta S / (\gamma N)$.
    ///
    /// # Arguments
    ///
    /// * `transmission_rate` - The transmission rate $\beta$, per day.
    /// * `susceptible` - The number susceptible, $S$.
    ///
    /// # Returns
    ///
    /// $\mathcal{R}_t$: how many people one infectious person infects, at the current $S$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::epidemic::Parameters;
    ///
    /// let parameters = Parameters::NOMINAL;
    /// let reproduction = parameters.reproduction_number(2.5 * parameters.recovery_rate, parameters.population);
    /// assert!((reproduction - 2.5).abs() < 1e-12);
    /// ```
    pub fn reproduction_number(&self, transmission_rate: f64, susceptible: f64) -> f64 {
        transmission_rate * susceptible / (self.recovery_rate * self.population)
    }
}

/// The stoichiometry $B$ of the SEIR flows $S \to E$, $E \to I$ and $I \to R$: column $j$ is how
/// one person moving along flow $j$ changes $(S, E, I, R)$.
#[rustfmt::skip]
const SEIR_STOICHIOMETRY: SMatrix<f64, 4, 3> = SMatrix::<f64, 4, 3>::new(
    -1.0,  0.0,  0.0,
     1.0, -1.0,  0.0,
     0.0,  1.0, -1.0,
     0.0,  0.0,  1.0,
);

/// The stoichiometry $B$ of the SIR flows $S \to I$ and $I \to R$.
#[rustfmt::skip]
const SIR_STOICHIOMETRY: SMatrix<f64, 3, 2> = SMatrix::<f64, 3, 2>::new(
    -1.0,  0.0,
     1.0, -1.0,
     0.0,  1.0,
);

/// The mean and variance of one day's binomial flows, $n_j \sim \operatorname{Bin}(m_j, p_j)$:
/// $\bar n_j = m_j p_j$ and $v_j = m_j p_j (1 - p_j)$.
fn flow_moments<const F: usize>(trials: &SVector<f64, F>, probabilities: &SVector<f64, F>) -> [SVector<f64, F>; 2] {
    let mean = trials.component_mul(probabilities);
    let variance = mean.component_mul(&probabilities.map(|probability| 1.0 - probability));
    [mean, variance]
}

/// The SEIR flows' trial counts $(S, E, I)$ and daily probabilities $(p_{SE}, p_{EI}, p_{IR})$.
fn seir_flows(parameters: &Parameters, state: &Positive<5>) -> [SVector<f64, 3>; 2] {
    let [susceptible, exposed, infectious, _removed, transmission_rate]: [f64; 5] = (*state.values()).into();
    flow_moments(
        &SVector::<f64, 3>::new(susceptible, exposed, infectious),
        &SVector::<f64, 3>::new(
            parameters.infection_probability(transmission_rate, infectious),
            parameters.onset_probability(),
            parameters.removal_probability(),
        ),
    )
}

/// The SIR flows' trial counts $(S, I)$ and daily probabilities $(p_{SI}, p_{IR})$.
fn sir_flows(parameters: &Parameters, state: &Positive<4>) -> [SVector<f64, 2>; 2] {
    let [susceptible, infectious, _removed, transmission_rate]: [f64; 4] = (*state.values()).into();
    flow_moments(
        &SVector::<f64, 2>::new(susceptible, infectious),
        &SVector::<f64, 2>::new(
            parameters.infection_probability(transmission_rate, infectious),
            parameters.removal_probability(),
        ),
    )
}

/// The demographic noise of one day's flows, moved into log space at the predicted compartments.
///
/// With flow variances $v$ and stoichiometry $B$, the compartments' covariance is
/// $\Sigma = B \operatorname{diag}(v) B^\top$; in the tangent space at the predicted compartments
/// $c$ it is $D^{-1} \Sigma D^{-1}$, $D = \operatorname{diag}(c)$, plus a small floor. This is the
/// linear noise approximation of the chain binomial.
fn log_demographic_noise<const C: usize, const F: usize>(
    stoichiometry: &SMatrix<f64, C, F>,
    flow_variances: &SVector<f64, F>,
    predicted: &SVector<f64, C>,
) -> SMatrix<f64, C, C> {
    let scaled = SMatrix::<f64, C, C>::from_diagonal(&predicted.map(f64::recip)) * stoichiometry;
    scaled * SMatrix::<f64, F, F>::from_diagonal(flow_variances) * scaled.transpose()
        + SMatrix::<f64, C, C>::identity() * LOG_VARIANCE_FLOOR
}

/// A variance floor on each compartment's log, $(10^{-4})^2$, so the covariance stays positive
/// definite along the conserved total $S + E + I + R$, which the flows never perturb.
const LOG_VARIANCE_FLOOR: f64 = 1e-8;

/// The SEIR process on [`Positive`] states $x = (S, E, I, R, \beta)$, for the UKF and the EnKF.
///
/// The compartments $c = (S, E, I, R)$ move by the mean of one day of the chain binomial
/// ([`SeirChain`]), and $\log\beta$ takes a random-walk step:
///
/// ```math
/// x_{k+1} = \Phi(x_k) \boxplus w_k, \qquad
/// \Phi(x) = \left(c + B \bar n,\ \beta\right), \qquad
/// w_k \sim \mathcal{N}\!\left(0,\ \begin{bmatrix} D^{-1} B \operatorname{diag}(v) B^\top D^{-1} & 0 \\
///   0 & \sigma_\beta^2 \end{bmatrix}\right)
/// ```
///
/// The flows $S \to E$, $E \to I$ and $I \to R$ are binomial with means
/// $\bar n = (S p_{SE},\ E p_{EI},\ I p_{IR})$ and variances $v_j = \bar n_j (1 - p_j)$, and the
/// stoichiometry $B$ says how each flow changes each compartment. The noise is that variance,
/// carried into log space at the predicted compartments $D = \operatorname{diag}(c + B \bar n)$:
/// large in relative terms when a compartment is small (early in the outbreak) and small when it is
/// large, which no constant log-space variance can be. So this model and [`SeirChain`] are one
/// system, to second order. $\Phi$ conserves $S + E + I + R$, and keeps every compartment positive;
/// the filter's updates do not conserve the total.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::GaussianProcess;
/// use estimate_examples::epidemic::{Parameters, Positive, SeirFlow};
/// use nalgebra::Vector5;
///
/// let parameters = Parameters::NOMINAL;
/// let state = Positive::new(Vector5::new(999_969.0, 20.0, 10.0, 1.0, 0.36))?;
/// let next = SeirFlow { parameters }.transition(&state, &());
/// let total: f64 = next.values().fixed_rows::<4>(0).sum();
/// assert!((total - 1_000_000.0).abs() < 1e-6);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:flow]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeirFlow {
    /// The disease parameters.
    pub parameters: Parameters,
}

// Layer 1, what the model is: a process on the positive-reals state (S, E, I, R, β). A day is
// the fixed time step and nothing drives the outbreak, so there is no input.
impl ProcessModel<Positive<5>> for SeirFlow {
    type Input = ();
}

// Layer 2, what it can compute: a mean and a covariance. The UKF calls both in `predict`. The
// ensemble filters reach them through the library's blanket `SampleProcess`, which draws
// Φ(x) ⊞ Lξ with L Lᵀ = Q(x).
impl GaussianProcess<Positive<5>> for SeirFlow {
    /// $f(x) = \Phi(x) = (c + B \bar n,\ \beta)$: the compartments move by the mean flows.
    fn transition(&self, state: &Positive<5>, _input: &()) -> Positive<5> {
        let [flow_mean, _] = seir_flows(&self.parameters, state);
        let compartments = state.values().fixed_rows::<4>(0) + SEIR_STOICHIOMETRY * flow_mean;
        Positive::or_nan(compartments.push(state.values().a))
    }

    /// $Q(x)$: the flows' binomial variance in log space, and $\sigma_\beta^2$ for $\log\beta$.
    fn process_noise(&self, state: &Positive<5>, input: &()) -> Matrix5<f64> {
        let [_, flow_variance] = seir_flows(&self.parameters, state);
        let predicted = self.transition(state, input).values().fixed_rows::<4>(0).into_owned();
        let mut noise = Matrix5::zeros();
        noise.fixed_view_mut::<4, 4>(0, 0).copy_from(&log_demographic_noise(
            &SEIR_STOICHIOMETRY,
            &flow_variance,
            &predicted,
        ));
        noise.m55 = self.parameters.transmission_walk.powi(2);
        noise
    }
}
// --8<-- [end:flow]

/// The SIR process on [`Positive`] states $x = (S, I, R, \beta)$, for the model comparison.
///
/// The SEIR model without the latent compartment.
///
/// The same construction as [`SeirFlow`], from one day of [`SirChain`]: the mean flows, their
/// variance in log space, and a random walk on $\log\beta$. New infections are infectious at once.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::GaussianProcess;
/// use estimate_examples::epidemic::{Parameters, Positive, SirFlow};
/// use nalgebra::Vector4;
///
/// let parameters = Parameters::NOMINAL;
/// let state = Positive::new(Vector4::new(999_970.0, 30.0, 1.0, 0.36))?;
/// let next = SirFlow { parameters }.transition(&state, &());
/// // R0 = 2.5 with no latent period: the infectious grow by about 20% a day.
/// assert!(next.values().y > 35.0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SirFlow {
    /// The disease parameters; the latency rate is unused.
    pub parameters: Parameters,
}

// The same two layers as `SeirFlow`, on the four-component state (S, I, R, β).
impl ProcessModel<Positive<4>> for SirFlow {
    type Input = ();
}

impl GaussianProcess<Positive<4>> for SirFlow {
    /// $f(x) = (c + B \bar n,\ \beta)$ with the two SIR flows.
    fn transition(&self, state: &Positive<4>, _input: &()) -> Positive<4> {
        let [flow_mean, _] = sir_flows(&self.parameters, state);
        let compartments = state.values().fixed_rows::<3>(0) + SIR_STOICHIOMETRY * flow_mean;
        Positive::or_nan(compartments.push(state.values().w))
    }

    /// $Q(x)$, built as for [`SeirFlow`].
    fn process_noise(&self, state: &Positive<4>, input: &()) -> Matrix4<f64> {
        let [_, flow_variance] = sir_flows(&self.parameters, state);
        let predicted = self.transition(state, input).values().fixed_rows::<3>(0).into_owned();
        let mut noise = Matrix4::zeros();
        noise.fixed_view_mut::<3, 3>(0, 0).copy_from(&log_demographic_noise(
            &SIR_STOICHIOMETRY,
            &flow_variance,
            &predicted,
        ));
        noise.m44 = self.parameters.transmission_walk.powi(2);
        noise
    }
}

/// Reported cases as a Gaussian, moment-matched to the negative binomial, for the UKF and EnKF.
///
/// The cases reported for day $k$ are the onsets during day $k$, so they measure the state at the
/// start of that day, $x_{k-1}$: a filter updates with $z_k$ and then predicts. The expected
/// count and its variance are the negative binomial's (see [`CaseCounts`]):
///
/// ```math
/// h(x) = \mu = \rho\, p_{EI}\, E, \qquad
/// R(x) = \mu + \frac{\mu^2}{\phi}, \qquad
/// p_{EI} = 1 - e^{-\sigma \Delta t}
/// ```
///
/// For the SIR model the onsets are the new infections, $\mu = \rho S (1 - e^{-\beta I \Delta t / N})$.
/// A Gaussian is a poor fit to a count of a few cases, which is where the particle filter's
/// exact likelihood earns its cost.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::GaussianMeasurement;
/// use estimate_examples::epidemic::{ExpectedCases, Parameters, Positive};
/// use nalgebra::Vector5;
///
/// let parameters = Parameters::NOMINAL;
/// let state = Positive::new(Vector5::new(999_000.0, 500.0, 400.0, 100.0, 0.36))?;
/// let sensor = ExpectedCases { parameters };
/// let expected = sensor.observe(&state).x;
/// // 30% of the 18% of 500 exposed who become infectious in a day.
/// assert!((expected - 0.3 * 500.0 * (1.0 - (-0.2_f64).exp())).abs() < 1e-9);
/// assert!((sensor.measurement_noise(&state).x - (expected + expected * expected / 10.0)).abs() < 1e-9);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:expected]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpectedCases {
    /// The disease and reporting parameters.
    pub parameters: Parameters,
}

impl ExpectedCases {
    /// The negative binomial's variance at mean $\mu$, $\mu + \mu^2 / \phi$.
    fn variance(&self, expected: f64) -> Matrix1<f64> {
        Matrix1::new(expected + expected.powi(2) / self.parameters.overdispersion)
    }
}

// Layer 1: the measurement is one number, the day's reported cases, as a 1-vector.
impl MeasurementModel<Positive<5>> for ExpectedCases {
    type Z = Vector1<f64>;
}

// Layer 2: a mean and a variance, the negative binomial's first two moments. The UKF, the EnKF
// and the EAKF call both in `update`.
impl GaussianMeasurement<Positive<5>> for ExpectedCases {
    /// $h(x) = \mu = \rho\, p_{EI}\, E$: the expected reported cases.
    fn observe(&self, state: &Positive<5>) -> Vector1<f64> {
        let exposed = state.values().y;
        Vector1::new(self.parameters.reporting_fraction * self.parameters.onset_probability() * exposed)
    }

    /// $R(x) = \mu + \mu^2 / \phi$: it depends on the state, through $\mu$.
    fn measurement_noise(&self, state: &Positive<5>) -> Matrix1<f64> {
        self.variance(self.observe(state).x)
    }
}
// --8<-- [end:expected]

// --8<-- [start:expected_sir]
// The same struct is also a measurement model of the SIR state (S, I, R, β). The state is the
// trait's type parameter, so one model can implement the traits once per state type.
impl MeasurementModel<Positive<4>> for ExpectedCases {
    type Z = Vector1<f64>;
}

impl GaussianMeasurement<Positive<4>> for ExpectedCases {
    /// $h(x) = \rho\, S\, p_{SI}$: with no latent period, the onsets are the new infections.
    fn observe(&self, state: &Positive<4>) -> Vector1<f64> {
        let [susceptible, infectious, _removed, transmission_rate]: [f64; 4] = (*state.values()).into();
        let infections = susceptible * self.parameters.infection_probability(transmission_rate, infectious);
        Vector1::new(self.parameters.reporting_fraction * infections)
    }

    /// $R(x) = \mu + \mu^2 / \phi$.
    fn measurement_noise(&self, state: &Positive<4>) -> Matrix1<f64> {
        self.variance(self.observe(state).x)
    }
}
// --8<-- [end:expected_sir]

/// Draws $n \sim \operatorname{Bin}(\text{trials}, p)$.
fn binomial<R: Rng + ?Sized>(trials: f64, probability: f64, rng: &mut R) -> Result<f64, FilterError> {
    let trials = trials.round().to_u64().ok_or(FilterError::NonFinite)?;
    let distribution = Binomial::new(trials, probability).map_err(|_| FilterError::NonFinite)?;
    let draw: u64 = distribution.sample(rng);
    draw.to_f64().ok_or(FilterError::NonFinite)
}

/// Takes one log-random-walk step, $\beta' = \beta\, e^{\sigma_\beta \varepsilon}$ with
/// $\varepsilon \sim \mathcal{N}(0, 1)$.
fn walk<R: Rng + ?Sized>(transmission_rate: f64, deviation: f64, rng: &mut R) -> f64 {
    let step: f64 = StandardNormal.sample(rng);
    transmission_rate * (deviation * step).exp()
}

/// The chain-binomial SEIR process on $(S, E, I, R, \beta, C) \in \mathbb{R}^6$, for the particle filter.
///
/// Over day $k$, each person moves on independently with the daily probabilities of the SEIR
/// rates, and $\log\beta$ takes a random-walk step:
///
/// ```math
/// \begin{aligned}
/// n^{SE}_k &\sim \operatorname{Bin}\!\left(S_k,\ 1 - e^{-\beta_k I_k / N}\right), &
/// n^{EI}_k &\sim \operatorname{Bin}\!\left(E_k,\ 1 - e^{-\sigma}\right), &
/// n^{IR}_k &\sim \operatorname{Bin}\!\left(I_k,\ 1 - e^{-\gamma}\right), \\
/// S_{k+1} &= S_k - n^{SE}_k, &
/// E_{k+1} &= E_k + n^{SE}_k - n^{EI}_k, &
/// I_{k+1} &= I_k + n^{EI}_k - n^{IR}_k, \\
/// R_{k+1} &= R_k + n^{IR}_k, &
/// \log\beta_{k+1} &= \log\beta_k + \sigma_\beta \varepsilon_k, &
/// C_{k+1} &= n^{EI}_k.
/// \end{aligned}
/// ```
///
/// $C$ is the day's symptom onsets, which the reported cases count. Every count stays a
/// non-negative integer, so the state lives on plain $\mathbb{R}^6$. With
/// `transmission_walk: 0.0` it is the truth simulator.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::SampleProcess;
/// use estimate_examples::epidemic::{Parameters, SeirChain};
/// use nalgebra::Vector6;
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
///
/// let parameters = Parameters::NOMINAL;
/// let state = Vector6::new(999_970.0, 20.0, 10.0, 0.0, 0.36, 0.0);
/// let next = SeirChain { parameters }.sample(&state, &(), &mut StdRng::seed_from_u64(3))?;
/// // People move between compartments, but nobody is created or lost.
/// assert_eq!(next.fixed_rows::<4>(0).sum(), 1_000_000.0);
/// // The day's onsets C left the exposed compartment.
/// assert!(0.0 <= next.b && next.b <= state.y);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:chain]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeirChain {
    /// The disease parameters.
    pub parameters: Parameters,
}

// Layer 1, what the model is: a process on the count state (S, E, I, R, β, C), with no input.
impl ProcessModel<Vector6<f64>> for SeirChain {
    type Input = ();
}

// Layer 2, what it can compute: one random draw of the next state. There is no
// `GaussianProcess` impl, because binomial flows are not a mean plus Gaussian noise. The
// particle filter calls `sample` once per particle in `predict`, with its own generator.
impl SampleProcess<Vector6<f64>> for SeirChain {
    /// A draw $x_{k+1} \sim p(\cdot \mid x_k)$: three binomial flows and a step of $\log\beta$.
    fn sample<R: Rng + ?Sized>(
        &self,
        state: &Vector6<f64>,
        _input: &(),
        rng: &mut R,
    ) -> Result<Vector6<f64>, FilterError> {
        let [susceptible, exposed, infectious, removed, transmission_rate, _onsets]: [f64; 6] = (*state).into();
        let parameters = &self.parameters;
        // The flows S → E, E → I and I → R of one day.
        let infections = binomial(
            susceptible,
            parameters.infection_probability(transmission_rate, infectious),
            rng,
        )?;
        let onsets = binomial(exposed, parameters.onset_probability(), rng)?;
        let removals = binomial(infectious, parameters.removal_probability(), rng)?;
        Ok(Vector6::new(
            susceptible - infections,
            exposed + infections - onsets,
            infectious + onsets - removals,
            removed + removals,
            walk(transmission_rate, parameters.transmission_walk, rng),
            onsets,
        ))
    }
}
// --8<-- [end:chain]

/// The chain-binomial SIR process on $(S, I, R, \beta, C) \in \mathbb{R}^5$, for the model comparison.
///
/// It is [`SeirChain`] without the latent compartment.
///
/// $C$ is the day's new infections, which are also its onsets.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::SampleProcess;
/// use estimate_examples::epidemic::{Parameters, SirChain};
/// use nalgebra::Vector5;
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
///
/// let parameters = Parameters::NOMINAL;
/// let state = Vector5::new(999_970.0, 30.0, 0.0, 0.36, 0.0);
/// let next = SirChain { parameters }.sample(&state, &(), &mut StdRng::seed_from_u64(3))?;
/// assert_eq!(next.fixed_rows::<3>(0).sum(), 1_000_000.0);
/// // The day's onsets are the susceptibles lost.
/// assert_eq!(next.a, state.x - next.x);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SirChain {
    /// The disease parameters; the latency rate is unused.
    pub parameters: Parameters,
}

// The same two layers as `SeirChain`, on the five-component state (S, I, R, β, C).
impl ProcessModel<Vector5<f64>> for SirChain {
    type Input = ();
}

impl SampleProcess<Vector5<f64>> for SirChain {
    /// A draw of the next state: two binomial flows and a step of $\log\beta$.
    fn sample<R: Rng + ?Sized>(
        &self,
        state: &Vector5<f64>,
        _input: &(),
        rng: &mut R,
    ) -> Result<Vector5<f64>, FilterError> {
        let [susceptible, infectious, removed, transmission_rate, _onsets]: [f64; 5] = (*state).into();
        let parameters = &self.parameters;
        let infections = binomial(
            susceptible,
            parameters.infection_probability(transmission_rate, infectious),
            rng,
        )?;
        let removals = binomial(infectious, parameters.removal_probability(), rng)?;
        Ok(Vector5::new(
            susceptible - infections,
            infectious + infections - removals,
            removed + removals,
            walk(transmission_rate, parameters.transmission_walk, rng),
            infections,
        ))
    }
}

/// $\log\Gamma(x)$ for $x > 0$, by the Lanczos approximation.
///
/// With $g = 7$ and nine terms it is accurate to about $10^{-15}$ relative.
///
/// ```math
/// \Gamma(x + 1) = \sqrt{2\pi}\, t^{x + 1/2} e^{-t} A_g(x), \qquad t = x + g + \tfrac12,
/// \qquad A_g(x) = c_0 + \sum_{i=1}^{8} \frac{c_i}{x + i}
/// ```
///
/// Below $\tfrac12$ it uses the reflection $\Gamma(x) \Gamma(1 - x) = \pi / \sin(\pi x)$.
///
/// # Arguments
///
/// * `value` - The argument $x > 0$.
///
/// # Returns
///
/// $\log\Gamma(x)$; NaN for $x \le 0$.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::log_gamma;
///
/// // Γ(5) = 4! = 24, and Γ(1/2) = √π.
/// assert!((log_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-12);
/// assert!((log_gamma(0.5) - core::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
/// ```
pub fn log_gamma(value: f64) -> f64 {
    /// The Lanczos coefficients $c_0, \dots, c_8$ for $g = 7$.
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    /// The Lanczos parameter $g$.
    const SHIFT: f64 = 7.0;
    if value.is_nan() || value <= 0.0 {
        return f64::NAN;
    }
    if value < 0.5 {
        return (PI / (PI * value).sin()).ln() - log_gamma(1.0 - value);
    }
    let argument = value - 1.0;
    let (series, _) = COEFFICIENTS.iter().skip(1).fold(
        (COEFFICIENTS.first().copied().unwrap_or(1.0), 1.0),
        |(sum, index), coefficient| (sum + coefficient / (argument + index), index + 1.0),
    );
    let shifted = argument + SHIFT + 0.5;
    0.5 * (2.0 * PI).ln() + (argument + 0.5) * shifted.ln() - shifted + series.ln()
}

/// The negative-binomial log-probability of a count, with mean $\mu$ and overdispersion $\phi$.
///
/// ```math
/// \log p(z) = \log\Gamma(z + \phi) - \log\Gamma(\phi) - \log\Gamma(z + 1)
///   + \phi \log\frac{\phi}{\phi + \mu} + z \log\frac{\mu}{\phi + \mu}
/// ```
///
/// At $\mu = 0$ only $z = 0$ is possible: $\log p(0) = 0$ and $\log p(z > 0) = -\infty$.
///
/// # Arguments
///
/// * `count` - The count $z \ge 0$.
/// * `mean` - The mean $\mu \ge 0$.
/// * `overdispersion` - The overdispersion $\phi > 0$.
///
/// # Returns
///
/// $\log p(z \mid \mu, \phi)$.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::log_negative_binomial;
///
/// // The probabilities of every count sum to one.
/// let total: f64 = (0..400).map(|count| log_negative_binomial(f64::from(count), 20.0, 10.0).exp()).sum();
/// assert!((total - 1.0).abs() < 1e-9);
/// assert_eq!(log_negative_binomial(3.0, 0.0, 10.0), f64::NEG_INFINITY);
/// ```
// --8<-- [start:negative_binomial]
pub fn log_negative_binomial(count: f64, mean: f64, overdispersion: f64) -> f64 {
    if mean <= 0.0 {
        return if count == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    let total = overdispersion + mean;
    log_gamma(count + overdispersion) - log_gamma(overdispersion) - log_gamma(count + 1.0)
        + overdispersion * (overdispersion / total).ln()
        + count * (mean / total).ln()
}
// --8<-- [end:negative_binomial]

/// Reported cases as a negative-binomial count of the day's onsets, for the particle filter.
///
/// A fraction $\rho$ of the onsets $C_k$ carried in the state is reported, with overdispersion
/// $\phi$:
///
/// ```math
/// z_k \sim \operatorname{NegBin}(\mu_k, \phi), \qquad \mu_k = \rho\, C_k, \qquad
/// \operatorname{Var}(z_k) = \mu_k + \frac{\mu_k^2}{\phi}
/// ```
///
/// The likelihood is exact, so the particle filter's $\log p(z_k \mid z_{1:k-1})$ is the
/// standard unbiased estimator of the evidence. $C$ is the last component of the state:
/// $(S, E, I, R, \beta, C)$ for SEIR and $(S, I, R, \beta, C)$ for SIR.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::Likelihood;
/// use estimate_examples::epidemic::{CaseCounts, Parameters};
/// use nalgebra::Vector6;
///
/// let sensor = CaseCounts { parameters: Parameters::NOMINAL };
/// let state = Vector6::new(999_000.0, 500.0, 400.0, 100.0, 0.36, 100.0);
/// // 30 cases are expected from 100 onsets; 30 is likelier than 60.
/// assert!(sensor.log_likelihood(&state, &30.0)? > sensor.log_likelihood(&state, &60.0)?);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:counts]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaseCounts {
    /// The disease and reporting parameters.
    pub parameters: Parameters,
}

impl CaseCounts {
    /// $\log p(z \mid C)$ for the day's onsets $C$.
    fn log_probability(&self, onsets: f64, cases: f64) -> Result<f64, FilterError> {
        let value = log_negative_binomial(
            cases,
            self.parameters.reporting_fraction * onsets,
            self.parameters.overdispersion,
        );
        if value.is_nan() {
            Err(FilterError::NonFinite)
        } else {
            Ok(value)
        }
    }
}

// Layer 1: the measurement is the day's reported count, a plain number.
impl MeasurementModel<Vector6<f64>> for CaseCounts {
    type Z = f64;
}

// Layer 2: the log-density of a count given a state. There is no `GaussianMeasurement` impl,
// because a count has no covariance R that describes it. The particle filter calls
// `log_likelihood` once per particle in `update` and adds the result to that particle's log
// weight.
impl Likelihood<Vector6<f64>> for CaseCounts {
    type Scalar = f64;

    /// $\log p(z_k \mid x_k)$, the negative binomial at $\mu = \rho\, C_k$.
    fn log_likelihood(&self, state: &Vector6<f64>, cases: &f64) -> Result<f64, FilterError> {
        self.log_probability(state.b, *cases)
    }
}
// --8<-- [end:counts]

// --8<-- [start:counts_sir]
// The same count model for the SIR state (S, I, R, β, C): only the position of C differs.
impl MeasurementModel<Vector5<f64>> for CaseCounts {
    type Z = f64;
}

impl Likelihood<Vector5<f64>> for CaseCounts {
    type Scalar = f64;

    /// $\log p(z_k \mid x_k)$, with $C_k$ the fifth component.
    fn log_likelihood(&self, state: &Vector5<f64>, cases: &f64) -> Result<f64, FilterError> {
        self.log_probability(state.a, *cases)
    }
}
// --8<-- [end:counts_sir]

impl CaseCounts {
    /// Draws a reported count for a day's onsets, as a gamma-Poisson mixture.
    ///
    /// ```math
    /// \lambda \sim \operatorname{Gamma}\!\left(\phi,\ \tfrac{\mu}{\phi}\right), \qquad
    /// z \sim \operatorname{Poisson}(\lambda), \qquad \mu = \rho\, C
    /// ```
    ///
    /// # Arguments
    ///
    /// * `onsets` - The day's onsets $C \ge 0$.
    /// * `rng` - The random number generator to draw from.
    ///
    /// # Returns
    ///
    /// One draw $z \sim \operatorname{NegBin}(\rho C, \phi)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if `onsets` is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::{CaseCounts, Parameters};
    /// use rand::SeedableRng;
    /// use rand::rngs::StdRng;
    ///
    /// let sensor = CaseCounts { parameters: Parameters::NOMINAL };
    /// let mut rng = StdRng::seed_from_u64(5);
    /// let draws = (0..2000).map(|_| sensor.draw(1000.0, &mut rng)).collect::<Result<Vec<_>, _>>()?;
    /// let mean = draws.iter().sum::<f64>() / 2000.0;
    /// assert!((mean - 300.0).abs() < 10.0);
    /// assert_eq!(sensor.draw(0.0, &mut rng)?, 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn draw<R: Rng + ?Sized>(&self, onsets: f64, rng: &mut R) -> Result<f64, FilterError> {
        if !onsets.is_finite() || onsets < 0.0 {
            return Err(FilterError::NonFinite);
        }
        let mean = self.parameters.reporting_fraction * onsets;
        if mean == 0.0 {
            return Ok(0.0);
        }
        let overdispersion = self.parameters.overdispersion;
        let rate: f64 = Gamma::new(overdispersion, mean / overdispersion)
            .map_err(|_| FilterError::NonFinite)?
            .sample(rng);
        if rate <= 0.0 {
            return Ok(0.0);
        }
        Ok(Poisson::new(rate).map_err(|_| FilterError::NonFinite)?.sample(rng))
    }
}

/// The Poisson log-probability of a count with mean $\mu$.
///
/// ```math
/// \log p(z) = z \log\mu - \mu - \log\Gamma(z + 1)
/// ```
///
/// At $\mu = 0$ only $z = 0$ is possible: $\log p(0) = 0$ and $\log p(z > 0) = -\infty$.
///
/// # Arguments
///
/// * `count` - The count $z \ge 0$.
/// * `mean` - The mean $\mu \ge 0$.
///
/// # Returns
///
/// $\log p(z \mid \mu)$.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::log_poisson;
///
/// // The probabilities of every count sum to one.
/// let total: f64 = (0..200).map(|count| log_poisson(f64::from(count), 20.0).exp()).sum();
/// assert!((total - 1.0).abs() < 1e-9);
/// assert_eq!(log_poisson(0.0, 0.0), 0.0);
/// assert_eq!(log_poisson(3.0, 0.0), f64::NEG_INFINITY);
/// ```
pub fn log_poisson(count: f64, mean: f64) -> f64 {
    if mean <= 0.0 {
        return if count == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    count * mean.ln() - mean - log_gamma(count + 1.0)
}

/// The reporting delay: the probability $\pi_d$ that a case is reported $d$ days after onset.
///
/// A reported case with onset on day $k$ is reported on day $k + d$, for $d = 0, \dots, D$. A
/// gamma delay with integer shape $a$ and scale $\theta$, rounded to whole days and truncated
/// at $D$ days:
///
/// ```math
/// \pi_d = \frac{G(d + \tfrac12) - G(d - \tfrac12)}{G(D + \tfrac12)}, \qquad
/// G(x) = 1 - e^{-x/\theta} \sum_{i=0}^{a-1} \frac{(x/\theta)^i}{i!}, \qquad G(x \le 0) = 0
/// ```
///
/// $G$ is the gamma CDF, in closed form for an integer shape. Each case is reported once, after
/// a delay drawn independently of every other case's, so the reports for one onset day split
/// into $D + 1$ increments by delay ([`draw`](Self::draw)).
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::epidemic::ReportingDelay;
///
/// // Shape 2 and scale 2 days: a mean of 4 days, truncated at 14.
/// let delay = ReportingDelay::discretized_gamma(2, 2.0, 14)?;
/// assert_eq!(delay.longest(), 14);
/// assert!((delay.fraction(0, 14) - 1.0).abs() < 1e-12);
/// assert!((delay.mean() - 4.0).abs() < 0.1);
/// // Few cases are reported on the day of onset; half are in by day 3.
/// assert!(delay.probability(0) < 0.05);
/// assert!(delay.fraction(0, 3) > 0.5);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:delay]
#[derive(Clone, Debug, PartialEq)]
pub struct ReportingDelay {
    /// $\pi_0, \dots, \pi_D$, summing to one.
    probabilities: Vec<f64>,
}
// --8<-- [end:delay]

impl ReportingDelay {
    /// A gamma delay with integer shape, rounded to whole days and truncated at `longest` days.
    ///
    /// # Arguments
    ///
    /// * `shape` - The gamma shape $a \ge 1$, an integer.
    /// * `scale` - The gamma scale $\theta > 0$, in days. The mean is $a \theta$ before rounding.
    /// * `longest` - The longest delay $D$, in days.
    ///
    /// # Returns
    ///
    /// $\pi_0, \dots, \pi_D$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if `shape` is zero or `scale` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::ReportingDelay;
    ///
    /// // Shape 1 is the exponential: each day's probability is a fixed fraction of the last's.
    /// let delay = ReportingDelay::discretized_gamma(1, 2.0, 14)?;
    /// let ratio = delay.probability(2) / delay.probability(1);
    /// assert!((ratio - (-0.5_f64).exp()).abs() < 1e-12);
    /// assert!(ReportingDelay::discretized_gamma(0, 2.0, 14).is_err());
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn discretized_gamma(shape: u32, scale: f64, longest: usize) -> Result<Self, FilterError> {
        if shape == 0 || !(scale.is_finite() && scale > 0.0) {
            return Err(FilterError::NonFinite);
        }
        let cumulative = |days: f64| {
            if days <= 0.0 {
                return 0.0;
            }
            let ratio = days / scale;
            let (sum, _) = (1..shape).fold((1.0, 1.0), |(sum, term), index| {
                let term = term * ratio / f64::from(index);
                (sum + term, term)
            });
            1.0 - (-ratio).exp() * sum
        };
        let mut lower = 0.0;
        let mut probabilities = Vec::with_capacity(longest.saturating_add(1));
        for _ in 0..=longest {
            let upper = lower + 1.0;
            probabilities.push(cumulative(upper - 0.5) - cumulative(lower - 0.5));
            lower = upper;
        }
        let total: f64 = probabilities.iter().sum();
        if !(total.is_finite() && total > 0.0) {
            return Err(FilterError::NonFinite);
        }
        for probability in &mut probabilities {
            *probability /= total;
        }
        Ok(Self { probabilities })
    }

    /// The longest delay $D$, in days.
    ///
    /// # Returns
    ///
    /// $D$: every case is reported within $D$ days of its onset.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::ReportingDelay;
    ///
    /// assert_eq!(ReportingDelay::discretized_gamma(2, 2.0, 7)?.longest(), 7);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub const fn longest(&self) -> usize {
        self.probabilities.len().saturating_sub(1)
    }

    /// The probability $\pi_d$ of a delay of $d$ days.
    ///
    /// # Arguments
    ///
    /// * `delay` - The delay $d$, in days.
    ///
    /// # Returns
    ///
    /// $\pi_d$, or zero past $D$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::ReportingDelay;
    ///
    /// let delay = ReportingDelay::discretized_gamma(2, 2.0, 14)?;
    /// assert!(delay.probability(3) > delay.probability(10));
    /// assert_eq!(delay.probability(15), 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn probability(&self, delay: usize) -> f64 {
        self.probabilities.get(delay).copied().unwrap_or(0.0)
    }

    /// The fraction of the reports that arrive with delays $d_1$ through $d_2$.
    ///
    /// That is $\sum_{d = d_1}^{d_2} \pi_d$.
    ///
    /// # Arguments
    ///
    /// * `first` - The shortest delay $d_1$, in days.
    /// * `last` - The longest delay $d_2$, in days.
    ///
    /// # Returns
    ///
    /// The fraction; one for $d_1 = 0$ and $d_2 \ge D$, zero for an empty range.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::ReportingDelay;
    ///
    /// let delay = ReportingDelay::discretized_gamma(2, 2.0, 14)?;
    /// // The reports in by day 2 and those still to come add up to all of them.
    /// assert!((delay.fraction(0, 2) + delay.fraction(3, 14) - 1.0).abs() < 1e-12);
    /// assert_eq!(delay.fraction(5, 4), 0.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn fraction(&self, first: usize, last: usize) -> f64 {
        let last = last.min(self.longest());
        self.probabilities
            .get(first..=last)
            .map_or(0.0, |probabilities| probabilities.iter().sum())
    }

    /// The mean delay, $\sum_d d \pi_d$, in days.
    ///
    /// # Returns
    ///
    /// The mean of the rounded, truncated delay.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::ReportingDelay;
    ///
    /// // A delay that is always zero days.
    /// let delay = ReportingDelay::discretized_gamma(1, 1e-3, 14)?;
    /// assert!(delay.mean() < 1e-9);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn mean(&self) -> f64 {
        let (mean, _) = self.probabilities.iter().fold((0.0, 0.0), |(sum, days), probability| {
            (sum + days * probability, days + 1.0)
        });
        mean
    }

    /// Draws the reports for one onset day, split by delay.
    ///
    /// Each of the day's reported cases is delayed independently, so by Poisson thinning the
    /// increments are independent Poisson counts:
    ///
    /// ```math
    /// \Delta z_d \sim \operatorname{Poisson}\!\left(\pi_d\, \mu\right), \qquad d = 0, \dots, D,
    /// \qquad \sum_d \Delta z_d \sim \operatorname{Poisson}(\mu)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `expected` - The expected number of reports for the day, $\mu = \rho C_k$.
    /// * `rng` - The random number generator to draw from.
    ///
    /// # Returns
    ///
    /// $\Delta z_0, \dots, \Delta z_D$: the reports that arrive 0 to $D$ days after onset.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if `expected` is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::ReportingDelay;
    /// use rand::SeedableRng;
    /// use rand::rngs::StdRng;
    ///
    /// let delay = ReportingDelay::discretized_gamma(2, 2.0, 14)?;
    /// let mut rng = StdRng::seed_from_u64(4);
    /// let increments = delay.draw(1000.0, &mut rng)?;
    /// assert_eq!(increments.len(), 15);
    /// // About a thousand reports in all, most of them a few days after onset.
    /// assert!((increments.iter().sum::<f64>() - 1000.0).abs() < 120.0);
    /// assert!(increments[3] > increments[0]);
    /// # Ok::<(), FilterError>(())
    /// ```
    // --8<-- [start:delay_draw]
    pub fn draw<R: Rng + ?Sized>(&self, expected: f64, rng: &mut R) -> Result<Vec<f64>, FilterError> {
        if !expected.is_finite() || expected < 0.0 {
            return Err(FilterError::NonFinite);
        }
        self.probabilities
            .iter()
            .map(|probability| {
                let mean = probability * expected;
                if mean <= 0.0 {
                    return Ok(0.0);
                }
                Ok(Poisson::new(mean).map_err(|_| FilterError::NonFinite)?.sample(rng))
            })
            .collect()
    }
    // --8<-- [end:delay_draw]
}

/// Reports for one onset day: the count that arrived with delays $d_1$ through $d_2$.
///
/// A single increment $\Delta z_{k,d}$ has $d_1 = d_2 = d$
/// ([`increment`](Self::increment)); a day's count as reported $t$ days after onset has $d_1 = 0$
/// and $d_2 = t$ ([`through`](Self::through)), and is complete once $d_2 \ge D$.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::Reports;
///
/// let late = Reports::increment(3, 12.0);
/// assert_eq!((late.first_delay, late.last_delay), (3, 3));
/// assert_eq!(Reports::through(14, 40.0).first_delay, 0);
/// ```
// --8<-- [start:reports_type]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reports {
    /// The number of reports, $z$.
    pub count: f64,
    /// The shortest delay $d_1$ the count includes, in days.
    pub first_delay: usize,
    /// The longest delay $d_2$ the count includes, in days.
    pub last_delay: usize,
}
// --8<-- [end:reports_type]

impl Reports {
    /// The reports that arrived exactly `delay` days after onset, $\Delta z_{k,d}$.
    ///
    /// # Arguments
    ///
    /// * `delay` - The delay $d$, in days.
    /// * `count` - The number of reports, $\Delta z_{k,d}$.
    ///
    /// # Returns
    ///
    /// The increment.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::epidemic::Reports;
    ///
    /// assert_eq!(Reports::increment(2, 5.0).count, 5.0);
    /// ```
    pub const fn increment(delay: usize, count: f64) -> Self {
        Self {
            count,
            first_delay: delay,
            last_delay: delay,
        }
    }

    /// The reports that arrived within `last_delay` days of onset, $\sum_{d \le d_2} \Delta z_{k,d}$.
    ///
    /// # Arguments
    ///
    /// * `last_delay` - The longest delay $d_2$ included, in days: $D$ or more for a complete count.
    /// * `count` - The number of reports.
    ///
    /// # Returns
    ///
    /// The cumulative count.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::epidemic::Reports;
    ///
    /// assert_eq!(Reports::through(14, 40.0).last_delay, 14);
    /// ```
    pub const fn through(last_delay: usize, count: f64) -> Self {
        Self {
            count,
            first_delay: 0,
            last_delay,
        }
    }
}

/// Reported cases by reporting delay, as Poisson counts of the day's onsets.
///
/// This is the measurement model of the particle filter under rollback. A fraction $\rho$ of the onsets $C_k$ is reported, a fraction $\pi_d$ of those $d$ days late.
/// A count of the reports with delays $d_1$ through $d_2$ ([`Reports`]) is Poisson:
///
/// ```math
/// z \sim \operatorname{Poisson}\!\left(\rho\, C_k \sum_{d = d_1}^{d_2} \pi_d\right), \qquad
/// \Delta z_{k,d} \sim \operatorname{Poisson}\!\left(\rho\, \pi_d\, C_k\right)
/// ```
///
/// By Poisson thinning the increments $\Delta z_{k,0}, \dots, \Delta z_{k,D}$ are independent
/// given $C_k$, so each is a separate measurement of the state on day $k$, and their likelihoods
/// multiply to the complete count's, $\operatorname{Poisson}(\rho C_k)$, up to a constant. A
/// negative binomial ([`CaseCounts`]) does not split this way: its increments share one gamma
/// rate, so they are dependent given $C_k$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate::model::Likelihood;
/// use estimate_examples::epidemic::{DelayedReports, Parameters, ReportingDelay, Reports};
/// use nalgebra::Vector6;
///
/// let sensor = DelayedReports {
///     parameters: Parameters::NOMINAL,
///     delay: ReportingDelay::discretized_gamma(2, 2.0, 14)?,
/// };
/// let increments = [1.0, 6.0, 9.0, 7.0, 4.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let complete = Reports::through(14, increments.iter().sum());
/// // The increments carry exactly the complete count's information: the gap is the same at any C.
/// let gap = |onsets: f64| -> Result<f64, FilterError> {
///     let state = Vector6::new(999_000.0, 500.0, 400.0, 100.0, 0.36, onsets);
///     let mut sum = 0.0;
///     for (delay, count) in increments.iter().enumerate() {
///         sum += sensor.log_likelihood(&state, &Reports::increment(delay, *count))?;
///     }
///     Ok(sum - sensor.log_likelihood(&state, &complete)?)
/// };
/// assert!((gap(60.0)? - gap(150.0)?).abs() < 1e-9);
/// # Ok::<(), FilterError>(())
/// ```
// --8<-- [start:reports]
#[derive(Clone, Debug, PartialEq)]
pub struct DelayedReports {
    /// The disease and reporting parameters; the overdispersion is unused.
    pub parameters: Parameters,
    /// The reporting delay $\pi_d$.
    pub delay: ReportingDelay,
}

// Layer 1: the measurement is a `Reports`, a count together with the range of delays it covers.
// A measurement type under `Likelihood` can be any type: nothing subtracts two of them.
impl MeasurementModel<Vector6<f64>> for DelayedReports {
    type Z = Reports;
}

// Layer 2: the log-density of that count given a state. The particle filter calls it in
// `update`, whether the update is today's or one that rollback replays at an earlier day.
impl Likelihood<Vector6<f64>> for DelayedReports {
    type Scalar = f64;

    /// $\log p(z \mid x_k)$, Poisson with mean $\rho\, C_k \sum_{d = d_1}^{d_2} \pi_d$.
    fn log_likelihood(&self, state: &Vector6<f64>, reports: &Reports) -> Result<f64, FilterError> {
        let fraction = self.delay.fraction(reports.first_delay, reports.last_delay);
        let value = log_poisson(reports.count, self.parameters.reporting_fraction * fraction * state.b);
        if value.is_nan() {
            Err(FilterError::NonFinite)
        } else {
            Ok(value)
        }
    }
}
// --8<-- [end:reports]

/// One simulated day: the true chain-binomial state at its end and the cases reported for it.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::epidemic::{Parameters, Scenario};
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
///
/// let outbreak = Scenario::NOMINAL.simulate(&Parameters::NOMINAL, 5, &mut StdRng::seed_from_u64(1))?;
/// let day = &outbreak.days[4];
/// assert_eq!(day.day, 5.0);
/// assert!(day.cases >= 0.0);
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Day {
    /// The day number $k$, from 1.
    pub day: f64,
    /// The true state $(S, E, I, R, \beta, C)$ at the end of day $k$, with $C$ the day's onsets.
    pub state: Vector6<f64>,
    /// The reported cases $z_k$.
    pub cases: f64,
}

/// A simulated outbreak: the true initial state and every day after it.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::epidemic::{Parameters, Scenario};
/// use rand::SeedableRng;
/// use rand::rngs::StdRng;
///
/// let outbreak = Scenario::NOMINAL.simulate(&Parameters::NOMINAL, 10, &mut StdRng::seed_from_u64(1))?;
/// assert_eq!(outbreak.days.len(), 10);
/// // The state at the start of day 1 is the initial state.
/// assert_eq!(outbreak.start_of(1), Some(&outbreak.initial));
/// # Ok::<(), FilterError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Outbreak {
    /// The true state $(S, E, I, R, \beta, 0)$ at the start of day 1.
    pub initial: Vector6<f64>,
    /// Days $1, \dots, K$.
    pub days: Vec<Day>,
}

impl Outbreak {
    /// The true state at the start of day $k$.
    ///
    /// That is the initial state for $k = 1$, else the end of day $k - 1$.
    ///
    /// # Arguments
    ///
    /// * `day` - The day $k \ge 1$.
    ///
    /// # Returns
    ///
    /// The state, or `None` outside days $1, \dots, K + 1$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::{Parameters, Scenario};
    /// use rand::SeedableRng;
    /// use rand::rngs::StdRng;
    ///
    /// let outbreak = Scenario::NOMINAL.simulate(&Parameters::NOMINAL, 10, &mut StdRng::seed_from_u64(1))?;
    /// assert_eq!(outbreak.start_of(3), Some(&outbreak.days[1].state));
    /// assert_eq!(outbreak.start_of(11), Some(&outbreak.days[9].state));
    /// assert_eq!(outbreak.start_of(12), None);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn start_of(&self, day: usize) -> Option<&Vector6<f64>> {
        match day.checked_sub(2) {
            Some(index) => self.days.get(index).map(|record| &record.state),
            None if day == 1 => Some(&self.initial),
            None => None,
        }
    }
}

/// The smallest count used in log space: a compartment of zero is read as one half, so that its
/// log is finite (a continuity correction).
const LOG_COUNT_FLOOR: f64 = 0.5;

/// The compartments and transmission rate of a chain-binomial state, as a [`Positive`] state.
///
/// For scoring against the [`Positive`] filters. A compartment that has reached zero is read as
/// one half, so its log is finite; the filters' compartments are never zero.
///
/// # Arguments
///
/// * `state` - The chain-binomial state $(S, E, I, R, \beta, C)$.
///
/// # Returns
///
/// $(S, E, I, R, \beta)$ on $\mathbb{R}_{>0}^5$.
///
/// # Errors
///
/// [`FilterError::NonFinite`] if a component is negative, NaN or $\pm\infty$, or $\beta = 0$.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::epidemic::positive_compartments;
/// use nalgebra::Vector6;
///
/// let state = positive_compartments(&Vector6::new(999_970.0, 20.0, 10.0, 0.0, 0.36, 4.0))?;
/// assert_eq!(state.values().a, 0.36);
/// assert_eq!(state.values().w, 0.5);
/// assert!(positive_compartments(&Vector6::new(999_970.0, -1.0, 10.0, 0.0, 0.36, 4.0)).is_err());
/// # Ok::<(), FilterError>(())
/// ```
pub fn positive_compartments(state: &Vector6<f64>) -> Result<Positive<5>, FilterError> {
    let [susceptible, exposed, infectious, removed, transmission_rate, _onsets]: [f64; 6] = (*state).into();
    let floored = |count: f64| {
        if count >= 0.0 {
            Ok(count.max(LOG_COUNT_FLOOR))
        } else {
            Err(FilterError::NonFinite)
        }
    };
    Positive::new(Vector5::new(
        floored(susceptible)?,
        floored(exposed)?,
        floored(infectious)?,
        floored(removed)?,
        transmission_rate,
    ))
}

/// The log-space mean and covariance of weighted chain-binomial states, as a [`Positive`] belief.
///
/// The particle filter's belief summarized the way the UKF's is, so that both are scored by the
/// same NEES and RMSE: the manifold mean $\bar x$ (the weighted geometric mean) and the weighted
/// covariance of the log-ratios $x^i \boxminus \bar x$.
///
/// ```math
/// \bar x = \operatorname*{arg\,min}_x \sum_i w^i \lVert x^i \boxminus x \rVert^2, \qquad
/// P = \sum_i w^i (x^i \boxminus \bar x)(x^i \boxminus \bar x)^\top
/// ```
///
/// # Arguments
///
/// * `particles` - The states $(S, E, I, R, \beta, C)$ with normalized weights $w^i$.
///
/// # Returns
///
/// $\bar x$ and $P$, over $(S, E, I, R, \beta)$.
///
/// # Errors
///
/// [`FilterError::Degenerate`] if there are no particles, and [`FilterError::NonFinite`] if a
/// state is invalid (see [`positive_compartments`]).
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::epidemic::log_space_belief;
/// use nalgebra::Vector6;
///
/// let particles = [
///     (Vector6::new(999_000.0, 400.0, 300.0, 300.0, 0.3, 50.0), 0.5),
///     (Vector6::new(999_000.0, 100.0, 300.0, 600.0, 0.3, 50.0), 0.5),
/// ];
/// let (mean, covariance) = log_space_belief(&particles)?;
/// // The geometric mean of 400 and 100.
/// assert!((mean.values().y - 200.0).abs() < 1e-9);
/// assert!((covariance.m22 - 2.0_f64.ln().powi(2)).abs() < 1e-9);
/// # Ok::<(), FilterError>(())
/// ```
pub fn log_space_belief(particles: &[(Vector6<f64>, f64)]) -> Result<(Positive<5>, Matrix5<f64>), FilterError> {
    let states = particles
        .iter()
        .map(|(state, weight)| positive_compartments(state).map(|positive| (positive, *weight)))
        .collect::<Result<Vec<_>, _>>()?;
    let start = states.first().map(|(state, _)| *state).ok_or(FilterError::Degenerate)?;
    let points = states.iter().map(|(state, weight)| (state, *weight));
    let mean = weighted_mean(&start, &points, &MeanOptions::default())?;
    let covariance = states.iter().fold(Matrix5::zeros(), |sum, (state, weight)| {
        let anomaly = state.boxminus(&mean);
        sum + anomaly * anomaly.transpose() * *weight
    });
    Ok((mean, covariance))
}

/// The weighted quantiles of a sample.
///
/// For each probability $q$, the quantile is the smallest value whose cumulative weight reaches $q$.
///
/// # Arguments
///
/// * `samples` - `(value, weight)` pairs, in any order, with weights summing to one.
/// * `probabilities` - The probabilities $q \in [0, 1]$.
///
/// # Returns
///
/// One quantile per probability, or NaN if `samples` is empty.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::weighted_quantiles;
///
/// let samples = [(3.0, 0.25), (1.0, 0.25), (2.0, 0.5)];
/// assert_eq!(weighted_quantiles(&samples, &[0.2, 0.5, 0.9]), vec![1.0, 2.0, 3.0]);
/// ```
pub fn weighted_quantiles(samples: &[(f64, f64)], probabilities: &[f64]) -> Vec<f64> {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|left, right| left.0.total_cmp(&right.0));
    probabilities
        .iter()
        .map(|&probability| {
            let mut cumulative = 0.0;
            sorted
                .iter()
                .find(|(_, weight)| {
                    cumulative += weight;
                    cumulative >= probability
                })
                .or_else(|| sorted.last())
                .map_or(f64::NAN, |(value, _)| *value)
        })
        .collect()
}

/// The median and central interval of $\mathcal{R}_t = \beta S / (\gamma N)$ under a log-normal belief.
///
/// $\log\mathcal{R}_t = \log\beta + \log S - \log(\gamma N)$ is linear in the tangent space, so it is
/// Gaussian with variance $P_{\beta\beta} + P_{SS} + 2 P_{S\beta}$, and its interval is exact
/// under the filter's own belief:
///
/// ```math
/// \mathcal{R}_t \in \hat{\mathcal{R}}_t\, e^{\pm z \sqrt{P_{\beta\beta} + P_{SS} + 2 P_{S\beta}}}
/// ```
///
/// # Arguments
///
/// * `parameters` - The disease parameters, for $\gamma$ and $N$.
/// * `mean` - The belief's mean $\hat x$.
/// * `covariance` - Its covariance $P$ in the tangent space at $\hat x$.
/// * `standard_score` - The half-width $z$ in standard deviations, 1.96 for 95%.
///
/// # Returns
///
/// `[median, lower, upper]`.
///
/// # Examples
///
/// ```
/// use estimate::FilterError;
/// use estimate_examples::epidemic::{Parameters, Positive, reproduction_interval};
/// use nalgebra::{Matrix5, Vector5};
///
/// let parameters = Parameters::NOMINAL;
/// let mean = Positive::new(Vector5::new(1e6, 20.0, 10.0, 1.0, 2.0 * parameters.recovery_rate))?;
/// let covariance = Matrix5::from_diagonal(&Vector5::new(0.0, 0.1, 0.1, 0.1, 0.01));
/// let [median, lower, upper] = reproduction_interval(&parameters, &mean, &covariance, 1.96);
/// assert!((median - 2.0).abs() < 1e-12);
/// assert!((upper / median - (1.96 * 0.1_f64).exp()).abs() < 1e-12);
/// assert!((median / lower - (1.96 * 0.1_f64).exp()).abs() < 1e-12);
/// # Ok::<(), FilterError>(())
/// ```
pub fn reproduction_interval(
    parameters: &Parameters,
    mean: &Positive<5>,
    covariance: &Matrix5<f64>,
    standard_score: f64,
) -> [f64; 3] {
    let median = parameters.reproduction_number(mean.values().a, mean.values().x);
    let deviation = (covariance.m55 + covariance.m11 + 2.0 * covariance.m15).max(0.0).sqrt();
    let spread = (standard_score * deviation).exp();
    [median, median / spread, median * spread]
}

/// A chain-binomial SEIR state as an SIR state: the exposed are counted as infectious.
///
/// # Arguments
///
/// * `state` - The SEIR state $(S, E, I, R, \beta, C)$.
///
/// # Returns
///
/// The SIR state $(S, E + I, R, \beta, C)$.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::to_sir;
/// use nalgebra::{Vector5, Vector6};
///
/// let state = to_sir(&Vector6::new(999_970.0, 20.0, 10.0, 1.0, 0.36, 4.0));
/// assert_eq!(state, Vector5::new(999_970.0, 30.0, 1.0, 0.36, 4.0));
/// ```
pub fn to_sir(state: &Vector6<f64>) -> Vector5<f64> {
    let [susceptible, exposed, infectious, removed, transmission_rate, onsets]: [f64; 6] = (*state).into();
    Vector5::new(susceptible, exposed + infectious, removed, transmission_rate, onsets)
}

/// The outbreak: who is infected on day 0, how uncertain that is, and the intervention.
///
/// The initial exposed, infectious and removed counts, and $\beta_0$, are log-normal about their
/// medians; the rest of the population is susceptible. The truth is one draw from this prior, so
/// a filter started from it starts consistent. On `intervention_day` the true $\beta$ drops so
/// that $\mathcal{R}_0$ becomes `reproduction_after`; the filters are not told, and must learn it
/// through their random walk on $\log\beta$.
///
/// # Examples
///
/// ```
/// use estimate_examples::epidemic::Scenario;
///
/// let scenario = Scenario::NOMINAL;
/// assert!(scenario.reproduction_after < scenario.reproduction_number);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scenario {
    /// The median number exposed on day 0, $E_0$.
    pub initial_exposed: f64,
    /// The median number infectious on day 0, $I_0$.
    pub initial_infectious: f64,
    /// The median number already removed on day 0, $R_0$.
    ///
    /// Positive, so that every compartment is a point of $\mathbb{R}_{>0}$ from the start.
    pub initial_removed: f64,
    /// The log-normal spread of $E_0$, $I_0$ and $R_0$: the standard deviation of their logs.
    pub initial_spread: f64,
    /// The basic reproduction number before the intervention, $\mathcal{R}_0 = \beta_0 / \gamma$.
    pub reproduction_number: f64,
    /// The standard deviation of $\log\beta_0$.
    pub transmission_spread: f64,
    /// The day from which the intervention acts.
    pub intervention_day: f64,
    /// $\beta / \gamma$ from the intervention day on.
    pub reproduction_after: f64,
}

impl Scenario {
    /// The example's outbreak.
    ///
    /// 20 exposed, 10 infectious and 5 removed on day 0, and $\mathcal{R}_0 = 2.5$, which an
    /// intervention on day 70 scales down to 1.4.
    pub const NOMINAL: Self = Self {
        initial_exposed: 20.0,
        initial_infectious: 10.0,
        initial_removed: 5.0,
        initial_spread: 0.3,
        reproduction_number: 2.5,
        transmission_spread: 0.05,
        intervention_day: 70.0,
        reproduction_after: 1.4,
    };

    /// The median of the prior on $\beta_0$, $\mathcal{R}_0 \gamma$.
    fn initial_transmission(&self, parameters: &Parameters) -> f64 {
        self.reproduction_number * parameters.recovery_rate
    }

    /// Draws a day-0 chain-binomial state from the prior.
    ///
    /// ```math
    /// E_0 = \operatorname{round}(\bar E_0 e^{s \xi_1}), \quad
    /// I_0 = \operatorname{round}(\bar I_0 e^{s \xi_2}), \quad
    /// R_0 = \operatorname{round}(\bar R_0 e^{s \xi_3}), \quad
    /// \beta_0 = \bar\beta_0 e^{s_\beta \xi_4}, \quad
    /// S_0 = N - E_0 - I_0 - R_0
    /// ```
    ///
    /// with $\xi_i \sim \mathcal{N}(0, 1)$ and each count at least 1.
    ///
    /// # Arguments
    ///
    /// * `parameters` - The disease parameters, for $N$ and $\gamma$.
    /// * `rng` - The random number generator to draw from.
    ///
    /// # Returns
    ///
    /// The state $(S_0, E_0, I_0, R_0, \beta_0, 0)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a draw is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::{Parameters, Scenario};
    /// use rand::SeedableRng;
    /// use rand::rngs::StdRng;
    ///
    /// let state = Scenario::NOMINAL.draw_initial(&Parameters::NOMINAL, &mut StdRng::seed_from_u64(1))?;
    /// assert_eq!(state.fixed_rows::<4>(0).sum(), 1e6);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn draw_initial<R: Rng + ?Sized>(
        &self,
        parameters: &Parameters,
        rng: &mut R,
    ) -> Result<Vector6<f64>, FilterError> {
        let mut log_normal = |median: f64, spread: f64| {
            let draw: f64 = StandardNormal.sample(rng);
            median * (spread * draw).exp()
        };
        let exposed = log_normal(self.initial_exposed, self.initial_spread).round().max(1.0);
        let infectious = log_normal(self.initial_infectious, self.initial_spread)
            .round()
            .max(1.0);
        let removed = log_normal(self.initial_removed, self.initial_spread).round().max(1.0);
        let transmission_rate = log_normal(self.initial_transmission(parameters), self.transmission_spread);
        let susceptible = parameters.population - exposed - infectious - removed;
        let state = Vector6::new(susceptible, exposed, infectious, removed, transmission_rate, 0.0);
        if state.iter().all(|value| value.is_finite()) {
            Ok(state)
        } else {
            Err(FilterError::NonFinite)
        }
    }

    /// The prior's median as a [`Positive`] SEIR state, the Gaussian filters' prior mean.
    ///
    /// # Arguments
    ///
    /// * `parameters` - The disease parameters, for $N$ and $\gamma$.
    ///
    /// # Returns
    ///
    /// $(N - \bar E_0 - \bar I_0 - \bar R_0,\ \bar E_0,\ \bar I_0,\ \bar R_0,\ \bar\beta_0)$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a component is not positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::{Parameters, Scenario};
    ///
    /// let mean = Scenario::NOMINAL.prior_mean(&Parameters::NOMINAL)?;
    /// assert_eq!(mean.values().y, 20.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn prior_mean(&self, parameters: &Parameters) -> Result<Positive<5>, FilterError> {
        let susceptible = parameters.population - self.initial_exposed - self.initial_infectious - self.initial_removed;
        Positive::new(Vector5::new(
            susceptible,
            self.initial_exposed,
            self.initial_infectious,
            self.initial_removed,
            self.initial_transmission(parameters),
        ))
    }

    /// The prior's covariance in the tangent space at [`prior_mean`](Self::prior_mean).
    ///
    /// Its diagonal holds the variances of the logs.
    ///
    /// # Returns
    ///
    /// $\operatorname{diag}(\epsilon, s^2, s^2, s^2, s_\beta^2)$, with $\epsilon$ the small log-variance of $S_0$.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::epidemic::Scenario;
    ///
    /// let covariance = Scenario::NOMINAL.prior_covariance();
    /// assert!((covariance.m22 - 0.09).abs() < 1e-12);
    /// ```
    pub fn prior_covariance(&self) -> Matrix5<f64> {
        let spread = self.initial_spread.powi(2);
        Matrix5::from_diagonal(&Vector5::new(
            LOG_VARIANCE_FLOOR,
            spread,
            spread,
            spread,
            self.transmission_spread.powi(2),
        ))
    }

    /// The prior as a [`Positive`] SIR state $(S, I, R, \beta)$, with the exposed counted as infectious.
    ///
    /// # Arguments
    ///
    /// * `parameters` - The disease parameters, for $N$ and $\gamma$.
    ///
    /// # Returns
    ///
    /// The mean and covariance; $\log I$'s variance is that of $\log(E + I)$ for log-normal $E$ and
    /// $I$, matched to first order.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a component is not positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::{Parameters, Scenario};
    ///
    /// let (mean, _covariance) = Scenario::NOMINAL.sir_prior(&Parameters::NOMINAL)?;
    /// assert_eq!(mean.values().y, 30.0);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn sir_prior(&self, parameters: &Parameters) -> Result<(Positive<4>, Matrix4<f64>), FilterError> {
        let infected = self.initial_exposed + self.initial_infectious;
        let mean = Positive::new(Vector4::new(
            parameters.population - infected - self.initial_removed,
            infected,
            self.initial_removed,
            self.initial_transmission(parameters),
        ))?;
        // log(E + I) = log E · E/(E+I) + log I · I/(E+I) to first order.
        let share = self.initial_exposed / infected;
        let infected_variance = (share.powi(2) + (1.0 - share).powi(2)) * self.initial_spread.powi(2);
        let covariance = Matrix4::from_diagonal(&Vector4::new(
            LOG_VARIANCE_FLOOR,
            infected_variance,
            self.initial_spread.powi(2),
            self.transmission_spread.powi(2),
        ));
        Ok((mean, covariance))
    }

    /// The true transmission rate's factor on `day`: 1 before the intervention, and
    /// $\mathcal{R}_\text{after} / \mathcal{R}_0$ from it on.
    fn transmission_factor(&self, day: f64) -> f64 {
        if day >= self.intervention_day {
            self.reproduction_after / self.reproduction_number
        } else {
            1.0
        }
    }

    // --8<-- [start:simulate]
    /// Simulates the true outbreak and its reported cases.
    ///
    /// The truth is a draw from the prior ([`draw_initial`](Self::draw_initial)) run through
    /// [`SeirChain`] with no random walk on $\beta$; on the intervention day $\beta$ drops by
    /// $\mathcal{R}_\text{after} / \mathcal{R}_0$. Each day's cases are drawn by [`CaseCounts`].
    ///
    /// # Arguments
    ///
    /// * `parameters` - The disease and reporting parameters.
    /// * `days` - The number of days $K$ to simulate.
    /// * `rng` - The random number generator to draw from.
    ///
    /// # Returns
    ///
    /// The initial state and days $1, \dots, K$.
    ///
    /// # Errors
    ///
    /// [`FilterError::NonFinite`] if a draw fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate::FilterError;
    /// use estimate_examples::epidemic::{Parameters, Scenario};
    /// use rand::SeedableRng;
    /// use rand::rngs::StdRng;
    ///
    /// let scenario = Scenario::NOMINAL;
    /// let parameters = Parameters::NOMINAL;
    /// let outbreak = scenario.simulate(&parameters, 100, &mut StdRng::seed_from_u64(1))?;
    /// // After the intervention, R0 is 1.2.
    /// let late = outbreak.days[90].state;
    /// assert!((late.a / parameters.recovery_rate - 1.2).abs() < 0.3);
    /// # Ok::<(), FilterError>(())
    /// ```
    pub fn simulate<R: Rng + ?Sized>(
        &self,
        parameters: &Parameters,
        days: usize,
        rng: &mut R,
    ) -> Result<Outbreak, FilterError> {
        let truth = SeirChain {
            parameters: Parameters {
                transmission_walk: 0.0,
                ..*parameters
            },
        };
        let sensor = CaseCounts {
            parameters: *parameters,
        };
        let initial = self.draw_initial(parameters, rng)?;
        let mut state = initial;
        let mut records = Vec::with_capacity(days);
        let mut day = 0.0;
        for _ in 0..days {
            day += 1.0;
            let mut start = state;
            start.a = state.a * self.transmission_factor(day) / self.transmission_factor(day - 1.0);
            state = truth.sample(&start, &(), rng)?;
            let cases = sensor.draw(state.b, rng)?;
            records.push(Day { day, state, cases });
        }
        Ok(Outbreak { initial, days: records })
    }
    // --8<-- [end:simulate]
}

#[cfg(test)]
mod tests {
    use estimate::manifold::axioms;
    use estimate::model::{GaussianProcess, SampleProcess};
    use nalgebra::{Vector5, Vector6};
    use proptest::prelude::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::{Parameters, Positive, SeirChain, SeirFlow, log_gamma};

    /// A positive 5-vector spanning compartment-sized and rate-sized values.
    fn positive() -> impl Strategy<Value = Positive<5>> {
        prop::array::uniform5(-5.0..14.0_f64)
            .prop_map(|logs| Positive::new(Vector5::from(logs).map(f64::exp)))
            .prop_filter_map("positive", Result::ok)
    }

    proptest! {
        // --8<-- [start:axioms]
        /// The positive reals satisfy the ⊞/⊟ axioms, from 10⁻² to 10⁶ and beyond.
        #[test]
        fn positive_reals_satisfy_axioms(
            base in positive(),
            target in positive(),
            step in prop::array::uniform5(-10.0..10.0_f64),
        ) {
            axioms::check(&base, &target, &Vector5::from(step), 1e-9)?;
        }
        // --8<-- [end:axioms]
    }

    /// The flow model and the chain binomial agree on the expected day-ahead state.
    #[test]
    fn flow_matches_chain_binomial_on_average() {
        let parameters = Parameters {
            transmission_walk: 0.0,
            ..Parameters::NOMINAL
        };
        let start = Vector6::new(900_000.0, 20_000.0, 30_000.0, 50_000.0, 0.36, 0.0);
        let mut rng = StdRng::seed_from_u64(9);
        let chain = SeirChain { parameters };
        let draws = 2000.0;
        let mut mean = Vector6::zeros();
        for _ in 0..2000 {
            mean += chain.sample(&start, &(), &mut rng).unwrap() / draws;
        }
        let state = Positive::new(start.fixed_rows::<5>(0).into_owned()).unwrap();
        let flow = SeirFlow { parameters }.transition(&state, &());
        for (chain_mean, flow_value) in mean.fixed_rows::<4>(0).iter().zip(flow.values().iter()) {
            // The flow model is the chain binomial's mean, so they differ only by Monte Carlo noise.
            assert!(
                (chain_mean / flow_value - 1.0).abs() < 0.002,
                "{chain_mean} vs {flow_value}"
            );
        }
    }

    /// Lanczos matches log factorials.
    #[test]
    fn log_gamma_matches_factorials() {
        let mut log_factorial = 0.0;
        for n in 1..60_u32 {
            log_factorial += f64::from(n).ln();
            assert!((log_gamma(f64::from(n) + 1.0) - log_factorial).abs() < 1e-10 * log_factorial.max(1.0));
        }
    }
}
