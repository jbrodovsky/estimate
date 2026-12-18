//! 2-D navigation: map matching with odometry biases, by a Rao-Blackwellized particle filter.
//!
//! A robot drives a loop in a known room, sensing it with a range finder. Its wheel odometry reads
//! the speed short by a scale factor $s$, and its gyro reads the yaw rate with a bias $b$. The pose
//! $x^n = (p, \theta)$ is nonlinear, so particles carry it; given the pose, the biases
//! $x^l = (s, b)$ enter the motion linearly, so each particle carries a Kalman filter over them
//! (`rao_blackwell::RaoBlackwellizedParticleFilter`). The biases never appear in the measurement:
//! they are learned only through the poses the particles sample, which is the mixed
//! linear/nonlinear model of the marginalized particle filter. A bootstrap particle filter over
//! the full 5-dimensional state $(p, \theta, s, b)$, with the same number of particles, is the
//! baseline. See `docs/examples/navigation.md`.
//!
//! # The models
//!
//! The two models are defined in this file. Each is declared twice, once per state type, because
//! the two filters hold the state differently: the RBPF as a sampled pose with a Kalman filter
//! over the biases, `(Pose, Vector2<f64>)`, and the bootstrap filter as one `BiasedPose`.
//!
//! | Model | What it is | For the RBPF | For the bootstrap filter |
//! |---|---|---|---|
//! | `BiasedOdometry` | the `Unicycle` with a scale factor and a gyro bias | `ProcessModel<(Pose, Vector2<f64>)>`, `ConditionallyLinearProcess` (`nonlinear_step`, `couple`, `linear_step`) | `ProcessModel<BiasedPose>`, `GaussianProcess` (`transition`, `process_noise`), sampled through the blanket `SampleProcess` |
//! | `MapMatching` | the `RangeFinder` without clutter, $z = \hat r(x^n) + e$ | `MeasurementModel<(Pose, Vector2<f64>)>`, `ConditionallyLinearMeasurement` (`linear_observation`) | `MeasurementModel<BiasedPose>`, `GaussianMeasurement` (`observe`, `measurement_noise`), whose density is the blanket `Likelihood` |
//! | `BiasedPose` | the full state $(p, \theta, s, b)$ | used for scoring only | `Manifold` (`boxplus`, `boxminus`) |
//!
//! `Pose`, `Unicycle` and `RangeFinder` come from `estimate-examples/src/navigation.rs`.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `BiasedPose`, `BiasedOdometry`, `MapMatching` | the state and the two models, with every trait impl |
//! | `models`, `bias_prior` | build the models and the prior over the biases from the constants below |
//! | `Drive` | the simulated robot: `Drive::epoch` moves the truth, reads the biased odometry and takes a scan |
//! | `Filters` | the two filters: `new` draws their particles, `step` is the predict/update recursion |
//! | `rbpf_moments`, `bootstrap_moments` | each filter's estimate and bias covariance |
//! | `Scores`, `Epoch`, `Spread` | the record over the runs, and the spread of the estimates across runs |
//! | `Experiment::drive` | one Monte Carlo run: simulate, filter, record |
//! | `main`, `report`, `check` | run every drive, print the tables, draw the figures and check the results |
//!
//! # Running it
//!
//! Run it with `cargo run -p estimate-examples --example navigation_rbpf`. It prints the harness
//! summary for both filters over the biases, then the final bias estimates (their error and their
//! spread over the runs) and the pose errors. It writes one CSV per run under
//! `target/examples/navigation_rbpf/`, and `--figure` redraws
//! `docs/examples/figures/navigation_rbpf_*.svg`. It exits with an error if the RBPF's biases do
//! not converge, if its estimates spread over the runs more than the bootstrap filter's, or if
//! its mean NEES leaves its bounds.

use std::error::Error;
use std::path::PathBuf;

use estimate::FilterError;
use estimate::covariance::Dense;
use estimate::filter::{Estimate, Filter, Predict, Update};
use estimate::gaussian::Kf;
use estimate::manifold::Manifold;
use estimate::manifold::so2::So2;
use estimate::model::{GaussianMeasurement, GaussianProcess, MeasurementModel, ProcessModel};
use estimate::particle::{Particle, ParticleFilter, ParticleVec};
use estimate::rao_blackwell::{
    Conditional, ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep,
    NonlinearStep, RaoBlackwellizedParticleFilter,
};
use estimate_examples::figure::{Color, Figure};
use estimate_examples::navigation::{Map, Odometry, Pose, RangeFinder, Unicycle, weighted_covariance};
use estimate_examples::{Csv, MonteCarlo, Options, Simulator, Summary};
use nalgebra::{Matrix2, Matrix3, Matrix5, SMatrix, SVector, U2, U3, U5, Vector2, Vector3, Vector5};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// Seconds between odometry readings and between scans, $\Delta t$.
const TIME_STEP: f64 = 0.4;
/// Odometry speed noise $\sigma_v$, in m/s.
const SPEED_DEVIATION: f64 = 0.05;
/// Gyro noise $\sigma_\omega$, in rad/s.
const TURN_RATE_DEVIATION: f64 = 0.02;
/// Slip as random walks, position (m/√s) and heading (rad/√s); $Q_0$ is their squares times
/// $\Delta t$.
const SLIP_RATE: (f64, f64) = (0.05, 0.01);
/// Range-finder beams $B$, evenly spaced around the robot.
const BEAMS: usize = 6;
/// The range finder's largest range $r_{\max}$, in metres.
const MAX_RANGE: f64 = 6.0;
/// The range noise $\sigma_{\mathrm{hit}}$, in metres. Every reading is a hit: see [`MapMatching`].
const HIT_DEVIATION: f64 = 0.2;
/// The number of particles $N$, the same for both filters.
const PARTICLES: usize = 120;
/// The true wheel-speed scale factor $s$: the wheels read the speed 3% short.
const TRUE_SCALE: f64 = 1.03;
/// The true gyro bias $b$, in degrees per second.
const TRUE_GYRO_BIAS_DEGREES: f64 = 0.5;
/// Prior standard deviations of the scale factor and of the gyro bias (degrees per second); the
/// prior means are 1 and 0.
const PRIOR_BIAS_DEVIATION: (f64, f64) = (0.05, 1.0);
/// The filters let the biases drift as random walks: scale factor (per √s) and gyro bias
/// (degrees per second, per √s).
///
/// The true biases are constant. A little drift keeps the RBPF's bias filters from all
/// converging on the few trajectories that survive resampling, which with 120 particles made it
/// overconfident (bias NEES 3 to 4 against 2).
const BIAS_DRIFT_RATE: (f64, f64) = (3e-4, 0.02);
/// Prior standard deviations of the pose: position (m) and heading (degrees).
const PRIOR_POSE_DEVIATION: (f64, f64) = (0.1, 2.0);
/// The centre of the robot's loop, in metres: the centre of the room.
const LOOP_CENTRE: (f64, f64) = (10.0, 6.0);
/// The loop's radius, in metres.
const LOOP_RADIUS: f64 = 3.0;
/// The robot's speed, in m/s; it drives the loop anticlockwise.
const SPEED: f64 = 2.0;
/// The scale factor's estimate must end within this of the truth, averaged over runs.
const SCALE_TOLERANCE: f64 = 0.01;
/// The gyro bias's estimate must end within this of the truth (degrees per second), averaged over
/// runs.
const GYRO_BIAS_TOLERANCE_DEGREES: f64 = 0.15;
/// The dimension of the biases $(s, b)$, the NEES degrees of freedom.
const BIAS_DIMENSION: u32 = 2;

// --8<-- [start:biased_pose]
/// The full state $x = (p, \theta, s, b) \in \mathbb{R}^2 \times SO(2) \times \mathbb{R}^2$: the
/// pose and the odometry biases, for the bootstrap filter and for scoring.
///
/// ```math
/// (x^n, x^l) \boxplus \begin{bmatrix} \delta^n \\ \delta^l \end{bmatrix}
///   = \left(x^n \boxplus \delta^n,\ x^l + \delta^l\right)
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
struct BiasedPose {
    /// The pose $x^n = (p, \theta)$.
    pose: Pose,
    /// The biases $x^l = (s, b)$: the scale factor, and the gyro bias in rad/s.
    biases: Vector2<f64>,
}

// The bootstrap filter needs the full state as one manifold: ⊞ adds the sampled noise to a
// particle, and ⊟ gives the weighted mean and covariance. Each part delegates to its own impl.
impl Manifold for BiasedPose {
    type Scalar = f64;
    // The pose's three, and the two biases.
    type Dim = U5;

    fn tangent_dim(&self) -> usize {
        5
    }

    fn boxplus(&self, delta: &Vector5<f64>) -> Self {
        Self {
            pose: self.pose.boxplus(&delta.fixed_rows::<3>(0).into_owned()),
            biases: self.biases + delta.fixed_rows::<2>(3),
        }
    }

    fn boxminus(&self, base: &Self) -> Vector5<f64> {
        let pose = self.pose.boxminus(&base.pose);
        let biases = self.biases - base.biases;
        Vector5::new(pose.x, pose.y, pose.z, biases.x, biases.y)
    }

    fn reset_jacobian(&self, _correction: &Vector5<f64>) -> Option<Matrix5<f64>> {
        Some(Matrix5::identity())
    }
}
// --8<-- [end:biased_pose]

// --8<-- [start:odometry]
/// Odometry with a wheel-speed scale factor $s$ and a gyro bias $b$.
///
/// The robot moves with the corrected input $(s \tilde v,\ \tilde\omega - b)$:
///
/// ```math
/// p_{k+1} = p_k + s\, \tilde v\, \Delta t \begin{bmatrix} \cos\theta_k \\ \sin\theta_k \end{bmatrix},
/// \qquad
/// \theta_{k+1} = \theta_k \boxplus (\tilde\omega - b) \Delta t
/// ```
///
/// plus the unicycle's noise $Q^n = G \Sigma_u G^\top + Q_0$, and the biases drift slowly,
/// $x^l_{k+1} = x^l_k + w^l_k$ with $w^l_k \sim \mathcal{N}(0, Q^l)$.
#[derive(Clone, Copy, Debug)]
struct BiasedOdometry {
    /// The unicycle: $\Delta t$, the reading noise and the slip.
    unicycle: Unicycle,
    /// The bias drift per step, $Q^l$.
    bias_drift: Matrix2<f64>,
}

// Layer 1 for the RBPF, what the model is: a process on a pair, the sampled part and the linear
// part, driven by an odometry reading.
impl ProcessModel<(Pose, Vector2<f64>)> for BiasedOdometry {
    type Input = Odometry;
}

// Layer 2 for the RBPF. `predict` calls the three methods in turn for every particle:
// `nonlinear_step` for fⁿ, Aⁿ and Qⁿ, from which it samples the pose's increment; `couple` to
// apply the increment; and `linear_step` for the time update of that particle's Kalman filter.
// Between them the filter uses the sampled increment as a measurement of the biases.

/// For the RBPF: given the pose, the step is linear in the biases.
impl ConditionallyLinearProcess<Pose, f64, U2> for BiasedOdometry {
    type Coupling = U3;

    /// $f^n(x^n, \tilde u) = (p,\ \theta \boxplus \tilde\omega \Delta t)$ and
    /// $A^n = G \operatorname{diag}(\tilde v, -1)$, so $f^n \boxplus A^n x^l$ is the corrected step.
    fn nonlinear_step<R: Rng + ?Sized>(
        &self,
        pose: &Pose,
        reading: &Odometry,
        _rng: &mut R,
    ) -> Result<NonlinearStep<Pose, f64, U3, U2>, FilterError> {
        let turned = Odometry {
            speed: 0.0,
            turn_rate: reading.turn_rate,
        };
        Ok(NonlinearStep {
            base: self.unicycle.transition(pose, &turned),
            coupling: self.unicycle.input_jacobian(pose) * Matrix2::new(reading.speed, 0.0, 0.0, -1.0),
            noise: self.unicycle.process_noise(pose, reading),
        })
    }

    /// $x^n_{k+1} = f^n \boxplus \delta$.
    fn couple(&self, base: &Pose, increment: &Vector3<f64>) -> Pose {
        base.boxplus(increment)
    }

    /// $x^l_{k+1} = x^l_k + w^l_k$.
    fn linear_step(
        &self,
        _previous: &Pose,
        _next: &Pose,
        _reading: &Odometry,
    ) -> Result<LinearStep<f64, U2>, FilterError> {
        Ok(LinearStep {
            transition: Matrix2::identity(),
            offset: Vector2::zeros(),
            noise: self.bias_drift,
        })
    }
}

// Layer 1 for the bootstrap filter: the same model, declared for the full state.
impl ProcessModel<BiasedPose> for BiasedOdometry {
    type Input = Odometry;
}

// Layer 2 for the bootstrap filter: f and Q. Its `predict` draws one sample per particle from
// them, through the blanket `SampleProcess`.

/// For the bootstrap filter: the same step on the full state, sampled through `SampleProcess`.
impl GaussianProcess<BiasedPose> for BiasedOdometry {
    /// $f(x, \tilde u) = (\text{unicycle}(x^n, (s \tilde v,\ \tilde\omega - b)),\ x^l)$.
    fn transition(&self, state: &BiasedPose, reading: &Odometry) -> BiasedPose {
        let corrected = Odometry {
            speed: state.biases.x * reading.speed,
            turn_rate: reading.turn_rate - state.biases.y,
        };
        BiasedPose {
            pose: self.unicycle.transition(&state.pose, &corrected),
            biases: state.biases,
        }
    }

    /// $Q = \operatorname{blockdiag}(Q^n, Q^l)$.
    fn process_noise(&self, state: &BiasedPose, reading: &Odometry) -> Matrix5<f64> {
        let mut noise = Matrix5::zeros();
        noise
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&self.unicycle.process_noise(&state.pose, reading));
        noise.fixed_view_mut::<2, 2>(3, 3).copy_from(&self.bias_drift);
        noise
    }
}
// --8<-- [end:odometry]

// --8<-- [start:map_matching]
/// A range-finder scan matched against the map: $z = \hat r(x^n) + e$, with
/// $e \sim \mathcal{N}(0, \sigma_{\mathrm{hit}}^2 I_B)$.
///
/// The scan depends on the pose only, so for the RBPF $C = 0$: the update reweights the particles
/// and leaves their bias filters alone. The RBPF's update takes a Gaussian
/// `ConditionallyLinearMeasurement`, so this is the range finder without its clutter term.
#[derive(Clone, Debug)]
struct MapMatching {
    /// The map and beams; only the expected ranges are used.
    range_finder: RangeFinder<BEAMS>,
}

impl MapMatching {
    /// $R = \sigma_{\mathrm{hit}}^2 I_B$.
    fn noise(&self) -> SMatrix<f64, BEAMS, BEAMS> {
        SMatrix::<f64, BEAMS, BEAMS>::identity() * self.range_finder.hit_deviation.powi(2)
    }
}

// Layer 1 for the RBPF: a sensor on the pair, whose reading is one range per beam.
impl MeasurementModel<(Pose, Vector2<f64>)> for MapMatching {
    type Z = SVector<f64, BEAMS>;
}

// Layer 2 for the RBPF. `update` calls this for every particle: z = h(xⁿ) + C xˡ + e, returned as
// the offset h, the matrix C and the noise R.

/// For the RBPF: $h(x^n) = \hat r(x^n)$, $C = 0$.
impl ConditionallyLinearMeasurement<Pose, f64, U2> for MapMatching {
    fn linear_observation(&self, pose: &Pose) -> Result<LinearObservation<SVector<f64, BEAMS>, f64, U2>, FilterError> {
        Ok(LinearObservation {
            offset: self.range_finder.expected_ranges(pose),
            matrix: SMatrix::<f64, BEAMS, 2>::zeros(),
            noise: self.noise(),
        })
    }
}

// Layer 1 for the bootstrap filter: the same sensor, declared for the full state.
impl MeasurementModel<BiasedPose> for MapMatching {
    type Z = SVector<f64, BEAMS>;
}

// Layer 2 for the bootstrap filter: h and R. Its `update` weights each particle by the Gaussian
// density they define, through the blanket `Likelihood`.

/// For the bootstrap filter: the same Gaussian, whose density is its `Likelihood`.
impl GaussianMeasurement<BiasedPose> for MapMatching {
    fn observe(&self, state: &BiasedPose) -> SVector<f64, BEAMS> {
        self.range_finder.expected_ranges(&state.pose)
    }

    fn measurement_noise(&self, _state: &BiasedPose) -> SMatrix<f64, BEAMS, BEAMS> {
        self.noise()
    }
}
// --8<-- [end:map_matching]

/// One particle's bias filter: a Kalman filter over $x^l = (s, b)$.
type BiasFilter = Kf<Vector2<f64>>;
/// The RBPF: poses sampled, biases filtered per particle.
type Rbpf =
    RaoBlackwellizedParticleFilter<f64, Pose, BiasFilter, Vec<Particle<Conditional<Pose, BiasFilter>, f64>>, StdRng>;
/// The baseline: a bootstrap particle filter over the full state.
type Bootstrap = ParticleFilter<BiasedPose, ParticleVec<BiasedPose>, StdRng>;

/// The models the filters use, and the truth's motion.
#[derive(Clone, Debug)]
struct Models {
    /// Odometry with biases, for both filters.
    odometry: BiasedOdometry,
    /// The truth's motion: the commanded input exactly, up to slip.
    truth_motion: Unicycle,
    /// The scan, for both filters.
    map_matching: MapMatching,
}

// --8<-- [start:models]
/// Builds the models from the scenario's constants.
///
/// Both models wrap a shared one: `BiasedOdometry` holds the `Unicycle`, and `MapMatching` holds
/// the `RangeFinder`. Their trait impls call the shared models' methods.
fn models() -> Models {
    let (slip_position, slip_heading) = SLIP_RATE;
    let unicycle = Unicycle {
        time_step: TIME_STEP,
        speed_deviation: SPEED_DEVIATION,
        turn_rate_deviation: TURN_RATE_DEVIATION,
        slip: Matrix3::from_diagonal(&Vector3::new(
            slip_position.powi(2),
            slip_position.powi(2),
            slip_heading.powi(2),
        )) * TIME_STEP,
    };
    let (scale_drift, gyro_bias_drift) = BIAS_DRIFT_RATE;
    let odometry = BiasedOdometry {
        unicycle,
        // Qˡ: the random walk the filters allow the biases, over one step.
        bias_drift: Matrix2::from_diagonal(&Vector2::new(scale_drift.powi(2), gyro_bias_drift.to_radians().powi(2)))
            * TIME_STEP,
    };
    let map_matching = MapMatching {
        range_finder: RangeFinder {
            map: Map::localization_room(),
            beam_angles: RangeFinder::<BEAMS>::evenly_spaced(),
            max_range: MAX_RANGE,
            hit_deviation: HIT_DEVIATION,
            // Every reading is a hit, so the scan is Gaussian.
            hit_weight: 1.0,
        },
    };
    Models {
        odometry,
        // The truth moves with the commanded input, without the reading noise or the biases.
        truth_motion: Unicycle {
            speed_deviation: 0.0,
            turn_rate_deviation: 0.0,
            ..unicycle
        },
        map_matching,
    }
}
// --8<-- [end:models]

/// The loop's commanded input: constant speed and turn rate.
const fn command() -> Odometry {
    Odometry {
        speed: SPEED,
        turn_rate: SPEED / LOOP_RADIUS,
    }
}

/// The true biases $(s, b)$, with $b$ in rad/s.
const fn true_biases() -> Vector2<f64> {
    Vector2::new(TRUE_SCALE, TRUE_GYRO_BIAS_DEGREES.to_radians())
}

/// The prior over the biases: mean $(1, 0)$ and a diagonal covariance.
fn bias_prior() -> (Vector2<f64>, Matrix2<f64>) {
    let (scale, gyro_bias) = PRIOR_BIAS_DEVIATION;
    (
        Vector2::new(1.0, 0.0),
        Matrix2::from_diagonal(&Vector2::new(scale.powi(2), gyro_bias.to_radians().powi(2))),
    )
}

/// A standard normal draw.
fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    StandardNormal.sample(rng)
}

/// Where every run starts: on the loop's west side, heading south.
fn start() -> Pose {
    Pose {
        position: Vector2::new(LOOP_CENTRE.0 - LOOP_RADIUS, LOOP_CENTRE.1),
        heading: So2::from_degrees(-90.0),
    }
}

/// The simulated robot: the truth, which the filters never see.
#[derive(Clone, Copy, Debug)]
struct Drive {
    /// The true pose.
    truth: Pose,
    /// Seconds since the start.
    time: f64,
}

impl Drive {
    /// Moves the robot one step round the loop, reads its biased odometry and takes a scan.
    fn epoch(
        &mut self,
        models: &Models,
        simulator: &mut Simulator,
        rng: &mut StdRng,
    ) -> Result<(Odometry, SVector<f64, BEAMS>), FilterError> {
        let truth_biases = true_biases();
        self.truth = simulator.advance(&models.truth_motion, &self.truth, &command())?;
        self.time += TIME_STEP;
        // --8<-- [start:readings]
        // The wheels read the speed short by s; the gyro adds b.
        let reading = Odometry {
            speed: SPEED_DEVIATION.mul_add(simulator.standard_normal(), command().speed / truth_biases.x),
            turn_rate: TURN_RATE_DEVIATION.mul_add(simulator.standard_normal(), command().turn_rate + truth_biases.y),
        };
        // --8<-- [end:readings]
        let scan = models.map_matching.range_finder.scan(&self.truth, rng);
        Ok((reading, scan))
    }
}

/// The two filters that follow one drive.
struct Filters {
    /// Poses sampled, biases filtered per particle.
    rbpf: Rbpf,
    /// The baseline: poses and biases sampled together.
    bootstrap: Bootstrap,
}

impl Filters {
    // --8<-- [start:filters]
    /// Draws both filters' particles around the known start.
    ///
    /// Both filters start from the same poses. An RBPF particle carries the prior over the biases
    /// whole, as its Kalman filter. A bootstrap particle carries one draw from that prior.
    fn new(start: &Pose, rng: &mut StdRng) -> Result<Self, FilterError> {
        let (position_deviation, heading_deviation) = PRIOR_POSE_DEVIATION;
        let (bias_mean, bias_covariance) = bias_prior();
        // The prior covariance is diagonal, so its square root is elementwise.
        let bias_root = bias_covariance.map(f64::sqrt);
        let mut conditionals = Vec::with_capacity(PARTICLES);
        let mut augmented: ParticleVec<BiasedPose> = Vec::with_capacity(PARTICLES);
        for _ in 0..PARTICLES {
            let pose = start.boxplus(&Vector3::new(
                position_deviation * standard_normal(rng),
                position_deviation * standard_normal(rng),
                heading_deviation.to_radians() * standard_normal(rng),
            ));
            let bias_filter = BiasFilter::new(bias_mean, Dense::new(bias_covariance)?)?;
            conditionals.push(Particle {
                state: Conditional {
                    nonlinear: pose,
                    linear: bias_filter,
                },
                log_weight: 0.0,
            });
            let biases = bias_mean + bias_root * Vector2::new(standard_normal(rng), standard_normal(rng));
            augmented.push(Particle::new(BiasedPose { pose, biases }));
        }
        Ok(Self {
            rbpf: RaoBlackwellizedParticleFilter::new(conditionals, StdRng::seed_from_u64(rng.next_u64()))?,
            bootstrap: ParticleFilter::new(augmented, StdRng::seed_from_u64(rng.next_u64()))?,
        })
    }
    // --8<-- [end:filters]

    // --8<-- [start:updates]
    /// One epoch of the recursion for each filter, timed for the runtime column. The calls are the
    /// same; what differs is which of the models' impls each filter uses.
    fn step(
        &mut self,
        models: &Models,
        reading: &Odometry,
        scan: &SVector<f64, BEAMS>,
        scores: (&mut Scores, &mut Scores),
    ) -> Result<(), FilterError> {
        let (rbpf, bootstrap) = (&mut self.rbpf, &mut self.bootstrap);
        let (rbpf_scores, bootstrap_scores) = scores;
        rbpf_scores.time(|| {
            // Samples each pose, and learns the biases from the pose's sampled step.
            rbpf.predict(&models.odometry, reading)?;
            // Reweights the particles. With C = 0 the bias filters are left as they are.
            rbpf.update(&models.map_matching, scan)
        })?;
        bootstrap_scores.time(|| {
            bootstrap.predict(&models.odometry, reading)?;
            bootstrap.update(&models.map_matching, scan)
        })?;
        Ok(())
    }
    // --8<-- [end:updates]
}

/// The RBPF's estimate, and the covariance of its biases.
///
/// The estimate is the weighted mean of the poses and the mixture mean of the biases; the
/// covariance is the mixture's, $\sum_i w_i [P^{l,i} + (\hat x^{l,i} - \hat x^l)(\hat x^{l,i} - \hat x^l)^\top]$,
/// from `linear_mixture`.
fn rbpf_moments(filter: &Rbpf) -> Result<(BiasedPose, Matrix2<f64>), FilterError> {
    let (pose, biases) = filter.estimate()?;
    let (_, covariance) = filter.linear_mixture()?;
    Ok((BiasedPose { pose, biases }, covariance))
}

/// The bootstrap filter's estimate, and the weighted sample covariance of its biases.
fn bootstrap_moments(filter: &Bootstrap) -> Result<(BiasedPose, Matrix2<f64>), FilterError> {
    let mean = filter.estimate()?;
    let samples = filter
        .belief()
        .iter()
        .map(|particle| (&particle.state, particle.log_weight.exp()));
    let covariance = weighted_covariance(&mean, samples);
    Ok((mean, covariance.fixed_view::<2, 2>(3, 3).into_owned()))
}

/// One epoch's bias estimates, $(s, b)$, of each filter.
#[derive(Clone, Copy, Debug)]
struct Epoch {
    /// Seconds since the start.
    time: f64,
    /// The RBPF's $(\hat s, \hat b)$.
    rbpf: Vector2<f64>,
    /// The bootstrap filter's $(\hat s, \hat b)$.
    bootstrap: Vector2<f64>,
}

/// The Monte Carlo experiment: the models, the shared truth and the record of both filters.
struct Experiment {
    /// The models.
    models: Models,
    /// Epochs per run.
    steps: usize,
    /// The truth and the readings.
    simulator: Simulator,
    /// Randomness for the initial particles and the filters' generators.
    rng: StdRng,
    /// The RBPF's scores.
    rbpf: Scores,
    /// The bootstrap filter's scores.
    bootstrap: Scores,
    /// Every run's bias estimates, by run then epoch.
    runs: Vec<Vec<Epoch>>,
}

/// One filter's scores: the harness metrics over the biases, and the pose errors.
///
/// The NEES is over the biases $x^l$ only. After resampling, a cloud whose weight sat on a few
/// particles is a few distinct poses, so the sample covariance of the pose is near singular and
/// its NEES says more about the resampling than about the filter. The RBPF's bias covariance adds
/// each particle's own $P^l$, so it stays well conditioned.
#[derive(Clone, Debug)]
struct Scores {
    /// RMSE and NEES of $(s, b)$, and the runtime.
    biases: MonteCarlo,
    /// Sums of the squared position error (m²) and heading error (rad²) over every epoch.
    pose_squared_errors: (f64, f64),
    /// Epochs whose bias covariance was singular, so the NEES was undefined.
    degenerate: u32,
}

impl Scores {
    /// Empty scores for `runs` runs of `steps` epochs.
    fn new(runs: u32, steps: u32) -> Self {
        Self {
            biases: MonteCarlo::new(runs, steps),
            pose_squared_errors: (0.0, 0.0),
            degenerate: 0,
        }
    }

    /// Runs and times one epoch's filter work.
    fn time<R>(&mut self, work: impl FnOnce() -> R) -> R {
        self.biases.time(work)
    }

    /// Records one epoch's estimate against the truth.
    fn record(
        &mut self,
        estimate: &BiasedPose,
        bias_covariance: &Matrix2<f64>,
        truth: &BiasedPose,
        step: usize,
    ) -> Result<(), FilterError> {
        let error = truth.pose.boxminus(&estimate.pose);
        self.pose_squared_errors.0 += error.fixed_rows::<2>(0).norm_squared();
        self.pose_squared_errors.1 += error.z.powi(2);
        match self
            .biases
            .record_estimate(step, &estimate.biases, bias_covariance, &truth.biases)
        {
            Err(FilterError::NotPositiveDefinite) => {
                self.degenerate = self.degenerate.saturating_add(1);
                Ok(())
            }
            other => other,
        }
    }
}

impl Experiment {
    /// One Monte Carlo run: simulates a drive, follows it with both filters, and writes the run's
    /// CSV.
    fn drive(&mut self, run: u32) -> Result<(), Box<dyn Error>> {
        let models = self.models.clone();
        let mut drive = Drive {
            truth: start(),
            time: 0.0,
        };
        let mut filters = Filters::new(&start(), &mut self.rng)?;
        let mut csv = Csv::create("navigation_rbpf", &format!("run-{run}.csv"), &COLUMNS)?;
        let mut epochs = Vec::with_capacity(self.steps);
        for step in 0..self.steps {
            // Simulate: the truth moves, the odometry reads it with its biases, the scan sees it.
            let (reading, scan) = drive.epoch(&models, &mut self.simulator, &mut self.rng)?;
            // Filter: predict with the odometry, update with the scan.
            filters.step(&models, &reading, &scan, (&mut self.rbpf, &mut self.bootstrap))?;
            // Score: compare both estimates with the truth.
            let (epoch, row) = self.record(step, &drive, &filters)?;
            csv.row(&row)?;
            epochs.push(epoch);
        }
        csv.finish()?;
        self.runs.push(epochs);
        Ok(())
    }

    /// Scores both filters against the truth after one epoch.
    ///
    /// Returns the epoch's bias estimates, and its CSV row.
    fn record(&mut self, step: usize, drive: &Drive, filters: &Filters) -> Result<(Epoch, [f64; 12]), FilterError> {
        let Drive { truth, time } = *drive;
        let full_truth = BiasedPose {
            pose: truth,
            biases: true_biases(),
        };
        let (rbpf_estimate, rbpf_covariance) = rbpf_moments(&filters.rbpf)?;
        let (bootstrap_estimate, bootstrap_covariance) = bootstrap_moments(&filters.bootstrap)?;
        self.rbpf.record(&rbpf_estimate, &rbpf_covariance, &full_truth, step)?;
        self.bootstrap
            .record(&bootstrap_estimate, &bootstrap_covariance, &full_truth, step)?;
        let epoch = Epoch {
            time,
            rbpf: rbpf_estimate.biases,
            bootstrap: bootstrap_estimate.biases,
        };
        let row = [
            time,
            truth.position.x,
            truth.position.y,
            truth.heading.radians(),
            rbpf_estimate.biases.x,
            rbpf_estimate.biases.y,
            rbpf_covariance.m11.sqrt(),
            rbpf_covariance.m22.sqrt(),
            bootstrap_estimate.biases.x,
            bootstrap_estimate.biases.y,
            bootstrap_covariance.m11.sqrt(),
            bootstrap_covariance.m22.sqrt(),
        ];
        Ok((epoch, row))
    }
}

/// The CSV columns: the truth, then each filter's bias estimates and standard deviations.
const COLUMNS: [&str; 12] = [
    "time",
    "true_x",
    "true_y",
    "true_heading",
    "rbpf_scale",
    "rbpf_gyro_bias",
    "rbpf_scale_deviation",
    "rbpf_gyro_bias_deviation",
    "bootstrap_scale",
    "bootstrap_gyro_bias",
    "bootstrap_scale_deviation",
    "bootstrap_gyro_bias_deviation",
];

/// The mean and the standard deviation over runs of each epoch's estimate.
#[derive(Clone, Copy, Debug)]
struct Spread {
    /// Seconds since the start.
    time: f64,
    /// The mean over runs of $(\hat s, \hat b)$.
    mean: Vector2<f64>,
    /// The standard deviation over runs of $(\hat s, \hat b)$.
    deviation: Vector2<f64>,
    /// The root-mean-square error over runs of $(\hat s, \hat b)$.
    error: Vector2<f64>,
}

/// The spread over runs of one filter's bias estimates, epoch by epoch.
fn spread(runs: &[Vec<Epoch>], estimate: impl Fn(&Epoch) -> Vector2<f64>) -> Vec<Spread> {
    let Some(first) = runs.first() else {
        return Vec::new();
    };
    let count = u32::try_from(runs.len()).map_or(f64::NAN, f64::from);
    first
        .iter()
        .enumerate()
        .map(|(step, epoch)| {
            let values: Vec<Vector2<f64>> = runs.iter().filter_map(|run| run.get(step)).map(&estimate).collect();
            let mean = values.iter().sum::<Vector2<f64>>() / count;
            let variance = values
                .iter()
                .map(|value| (value - mean).component_mul(&(value - mean)))
                .sum::<Vector2<f64>>()
                / (count - 1.0).max(1.0);
            let squared_error = values
                .iter()
                .map(|value| (value - true_biases()).component_mul(&(value - true_biases())))
                .sum::<Vector2<f64>>()
                / count;
            Spread {
                time: epoch.time,
                mean,
                deviation: variance.map(f64::sqrt),
                error: squared_error.map(f64::sqrt),
            }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 7,
        runs: 50,
        steps: 300,
        figure: false,
    })?;
    let mut experiment = Experiment {
        models: models(),
        steps: usize::try_from(options.steps)?,
        simulator: Simulator::new(options.seed),
        rng: StdRng::seed_from_u64(options.seed),
        rbpf: Scores::new(options.runs, options.steps),
        bootstrap: Scores::new(options.runs, options.steps),
        runs: Vec::new(),
    };
    for run in 0..options.runs {
        experiment.drive(run)?;
    }

    let rbpf_summary = experiment.rbpf.biases.summary("RBPF (s, b)");
    let bootstrap_summary = experiment.bootstrap.biases.summary("bootstrap PF (s, b)");
    println!("{}", Summary::HEADER);
    println!("{rbpf_summary}");
    println!("{bootstrap_summary}");
    // How each filter's estimate varies from run to run: the estimator's variance.
    let rbpf_spread = spread(&experiment.runs, |epoch| epoch.rbpf);
    let bootstrap_spread = spread(&experiment.runs, |epoch| epoch.bootstrap);
    let (Some(rbpf_end), Some(bootstrap_end)) = (rbpf_spread.last(), bootstrap_spread.last()) else {
        return Err("no epochs".into());
    };
    report(&experiment, &options, rbpf_end, bootstrap_end);
    if options.figure {
        for path in figures(&rbpf_spread, &bootstrap_spread)? {
            println!("figure: {}", path.display());
        }
    }
    check(&rbpf_summary, rbpf_end, bootstrap_end)
}

/// Prints the final bias estimates of both filters, with their spread and error over the runs,
/// and the pose errors.
fn report(experiment: &Experiment, options: &Options, rbpf_end: &Spread, bootstrap_end: &Spread) {
    println!("  {PARTICLES} particles each; true scale factor {TRUE_SCALE}, gyro bias {TRUE_GYRO_BIAS_DEGREES} °/s");
    println!(
        "  at {:.0} s, over {} runs:   mean        spread (std)  RMS error",
        rbpf_end.time, options.runs
    );
    for (name, end) in [("RBPF", rbpf_end), ("bootstrap PF", bootstrap_end)] {
        println!(
            "  {name:<13} scale     {:>8.4}    {:>8.4}      {:>8.4}",
            end.mean.x, end.deviation.x, end.error.x
        );
        println!(
            "  {:<13} gyro bias {:>8.3}°/s {:>8.3}°/s    {:>8.3}°/s",
            "",
            end.mean.y.to_degrees(),
            end.deviation.y.to_degrees(),
            end.error.y.to_degrees()
        );
    }
    let epochs = f64::from(options.runs.saturating_mul(options.steps));
    for (name, scores) in [("RBPF", &experiment.rbpf), ("bootstrap PF", &experiment.bootstrap)] {
        let (position, heading) = scores.pose_squared_errors;
        println!(
            "  {name:<13} position RMSE {:.3} m, heading RMSE {:.3}°; epochs with a singular bias covariance: {}",
            (position / epochs).sqrt(),
            (heading / epochs).sqrt().to_degrees(),
            scores.degenerate
        );
    }
}

/// The bias convergence figures: the mean over runs of each filter's estimate, with a band of one
/// standard deviation over runs, against the truth.
fn figures(rbpf: &[Spread], bootstrap: &[Spread]) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let truth = true_biases();
    let band = |spread: &[Spread], component: usize, scale: f64| -> Vec<(f64, f64, f64)> {
        spread
            .iter()
            .filter_map(|epoch| {
                let mean = epoch.mean.get(component)?;
                let deviation = epoch.deviation.get(component)?;
                Some((epoch.time, scale * (mean - deviation), scale * (mean + deviation)))
            })
            .collect()
    };
    let line = |spread: &[Spread], component: usize, scale: f64| -> Vec<(f64, f64)> {
        spread
            .iter()
            .filter_map(|epoch| Some((epoch.time, scale * epoch.mean.get(component)?)))
            .collect()
    };
    let times: Vec<f64> = rbpf.iter().map(|epoch| epoch.time).collect();
    let mut paths = Vec::new();
    for (name, label, component, scale, true_value) in [
        ("navigation_rbpf_scale", "wheel-speed scale factor", 0, 1.0, truth.x),
        (
            "navigation_rbpf_gyro_bias",
            "gyro bias (deg/s)",
            1,
            1.0_f64.to_degrees(),
            truth.y.to_degrees(),
        ),
    ] {
        paths.push(
            Figure::new("time (s)", label)
                .band(
                    "bootstrap PF ±1σ over runs",
                    Color::Orange,
                    band(bootstrap, component, scale),
                )
                .band("RBPF ±1σ over runs", Color::Blue, band(rbpf, component, scale))
                .line("truth", Color::Black, times.iter().map(|&time| (time, true_value)))
                .line("bootstrap PF", Color::Orange, line(bootstrap, component, scale))
                .line("RBPF", Color::Blue, line(rbpf, component, scale))
                .save(name)?,
        );
    }
    Ok(paths)
}

/// Fails unless the RBPF's biases converge, spread less over the runs than the bootstrap
/// filter's, and its mean NEES is within bounds.
fn check(rbpf_summary: &Summary, rbpf: &Spread, bootstrap: &Spread) -> Result<(), Box<dyn Error>> {
    let truth = true_biases();
    let scale_offset = (rbpf.mean.x - truth.x).abs();
    if scale_offset > SCALE_TOLERANCE {
        return Err(format!("the RBPF's scale factor ended {scale_offset:.4} from the truth").into());
    }
    let gyro_bias_offset = (rbpf.mean.y - truth.y).abs().to_degrees();
    if gyro_bias_offset > GYRO_BIAS_TOLERANCE_DEGREES {
        return Err(format!("the RBPF's gyro bias ended {gyro_bias_offset:.3} °/s from the truth").into());
    }
    if rbpf.deviation.x > bootstrap.deviation.x || rbpf.deviation.y > bootstrap.deviation.y {
        return Err(format!(
            "the RBPF's estimates spread more than the bootstrap filter's: {:?} against {:?}",
            rbpf.deviation, bootstrap.deviation
        )
        .into());
    }
    let nees = &rbpf_summary.nees;
    let (lower, upper) = nees.bounds;
    if !(lower..=upper).contains(&nees.mean) {
        return Err(format!(
            "the RBPF's mean NEES {:.3} is outside [{lower:.3}, {upper:.3}] (n = {BIAS_DIMENSION})",
            nees.mean
        )
        .into());
    }
    Ok(())
}
