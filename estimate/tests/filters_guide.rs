//! The code shown on the user guide's per-filter pages and its "Outliers" section.
//!
//! `docs/filters/*.md` and `docs/concepts/filters.md` include the regions between the `--8<--`
//! markers, so the pages always show code that compiles and passes. Each region is a complete
//! function body, imports included.

use estimate::FilterError;

fn kalman_page() -> Result<(f64, f64), FilterError> {
    // --8<-- [start:kalman]
    use estimate::covariance::{Covariance, Dense};
    use estimate::filter::{Filter, Predict, Update};
    use estimate::gaussian::Kf;
    use estimate::model::{LinearMeasurement, LinearProcess};
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Vector1, Vector2};

    // (position, velocity), one second per step, driven by a measured acceleration.
    let motion = LinearProcess::new(
        Matrix2::new(1.0, 1.0, 0.0, 1.0),
        Matrix2x1::new(0.5, 1.0),
        Matrix2::identity() * 0.01,
    )?;
    let sensor = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;

    let mut filter = Kf::new(Vector2::zeros(), Dense::new(Matrix2::identity())?)?;
    filter.predict(&motion, &Vector1::new(0.2))?;
    let report = filter.update(&sensor, &Vector1::new(0.3))?;

    let mean = filter.belief().mean();
    let standard_deviation = filter.belief().covariance().dense().diagonal().map(f64::sqrt);
    println!(
        "position {:.2} ± {:.2}, NIS {:.2}",
        mean.x,
        standard_deviation.x,
        report.nis()
    );
    // --8<-- [end:kalman]
    Ok((mean.x, standard_deviation.x))
}

#[test]
fn kalman() {
    let (position, deviation) = kalman_page().unwrap();
    assert!((position - 0.3).abs() < 0.1 && deviation < 0.5);
}

fn unscented_page() -> Result<f64, FilterError> {
    // --8<-- [start:unscented]
    use estimate::covariance::Dense;
    use estimate::filter::{Filter, Predict, Update};
    use estimate::gaussian::Ukf;
    use estimate::model::{GaussianMeasurement, LinearProcess, MeasurementModel};
    use nalgebra::{Matrix1, Matrix2, Matrix2x1, Vector1, Vector2};

    /// The distance to a beacon at the origin. Nonlinear, and no Jacobian is written.
    struct Range;
    impl MeasurementModel<Vector2<f64>> for Range {
        type Z = Vector1<f64>;
    }
    impl GaussianMeasurement<Vector2<f64>> for Range {
        fn observe(&self, position: &Vector2<f64>) -> Vector1<f64> {
            Vector1::new(position.norm())
        }
        fn measurement_noise(&self, _position: &Vector2<f64>) -> Matrix1<f64> {
            Matrix1::new(0.01)
        }
    }

    // A position in the plane that drifts at random.
    let motion = LinearProcess::new(Matrix2::identity(), Matrix2x1::zeros(), Matrix2::identity() * 0.01)?;

    let mut filter = Ukf::new(Vector2::new(3.0, 4.0), Dense::new(Matrix2::identity())?)?;
    filter.predict(&motion, &Vector1::zeros())?;
    let report = filter.update(&Range, &Vector1::new(5.5))?;
    let mean = filter.belief().mean();
    println!("({:.2}, {:.2}), NIS {:.2}", mean.x, mean.y, report.nis());
    // --8<-- [end:unscented]
    Ok(filter.belief().mean().norm())
}

#[test]
fn unscented() {
    assert!((unscented_page().unwrap() - 5.5).abs() < 0.2);
}

fn information_page() -> Result<[f64; 2], FilterError> {
    // --8<-- [start:information]
    use estimate::filter::{Filter, Update};
    use estimate::gaussian::{Information, InformationFilter};
    use estimate::model::LinearMeasurement;
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector1, Vector2};

    // Two sensors, each of which sees one axis.
    let along_x = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(1.0))?;
    let along_y = LinearMeasurement::new(Matrix1x2::new(0.0, 1.0), Matrix1::new(1.0))?;

    // No prior at all.
    let mut filter = InformationFilter::new(Information::new(Vector2::zeros(), Matrix2::zeros())?);
    filter.update(&along_x, &Vector1::new(3.0))?;
    filter.update(&along_y, &Vector1::new(-1.0))?;
    let mean = filter.belief().mean()?; // exists now that Y is positive definite
    // --8<-- [end:information]
    Ok([mean.x, mean.y])
}

#[test]
fn information() {
    let [along_x, along_y] = information_page().unwrap();
    assert!((along_x - 3.0).abs() < 1e-12 && (along_y + 1.0).abs() < 1e-12);
}

fn federated_page() -> Result<(f64, f64), FilterError> {
    // --8<-- [start:federated]
    use estimate::covariance::{Covariance, Dense};
    use estimate::federated::Federated;
    use estimate::model::{LinearMeasurement, LinearProcess};
    use nalgebra::{Matrix1, Matrix1x2, Matrix2, Matrix2x1, Vector1, Vector2};

    // (position, velocity), one second per step, and two sensors of the position.
    let motion = LinearProcess::new(
        Matrix2::new(1.0, 1.0, 0.0, 1.0),
        Matrix2x1::new(0.5, 1.0),
        Matrix2::identity() * 0.01,
    )?;
    let coarse = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(4.0))?;
    let fine = LinearMeasurement::new(Matrix1x2::new(1.0, 0.0), Matrix1::new(0.25))?;

    // A local filter for each. Give the prior and the process noise of the whole: the shares are taken care of.
    let mut federated = Federated::<_, _, 2>::new(Vector2::<f64>::zeros(), &Dense::new(Matrix2::identity())?)?;
    federated.predict(&motion, &Vector1::new(0.2))?;
    federated.update(0, &coarse, &Vector1::new(0.9))?;
    federated.update(1, &fine, &Vector1::new(0.3))?;
    let master = federated.fuse()?; // or `share()`, to give it back to the local filters

    // The coarse sensor fails: without it, the master is what the fine one knows.
    federated.take_out(0)?;
    let without = federated.fuse()?;
    let deviations = (
        master.covariance().dense().m11.sqrt(),
        without.covariance().dense().m11.sqrt(),
    );
    // --8<-- [end:federated]
    Ok(deviations)
}

#[test]
fn federated() {
    let (both, fine_only) = federated_page().unwrap();
    assert!(both < fine_only && fine_only < 0.5, "{both} {fine_only}");
}

fn particle_page() -> Result<f64, FilterError> {
    // --8<-- [start:particle]
    use estimate::filter::{Estimate, Predict, Update};
    use estimate::model::{LinearMeasurement, LinearProcess};
    use estimate::particle::{Particle, ParticleArray, ParticleFilter};
    use nalgebra::{Matrix1, Vector1};
    use rand_pcg::Pcg64Mcg;

    // A random walk, measured directly.
    let motion = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.1))?;
    let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?;

    // 200 particles spread evenly from -2 to 2.
    let mut start = -2.0;
    let particles: ParticleArray<Vector1<f64>, 200> = core::array::from_fn(|_| {
        start += 0.02;
        Particle::new(Vector1::new(start))
    });
    let mut filter = ParticleFilter::new(particles, Pcg64Mcg::new(1))?;
    for reading in [0.9, 1.1, 1.0, 0.95] {
        filter.predict(&motion, &Vector1::zeros())?;
        filter.update(&sensor, &Vector1::new(reading))?;
    }
    let estimate = filter.estimate()?;
    // --8<-- [end:particle]
    Ok(estimate.x)
}

#[test]
fn particle() {
    assert!((particle_page().unwrap() - 1.0).abs() < 0.3);
}

fn histogram_page() -> Result<usize, FilterError> {
    // --8<-- [start:histogram]
    use estimate::discrete::{HistogramFilter, TransitionMatrix};
    use estimate::filter::{Estimate, Predict, Update};
    use estimate::model::{Likelihood, MeasurementModel};
    use nalgebra::Matrix3;

    /// A vibration alarm: p(alarm | healthy, worn, failed).
    struct Alarm;
    impl MeasurementModel<usize> for Alarm {
        type Z = bool;
    }
    impl Likelihood<usize> for Alarm {
        type Scalar = f64;
        fn log_likelihood(&self, mode: &usize, alarm: &bool) -> Result<f64, FilterError> {
            let probability: f64 = [0.05, 0.6, 0.95].get(*mode).copied().ok_or(FilterError::Degenerate)?;
            Ok(if *alarm { probability } else { 1.0 - probability }.ln())
        }
    }

    // healthy -> worn -> failed; column i holds p(next | i).
    let wear = TransitionMatrix::new(Matrix3::new(0.95, 0.0, 0.0, 0.05, 0.9, 0.0, 0.0, 0.1, 1.0))?;

    // Certainly healthy at the start.
    let mut filter = HistogramFilter::new([0.0, f64::NEG_INFINITY, f64::NEG_INFINITY])?;
    for alarm in [false, true, true, true] {
        filter.predict(&wear, &())?;
        filter.update(&Alarm, &alarm)?;
    }
    let most_likely_mode = filter.estimate()?; // 1: worn
    // --8<-- [end:histogram]
    Ok(most_likely_mode)
}

#[test]
fn histogram() {
    assert_eq!(histogram_page().unwrap(), 1);
}

fn ensemble_page() -> Result<f64, FilterError> {
    // --8<-- [start:ensemble]
    use estimate::ensemble::{Analysis, EnsembleArray, EnsembleKalmanFilter};
    use estimate::filter::{Estimate, Predict, Update};
    use estimate::model::{LinearMeasurement, LinearProcess};
    use nalgebra::{Matrix1, Vector1};
    use rand_pcg::Pcg64Mcg;

    // A random walk, measured directly.
    let motion = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.1))?;
    let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?;

    // 100 members spread evenly from -2 to 2.
    let mut start = -2.0;
    let members: EnsembleArray<Vector1<f64>, 100> = core::array::from_fn(|_| {
        start += 0.04;
        Vector1::new(start)
    });
    let mut filter = EnsembleKalmanFilter::new(members, Pcg64Mcg::new(7))?
        .with_analysis(Analysis::Adjustment)
        .with_inflation(1.02)?;
    for reading in [0.9, 1.1, 1.0, 0.95] {
        filter.predict(&motion, &Vector1::zeros())?;
        filter.update(&sensor, &Vector1::new(reading))?;
    }
    let estimate = filter.estimate()?;
    // --8<-- [end:ensemble]
    Ok(estimate.x)
}

#[test]
fn ensemble() {
    assert!((ensemble_page().unwrap() - 1.0).abs() < 0.3);
}

fn rao_blackwellized_page() -> Result<f64, FilterError> {
    // --8<-- [start:rao_blackwellized]
    use estimate::covariance::Dense;
    use estimate::filter::{Predict, Update};
    use estimate::gaussian::Kf;
    use estimate::model::{MeasurementModel, ProcessModel};
    use estimate::particle::Particle;
    use estimate::rand_core::Rng;
    use estimate::rao_blackwell::{
        Conditional, ConditionallyLinearMeasurement, ConditionallyLinearProcess, LinearObservation, LinearStep,
        NonlinearStep, RaoBlackwellizedParticleFilter,
    };
    use nalgebra::{Matrix1, OVector, U0, U1, Vector1};
    use rand_pcg::Pcg64Mcg;

    /// Mode 0 drifts by -1 a step and mode 1 by +1. The mode switches with probability 0.1.
    struct Drift;
    impl ProcessModel<(usize, Vector1<f64>)> for Drift {
        type Input = ();
    }
    impl ConditionallyLinearProcess<usize, f64, U1> for Drift {
        type Coupling = U0;
        fn nonlinear_step<R: Rng + ?Sized>(
            &self,
            mode: &usize,
            _input: &(),
            rng: &mut R,
        ) -> Result<NonlinearStep<usize, f64, U0, U1>, FilterError> {
            let switch = rng.next_u32() < u32::MAX / 10;
            let other = usize::from(*mode == 0);
            Ok(NonlinearStep::uncoupled(if switch { other } else { *mode }))
        }
        fn couple(&self, mode: &usize, _increment: &OVector<f64, U0>) -> usize {
            *mode
        }
        fn linear_step(
            &self,
            _previous: &usize,
            mode: &usize,
            _input: &(),
        ) -> Result<LinearStep<f64, U1>, FilterError> {
            Ok(LinearStep {
                transition: Matrix1::new(1.0),
                offset: Vector1::new(if *mode == 0 { -1.0 } else { 1.0 }),
                noise: Matrix1::new(0.01),
            })
        }
    }

    /// The position, measured directly.
    struct Position;
    impl MeasurementModel<(usize, Vector1<f64>)> for Position {
        type Z = Vector1<f64>;
    }
    impl ConditionallyLinearMeasurement<usize, f64, U1> for Position {
        fn linear_observation(&self, _mode: &usize) -> Result<LinearObservation<Vector1<f64>, f64, U1>, FilterError> {
            Ok(LinearObservation {
                offset: Vector1::zeros(),
                matrix: Matrix1::new(1.0),
                noise: Matrix1::new(0.25),
            })
        }
    }

    // 100 particles, half in each mode, each with its own Kalman filter over the position.
    let start = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    let particles: [_; 100] = core::array::from_fn(|index| Particle {
        state: Conditional {
            nonlinear: index % 2,
            linear: start.clone(),
        },
        log_weight: 0.0_f64,
    });
    let mut filter = RaoBlackwellizedParticleFilter::new(particles, Pcg64Mcg::new(3))?;
    for position in [1.0, 2.1, 2.9, 4.1, 5.0] {
        filter.predict(&Drift, &())?;
        filter.update(&Position, &Vector1::new(position))?;
    }
    let climbing = filter.probability(|mode| *mode == 1); // nearly 1
    // --8<-- [end:rao_blackwellized]
    Ok(climbing)
}

#[test]
fn rao_blackwellized() {
    assert!(rao_blackwellized_page().unwrap() > 0.9);
}

/// The mean at the end of the run, the average NIS and how many fixes it is over.
fn rollback_page() -> Result<(f64, Option<f64>, u32), FilterError> {
    // --8<-- [start:rollback]
    use estimate::consistency::RunningMean;
    use estimate::covariance::Dense;
    use estimate::filter::{Filter, Predict, Update};
    use estimate::fusion::{Models, Rollback};
    use estimate::gaussian::{GaussianReport, Kf};
    use estimate::model::{LinearMeasurement, LinearProcess};
    use nalgebra::{Matrix1, U1, Vector1};

    /// How to replay: which model each stored input and measurement goes to.
    struct Walk {
        motion: LinearProcess<f64, U1, U1>,
        sensor: LinearMeasurement<f64, U1, U1>,
    }
    impl Models<Kf<Vector1<f64>>> for Walk {
        type Input = ();
        type Measurement = f64;
        type Report = GaussianReport<f64, U1>;
        fn predict(&self, filter: &mut Kf<Vector1<f64>>, _input: &()) -> Result<(), FilterError> {
            filter.predict(&self.motion, &Vector1::zeros())
        }
        fn update(&self, filter: &mut Kf<Vector1<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
            filter.update(&self.sensor, &Vector1::new(*position))
        }
    }

    let models = Walk {
        motion: LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), Matrix1::new(0.1))?,
        sensor: LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?,
    };
    let filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;

    // Up to 8 stored steps, with integer ticks for time, starting at 0.
    let mut estimator = Rollback::<_, _, u32, 8>::new(filter, models, 0);
    estimator.predict((), 1)?;
    estimator.predict((), 2)?;
    estimator.predict((), 3)?;
    estimator.update(1.1, 1)?; // stamped t = 1, arrives at t = 3: same belief as on time
    let mean = estimator.belief().mean().x;
    // --8<-- [end:rollback]

    // --8<-- [start:rollback_reports]
    // Average the NIS over the run, with each fix counted once and at its final value.
    let mut average = RunningMean::new();
    let mut count = |report: GaussianReport<f64, U1>, _time| {
        let _ = average.update(report.nis()); // refuses only a value that is not finite
    };
    for (time, stamp, late_fix) in [(4, 2, 1.0), (5, 3, 0.7), (6, 4, 1.3), (7, 5, 1.2), (8, 6, 0.8)] {
        // Reports the fixes that no older one can change any more: here, the first ones.
        estimator.predict_with((), time, &mut count)?;
        estimator.update_with(late_fix, stamp, &mut count)?; // two steps late
    }
    estimator.flush(&mut count); // the run is over: the rest
    // --8<-- [end:rollback_reports]
    Ok((mean, average.mean(), average.count()))
}

#[test]
fn rollback() {
    let (mean, nis, count) = rollback_page().unwrap();
    // K = 1.1 / (1.1 + 0.5), and the walk then predicts no change.
    assert!((mean - 1.1 * 1.1 / 1.6).abs() < 1e-12);

    // The scalar filter by hand, with every fix on time, which the reports must match.
    let (mut mean, mut variance, mut sum) = (0.0_f64, 1.0_f64, 0.0_f64);
    let fixes = [1.1, 1.0, 0.7, 1.3, 1.2, 0.8];
    for fix in fixes {
        variance += 0.1;
        let innovation_variance = variance + 0.5;
        sum += (fix - mean).powi(2) / innovation_variance;
        mean += variance / innovation_variance * (fix - mean);
        variance *= 0.5 / innovation_variance;
    }
    assert_eq!(count, 6);
    assert!((nis.unwrap() - sum / 6.0).abs() < 1e-12);
}

/// The belief's mean and variance at the end.
fn split_steps_page() -> Result<(f64, f64), FilterError> {
    // --8<-- [start:split_steps]
    use estimate::covariance::{Covariance, Dense};
    use estimate::filter::{Filter, Predict, Update};
    use estimate::fusion::{Models, Rollback, SplitInput};
    use estimate::gaussian::{GaussianReport, Kf};
    use estimate::model::{LinearMeasurement, LinearProcess};
    use nalgebra::{Matrix1, U1, Vector1};

    /// A random walk whose variance grows by 2 per second. The input is a step's duration in ms.
    struct Walk;
    impl Models<Kf<Vector1<f64>>> for Walk {
        type Input = u32;
        type Measurement = f64;
        type Report = GaussianReport<f64, U1>;
        fn predict(&self, filter: &mut Kf<Vector1<f64>>, duration: &u32) -> Result<(), FilterError> {
            let noise = Matrix1::new(2.0 * f64::from(*duration) / 1000.0);
            let motion = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(0.0), noise)?;
            filter.predict(&motion, &Vector1::zeros())
        }
        fn update(&self, filter: &mut Kf<Vector1<f64>>, position: &f64) -> Result<Self::Report, FilterError> {
            let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?;
            filter.update(&sensor, &Vector1::new(*position))
        }
    }
    impl SplitInput<Kf<Vector1<f64>>, u32> for Walk {
        fn split(&self, _duration: &u32, from: u32, at: u32, to: u32) -> Option<(u32, u32)> {
            Some((at.checked_sub(from)?, to.checked_sub(at)?))
        }
    }

    let filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    let mut estimator = Rollback::<_, _, u32, 8>::new(filter, Walk, 0).with_split_steps();
    estimator.predict(100, 100)?;
    estimator.predict(100, 200)?;
    estimator.update(1.1, 130)?; // inside the second step, which becomes one of 30 ms and one of 70 ms
    // --8<-- [end:split_steps]
    let belief = estimator.belief();
    Ok((belief.mean().x, belief.covariance().dense().x))
}

#[test]
fn split_steps() {
    let (mean, variance) = split_steps_page().unwrap();
    // 1.26 is the variance after 130 ms, and the last 70 ms add 0.14.
    assert!((mean - 1.1 * 1.26 / 1.76).abs() < 1e-12);
    assert!((variance - (1.26 * 0.5 / 1.76 + 0.14)).abs() < 1e-12);
}

fn consistency_section() -> Result<bool, FilterError> {
    // --8<-- [start:consistency]
    use estimate::consistency::{RunningMean, chi_squared_bounds};
    use estimate::covariance::Dense;
    use estimate::filter::Update;
    use estimate::gaussian::Kf;
    use estimate::model::LinearMeasurement;
    use nalgebra::{Matrix1, Vector1};

    // The model claims a noise variance of 0.01, but the readings scatter by about 0.5.
    let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.01))?;
    let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;
    let mut average = RunningMean::new();
    for reading in [0.6, -0.4, 0.5, -0.7, 0.3, 0.1, -0.5, 0.4] {
        average.update(filter.update(&sensor, &Vector1::new(reading))?.nis())?;
    }

    // Where the average of this many one-dimensional samples lies 95% of the time.
    let (_, upper) = chi_squared_bounds(average.count(), 1, 0.95)?;
    let overconfident = average.mean().is_some_and(|nis| nis > upper);
    // --8<-- [end:consistency]
    Ok(overconfident)
}

#[test]
fn consistency() {
    assert!(consistency_section().unwrap());
}

fn health_section() -> Result<(Option<u32>, bool), FilterError> {
    // --8<-- [start:health]
    use estimate::covariance::{Covariance, Dense};
    use estimate::filter::{Filter, Predict, Update};
    use estimate::gaussian::Kf;
    use estimate::health::{Consistency, NisMonitor, UncertaintyLimits};
    use estimate::model::{LinearMeasurement, LinearProcess};
    use nalgebra::{Matrix1, U1, Vector1};

    // The level in metres. The input is the metered net inflow, in metres per step.
    let tank = LinearProcess::new(Matrix1::new(1.0), Matrix1::new(1.0), Matrix1::new(1e-6))?;
    let gauge = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(4e-4))?; // (2 cm)²
    let mut filter = Kf::new(Vector1::new(2.0), Dense::new(Matrix1::new(1e-4))?)?;

    // The last 20 readings, with one false alarm in a thousand windows; and usable to 10 cm.
    let mut monitor = NisMonitor::<f64, U1, 20>::new(0.999)?;
    let limits = UncertaintyLimits::<Vector1<f64>>::new(Vector1::new(0.1))?;

    let mut leak_noticed = None;
    let mut too_uncertain = false;
    for step in 0..100_u32 {
        // The leak starts at step 40 and takes 1 cm per step, which the meter does not see.
        let level = 2.0 - 0.01 * f64::from(step.saturating_sub(40));
        let noise = if step.is_multiple_of(2) { 0.02 } else { -0.02 };
        filter.predict(&tank, &Vector1::new(0.0))?;
        let report = filter.update(&gauge, &Vector1::new(level + noise))?;

        let overconfident = monitor.update(&report) == Consistency::Overconfident;
        if overconfident && leak_noticed.is_none() {
            leak_noticed = Some(step);
        }
        // The filter never becomes unsure of the level, so this check alone would miss the leak.
        too_uncertain |= limits.exceeded(&filter.belief().covariance().dense()).is_some();
    }
    // --8<-- [end:health]
    Ok((leak_noticed, too_uncertain))
}

#[test]
fn health() {
    let (noticed, too_uncertain) = health_section().unwrap();
    assert!(!too_uncertain);
    assert!(noticed.is_some_and(|step| (45..70).contains(&step)), "{noticed:?}");
}

fn outliers_section() -> Result<(f64, Vec<(f64, f64)>), FilterError> {
    // --8<-- [start:gate]
    use estimate::covariance::Dense;
    use estimate::filter::Filter;
    use estimate::gate::{Gate, GateOutcome, GateRecovery};
    use estimate::gaussian::Kf;
    use estimate::model::LinearMeasurement;
    use nalgebra::{Matrix1, U1, Vector1};

    let sensor = LinearMeasurement::new(Matrix1::new(1.0), Matrix1::new(0.5))?;
    let mut filter = Kf::new(Vector1::new(0.0), Dense::new(Matrix1::new(1.0))?)?;

    // Once, at setup, for this sensor: accept 99% of good readings, and on each rejection grow the
    // uncertainty in what the sensor observes by half.
    let recovery = GateRecovery::none().with_inflation(1.5)?;
    let mut gate = Gate::<f64, U1>::new(0.99, recovery)?; // U1: a one-dimensional measurement

    // Then for each reading:
    let mut rejected = Vec::new();
    for reading in [0.4, 50.0, 0.2] {
        match gate.update(&mut filter, &sensor, &Vector1::new(reading))? {
            GateOutcome::Accepted(_) | GateOutcome::Forced(_) => {} // the filter took it
            GateOutcome::Rejected(report) => rejected.push((reading, report.nis())),
        }
    }
    // --8<-- [end:gate]
    Ok((filter.belief().mean().x, rejected))
}

#[test]
fn gate() {
    let (mean, rejected) = outliers_section().unwrap();
    let [(reading, nis)] = rejected[..] else {
        panic!("{rejected:?}");
    };
    assert_eq!((reading, nis > 1000.0), (50.0, true));
    assert!(mean.abs() < 0.5);
}
