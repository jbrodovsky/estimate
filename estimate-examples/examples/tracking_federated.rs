//! A federated filter with three sensors, one of which drifts for a minute.
//!
//! Three sensors read the position of one target. From 40 s on, the third drifts away at 2 m/s. At 60 s somebody
//! notices and stops using it, and at 100 s it is repaired and used again. Four trackers get the same readings:
//!
//! - **one filter**: a Kalman filter with all three sensors
//! - **federated, sharing always**: a local filter per sensor, and the master's estimate given back to them after
//!   every round
//! - **federated, no sharing, told**: the same local filters, which never hear of each other
//! - **federated, no sharing, watching**: the same, and nobody tells it at 60 s: a `FaultDetector` compares the local
//!   filters after every round, and it takes out the one that the detector names
//!
//! The first two are the same filter until the drift begins, and both keep twenty seconds of drift in their
//! estimate when the sensor is taken out. Without sharing, the drift was only ever in the third local filter, and is
//! gone with it. See `docs/filters/federated.md`.
//!
//! # The models
//!
//! | Model | What it is | Traits it implements | Where |
//! |---|---|---|---|
//! | `constant_velocity` | the target, $f(x) = F x$ and $Q$ | none by hand: the library's `LinearProcess` | `estimate_examples::tracking` |
//! | `position_sensor` | $z = p + v$ | none by hand: the library's `LinearMeasurement` | `estimate_examples::tracking` |
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Models` | the target and the three sensors |
//! | `Tracker` | one of the four ways, with `round` for all of them |
//! | `federated_round`, `watched_round` | a round of the federated filter, told and watching |
//! | `protection` | how large a fault the detector finds |
//! | `track` | one Monte Carlo run |
//! | `main` | runs all, prints the table, draws the figure and checks the result |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example tracking_federated`. Add `--figure` to
//! redraw `docs/examples/figures/tracking_federated.svg`. It exits with an error if full sharing isn't the one
//! filter, if the federated filter without sharing doesn't get rid of the drift, or if the watching one doesn't find
//! it or takes a sound sensor out.

use std::error::Error;

use estimate::FilterError;
use estimate::covariance::Dense;
use estimate::exclusion::{FaultDetector, Verdict};
use estimate::federated::Federated;
use estimate::filter::{Filter, Predict, Update};
use estimate::gaussian::Kf;
use estimate::model::{LinearMeasurement, LinearProcess};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::tracking::{constant_velocity, position_sensor};
use estimate_examples::{Csv, Options, Simulator};
use nalgebra::{Matrix4, SVector, U0, U2, U4, Vector2, Vector4};

/// Seconds between readings.
const TIME_STEP: f64 = 1.0;
/// The target's acceleration noise density $\tilde q$, in m²/s³.
const ACCELERATION_DENSITY: f64 = 0.05;
/// The noise of each sensor, in metres.
const DEVIATIONS: [f64; 3] = [8.0, 12.0, 5.0];
/// Which sensor drifts.
const FAULTY: usize = 2;
/// How fast it drifts along $x$, in m/s.
const DRIFT_RATE: f64 = 2.0;
/// The rounds in which the drift begins, the sensor is taken out, and it is repaired and put back.
const FAULT: [u32; 3] = [40, 60, 100];
/// Prior standard deviations of position (m) and velocity (m/s).
const PRIOR_DEVIATION: (f64, f64) = (50.0, 5.0);

/// The models of the scenario.
struct Models {
    /// How the target moves.
    motion: LinearProcess<f64, U4, U0>,
    /// The three sensors.
    sensors: [LinearMeasurement<f64, U2, U4>; 3],
}

/// Builds the models from the scenario's constants.
fn models() -> Result<Models, FilterError> {
    let [first, second, third] = DEVIATIONS;
    Ok(Models {
        motion: constant_velocity(TIME_STEP, ACCELERATION_DENSITY)?,
        sensors: [
            position_sensor(first)?,
            position_sensor(second)?,
            position_sensor(third)?,
        ],
    })
}

/// What happens to the faulty sensor in a round.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Event {
    /// Nothing.
    None,
    /// It is taken out before the round.
    TakeOut,
    /// It is put back before the round.
    PutBack,
}

/// One of the four ways to track.
enum Tracker {
    /// One filter with all sensors, and whether it uses the faulty one.
    Central(Kf<Vector4<f64>>, bool),
    /// A local filter per sensor, and what is done with them after every round.
    Federated(Box<Federated<Vector4<f64>, Dense<f64, U4>, 3>>, Mode),
}

/// What a federated tracker does after the updates of a round.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// It gives the master's estimate back to the local filters. It is told when to take the sensor out.
    Sharing,
    /// Nothing. It is told when to take the sensor out.
    Told,
    /// It compares the local filters, and takes out the one that the detector names. Nobody tells it.
    Watching,
}

impl Tracker {
    /// One round with a reading of every sensor. Returns the estimate.
    fn round(
        &mut self,
        models: &Models,
        detector: &FaultDetector<Vector4<f64>, 3>,
        readings: &[Vector2<f64>; 3],
        event: Event,
    ) -> Result<Vector4<f64>, FilterError> {
        match self {
            Self::Central(filter, uses_faulty) => {
                *uses_faulty = match event {
                    Event::None => *uses_faulty,
                    Event::TakeOut => false,
                    Event::PutBack => true,
                };
                filter.predict(&models.motion, &SVector::zeros())?;
                for (index, (sensor, reading)) in models.sensors.iter().zip(readings).enumerate() {
                    if index != FAULTY || *uses_faulty {
                        filter.update(sensor, reading)?;
                    }
                }
                Ok(*filter.belief().mean())
            }
            Self::Federated(federated, Mode::Watching) => watched_round(federated, detector, models, readings, event),
            Self::Federated(federated, mode) => {
                federated_round(federated, *mode == Mode::Sharing, models, readings, event)
            }
        }
    }
}

// --8<-- [start:round]
/// One round of the federated filter. Returns the master's estimate.
fn federated_round(
    federated: &mut Federated<Vector4<f64>, Dense<f64, U4>, 3>,
    sharing: bool,
    models: &Models,
    readings: &[Vector2<f64>; 3],
    event: Event,
) -> Result<Vector4<f64>, FilterError> {
    match event {
        Event::None => {}
        Event::TakeOut => federated.take_out(FAULTY)?,
        Event::PutBack => {
            federated.put_back(FAULTY)?;
        }
    }
    federated.predict(&models.motion, &SVector::zeros())?;
    for (index, (sensor, reading)) in models.sensors.iter().zip(readings).enumerate() {
        if federated.takes_part(index) {
            federated.update(index, sensor, reading)?;
        }
    }
    let master = if sharing { federated.share()? } else { federated.fuse()? };
    Ok(*master.mean())
}
// --8<-- [end:round]

// --8<-- [start:watched]
/// One round of a federated filter that finds the faulty sensor by itself. Returns the master's estimate.
fn watched_round(
    federated: &mut Federated<Vector4<f64>, Dense<f64, U4>, 3>,
    detector: &FaultDetector<Vector4<f64>, 3>,
    models: &Models,
    readings: &[Vector2<f64>; 3],
    event: Event,
) -> Result<Vector4<f64>, FilterError> {
    // Somebody has to say that the sensor is repaired. Nobody says that it is broken.
    if event == Event::PutBack {
        federated.put_back(FAULTY)?;
    }
    federated.predict(&models.motion, &SVector::zeros())?;
    for (index, (sensor, reading)) in models.sensors.iter().zip(readings).enumerate() {
        if federated.takes_part(index) {
            federated.update(index, sensor, reading)?;
        }
    }
    if let Verdict::Excluded(index) = detector.check(&federated.sources())?.verdict() {
        federated.take_out(index)?;
    }
    Ok(*federated.fuse()?.mean())
}
// --8<-- [end:watched]

/// The squared position errors of the four trackers, summed over the runs, for every step.
type Errors = Vec<Vector4<f64>>;

/// What the watching tracker left out in a run.
#[derive(Default)]
struct Found {
    /// The round in which it took the drifting sensor out.
    round: Option<u32>,
    /// Whether it took a sound one out.
    wrong: bool,
}

/// One Monte Carlo run of all four, on the same truth and readings. Adds to the errors, and writes the run's
/// CSV. Returns what the watching tracker left out.
fn track(
    run: u32,
    models: &Models,
    detector: &FaultDetector<Vector4<f64>, 3>,
    simulator: &mut Simulator,
    errors: &mut Errors,
) -> Result<Found, Box<dyn Error>> {
    let mut found = Found::default();
    let (position, velocity) = PRIOR_DEVIATION;
    let prior = Matrix4::from_diagonal(&Vector4::new(position, position, velocity, velocity).map(|d| d.powi(2)));
    let start = Vector4::new(0.0, 0.0, 10.0, 0.0);
    let mut truth = start + simulator.tangent_noise(&start, &prior)?;
    let prior = Dense::new(prior)?;
    let mut trackers = [
        Tracker::Central(Kf::new(start, prior.clone())?, true),
        Tracker::Federated(Box::new(Federated::new(start, &prior)?), Mode::Sharing),
        Tracker::Federated(Box::new(Federated::new(start, &prior)?), Mode::Told),
        Tracker::Federated(Box::new(Federated::new(start, &prior)?), Mode::Watching),
    ];
    let columns = [
        "time",
        "one_filter_error",
        "sharing_error",
        "no_sharing_error",
        "watching_error",
    ];
    let mut csv = Csv::create("tracking_federated", &format!("run-{run}.csv"), &columns)?;
    let [begins, taken_out, put_back] = FAULT;
    for (round, sums) in (1_u32..).zip(errors.iter_mut()) {
        let time = f64::from(round) * TIME_STEP;
        truth = simulator.advance(&models.motion, &truth, &SVector::zeros())?;
        let [first, second, third] = &models.sensors;
        let drift = if (begins..put_back).contains(&round) {
            DRIFT_RATE * (time - f64::from(begins) * TIME_STEP)
        } else {
            0.0
        };
        let readings = [
            simulator.measure(first, &truth)?,
            simulator.measure(second, &truth)?,
            simulator.measure(third, &truth)? + Vector2::new(drift, 0.0),
        ];
        let event = if round == taken_out {
            Event::TakeOut
        } else if round == put_back {
            Event::PutBack
        } else {
            Event::None
        };
        let mut row = [time, 0.0, 0.0, 0.0, 0.0];
        for ((tracker, sum), cell) in trackers.iter_mut().zip(sums.iter_mut()).zip(row.iter_mut().skip(1)) {
            let estimate = tracker.round(models, detector, &readings, event)?;
            let error = (estimate - truth).xy().norm();
            *sum += error.powi(2);
            *cell = error;
        }
        csv.row(&row)?;
        if let [.., Tracker::Federated(watching, _)] = &trackers {
            found.wrong |= (0..3).any(|index| index != FAULTY && !watching.takes_part(index));
            if !watching.takes_part(FAULTY) && round < put_back {
                found.round.get_or_insert(round);
            }
        }
    }
    csv.finish()?;
    Ok(found)
}

/// What the detector protects against once the local filters have settled: the smallest drift of the third
/// sensor's local filter along $x$ that it finds, and how far a smaller one can move the master. In metres.
fn protection(models: &Models, detector: &FaultDetector<Vector4<f64>, 3>) -> Result<(f64, f64), FilterError> {
    let (position, velocity) = PRIOR_DEVIATION;
    let prior = Matrix4::from_diagonal(&Vector4::new(position, position, velocity, velocity).map(|d| d.powi(2)));
    let mut federated = Federated::<_, _, 3>::new(Vector4::zeros(), &Dense::new(prior)?)?;
    // The covariances don't depend on the readings.
    for _ in 0..FAULT[0] {
        federated.predict(&models.motion, &SVector::zeros())?;
        for (index, sensor) in models.sensors.iter().enumerate() {
            federated.update(index, sensor, &Vector2::zeros())?;
        }
    }
    let protection = detector.protection(&federated.sources())?;
    let detectable = protection.detectable(FAULTY).map_or(f64::NAN, |offset| offset.x);
    Ok((detectable, protection.undetected_error().x))
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 168,
        runs: 500,
        steps: 140,
        figure: false,
    })?;
    let models = models()?;
    let mut simulator = Simulator::new(options.seed);
    // --8<-- [start:detector]
    // One false alarm in 10 000 comparisons, and a fault of the protected size missed once in 100.
    let detector = FaultDetector::new(1e-4, 1e-2)?;
    // --8<-- [end:detector]
    let mut errors: Errors = vec![Vector4::zeros(); usize::try_from(options.steps)?];
    let mut found = Vec::new();
    for run in 0..options.runs {
        found.push(track(run, &models, &detector, &mut simulator, &mut errors)?);
    }
    let rmse: Vec<(f64, Vector4<f64>)> = errors
        .iter()
        .zip(std::iter::successors(Some(TIME_STEP), |time| Some(time + TIME_STEP)))
        .map(|(sums, time)| (time, sums.map(|sum: f64| (sum / f64::from(options.runs)).sqrt())))
        .collect();
    let [begins, taken_out, put_back] = FAULT.map(|round| f64::from(round) * TIME_STEP);
    println!("position RMSE (m)                 one filter   sharing always   no sharing     watching");
    let spans = [
        ("before the drift", 10.0, begins),
        ("just after taking it out", taken_out, taken_out + TIME_STEP),
        ("ten seconds later", taken_out + 10.0, taken_out + 10.0 + TIME_STEP),
        ("after it is put back", put_back + 10.0, f64::INFINITY),
    ];
    for (name, from, until) in spans {
        if let Some(mean) = mean_over(&rmse, from, until) {
            println!(
                "{name:<32} {:>11.2} {:>16.2} {:>12.2} {:>12.2}",
                mean.x, mean.y, mean.z, mean.w
            );
        }
    }
    if options.figure {
        let path = figure(&rmse).save("tracking_federated")?;
        println!("figure: {}", path.display());
    }
    let rounds: Vec<f64> = found.iter().filter_map(|found| found.round).map(f64::from).collect();
    let wrong = found.iter().filter(|found| found.wrong).count();
    let count = f64::from(u32::try_from(rounds.len())?);
    println!(
        "watching: took the drifting sensor out in {} of {} runs, after {:.1} s of drift on average (latest {:.0} s), and a sound one in {wrong}",
        rounds.len(),
        options.runs,
        (rounds.iter().sum::<f64>() / count - f64::from(FAULT[0])) * TIME_STEP,
        (rounds.iter().copied().fold(0.0, f64::max) - f64::from(FAULT[0])) * TIME_STEP,
    );
    let (detectable, undetected) = protection(&models, &detector)?;
    println!(
        "protection: finds an offset of {detectable:.1} m in the third local filter; a smaller one moves the master by up to {undetected:.1} m"
    );
    check(&rmse)?;
    if usize::try_from(options.steps)? >= usize::try_from(FAULT[1])?
        && (wrong > 0 || count < 0.95 * f64::from(options.runs))
    {
        return Err(format!(
            "watching found the drift in {} runs only, and left out a sound sensor in {wrong}",
            rounds.len()
        )
        .into());
    }
    Ok(())
}

/// The mean of each tracker's RMSE over the steps from `from` to before `until`, or `None` if there are none.
fn mean_over(rmse: &[(f64, Vector4<f64>)], from: f64, until: f64) -> Option<Vector4<f64>> {
    let span: Vec<Vector4<f64>> = rmse
        .iter()
        .filter(|(time, _)| *time >= from && *time < until)
        .map(|(_, errors)| *errors)
        .collect();
    let count = f64::from(u32::try_from(span.len()).ok()?);
    (count > 0.0).then(|| span.iter().sum::<Vector4<f64>>() / count)
}

/// The position RMSE over the runs of the three trackers, over time.
fn figure(rmse: &[(f64, Vector4<f64>)]) -> Figure {
    let series = |tracker: fn(&Vector4<f64>) -> f64| -> Vec<(f64, f64)> {
        rmse.iter().map(|(time, errors)| (*time, tracker(errors))).collect()
    };
    let highest = rmse.iter().map(|(_, errors)| errors.max()).fold(0.0, f64::max);
    // One line that goes up and down again at each of the three times.
    let marks = FAULT
        .map(|round| f64::from(round) * TIME_STEP)
        .into_iter()
        .flat_map(|time| [(time, 0.0), (time, highest), (time, 0.0)]);
    Figure::new("time (s)", "position RMSE over the runs (m)")
        .line("drift begins, taken out, put back", Color::Grey, marks)
        .line("one filter", Color::Orange, series(|errors| errors.x))
        .line("federated, sharing always", Color::Green, series(|errors| errors.y))
        .line("federated, no sharing, told", Color::Blue, series(|errors| errors.z))
        .line("federated, no sharing, watching", Color::Red, series(|errors| errors.w))
        .legend(Corner::UpperLeft)
}

/// Fails unless full sharing is the one filter while all sensors are sound, and no sharing is rid of the drift
/// as soon as the sensor is out, while the other two aren't.
fn check(rmse: &[(f64, Vector4<f64>)]) -> Result<(), Box<dyn Error>> {
    let [begins, taken_out, _] = FAULT.map(|round| f64::from(round) * TIME_STEP);
    let Some([one, sharing, alone]) = mean_over(rmse, 0.0, begins).map(|mean| [mean.x, mean.y, mean.z]) else {
        return Ok(());
    };
    if (one - sharing).abs() > 1e-9 * one {
        return Err(format!("sharing always isn't the one filter: {sharing} against {one}").into());
    }
    if alone > 1.5 * one {
        return Err(format!("no sharing costs too much before the drift: {alone:.2} against {one:.2} m").into());
    }
    let Some([one_after, sharing_after, alone_after]) =
        mean_over(rmse, taken_out, taken_out + TIME_STEP).map(|mean| [mean.x, mean.y, mean.z])
    else {
        return Ok(());
    };
    if alone_after > 1.5 * alone {
        return Err(format!("no sharing keeps the drift: {alone_after:.2} m after the sensor is out").into());
    }
    if one_after.min(sharing_after) < 2.0 * alone_after {
        return Err(format!("the drift did not reach the others: {one_after:.2} and {sharing_after:.2} m").into());
    }
    Ok(())
}
