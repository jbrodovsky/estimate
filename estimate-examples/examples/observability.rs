//! What a set of sensors can and can't say: yaw under gravity, and the heading of a vehicle with only GNSS.
//!
//! First, a body turns with a gyroscope and sees gravity, and then the magnetic field, too. The table names the directions of the
//! attitude that are not observed. Then a vehicle with odometry and GNSS stands still or drives. The figure shows how well a drive
//! of a given length says where it is heading. See `docs/concepts/models.md`.
//!
//! # The models
//!
//! `estimate_examples::attitude` has the `Gyroscope` and the `VectorSensor`, which is an accelerometer or a magnetometer, and
//! `estimate_examples::navigation` the `Unicycle` and its `Gnss`. They are those of the filters in the other examples.
//!
//! # How this file is laid out
//!
//! | Item | Role |
//! |---|---|
//! | `Attitude` | names the components of a rotation |
//! | `attitude_report` | what a tumbling body observes |
//! | `describe` | the unobserved directions in words |
//! | `heading_deviations` | what GNSS says about the heading, second by second |
//! | `main` | runs both, draws the figure and checks the results |
//!
//! # Running it
//!
//! Run it with `cargo run --release -p estimate-examples --example observability`. Add `--figure` to redraw
//! `docs/examples/figures/observability.svg`. It exits with an error if the yaw is observed under gravity alone, or not observed
//! with both sensors.

use std::error::Error;

use estimate::FilterError;
use estimate::blocks::{Block, Component, Label};
use estimate::manifold::so2::So2;
use estimate::manifold::so3::{Left, So3};
use estimate::model::GaussianProcess;
use estimate::observability::{Observability, ObservabilityReport};
use estimate_examples::attitude::{Gyroscope, VectorSensor};
use estimate_examples::figure::{Color, Corner, Figure};
use estimate_examples::navigation::{Gnss, Odometry, Pose, Unicycle};
use estimate_examples::{Csv, Options};
use nalgebra::{Matrix3, U3, UnitQuaternion, Vector2, Vector3};

/// How well the attitude is known before: 30° about each axis.
const ATTITUDE_SCALE_DEGREES: f64 = 30.0;

// --8<-- [start:attitude]
/// A rotation, whose errors are turns about the axes of the world.
struct Attitude;
impl Label for Attitude {
    const NAME: &'static str = "attitude";
    const COMPONENTS: &'static [Component] = &[
        Component::new("rotation about east", "rad"),
        Component::new("rotation about north", "rad"),
        Component::new("rotation about the vertical", "rad"),
    ];
}

/// What a body that turns for a few seconds observes about its attitude at the start.
fn attitude_report(sensors: &[VectorSensor], seconds: u32) -> Result<ObservabilityReport<f64, U3>, FilterError> {
    let gyroscope = Gyroscope {
        time_step: 0.1,
        noise_density: 0.005,
    };
    let tilt = Vector3::new(0.4, -0.2, 0.7);
    let mut attitude: So3<f64, Left> = So3::from_unit_quaternion(UnitQuaternion::from_scaled_axis(tilt));
    let mut span = Observability::new();
    for step in 0..seconds.saturating_mul(10) {
        let phase = 0.1 * f64::from(step);
        let rate = Vector3::new(phase.cos(), phase.sin(), 0.5);
        span.predict(&attitude, &gyroscope, &rate)?;
        attitude = gyroscope.transition(&attitude, &rate);
        for sensor in sensors {
            span.update(&attitude, sensor)?;
        }
    }
    span.report(&Vector3::repeat(ATTITUDE_SCALE_DEGREES.to_radians()))
}

/// The unobserved directions in words, with the share of each component that has a part.
fn describe(report: &ObservabilityReport<f64, U3>) -> Vec<String> {
    report
        .directions()
        .filter(|direction| !direction.is_observed())
        .map(|direction| {
            let parts: Vec<String> = direction
                .components::<Block<Attitude, So3<f64, Left>>>()
                .filter(|(_, _, share)| *share > 0.01)
                .map(|(block, component, share)| format!("{}, {} ({:.0}%)", block.name, component.name, 100.0 * share))
                .collect();
            parts.join(" + ")
        })
        .collect()
}
// --8<-- [end:attitude]

/// How well the heading at the start is known after each second, in degrees, if it was unknown to 1 rad before.
///
/// A GNSS fix of 1 m comes once a second, and the position was known to 10 m.
fn heading_deviations(speed: f64, seconds: u32) -> Result<Vec<f64>, FilterError> {
    let unicycle = Unicycle {
        time_step: 1.0,
        speed_deviation: 0.0,
        turn_rate_deviation: 0.0,
        slip: Matrix3::zeros(),
    };
    let gnss = Gnss { deviation: 1.0 };
    let odometry = Odometry { speed, turn_rate: 0.0 };
    let mut pose = Pose {
        position: Vector2::zeros(),
        heading: So2::from_degrees(30.0),
    };
    let mut span = Observability::new();
    span.update(&pose, &gnss)?;
    let mut deviations = Vec::new();
    for _ in 0..seconds {
        span.predict(&pose, &unicycle, &odometry)?;
        pose = unicycle.transition(&pose, &odometry);
        span.update(&pose, &gnss)?;
        let report = span.report(&Vector3::new(10.0, 10.0, 1.0))?;
        deviations.push(report.remaining_deviations().z.to_degrees());
    }
    Ok(deviations)
}

/// Fails unless exactly these many directions of the attitude are unobserved, and the first is the vertical.
fn check(report: &ObservabilityReport<f64, U3>, expected: &[&str]) -> Result<(), Box<dyn Error>> {
    let found = describe(report);
    if found == expected {
        Ok(())
    } else {
        Err(format!("unobserved are {found:?}, and should be {expected:?}").into())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::from_env(Options {
        seed: 167,
        runs: 1,
        steps: 30,
        figure: false,
    })?;
    let accelerometer = VectorSensor {
        reference: Vector3::new(0.0, 0.0, 9.81),
        deviation: 0.05,
    };
    let dip = 60.0_f64.to_radians();
    let magnetometer = VectorSensor {
        reference: Vector3::new(0.0, dip.cos(), -dip.sin()),
        deviation: 0.02,
    };
    let cases = [
        (
            "accelerometer",
            vec![accelerometer],
            vec!["attitude, rotation about the vertical (100%)"],
        ),
        ("both", vec![accelerometer, magnetometer], vec![]),
    ];
    for (name, sensors, expected) in cases {
        let report = attitude_report(&sensors, options.steps)?;
        let information: Vec<String> = report
            .directions()
            .map(|direction| format!("{:.3e}", direction.information()))
            .collect();
        println!("{name}: information {}", information.join(", "));
        let deviations = report.remaining_deviations().map(f64::to_degrees);
        println!(
            "  remaining deviation: east {:.3}°, north {:.3}°, vertical {:.3}°",
            deviations.x, deviations.y, deviations.z
        );
        println!("  unobserved: {:?}", describe(&report));
        check(&report, &expected)?;
    }
    vehicle(&options)
}

/// The heading of the vehicle at three speeds: the table and the figure.
fn vehicle(options: &Options) -> Result<(), Box<dyn Error>> {
    let mut figure = Figure::new("length of the span (s)", "deviation of the heading (°)").legend(Corner::LowerLeft);
    let mut csv = Csv::create("observability", "heading.csv", &["speed", "time", "deviation"])?;
    for (label, speed, color) in [
        ("standing", 0.0, Color::Orange),
        ("0.2 m/s", 0.2, Color::Green),
        ("1 m/s", 1.0, Color::Blue),
    ] {
        let deviations = heading_deviations(speed, options.steps)?;
        let points: Vec<(f64, f64)> = (1..).map(f64::from).zip(deviations).collect();
        for (time, deviation) in &points {
            csv.row(&[speed, *time, *deviation])?;
        }
        let (time, last) = points.last().ok_or("no steps")?;
        println!("{label}: the heading is known to {last:.1}° after {time} s");
        if speed == 0.0 && (last - 1.0_f64.to_degrees()).abs() > 1e-9 {
            return Err("GNSS alone can't see the heading of a vehicle that stands".into());
        }
        figure = figure.line(label, color, points);
    }
    csv.finish()?;
    if options.figure {
        println!("figure: {}", figure.save("observability")?.display());
    }
    Ok(())
}
