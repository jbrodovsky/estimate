//! SVG figures for the user guide, drawn in Rust with `plotters`.
//!
//! An example builds a [`Figure`] from one run's trajectory and saves it when run with
//! `--figure`. The SVG lands in `docs/examples/figures/<example>.svg`, where the example's page
//! embeds it. Output is deterministic: the same data gives the same bytes.
//!
//! # Examples
//!
//! ```no_run
//! use estimate_examples::figure::{Color, Figure};
//!
//! let path = Figure::new("step", "position")
//!     .dots("measurement", Color::Grey, [(0.0, 0.1), (1.0, 0.4)])
//!     .line("truth", Color::Black, [(0.0, 0.0), (1.0, 0.5)])
//!     .save("random_walk")?;
//! assert!(path.ends_with("random_walk.svg"));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use plotters::prelude::{
    ChartBuilder, Circle, IntoDrawingArea, LineSeries, PathElement, Polygon, RGBColor, Rectangle, SVGBackend,
    SeriesLabelPosition, WHITE,
};
use plotters::style::{Color as _, ShapeStyle};

/// Figure width in pixels.
const WIDTH: u32 = 800;
/// Figure height in pixels.
const HEIGHT: u32 = 350;
/// Fraction of the data range added above and below so lines don't touch the frame.
const VERTICAL_PADDING: f64 = 0.05;
/// Opacity of an uncertainty band.
const BAND_OPACITY: f64 = 0.2;

/// A color from the figure palette.
///
/// A small fixed set, so every example's figures read the same way: black for the truth, blue for
/// the estimate, grey for raw measurements.
///
/// # Examples
///
/// ```
/// use estimate_examples::figure::Color;
///
/// assert_ne!(Color::Blue, Color::Grey);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// The truth.
    Black,
    /// The estimate.
    Blue,
    /// Raw measurements.
    Grey,
    /// A second filter or estimate.
    Orange,
    /// A third filter or estimate.
    Green,
    /// Bounds and limits.
    Red,
}

/// Where a figure's legend goes: a corner of the plot area.
///
/// # Examples
///
/// ```
/// use estimate_examples::figure::Corner;
///
/// assert_eq!(Corner::default(), Corner::UpperLeft);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Corner {
    /// Top left, unless a figure asks for another.
    #[default]
    UpperLeft,
    /// Top right.
    UpperRight,
    /// Bottom left.
    LowerLeft,
    /// Bottom right.
    LowerRight,
}

impl Corner {
    /// The corner as `plotters` names it.
    const fn position(self) -> SeriesLabelPosition {
        match self {
            Self::UpperLeft => SeriesLabelPosition::UpperLeft,
            Self::UpperRight => SeriesLabelPosition::UpperRight,
            Self::LowerLeft => SeriesLabelPosition::LowerLeft,
            Self::LowerRight => SeriesLabelPosition::LowerRight,
        }
    }
}

impl Color {
    /// The color as RGB.
    const fn rgb(self) -> RGBColor {
        match self {
            Self::Black => RGBColor(0x20, 0x21, 0x24),
            Self::Blue => RGBColor(0x1a, 0x73, 0xe8),
            Self::Grey => RGBColor(0x9a, 0xa0, 0xa6),
            Self::Orange => RGBColor(0xe8, 0x71, 0x0a),
            Self::Green => RGBColor(0x18, 0x80, 0x38),
            Self::Red => RGBColor(0xd9, 0x30, 0x25),
        }
    }
}

/// One thing drawn on a figure.
#[derive(Clone, Debug)]
enum Series {
    /// A solid line through `(x, y)` points.
    Line {
        /// Legend text.
        label: String,
        /// Line color.
        color: Color,
        /// The points.
        points: Vec<(f64, f64)>,
    },
    /// Unconnected dots at `(x, y)` points.
    Dots {
        /// Legend text.
        label: String,
        /// Dot color.
        color: Color,
        /// The points.
        points: Vec<(f64, f64)>,
    },
    /// A shaded band between a lower and an upper curve.
    Band {
        /// Legend text.
        label: String,
        /// Fill color, drawn translucent.
        color: Color,
        /// `(x, lower, upper)` triples.
        bounds: Vec<(f64, f64, f64)>,
    },
}

/// A line chart for an example's page: lines, dots and shaded bands over a shared x axis.
///
/// Series are drawn in the order they are added, so add bands first and lines last.
///
/// # Examples
///
/// ```no_run
/// use estimate_examples::figure::{Color, Figure};
///
/// let time = [0.0, 1.0, 2.0];
/// let truth = [0.0, 0.4, 0.3];
/// let estimate = [0.0, 0.3, 0.35];
/// let deviation = [0.0, 0.2, 0.2];
/// let path = Figure::new("step", "position")
///     .band(
///         "estimate ± 2σ",
///         Color::Blue,
///         time.iter().zip(estimate.iter().zip(&deviation)).map(|(&step, (&mean, &spread))| {
///             (step, mean - 2.0 * spread, mean + 2.0 * spread)
///         }),
///     )
///     .line("truth", Color::Black, time.iter().copied().zip(truth))
///     .line("estimate", Color::Blue, time.iter().copied().zip(estimate))
///     .save("random_walk")?;
/// println!("wrote {}", path.display());
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Figure {
    /// The x axis label.
    x_label: String,
    /// The y axis label.
    y_label: String,
    /// What to draw, in drawing order.
    series: Vec<Series>,
    /// Where the legend goes.
    legend: Corner,
}

impl Figure {
    /// An empty figure with axis labels.
    ///
    /// # Arguments
    ///
    /// * `x_label` - The x axis label, such as `"time (s)"`.
    /// * `y_label` - The y axis label, such as `"position (m)"`.
    ///
    /// # Returns
    ///
    /// A figure with nothing on it yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::Figure;
    ///
    /// let figure = Figure::new("step", "position");
    /// # let _ = figure;
    /// ```
    pub fn new(x_label: &str, y_label: &str) -> Self {
        Self {
            x_label: x_label.to_owned(),
            y_label: y_label.to_owned(),
            series: Vec::new(),
            legend: Corner::UpperLeft,
        }
    }

    /// Moves the legend to another corner, out of the way of the data.
    ///
    /// # Arguments
    ///
    /// * `corner` - Where the legend goes; [`Corner::UpperLeft`] if this is never called.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::{Color, Corner, Figure};
    ///
    /// let figure = Figure::new("step", "position")
    ///     .line("truth", Color::Black, [(0.0, 0.0), (1.0, 0.5)])
    ///     .legend(Corner::LowerRight);
    /// assert!(format!("{figure:?}").contains("legend: LowerRight"));
    /// ```
    #[must_use]
    pub const fn legend(mut self, corner: Corner) -> Self {
        self.legend = corner;
        self
    }

    /// Adds a solid line.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text.
    /// * `color` - Line color.
    /// * `points` - `(x, y)` points, in x order.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("step", "position").line("truth", Color::Black, [(0.0, 0.0), (1.0, 0.5)]);
    /// # let _ = figure;
    /// ```
    #[must_use]
    pub fn line(mut self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.series.push(Series::Line {
            label: label.to_owned(),
            color,
            points: points.into_iter().collect(),
        });
        self
    }

    /// Adds unconnected dots, for raw measurements.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text.
    /// * `color` - Dot color.
    /// * `points` - `(x, y)` points.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("step", "position").dots("measurement", Color::Grey, [(0.0, 0.1), (1.0, 0.4)]);
    /// # let _ = figure;
    /// ```
    #[must_use]
    pub fn dots(mut self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.series.push(Series::Dots {
            label: label.to_owned(),
            color,
            points: points.into_iter().collect(),
        });
        self
    }

    /// Adds a translucent band between a lower and an upper curve, for an uncertainty bound.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text.
    /// * `color` - Fill color; drawn translucent.
    /// * `bounds` - `(x, lower, upper)` triples, in x order.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("step", "position").band("± 2σ", Color::Blue, [(0.0, -1.0, 1.0), (1.0, -0.8, 0.9)]);
    /// # let _ = figure;
    /// ```
    #[must_use]
    pub fn band(mut self, label: &str, color: Color, bounds: impl IntoIterator<Item = (f64, f64, f64)>) -> Self {
        self.series.push(Series::Band {
            label: label.to_owned(),
            color,
            bounds: bounds.into_iter().collect(),
        });
        self
    }

    /// Draws the figure to `docs/examples/figures/<example>.svg`.
    ///
    /// # Arguments
    ///
    /// * `example` - The example's name: the file name, without `.svg`.
    ///
    /// # Returns
    ///
    /// The path written.
    ///
    /// # Errors
    ///
    /// Any I/O error creating the directory or file, or a drawing error, as an `io::Error`. A
    /// figure with no finite points is an `InvalidInput` error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use estimate_examples::figure::{Color, Figure};
    ///
    /// let path = Figure::new("step", "position").line("truth", Color::Black, [(0.0, 0.0), (1.0, 0.5)]).save("random_walk")?;
    /// assert!(path.ends_with("random_walk.svg"));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn save(&self, example: &str) -> io::Result<PathBuf> {
        let directory = figures_directory();
        fs::create_dir_all(&directory)?;
        let path = directory.join(format!("{example}.svg"));
        self.draw(&path)?;
        Ok(path)
    }

    /// Draws the figure to an SVG file at `path`.
    fn draw(&self, path: &Path) -> io::Result<()> {
        let (x_range, y_range) = self
            .ranges()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the figure has no finite points to draw"))?;
        let root = SVGBackend::new(path, (WIDTH, HEIGHT)).into_drawing_area();
        root.fill(&WHITE).map_err(drawing)?;
        let mut chart = ChartBuilder::on(&root)
            .margin(10)
            .x_label_area_size(35)
            .y_label_area_size(50)
            .build_cartesian_2d(x_range, y_range)
            .map_err(drawing)?;
        chart
            .configure_mesh()
            .disable_mesh()
            .x_desc(self.x_label.as_str())
            .y_desc(self.y_label.as_str())
            .draw()
            .map_err(drawing)?;
        for series in &self.series {
            match series {
                Series::Line { label, color, points } => {
                    let style = ShapeStyle::from(color.rgb()).stroke_width(2);
                    chart
                        .draw_series(LineSeries::new(points.iter().copied(), style))
                        .map_err(drawing)?
                        .label(label.as_str())
                        .legend(move |(x, y)| PathElement::new(vec![(x, y), (x.saturating_add(20), y)], style));
                }
                Series::Dots { label, color, points } => {
                    let style = ShapeStyle::from(color.rgb()).filled();
                    chart
                        .draw_series(points.iter().map(|&point| Circle::new(point, 2, style)))
                        .map_err(drawing)?
                        .label(label.as_str())
                        .legend(move |(x, y)| Circle::new((x.saturating_add(10), y), 2, style));
                }
                Series::Band { label, color, bounds } => {
                    let fill = color.rgb().mix(BAND_OPACITY);
                    // The band is the upper curve forward and the lower curve back, closed.
                    let outline: Vec<(f64, f64)> = bounds
                        .iter()
                        .map(|&(x, _, upper)| (x, upper))
                        .chain(bounds.iter().rev().map(|&(x, lower, _)| (x, lower)))
                        .collect();
                    chart
                        .draw_series(core::iter::once(Polygon::new(outline, fill.filled())))
                        .map_err(drawing)?
                        .label(label.as_str())
                        .legend(move |(x, y)| {
                            Rectangle::new(
                                [(x, y.saturating_sub(5)), (x.saturating_add(20), y.saturating_add(5))],
                                fill.filled(),
                            )
                        });
                }
            }
        }
        chart
            .configure_series_labels()
            .position(self.legend.position())
            .background_style(WHITE.mix(0.8))
            .draw()
            .map_err(drawing)?;
        root.present().map_err(drawing)
    }

    /// The x and y ranges covering every finite point, with vertical padding.
    fn ranges(&self) -> Option<(core::ops::Range<f64>, core::ops::Range<f64>)> {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for series in &self.series {
            match series {
                Series::Line { points, .. } | Series::Dots { points, .. } => {
                    for &(x, y) in points {
                        xs.push(x);
                        ys.push(y);
                    }
                }
                Series::Band { bounds, .. } => {
                    for &(x, lower, upper) in bounds {
                        xs.push(x);
                        ys.push(lower);
                        ys.push(upper);
                    }
                }
            }
        }
        let (x_low, x_high) = finite_extent(&xs)?;
        let (y_low, y_high) = finite_extent(&ys)?;
        // A flat series still gets a visible range.
        let padding = if y_high > y_low {
            VERTICAL_PADDING * (y_high - y_low)
        } else {
            1.0
        };
        let x_high = if x_high > x_low { x_high } else { x_low + 1.0 };
        Some((x_low..x_high, (y_low - padding)..(y_high + padding)))
    }
}

/// The smallest and largest finite values, or `None` if there are none.
fn finite_extent(values: &[f64]) -> Option<(f64, f64)> {
    values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(None, |extent, value| match extent {
            None => Some((value, value)),
            Some((low, high)) => Some((low.min(value), high.max(value))),
        })
}

/// Wraps a `plotters` drawing error as an `io::Error`.
fn drawing<E: fmt::Display>(error: E) -> io::Error {
    io::Error::other(error.to_string())
}

/// `docs/examples/figures` in the workspace.
fn figures_directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("docs")
        .join("examples")
        .join("figures")
}

#[cfg(test)]
mod tests {
    use super::{Color, Figure, finite_extent};

    #[test]
    fn extent_skips_non_finite_values() {
        assert_eq!(finite_extent(&[f64::NAN, 2.0, -1.0, f64::INFINITY]), Some((-1.0, 2.0)));
        assert_eq!(finite_extent(&[f64::NAN]), None);
    }

    #[test]
    fn ranges_cover_bands_and_pad_vertically() {
        let figure = Figure::new("x", "y")
            .band("band", Color::Blue, [(0.0, -1.0, 1.0), (2.0, -2.0, 3.0)])
            .line("line", Color::Black, [(0.0, 0.0), (2.0, 0.5)]);
        let (x_range, y_range) = figure.ranges().unwrap();
        assert_eq!(x_range, 0.0..2.0);
        assert!((y_range.start + 2.25).abs() < 1e-12);
        assert!((y_range.end - 3.25).abs() < 1e-12);
    }

    #[test]
    fn empty_figure_is_an_error() {
        let directory = std::env::temp_dir().join("estimate-figure-test-empty.svg");
        assert!(Figure::new("x", "y").draw(&directory).is_err());
    }

    #[test]
    fn draws_deterministic_svg() {
        let figure = Figure::new("step", "position")
            .band("± 2σ", Color::Blue, [(0.0, -1.0, 1.0), (1.0, -0.5, 1.5)])
            .dots("measurement", Color::Grey, [(0.0, 0.2), (1.0, 0.7)])
            .line("truth", Color::Black, [(0.0, 0.0), (1.0, 0.5)]);
        let first = std::env::temp_dir().join("estimate-figure-test-first.svg");
        let second = std::env::temp_dir().join("estimate-figure-test-second.svg");
        figure.draw(&first).unwrap();
        figure.draw(&second).unwrap();
        let contents = std::fs::read_to_string(&first).unwrap();
        assert!(contents.starts_with("<svg"));
        assert!(contents.contains("truth"));
        assert_eq!(contents, std::fs::read_to_string(&second).unwrap());
    }
}
