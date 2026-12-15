//! SVG figures for the user guide, drawn in Rust with `plotters`.
//!
//! An example builds a [`Figure`] from one run's trajectory, or a [`HeatMap`] of a belief over a
//! grid, and saves it when run with `--figure`. The SVG lands in `docs/examples/figures/<example>.svg`, where the example's page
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
use std::ops::Range;
use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;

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

/// The number of shades a [`HeatMap`] quantizes its values to, from white to blue.
const HEAT_LEVELS: f64 = 16.0;
/// A [`HeatMap`] panel's height in pixels, when its axes are not drawn to the same scale.
const HEAT_PANEL_HEIGHT: u32 = 300;
/// Pixels around a [`HeatMap`] panel's plot area: its margin, caption and axis label areas.
const HEAT_PANEL_FRAME: (u32, u32) = (2 * 8 + 45, 2 * 8 + 24 + 35);

/// One panel of a [`HeatMap`]: a grid of values and the dots drawn over it.
#[derive(Clone, Debug)]
struct Panel {
    /// The caption.
    title: String,
    /// The number of cells per row.
    width: usize,
    /// The values, row by row from the bottom, left to right.
    values: Vec<f64>,
    /// Dots drawn over the cells.
    dots: Vec<Overlay>,
}

/// Dots drawn over a [`HeatMap`] panel.
#[derive(Clone, Debug)]
struct Overlay {
    /// Legend text; empty for no legend entry.
    label: String,
    /// Dot color.
    color: Color,
    /// The points.
    points: Vec<(f64, f64)>,
}

/// A heat map for an example's page: one or more panels of cell values over the same extent.
///
/// Each panel is a grid of non-negative values, such as the probabilities of a histogram filter's
/// cells, shaded from white (zero) to blue (the panel's largest value) in 16 steps; a cell below
/// half a step is left white. Dots can be drawn over a panel, for a map or the truth. Panels are
/// laid out left to right, `panels_per_row` to a row. The SVG lands where [`Figure`]'s do.
///
/// # Examples
///
/// ```no_run
/// use estimate_examples::figure::{Color, HeatMap};
///
/// // Two rows of three cells over [0, 3] × [0, 2], brightest in the middle of the top row.
/// let path = HeatMap::new("x", "y", 0.0..3.0, 0.0..2.0)
///     .panel("belief", 3, [0.0, 0.1, 0.0, 0.2, 0.6, 0.1])
///     .dots("truth", Color::Black, [(1.5, 1.5)])
///     .save("heat_map")?;
/// assert!(path.ends_with("heat_map.svg"));
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct HeatMap {
    /// The x axis label.
    x_label: String,
    /// The y axis label.
    y_label: String,
    /// The x extent the cells cover.
    x_range: Range<f64>,
    /// The y extent the cells cover.
    y_range: Range<f64>,
    /// Panels per row.
    panels_per_row: usize,
    /// Whether a metre on x is drawn as long as a metre on y.
    equal_axes: bool,
    /// The panels, in order.
    panels: Vec<Panel>,
}

impl HeatMap {
    /// An empty heat map over an extent.
    ///
    /// # Arguments
    ///
    /// * `x_label` - The x axis label, such as `"east (m)"`.
    /// * `y_label` - The y axis label, such as `"north (m)"`.
    /// * `x_range` - The x extent the cells cover, left edge to right edge.
    /// * `y_range` - The y extent the cells cover, bottom edge to top edge.
    ///
    /// # Returns
    ///
    /// A heat map with no panels yet, one panel per row.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::HeatMap;
    ///
    /// let map = HeatMap::new("east (m)", "north (m)", 0.0..20.0, 0.0..12.0);
    /// assert!(format!("{map:?}").contains("panels_per_row: 1"));
    /// ```
    pub fn new(x_label: &str, y_label: &str, x_range: Range<f64>, y_range: Range<f64>) -> Self {
        Self {
            x_label: x_label.to_owned(),
            y_label: y_label.to_owned(),
            x_range,
            y_range,
            panels_per_row: 1,
            equal_axes: false,
            panels: Vec::new(),
        }
    }

    /// Sets how many panels go side by side.
    ///
    /// # Arguments
    ///
    /// * `count` - Panels per row; 1 if this is never called, and at least 1.
    ///
    /// # Returns
    ///
    /// The heat map, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::HeatMap;
    ///
    /// let map = HeatMap::new("x", "y", 0.0..1.0, 0.0..1.0).panels_per_row(2);
    /// assert!(format!("{map:?}").contains("panels_per_row: 2"));
    /// ```
    #[must_use]
    pub const fn panels_per_row(mut self, count: usize) -> Self {
        self.panels_per_row = if count == 0 { 1 } else { count };
        self
    }

    /// Draws a unit of x as long as a unit of y, as on a map; each panel's height follows.
    ///
    /// # Returns
    ///
    /// The heat map, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::HeatMap;
    ///
    /// let map = HeatMap::new("east (m)", "north (m)", 0.0..20.0, 0.0..12.0).equal_axes();
    /// assert!(format!("{map:?}").contains("equal_axes: true"));
    /// ```
    #[must_use]
    pub const fn equal_axes(mut self) -> Self {
        self.equal_axes = true;
        self
    }

    /// Adds a panel of cell values.
    ///
    /// # Arguments
    ///
    /// * `title` - The panel's caption.
    /// * `width` - The number of cells per row; the number of rows is the number of values over
    ///   this.
    /// * `values` - The non-negative values, row by row from the bottom, left to right.
    ///
    /// # Returns
    ///
    /// The heat map, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::HeatMap;
    ///
    /// let map = HeatMap::new("x", "y", 0.0..2.0, 0.0..1.0).panel("t = 0", 2, [0.5, 0.5]);
    /// assert!(format!("{map:?}").contains("t = 0"));
    /// ```
    #[must_use]
    pub fn panel(mut self, title: &str, width: usize, values: impl IntoIterator<Item = f64>) -> Self {
        self.panels.push(Panel {
            title: title.to_owned(),
            width,
            values: values.into_iter().collect(),
            dots: Vec::new(),
        });
        self
    }

    /// Adds dots over the last panel added, such as a map's outline or the truth.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text; an empty label draws no legend entry.
    /// * `color` - Dot color.
    /// * `points` - `(x, y)` points.
    ///
    /// # Returns
    ///
    /// The heat map, for chaining. Dots added before any panel are dropped.
    ///
    /// # Examples
    ///
    /// ```
    /// use estimate_examples::figure::{Color, HeatMap};
    ///
    /// let map = HeatMap::new("x", "y", 0.0..2.0, 0.0..1.0)
    ///     .panel("t = 0", 2, [0.5, 0.5])
    ///     .dots("truth", Color::Black, [(0.5, 0.5)]);
    /// assert!(format!("{map:?}").contains("truth"));
    /// ```
    #[must_use]
    pub fn dots(mut self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        if let Some(panel) = self.panels.last_mut() {
            panel.dots.push(Overlay {
                label: label.to_owned(),
                color,
                points: points.into_iter().collect(),
            });
        }
        self
    }

    /// Draws the heat map to `docs/examples/figures/<example>.svg`.
    ///
    /// # Arguments
    ///
    /// * `example` - The figure's name: the file name, without `.svg`.
    ///
    /// # Returns
    ///
    /// The path written.
    ///
    /// # Errors
    ///
    /// Any I/O error creating the directory or file, or a drawing error, as an `io::Error`. A heat
    /// map with no panels, a panel with no cells or a width that does not divide its values, or an
    /// empty extent, is an `InvalidInput` error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use estimate_examples::figure::HeatMap;
    ///
    /// let path = HeatMap::new("x", "y", 0.0..2.0, 0.0..1.0).panel("t = 0", 2, [0.2, 0.8]).save("heat_map")?;
    /// assert!(path.ends_with("heat_map.svg"));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn save(&self, example: &str) -> io::Result<PathBuf> {
        let directory = figures_directory();
        fs::create_dir_all(&directory)?;
        let path = directory.join(format!("{example}.svg"));
        self.draw(&path)?;
        Ok(path)
    }

    /// The pixel size of one panel.
    fn panel_size(&self) -> io::Result<(u32, u32)> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_owned());
        let per_row = u32::try_from(self.panels_per_row).map_err(|_| invalid("too many panels per row"))?;
        let width = WIDTH.checked_div(per_row).ok_or_else(|| invalid("no panels per row"))?;
        if !self.equal_axes {
            return Ok((width, HEAT_PANEL_HEIGHT));
        }
        let (frame_width, frame_height) = HEAT_PANEL_FRAME;
        let plot_width = f64::from(width.saturating_sub(frame_width));
        let aspect = (self.y_range.end - self.y_range.start) / (self.x_range.end - self.x_range.start);
        let plot_height = (plot_width * aspect)
            .round()
            .to_u32()
            .ok_or_else(|| invalid("an empty extent"))?;
        Ok((width, plot_height.saturating_add(frame_height)))
    }

    /// Draws the heat map to an SVG file at `path`.
    fn draw(&self, path: &Path) -> io::Result<()> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_owned());
        if self.panels.is_empty() {
            return Err(invalid("the heat map has no panels"));
        }
        let extent = (
            self.x_range.end - self.x_range.start,
            self.y_range.end - self.y_range.start,
        );
        if !(extent.0 > 0.0 && extent.1 > 0.0) {
            return Err(invalid("the heat map's extent is empty"));
        }
        let (_, panel_height) = self.panel_size()?;
        let rows = self.panels.len().div_ceil(self.panels_per_row);
        let height = u32::try_from(rows)
            .ok()
            .and_then(|rows| rows.checked_mul(panel_height))
            .ok_or_else(|| invalid("too many panels"))?;
        let root = SVGBackend::new(path, (WIDTH, height)).into_drawing_area();
        root.fill(&WHITE).map_err(drawing)?;
        let areas = root.split_evenly((rows, self.panels_per_row));
        for (panel, area) in self.panels.iter().zip(&areas) {
            let cell_rows = panel
                .values
                .len()
                .checked_div(panel.width)
                .filter(|rows| *rows > 0 && panel.values.len().is_multiple_of(panel.width))
                .ok_or_else(|| invalid("a panel's width does not divide its values"))?;
            let mut chart = ChartBuilder::on(area)
                .caption(panel.title.as_str(), ("sans-serif", 16))
                .margin(8)
                .x_label_area_size(35)
                .y_label_area_size(45)
                .build_cartesian_2d(self.x_range.clone(), self.y_range.clone())
                .map_err(drawing)?;
            chart
                .configure_mesh()
                .disable_mesh()
                .x_desc(self.x_label.as_str())
                .y_desc(self.y_label.as_str())
                .draw()
                .map_err(drawing)?;
            let largest = panel
                .values
                .iter()
                .copied()
                .filter(|value| value.is_finite())
                .fold(0.0, f64::max);
            let cell = (extent.0 / count(panel.width), extent.1 / count(cell_rows));
            let mut rectangles = Vec::new();
            for (row, values) in panel.values.chunks(panel.width).enumerate() {
                let bottom = count(row).mul_add(cell.1, self.y_range.start);
                // Neighbouring cells of the same shade are drawn as one rectangle.
                let mut run: Option<(usize, u8)> = None;
                for (column, value) in values.iter().chain(core::iter::once(&0.0)).enumerate() {
                    let level = if largest > 0.0 && value.is_finite() {
                        (value / largest * HEAT_LEVELS)
                            .round()
                            .clamp(0.0, HEAT_LEVELS)
                            .to_u8()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let unchanged = run.is_some_and(|(_, shade)| shade == level);
                    if !unchanged {
                        if let Some((start, shade)) = run.filter(|(_, shade)| *shade > 0) {
                            let left = count(start).mul_add(cell.0, self.x_range.start);
                            let right = count(column).mul_add(cell.0, self.x_range.start);
                            rectangles.push(Rectangle::new(
                                [(left, bottom), (right, bottom + cell.1)],
                                shade_of(f64::from(shade) / HEAT_LEVELS).filled(),
                            ));
                        }
                        run = Some((column, level));
                    }
                }
            }
            chart.draw_series(rectangles).map_err(drawing)?;
            for overlay in &panel.dots {
                let style = ShapeStyle::from(overlay.color.rgb()).filled();
                let series = chart
                    .draw_series(overlay.points.iter().map(|&point| Circle::new(point, 2, style)))
                    .map_err(drawing)?;
                if !overlay.label.is_empty() {
                    series
                        .label(overlay.label.as_str())
                        .legend(move |(x, y)| Circle::new((x.saturating_add(10), y), 2, style));
                }
            }
            if panel.dots.iter().any(|overlay| !overlay.label.is_empty()) {
                chart
                    .configure_series_labels()
                    .position(SeriesLabelPosition::UpperRight)
                    .background_style(WHITE.mix(0.8))
                    .draw()
                    .map_err(drawing)?;
            }
        }
        root.present().map_err(drawing)
    }
}

/// A count as a float, for laying out cells.
fn count(value: usize) -> f64 {
    value.to_f64().unwrap_or(f64::NAN)
}

/// The shade of a heat map cell: white at 0, the estimate's blue at 1.
fn shade_of(fraction: f64) -> RGBColor {
    let blue = Color::Blue.rgb();
    let channel = |full: u8| {
        let white = 255.0;
        let value = (f64::from(full) - white).mul_add(fraction, white);
        value.round().clamp(0.0, 255.0).to_u8().unwrap_or(full)
    };
    RGBColor(channel(blue.0), channel(blue.1), channel(blue.2))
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
    use super::{Color, Figure, HeatMap, finite_extent};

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
    fn heat_map_draws_deterministic_svg_and_merges_runs() {
        let map = HeatMap::new("x", "y", 0.0..4.0, 0.0..2.0)
            .panels_per_row(2)
            .equal_axes()
            .panel("first", 4, [1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.0])
            .dots("truth", Color::Black, [(0.5, 0.5)])
            .panel("second", 4, [0.0; 8]);
        let first = std::env::temp_dir().join("estimate-heat-map-test-first.svg");
        let second = std::env::temp_dir().join("estimate-heat-map-test-second.svg");
        map.draw(&first).unwrap();
        map.draw(&second).unwrap();
        let contents = std::fs::read_to_string(&first).unwrap();
        assert!(contents.contains("truth") && contents.contains("second"));
        assert_eq!(contents, std::fs::read_to_string(&second).unwrap());
        // Three full cells in a row are one rectangle, and the two half cells another.
        let full = contents.matches(r##"fill="#1A73E8""##).count();
        assert_eq!(full, 1, "{contents}");
    }

    #[test]
    fn heat_map_rejects_bad_panels() {
        let path = std::env::temp_dir().join("estimate-heat-map-test-bad.svg");
        assert!(HeatMap::new("x", "y", 0.0..1.0, 0.0..1.0).draw(&path).is_err());
        let uneven = HeatMap::new("x", "y", 0.0..1.0, 0.0..1.0).panel("uneven", 2, [1.0, 2.0, 3.0]);
        assert!(uneven.draw(&path).is_err());
        let empty = HeatMap::new("x", "y", 0.0..0.0, 0.0..1.0).panel("empty", 1, [1.0]);
        assert!(empty.draw(&path).is_err());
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
