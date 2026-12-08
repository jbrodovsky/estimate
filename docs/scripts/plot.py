# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Render an example's CSV output into an SVG figure for the user guide.

Run an example first, then plot it:

    cargo run -p estimate-examples --example random_walk
    uv run docs/scripts/plot.py random_walk

The CSVs are read from target/examples/<example>/ (or $ESTIMATE_OUTPUT/<example>/), and the figure
is written to docs/examples/figures/<example>.svg. Each example registers a function in PLOTS
that draws its figure from run-0.csv.
"""

import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs" / "examples" / "figures"
# Fixed SVG ids and no timestamp, so re-rendering identical data gives an identical file.
plt.rcParams["svg.hashsalt"] = "estimate"
plt.rcParams["svg.fonttype"] = "none"


def read_columns(path: Path) -> dict[str, list[float]]:
    """Read a harness CSV into {column name: values}."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {name: [float(row[name]) for row in rows] for name in rows[0]}


def random_walk(run: dict[str, list[float]]) -> plt.Figure:
    """Truth, measurements and the KF estimate with its 2-sigma band."""
    time = run["time"]
    estimate = run["estimate"]
    band = [2.0 * deviation for deviation in run["standard_deviation"]]
    figure, axes = plt.subplots(figsize=(8, 3.5))
    axes.plot(time, run["measurement"], ".", color="#9aa0a6", markersize=3, label="measurement")
    axes.fill_between(
        time,
        [value - spread for value, spread in zip(estimate, band)],
        [value + spread for value, spread in zip(estimate, band)],
        color="#1a73e8",
        alpha=0.2,
        linewidth=0,
        label="estimate ± 2σ",
    )
    axes.plot(time, run["truth"], color="#202124", linewidth=1.2, label="truth")
    axes.plot(time, estimate, color="#1a73e8", linewidth=1.2, label="estimate")
    axes.set_xlabel("step")
    axes.set_ylabel("position")
    axes.legend(loc="upper left", ncols=4, frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure


PLOTS = {"random_walk": random_walk}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in PLOTS:
        print(f"usage: plot.py <example>, one of: {', '.join(sorted(PLOTS))}", file=sys.stderr)
        return 2
    example = sys.argv[1]
    output = Path(os.environ.get("ESTIMATE_OUTPUT", ROOT / "target" / "examples"))
    run = read_columns(output / example / "run-0.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)
    target = FIGURES / f"{example}.svg"
    PLOTS[example](run).savefig(target, metadata={"Date": None})
    print(target.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
