"""Draw the refusal gate's reading of the planted population.

The probabilities are the ones the fit measured for each source — the gate's
own reading of the same texts, so a point's position is what the seat said and
its fill is what the gate did with it. A point the fit and the gate disagree on
is marked, because those are the sources sitting close enough to the bar that
the seat's reading of one unchanged text moved across it.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \\
        python docs/evidence/fragments/sn-full-dd-continuation/contradiction-control-figure.py
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FIGURES = REPO / "docs/figures/sn-full-dd-continuation/sn-full-dd-continuation-s15"
FIT = HERE / "contradiction-fit-results.json"
MEASURED = HERE / "faulted-seats-measured.json"

CONTRADICTORY = "#2a6fb0"
SOUND = "#929292"
FOCUS = "#b8327e"
INK = "#4a4a4a"


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def helpers():
    spec = importlib.util.spec_from_file_location(
        "measurement_seats_figure", HERE / "measurement-seats-figure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def main() -> None:
    figlib = helpers()
    figlib.style()
    import matplotlib.pyplot as plt

    fit = load(FIT)
    control = load(MEASURED)["contradiction_control"]["population_arm"]
    bar = fit["bar"]
    refused = {source["path"] for source in fit["rows"] if source["probability"] >= bar}
    disagreements = {
        row["id"]
        for row in control["agrees_with_the_measured_seat"]["per_source_disagreements"]
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.115, top=0.96, wspace=0.34)
    labels: list = []

    ax = axes[0]
    for row_index, label in enumerate(("contradictory", "sound")):
        rows = [
            r
            for r in fit["rows"]
            if r["label"] == label and r["probability"] is not None
        ]
        for was_refused, marker, fill in (
            (True, "o", None),
            (False, "o", "white"),
        ):
            subset = [r for r in rows if (r["path"] in refused) == was_refused]
            y = [row_index + ((i % 9) - 4) * 0.038 for i, r in enumerate(subset)]
            ax.scatter(
                [r["probability"] for r in subset],
                y,
                s=54,
                marker=marker,
                facecolor=(CONTRADICTORY if label == "contradictory" else SOUND)
                if fill is None
                else fill,
                edgecolor=CONTRADICTORY if label == "contradictory" else SOUND,
                linewidth=1.3,
                zorder=3,
            )
        for row in rows:
            if row["id"] in disagreements:
                ax.scatter(
                    [row["probability"]],
                    [row_index + 0.30],
                    s=110,
                    facecolor="none",
                    edgecolor=FOCUS,
                    linewidth=1.8,
                    zorder=4,
                )
    ax.axvline(bar, color=INK, linestyle=":", linewidth=1.2, zorder=2)
    labels.append(
        ax.annotate(
            f"bar {bar:.2f}",
            xy=(bar, -0.48),
            xytext=(bar + 0.03, -0.48),
            color=INK,
            fontsize=14,
            va="center",
        )
    )
    labels.append(
        ax.text(
            0.30,
            1.62,
            "filled: refused at the bar · hollow: kept",
            color=INK,
            fontsize=14,
            va="center",
        )
    )
    labels.append(
        ax.text(
            0.30,
            1.46,
            "ringed: the two readings disagree",
            color=FOCUS,
            fontsize=14,
            va="center",
        )
    )
    ax.set_yticks([0, 1], ["contradictory", "sound"])
    ax.set_ylim(-0.6, 1.75)
    ax.set_xlim(0, 1)
    ax.set_xlabel("probability the text contradicts itself")

    ax = axes[1]
    recall = control["contradictory_recall"]
    bound = control["false_alarm_bound"]
    bars = [
        (
            "contradictory\nrefused",
            recall["refused"] / recall["of"],
            *wilson(recall["refused"], recall["of"]),
            CONTRADICTORY,
        ),
        (
            "sound\nrefused",
            bound["refused"] / bound["of"],
            *wilson(bound["refused"], bound["of"]),
            SOUND,
        ),
    ]
    for index, (_, rate, low, high, colour) in enumerate(bars):
        ax.bar([index], [rate], color=colour, width=0.52, zorder=3)
        labels.append(
            ax.text(
                index,
                rate + 0.03,
                f"{rate:.3f}\n[{low:.3f}, {high:.3f}]",
                ha="center",
                va="bottom",
                color=INK,
                fontsize=14,
            )
        )
    ax.axhline(0.05, color=FOCUS, linestyle=":", linewidth=1.2, zorder=2)
    # Beyond the last bar, in the margin, so the bound is named in clear space
    # rather than sitting on the bar it bounds.
    ax.set_xlim(-0.6, 2.9)
    labels.append(
        ax.text(
            1.62,
            0.05,
            "one in twenty = 0.05",
            color=FOCUS,
            fontsize=14,
            va="bottom",
            ha="left",
        )
    )
    ax.set_xticks([0, 1], [name for name, *_ in bars])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("rate on the planted population")

    report = figlib.figure_checks(fig, labels)
    FIGURES.mkdir(parents=True, exist_ok=True)
    svg = FIGURES / "contradiction-control.svg"
    fig.savefig(svg, format="svg")
    figlib.declare_canvas_cm(svg)
    import os

    png_dir = os.environ.get("FIGURE_PNG_DIR")
    written = {**report, "svg": str(svg)}
    if png_dir:
        png = Path(png_dir) / "contradiction-control.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=200)
        written["png_for_inspection"] = str(png)
    print(json.dumps(written, indent=1))


if __name__ == "__main__":
    main()
