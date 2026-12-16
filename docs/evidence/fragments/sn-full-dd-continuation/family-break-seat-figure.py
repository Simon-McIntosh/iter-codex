"""Draw the family-break seat: its iterations, its controls and its field.

Reads the committed study summaries and fit records and draws four panels:
the held-out balanced accuracy of each fitted dimension against its shuffle
null, the bar-free AUC of each dimension against its own null beside the
alternative question that looked stronger and failed calibration, the model
ranking at the chosen context level, and the context level ladder for the
adopted arm. Writes one SVG and one PNG, and refuses to write either while a
label runs off the canvas or two labels overlap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FRAGMENTS = Path(__file__).resolve().parent
FIGURES = ROOT / "figures" / "sn-full-dd-continuation" / "sn-full-dd-continuation-s9"
FIT = FRAGMENTS / "family-consistency-seat-fit-microsoft.json"
FIT_FAMILY = FRAGMENTS / "family-consistency-seat-fit-microsoft-family.json"
STUDY = FRAGMENTS / "family-consistency-study-member.json"

DIMENSIONS = ("quantity", "spelling", "template")
ADOPTED = "#2a6fb0"
REJECTED = "#929292"
NEUTRAL = "#4a4a4a"


def load() -> dict[str, Any]:
    return {
        "fit": json.loads(FIT.read_text()),
        "family_fit": json.loads(FIT_FAMILY.read_text()),
        "study": json.loads(STUDY.read_text()),
    }


def context_levels(study: dict, arm: str) -> list[tuple[str, float]]:
    """Mean per-dimension AUC at each context level for one arm."""
    levels = {}
    for row in study["rows"]:
        if row["arm"] != arm:
            continue
        levels.setdefault(row["level"], []).append(row)
    out = []
    for level in levels:
        scores = study["summary"][f"{arm}|member|{level}"]["scores"]
        out.append((level, sum(score["auc"] for score in scores) / len(scores)))
    return sorted(out, key=lambda item: -item[0 + 1])


def arm_ranking(study: dict) -> list[tuple[str, float, float]]:
    """(arm, mean AUC at definition level, re-read stability) for every arm."""
    rows = []
    for key, entry in study["summary"].items():
        if not key.endswith("|member|definition"):
            continue
        arm = entry["arm"]
        auc = sum(score["auc"] for score in entry["scores"]) / len(entry["scores"])
        rows.append((arm, auc, entry["stability"]["identical"]))
    return sorted(rows, key=lambda row: -row[1])


def figure_checks(fig: Any, labels: list) -> dict:
    """Refuse a figure whose text runs off the canvas or overlaps."""
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    boxes = {}
    outside = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        boxes[id(artist)] = box
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > width + 0.5
            or box.y1 > height + 0.5
        ):
            outside.append(artist.get_text())
    axis_labels = [
        artist for axis in fig.axes for artist in (axis.xaxis.label, axis.yaxis.label)
    ]
    collisions = []
    for index, artist in enumerate(labels):
        box = boxes[id(artist)]
        for other in labels[index + 1 :] + axis_labels:
            if other is None or id(other) not in boxes:
                continue
            if box.overlaps(boxes[id(other)]):
                collisions.append((artist.get_text(), other.get_text()))
    if outside or collisions:
        raise RuntimeError(
            "figure rejected: text outside the canvas "
            f"{outside}; overlapping labels {collisions}"
        )
    return {
        "texts_checked": len(boxes),
        "outside_canvas": 0,
        "overlapping_labels": 0,
        "canvas_px": f"{width}x{height}",
    }


def declare_canvas_cm(svg: Path, inches: Any) -> None:
    """Declare the canvas in centimetres so it drops onto a slide at that size."""
    import re

    width_cm, height_cm = (round(float(side) * 2.54, 2) for side in inches)
    text = svg.read_text()
    text = re.sub(
        r'(<svg[^>]*?)width="[^"]*" height="[^"]*"',
        rf'\1width="{width_cm}cm" height="{height_cm}cm"',
        text,
        count=1,
    )
    svg.write_text(text)


def draw(data: dict[str, Any], svg: Path, png: Path | None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        plt.style.use("data-ink")
    except OSError:
        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": False,
                "axes.labelsize": 16,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 14,
                "font.size": 14,
            }
        )

    fit = data["fit"]
    family_fit = data["family_fit"]
    study = data["study"]
    labels: list = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.2))

    # (a) held-out balanced accuracy, spread, and the shuffle null.
    ax = axes[0][0]
    entries = [
        (
            d,
            fit["per_dimension"][d]["pipeline"],
            fit["per_dimension"][d]["shuffle"]["mean_balanced_accuracy_p95"],
        )
        for d in DIMENSIONS
    ]
    entries.append(
        (
            "family OR",
            fit["family_decision_held_out"],
            fit["family_decision_shuffle"]["p95"],
        )
    )
    names = [name for name, _, _ in entries]
    for index, (_name, entry, null) in enumerate(entries):
        mean = entry["mean_balanced_accuracy"]
        ax.plot(
            [index, index],
            [entry["min_balanced_accuracy"], entry["max_balanced_accuracy"]],
            color=NEUTRAL,
            linewidth=1.2,
            zorder=2,
        )
        ax.plot([index], [mean], marker="o", color=ADOPTED, markersize=8, zorder=4)
        ax.plot(
            [index - 0.28, index + 0.28],
            [null, null],
            color=REJECTED,
            linewidth=1.2,
            linestyle=":",
            zorder=3,
        )
        labels.append(
            ax.annotate(
                f"{mean:.3f}",
                (index, mean),
                xytext=(6, 0),
                textcoords="offset points",
                color=ADOPTED,
                fontsize=14,
            )
        )
    ax.axhline(0.5, color=REJECTED, linewidth=1.0, linestyle="-", zorder=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0.40, 0.98)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("held-out balanced accuracy")

    # (b) bar-free AUC against its null, and the candidate that failed.
    ax = axes[0][1]
    for index, dimension in enumerate(DIMENSIONS):
        entry = fit["per_dimension"][dimension]
        ax.plot(
            [index], [entry["auc"]], marker="o", color=ADOPTED, markersize=8, zorder=4
        )
        ax.plot(
            [index - 0.20, index + 0.20],
            [entry["auc_p95"]] * 2,
            color=REJECTED,
            linewidth=1.2,
            linestyle=":",
            zorder=3,
        )
        other = family_fit["per_dimension"][dimension]["auc"]
        # Drawn beside the dimension marker, not beneath it: at template the
        # two values are 0.011 apart and one marker would hide the other.
        ax.plot(
            [index + 0.17],
            [other],
            marker="s",
            markerfacecolor="none",
            markeredgecolor=NEUTRAL,
            markersize=8,
            linestyle="none",
            zorder=5,
        )
        labels.append(
            ax.annotate(
                f"{entry['auc']:.3f}",
                (index, entry["auc"]),
                xytext=(-7, 8),
                ha="right",
                textcoords="offset points",
                va="bottom",
                color=ADOPTED,
                fontsize=14,
            )
        )
        labels.append(
            ax.annotate(
                f"{other:.3f}",
                (index + 0.17, other),
                xytext=(9, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=NEUTRAL,
                fontsize=14,
            )
        )
    ax.axhline(0.5, color=REJECTED, linewidth=1.0, zorder=1)
    ax.set_xticks(range(len(DIMENSIONS)), DIMENSIONS)
    ax.set_xlim(-0.45, len(DIMENSIONS) - 0.35)
    ax.set_ylim(0.40, 0.98)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("AUC (bar-free)")

    # (c) model ranking at the adopted question and context level.
    ax = axes[1][0]
    ranking = arm_ranking(study)
    for index, (arm, auc, stable) in enumerate(ranking):
        adopted = arm.startswith("microsoft")
        ax.barh(
            index, auc, height=0.55, color=ADOPTED if adopted else REJECTED, zorder=3
        )
        labels.append(
            ax.annotate(
                f"{auc:.3f}  re-read {stable:.2f}",
                (auc, index),
                xytext=(6, -4),
                textcoords="offset points",
                color=ADOPTED if adopted else NEUTRAL,
                fontsize=14,
            )
        )
    ax.set_yticks(
        range(len(ranking)),
        [
            arm.replace("-decision-1.14", "").replace("-decider", "")
            for arm, _, _ in ranking
        ],
    )
    ax.set_xlim(0.4, 0.98)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("mean AUC over the three questions (definition level)")
    ax.invert_yaxis()

    # (d) the context ladder for the adopted arm.
    ax = axes[1][1]
    levels = context_levels(study, "microsoft-decision-1.14")
    for index, (level, auc) in enumerate(levels):
        ax.barh(
            index,
            auc,
            height=0.55,
            color=ADOPTED if level == "definition" else REJECTED,
            zorder=3,
        )
        labels.append(
            ax.annotate(
                f"{auc:.3f}",
                (auc, index),
                xytext=(6, -4),
                textcoords="offset points",
                color=ADOPTED if level == "definition" else NEUTRAL,
                fontsize=14,
            )
        )
    ax.set_yticks(range(len(levels)), [level for level, _ in levels])
    ax.set_xlim(0.4, 0.92)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("mean AUC over the three questions")
    ax.invert_yaxis()

    fig.tight_layout()
    checks = figure_checks(
        fig, [label for label in labels if not isinstance(label, str)]
    )
    svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg)
    declare_canvas_cm(svg, fig.get_size_inches())
    if png is not None:
        fig.savefig(png, dpi=200)
    plt.close(fig)
    return checks


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--png",
        type=Path,
        default=None,
        help="Also write a raster copy here, for looking at the figure; the SVG is the artifact.",
    )
    args = parser.parse_args(argv)
    data = load()
    svg = FIGURES / "family-break-seat.svg"
    checks = draw(data, svg, args.png)
    ranking = arm_ranking(data["study"])
    print(
        json.dumps(
            {
                "svg": str(svg),
                "png": str(args.png) if args.png else None,
                "checks": checks,
                "ranking": [
                    {"arm": arm, "auc": round(auc, 4), "re-read": round(stable, 4)}
                    for arm, auc, stable in ranking
                ],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
