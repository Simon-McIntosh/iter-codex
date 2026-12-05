"""Render the coverage, repair and refusal-quality figure from the record.

The left panel is the fresh draw's outcome: every path ends named, in a
vocabulary gap, refused, or dropped by a qualification stage the plan leaves
unrepaired.  The middle panel is the same split for the paths the attribution
record faulted, after the two repaired stages and the re-ask of their refusals.
The right panel is the blind reader's wrongly-refused share for the repaired
stages and for each deferred stage, with its 95% Wilson interval against the
plan's 0.10 upper bound.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

RECORD = Path(__file__).resolve().with_name("nameable-paths-reach-a-name.json")
FIGURE = (
    ROOT
    / "docs"
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s21"
    / "nameable-paths-reach-a-name.svg"
)

NAMED = SUBJECT
VOCABULARY = REFERENCE
REFUSED = "#4d4d4d"
DEFERRED = "#c9c9c9"
INK = "#1c1c1c"


def _bar(ax, y, value, total, colour):
    share = value / total if total else 0.0
    ax.barh(y, share, height=0.58, color=colour, zorder=2)
    ax.annotate(
        f"{value}  {share:.0%}",
        xy=(0.97, y),
        xycoords=("axes fraction", "data"),
        va="center",
        ha="right",
        fontsize=14,
        color=INK,
    )


def _rows(ax, entries, total, xlabel, count_label):
    for y, value, colour, _label in entries:
        _bar(ax, y, value, total, colour)
    ax.set_yticks([entry[0] for entry in entries], [entry[3] for entry in entries])
    ax.set_xlim(0, 0.78)
    ax.set_xlabel(xlabel)
    ax.annotate(
        count_label,
        xy=(0.97, 0.02),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=14,
        color=INK,
    )


def main() -> int:
    record = json.loads(RECORD.read_text())
    use_style()

    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 7.2))
    figure.subplots_adjust(wspace=0.72)

    coverage = record["coverage"]
    drawn = coverage["drawn"]
    _rows(
        left,
        [
            (2, coverage["named"], NAMED, "named"),
            (1, coverage["vocabulary_gaps"], VOCABULARY, "vocabulary"),
            (0, coverage["refused"], REFUSED, "refused"),
            (-1, coverage["dropped_by_stage"], DEFERRED, "deferred drop"),
        ],
        drawn,
        "share of the draw",
        f"{drawn} unnamed paths",
    )

    repair = record["repair"]
    after = repair["faulted_after"]
    reached = repair["faulted_total"]
    named = after.get("named", 0)
    vocabulary = after.get("vocabulary", 0)
    refused = after.get("refused", 0)
    dropped = after.get("dropped", 0) + after.get("still_dropped", 0)
    _rows(
        middle,
        [
            (2, named, NAMED, "named"),
            (1, vocabulary, VOCABULARY, "vocabulary"),
            (0, refused, REFUSED, "refused"),
            (-1, dropped, DEFERRED, "dropped"),
        ],
        reached,
        "share of the faulted paths",
        f"{reached} faulted paths",
    )

    blind = record["blind"]
    strata = [
        ("draw sample", blind["headline"]),
        ("repaired", blind["repaired_stages"]),
    ]
    for reason, stats in blind["deferred_stages"].items():
        strata.append(
            (
                {
                    "temporal_coordinate": "temporal",
                    "local_coordinate_frame": "local frame",
                    "configurable_meaning": "configurable",
                }[reason],
                stats,
            )
        )
    strata.append(("grammar", blind["other"]))
    positions = list(range(len(strata)))
    for x, (label, stats) in zip(positions, strata, strict=True):
        count = stats.get("n", stats.get("sample", 0))
        low_high = stats["wilson_95"]
        if not low_high or count == 0:
            continue
        centre = stats["share"]
        low, high = low_high
        colour = SUBJECT if label == "draw sample" else REFERENCE
        right.plot(
            [low, high],
            [x, x],
            color=colour,
            linewidth=3.0,
            zorder=3,
            solid_capstyle="butt",
        )
        right.plot([centre], [x], "o", color=colour, markersize=8, zorder=4)
        if label == "draw sample":
            label_x, align = 0.42, "left"
        elif high > 0.7:
            label_x, align = low - 0.015, "right"
        else:
            label_x, align = high + 0.012, "left"
        right.annotate(
            f"{centre:.2f}  n={count}",
            xy=(label_x, x),
            va="center",
            ha=align,
            fontsize=14,
            color=INK,
        )
    bound = 0.10
    repaired_stats = blind["headline"]
    broken = bool(
        repaired_stats["wilson_95"] is not None
        and repaired_stats["wilson_95"][1] > bound
    )
    right.axvline(
        bound,
        color="#b3261e" if broken else REFERENCE,
        linewidth=1.2,
        linestyle=":",
        zorder=1,
    )
    right.set_yticks(positions, [label for label, _ in strata])
    right.set_xlim(0, 1.02)
    right.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    right.set_ylim(-0.7, len(strata) - 0.3)
    right.set_xlabel("wrongly refused share")
    right.annotate(
        "0.10 bound",
        xy=(bound + 0.012, -0.62),
        ha="left",
        va="bottom",
        fontsize=14,
        color=INK,
    )

    save_figure(figure, FIGURE)
    print(FIGURE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
