"""Draw the label-cleaning round: precision before and after, and which way the
labels moved.

The left panel scores one frozen configuration against the blind readers'
labels and against the same labels after the third reader cleaned them, with
Wilson's 95% interval on each. The right panel counts the moves, split by
whether the new label agrees with the detector's answer. Cleaning that fitted
the labels to the detector would show most moves on the "toward" side; most sit
on the other one. The move counts belong to neither arm of the left panel, so
they are drawn in a neutral of their own: filled for away, open for toward.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from study import (
    CANVAS,
    CHANGED,
    NEUTRAL_DARK,
    NEUTRAL_TEXT,
    PRECISION_BAR,
    REFERENCE,
    SAMPLES,
    export,
    fragment,
    use_style,
)

OUT = Path(__file__).with_suffix(".svg")

use_style()

block = fragment()["label_cleaning"]
sampled = [(key, label) for key, label in SAMPLES if key in block["samples"]]

figure, (scores, moves) = plt.subplots(
    1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1.35, 1.0]}
)
figure.subplots_adjust(bottom=0.13, top=0.84, wspace=0.3, left=0.09, right=0.97)

xs = list(range(len(sampled)))
offset = 0.14
bar = scores.axhline(
    PRECISION_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1
)
for index, (key, _) in enumerate(sampled):
    row = block["samples"][key]
    for arm_key, colour, dx, marker in (
        ("before", REFERENCE, -offset, "o"),
        ("after", CHANGED, offset, "D"),
    ):
        arm = row[arm_key]
        low, high = arm["precision_wilson"]
        scores.errorbar(
            index + dx,
            arm["precision"],
            yerr=[[arm["precision"] - low], [high - arm["precision"]]],
            fmt=marker,
            markersize=9,
            color=colour,
            markeredgecolor="white",
            markeredgewidth=1.0,
            capsize=4,
            zorder=4 if arm_key == "after" else 3,
        )
        scores.annotate(
            f"{100 * arm['precision']:.1f}%",
            (index + dx, arm["precision"]),
            textcoords="offset points",
            xytext=(-10 if arm_key == "before" else 10, 0),
            ha="right" if arm_key == "before" else "left",
            va="center",
            fontsize=14,
            color=NEUTRAL_TEXT if arm_key == "before" else colour,
        )
    scores.plot(
        [index - offset, index + offset],
        [row["before"]["precision"], row["after"]["precision"]],
        color=REFERENCE,
        linewidth=1.2,
        zorder=2,
    )
scores.set_xticks(xs)
scores.set_xticklabels([label for _, label in sampled])
scores.set_xlim(-0.5, len(sampled) - 0.5)
scores.set_ylim(0.0, 1.06)
scores.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
scores.set_ylabel("precision")
scores.set_xlabel("")
scores.spines[["top", "right"]].set_visible(False)

height = 0.32
for index, (key, _) in enumerate(sampled):
    row = block["samples"][key]
    toward = row["moves_toward_detector"]
    away = row["moves_away_from_detector"]
    moves.barh(
        index + height / 2,
        toward,
        height=height * 0.86,
        color="white",
        edgecolor=NEUTRAL_DARK,
        linewidth=1.6,
        zorder=3,
    )
    moves.barh(index - height / 2, away, height=height, color=NEUTRAL_DARK, zorder=3)
    moves.annotate(
        f"{toward} toward",
        (toward, index + height / 2),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=14,
        color=NEUTRAL_DARK,
    )
    moves.annotate(
        f"{away} away",
        (away, index - height / 2),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=14,
        color=NEUTRAL_DARK,
    )
moves.set_yticks(xs)
moves.set_yticklabels([label for _, label in sampled])
moves.invert_yaxis()
moves.set_xlabel("labels moved")
moves.set_xlim(0, max(block["samples"][key]["moved"] for key, _ in sampled) + 8)
moves.set_xticks(range(0, int(moves.get_xlim()[1]), 10))
moves.spines[["top", "right"]].set_visible(False)

handles = [
    plt.Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        color=REFERENCE,
        markersize=9,
        label="blind labels",
    ),
    plt.Line2D(
        [],
        [],
        marker="D",
        linestyle="",
        color=CHANGED,
        markersize=9,
        label="cleaned labels",
    ),
    plt.Line2D(
        [],
        [],
        color=REFERENCE,
        linewidth=1.2,
        linestyle=":",
        label="precision 0.95 bar",
    ),
]
figure.legend(
    handles=handles,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=14,
    bbox_to_anchor=(0.5, 0.975),
)

export(figure, OUT, decoration=[bar])
