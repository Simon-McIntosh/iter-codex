"""Draw every configuration of the reopened iteration against the bars.

Each panel is one labelled sample: the tuning pool the candidates were selected
on, the fresh sample drawn outside it, and the third sample drawn after that.
A circle is one configuration at the fixed 0.5 cut, with Wilson's 95% interval
on recall. A diamond is the same configuration at the threshold its own tuning
row selected, for the three candidates whose tuning curve keeps recall at or
above the bar, so the most the threshold choice bought is visible beside the
fixed cut. The published configuration and the one closest to the bars are
drawn in their own colours; the rest are grey.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from study import (
    CANVAS,
    CONTRAST,
    PRECISION_BAR,
    RECALL_BAR,
    REFERENCE,
    SAMPLES,
    SUBJECT,
    export,
    fragment,
    use_style,
)

OUT = Path(__file__).with_suffix(".svg")

use_style()

measurement = fragment()["definitional_measurement"]
candidates = measurement["candidates"]
closest = measurement["selection"]["closest_candidate"]
operating = measurement.get("operating_point") or {}

sampled = [
    (key, label) for key, label in SAMPLES if any(key in row for row in candidates)
]

figure, axes = plt.subplots(1, len(sampled), figsize=CANVAS, sharey=True)
if len(sampled) == 1:
    axes = [axes]
figure.subplots_adjust(bottom=0.14, top=0.86, wspace=0.24)

for axis, (key, half) in zip(axes, sampled, strict=True):
    for row in candidates:
        section = row.get(key)
        if not section:
            continue
        if row["name"] == "delivered":
            colour, order = SUBJECT, 4
        elif row["name"] == closest:
            colour, order = CONTRAST, 6
        else:
            colour, order = REFERENCE, 3
        low, high = section["recall_wilson"]
        axis.errorbar(
            section["recall"],
            section["precision"],
            xerr=[[section["recall"] - low], [high - section["recall"]]],
            fmt="o",
            markersize=8,
            color=colour,
            alpha=0.75,
            markeredgecolor="white",
            markeredgewidth=1.0,
            zorder=order,
        )
        chosen = (operating.get(row["name"]) or {}).get(key)
        if not chosen:
            continue
        low, high = chosen["recall_wilson"]
        axis.errorbar(
            chosen["recall"],
            chosen["precision"],
            xerr=[[chosen["recall"] - low], [high - chosen["recall"]]],
            fmt="D",
            markersize=10 if row["name"] == closest else 8,
            color=colour,
            markeredgecolor="white",
            markeredgewidth=1.0,
            zorder=order + 1,
        )
    axis.axhline(PRECISION_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.axvline(RECALL_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.set_xlim(0, 1.04)
    axis.set_ylim(0, 1.04)
    axis.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_xlabel("recall")
    axis.set_title(half, fontsize=14)
    axis.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("precision")

handles = [
    plt.Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        color=SUBJECT,
        markersize=8,
        label="published configuration",
    ),
    plt.Line2D(
        [],
        [],
        marker="D",
        linestyle="",
        color=CONTRAST,
        markersize=9,
        label="closest to the bars",
    ),
    plt.Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        color=REFERENCE,
        markersize=8,
        label="other configurations",
    ),
    plt.Line2D(
        [],
        [],
        color=REFERENCE,
        linewidth=1.2,
        linestyle=":",
        label="precision 0.95 and recall 0.85 bars",
    ),
]
figure.legend(
    handles=handles,
    loc="upper center",
    ncol=4,
    frameon=False,
    fontsize=14,
    bbox_to_anchor=(0.5, 0.985),
)

export(figure, OUT)
