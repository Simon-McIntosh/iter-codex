"""Draw every configuration of the reopened iteration against the bars.

Each panel is one labelled sample: the tuning pool the candidates were selected
on, the fresh sample drawn outside it, and the third sample drawn after that.
A circle is one configuration at the fixed 0.5 cut, with Wilson's 95% interval
on recall. A diamond is the same configuration at the threshold its own tuning
row selected, for the three candidates whose tuning curve keeps recall at or
above the bar, so the most the threshold choice bought is visible beside the
fixed cut. Colour names the configuration and shape names the cut, and the
legend gives each its own entries. The published configuration and the one
closest to the bars are filled in their own colours; the rest are open grey
marks drawn larger, so a configuration that lands on a highlighted one still
shows as a ring around it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from study import (
    CANVAS,
    CONTRAST,
    NEUTRAL_DARK,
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
figure.subplots_adjust(bottom=0.14, top=0.80, wspace=0.24)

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
        named = colour != REFERENCE
        face = {
            "markerfacecolor": colour if named else "white",
            "markeredgecolor": "white" if named else colour,
            "markeredgewidth": 1.0 if named else 1.6,
        }
        low, high = section["recall_wilson"]
        axis.errorbar(
            section["recall"],
            section["precision"],
            xerr=[[section["recall"] - low], [high - section["recall"]]],
            fmt="o",
            markersize=8 if named else 12,
            color=colour,
            zorder=order,
            **face,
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
            markersize=8 if named else 12,
            color=colour,
            zorder=order + 1,
            **face,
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


def swatch(colour: str, label: str, *, filled: bool = True):
    """A legend entry for a colour, which names a configuration."""
    return plt.Line2D(
        [],
        [],
        marker="s",
        linestyle="",
        markersize=10,
        markerfacecolor=colour if filled else "none",
        markeredgecolor=colour,
        markeredgewidth=1.6,
        label=label,
    )


def shape(marker: str, label: str):
    """A legend entry for a marker shape, which names the cut."""
    return plt.Line2D(
        [],
        [],
        marker=marker,
        linestyle="",
        markersize=9,
        markerfacecolor="none",
        markeredgecolor=NEUTRAL_DARK,
        markeredgewidth=1.6,
        label=label,
    )


handles = [
    swatch(SUBJECT, "published configuration"),
    shape("o", "at the fixed 0.5 cut"),
    swatch(CONTRAST, "closest to the bars"),
    shape("D", "at its own selected threshold"),
    swatch(REFERENCE, "other configurations", filled=False),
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
    ncol=3,
    frameon=False,
    fontsize=14,
    bbox_to_anchor=(0.5, 0.995),
)

export(figure, OUT)
