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

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]
FRAGMENT = (
    ROOT
    / "docs/evidence/fragments/names-follow-the-rules/duplicate-detection-measured.json"
)
OUT = Path(__file__).with_suffix(".svg")

PUBLISHED = "#1f6fb4"
CLOSEST = "#2e8b57"
OTHER = "#929292"
LIMIT = "#929292"
PRECISION_BAR = 0.95
RECALL_BAR = 0.85

HALVES = (
    ("tuning", "tuning pool"),
    ("fresh", "fresh sample"),
    ("holdout", "third sample"),
)

SHEET = Path.home() / "Code/dotfiles/matplotlib/stylelib/data-ink.mplstyle"
STYLE = str(SHEET) if SHEET.exists() else "data-ink"
plt.style.use(STYLE)

fragment = json.loads(FRAGMENT.read_text())
measurement = fragment["definitional_measurement"]
candidates = measurement["candidates"]
closest = measurement["selection"]["closest_candidate"]
operating = measurement.get("operating_point") or {}

present = [(key, label) for key, label in HALVES
           if any(key in row for row in candidates)]

fig, axes = plt.subplots(1, len(present), figsize=(14, 7.2))
if len(present) == 1:
    axes = [axes]
fig.subplots_adjust(bottom=0.14, top=0.86, wspace=0.24)

for ax, (key, half) in zip(axes, present, strict=True):
    for row in candidates:
        section = row.get(key)
        if not section:
            continue
        if row["name"] == "delivered":
            colour, order = PUBLISHED, 4
        elif row["name"] == closest:
            colour, order = CLOSEST, 6
        else:
            colour, order = OTHER, 3
        low, high = section["recall_wilson"]
        ax.errorbar(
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
        ax.errorbar(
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
    ax.axhline(PRECISION_BAR, color=LIMIT, linewidth=1.2, linestyle=":", zorder=1)
    ax.axvline(RECALL_BAR, color=LIMIT, linewidth=1.2, linestyle=":", zorder=1)
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(half, fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)

handles = [
    plt.Line2D([], [], marker="o", linestyle="", color=PUBLISHED,
               markersize=8, label="published configuration"),
    plt.Line2D([], [], marker="D", linestyle="", color=CLOSEST,
               markersize=9, label="closest to the bars"),
    plt.Line2D([], [], marker="o", linestyle="", color=OTHER,
               markersize=8, label="other configurations"),
    plt.Line2D([], [], color=LIMIT, linewidth=1.2, linestyle=":",
               label="precision 0.95 and recall 0.85 bars"),
]
fig.legend(
    handles=handles,
    loc="upper center",
    ncol=4,
    frameon=False,
    fontsize=14,
    bbox_to_anchor=(0.5, 0.985),
)

fig.savefig(OUT)
print("wrote", OUT)