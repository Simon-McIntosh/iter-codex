"""Draw every measured duplicate-detection configuration against the two bars.

The left panel is the tuning half, where each point is one configuration tried
against the labelled pairs the tuning half holds. The right panel is the
held-out half, where only the base revision and the delivered configuration
were scored, with Wilson's 95% interval on each axis. Both panels read the
node's committed evidence fragment.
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

DELIVERED = "#1f6fb4"
OTHER = "#929292"
LIMIT = "#929292"
PRECISION_BAR = 0.95
RECALL_BAR = 0.85

SHEET = Path.home() / "Code/dotfiles/matplotlib/stylelib/data-ink.mplstyle"
STYLE = str(SHEET) if SHEET.exists() else "data-ink"
plt.style.use(STYLE)

fragment = json.loads(FRAGMENT.read_text())
delivered = fragment["delivered"]
name = delivered["configuration"]["name"]
tuning = fragment["iterations"]
heldout = fragment["delivered"]["heldout"]
base = delivered["base_revision_heldout"]

fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
fig.subplots_adjust(bottom=0.16, top=0.86, wspace=0.22)

left = axes[0]
others = [
    item for item in tuning if item["configuration"]["name"] != name
]
left.scatter(
    [item["tuning"]["recall"] for item in others],
    [item["tuning"]["precision"] for item in others],
    s=46,
    color=OTHER,
    linewidths=0,
    zorder=2,
)
left.scatter(
    [item["tuning"]["recall"] for item in tuning if item["configuration"]["name"] == name],
    [item["tuning"]["precision"] for item in tuning if item["configuration"]["name"] == name],
    s=110,
    color=DELIVERED,
    linewidths=0,
    zorder=4,
)

right = axes[1]
for row, colour in ((base, OTHER), (heldout, DELIVERED)):
    right.errorbar(
        row["recall"],
        row["precision"],
        xerr=[
            [row["recall"] - row["recall_wilson"][0]],
            [row["recall_wilson"][1] - row["recall"]],
        ],
        yerr=[
            [row["precision"] - row["precision_wilson"][0]],
            [row["precision_wilson"][1] - row["precision"]],
        ],
        fmt="o",
        markersize=10,
        color=colour,
        capsize=4,
        linewidth=2.6,
        zorder=4 if colour == DELIVERED else 3,
    )

for ax, half in ((left, "tuning half"), (right, "held-out half")):
    ax.axhline(PRECISION_BAR, color=LIMIT, linewidth=1.2, linestyle=":", zorder=1)
    ax.axvline(RECALL_BAR, color=LIMIT, linewidth=1.2, linestyle=":", zorder=1)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"recall on the {half}")
    ax.set_ylabel(f"precision on the {half}")
    ax.spines[["top", "right"]].set_visible(False)

handles = [
    plt.Line2D([], [], marker="o", linestyle="", color=DELIVERED,
               markersize=10, label="delivered configuration"),
    plt.Line2D([], [], marker="o", linestyle="", color=OTHER,
               markersize=8, label="other configurations, base revision"),
    plt.Line2D([], [], color=LIMIT, linewidth=1.2, linestyle=":",
               label="precision 0.95, recall 0.85 bars"),
]
fig.legend(
    handles=handles,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=14,
    bbox_to_anchor=(0.5, 0.99),
)

fig.savefig(OUT)
print("wrote", OUT)