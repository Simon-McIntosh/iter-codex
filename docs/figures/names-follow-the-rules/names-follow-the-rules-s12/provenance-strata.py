"""Draw the frozen detector's score by provenance, on each sample.

Stratum A is a pair whose two names are both produced by a live DD source,
stratum B one produced name, stratum C neither. Precision and recall come from
the cleaned labels, each with Wilson's 95% interval. A stratum whose true
duplicates number in single digits cannot support a precision estimate, and its
interval is drawn wide so the figure says so rather than reading as perfect.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

DATA = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261208T000657585479-names-follow-the-rules-s12/work/strata.json"
)
OUT = Path(__file__).with_suffix(".svg")

PRECISION = "#2f5d9e"
RECALL = "#2e8b57"
BAR = "#929292"
PRECISION_BAR = 0.95

SAMPLES = (
    ("tuning", "tuning pool"),
    ("fresh", "fresh sample"),
    ("holdout", "third sample"),
)
STRATA = ("A", "B", "C")

SHEET = Path.home() / "Code/dotfiles/matplotlib/stylelib/data-ink.mplstyle"
plt.style.use(str(SHEET) if SHEET.exists() else "data-ink")

block = json.loads(DATA.read_text())["samples"]

fig, axes = plt.subplots(1, 3, figsize=(14, 7.2), sharey=True)
fig.subplots_adjust(bottom=0.16, top=0.86, wspace=0.12, left=0.07, right=0.98)

offset = 0.13
for ax, (key, title) in zip(axes, SAMPLES, strict=True):
    row = block[key]
    ax.axhline(PRECISION_BAR, color=BAR, linewidth=1.2, linestyle=":", zorder=1)
    for index, stratum in enumerate(STRATA):
        cell = row["by_stratum"][stratum]["cleaned"]
        if cell["precision"] is not None:
            low, high = cell["precision_wilson"]
            ax.errorbar(
                index - offset,
                cell["precision"],
                yerr=[[cell["precision"] - low], [high - cell["precision"]]],
                fmt="o",
                color=PRECISION,
                markersize=9,
                capsize=4,
                linewidth=2.0,
                zorder=4,
            )
        if cell["recall"] is not None:
            low, high = cell["recall_wilson"]
            ax.errorbar(
                index + offset,
                cell["recall"],
                yerr=[[cell["recall"] - low], [high - cell["recall"]]],
                fmt="s",
                color=RECALL,
                markersize=9,
                capsize=4,
                linewidth=2.0,
                zorder=4,
            )
        ax.annotate(
            f"{cell['tp']} found",
            (index, 1.055),
            ha="center",
            va="bottom",
            color="#444444",
            fontsize=14,
            annotation_clip=False,
        )
    ax.set_xticks(range(len(STRATA)))
    ax.set_xticklabels([f"{s}\n{row['counts'][s]} pairs" for s in STRATA])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.06, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(title, fontsize=16, pad=34)
    ax.set_xlabel("provenance stratum")

axes[0].set_ylabel("score against cleaned labels")
axes[0].plot([], [], "o", color=PRECISION, markersize=9, label="precision")
axes[0].plot([], [], "s", color=RECALL, markersize=9, label="recall")
axes[0].legend(frameon=False, loc="lower left", fontsize=14)

fig.savefig(OUT)
print("wrote", OUT)
