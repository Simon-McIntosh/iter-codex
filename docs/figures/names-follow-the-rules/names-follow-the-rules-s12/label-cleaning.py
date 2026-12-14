"""Draw the label-cleaning round: precision before and after, and which way the
labels moved.

The left panel scores one frozen configuration against the blind readers'
labels and against the same labels after the third reader cleaned them, with
Wilson's 95% interval on each. The right panel counts the moves, split by
whether the new label agrees with the detector's answer. Cleaning that fitted
the labels to the detector would show most moves on the "toward" side; most sit
on the other one.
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

READERS = "#929292"
CLEANED = "#b8327e"
BAR = "#929292"
PRECISION_BAR = 0.95

SAMPLES = (
    ("tuning", "tuning pool"),
    ("fresh", "fresh sample"),
    ("holdout", "third sample"),
)

SHEET = Path.home() / "Code/dotfiles/matplotlib/stylelib/data-ink.mplstyle"
plt.style.use(str(SHEET) if SHEET.exists() else "data-ink")

block = json.loads(FRAGMENT.read_text())["label_cleaning"]
present = [(key, label) for key, label in SAMPLES if key in block["samples"]]

fig, (scores, moves) = plt.subplots(
    1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
)
fig.subplots_adjust(bottom=0.13, top=0.84, wspace=0.3, left=0.09, right=0.97)

xs = list(range(len(present)))
offset = 0.14
for ax in (scores,):
    ax.axhline(PRECISION_BAR, color=BAR, linewidth=1.2, linestyle=":", zorder=1)
for index, (key, _) in enumerate(present):
    row = block["samples"][key]
    for arm_key, colour, dx, marker in (
        ("before", READERS, -offset, "o"),
        ("after", CLEANED, offset, "D"),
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
            (index + dx, high),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=14,
            color=colour,
        )
    scores.plot(
        [index - offset, index + offset],
        [row["before"]["precision"], row["after"]["precision"]],
        color=BAR,
        linewidth=1.2,
        zorder=2,
    )
scores.set_xticks(xs)
scores.set_xticklabels([label for _, label in present])
scores.set_xlim(-0.5, len(present) - 0.5)
scores.set_ylim(0.65, 1.02)
scores.set_ylabel("precision")
scores.set_xlabel("")
scores.spines[["top", "right"]].set_visible(False)

height = 0.32
for index, (key, _) in enumerate(present):
    row = block["samples"][key]
    toward = row["moves_toward_detector"]
    away = row["moves_away_from_detector"]
    moves.barh(index + height / 2, toward, height=height, color=READERS, zorder=3)
    moves.barh(index - height / 2, away, height=height, color=CLEANED, zorder=3)
    moves.annotate(
        f"{toward} toward",
        (toward, index + height / 2),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=14,
        color=READERS,
    )
    moves.annotate(
        f"{away} away",
        (away, index - height / 2),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=14,
        color=CLEANED,
    )
moves.set_yticks(xs)
moves.set_yticklabels([label for _, label in present])
moves.invert_yaxis()
moves.set_xlabel("labels moved")
moves.set_xlim(0, max(block["samples"][key]["moved"] for key, _ in present) + 8)
moves.spines[["top", "right"]].set_visible(False)

handles = [
    plt.Line2D(
        [],
        [],
        marker="o",
        linestyle="",
        color=READERS,
        markersize=9,
        label="blind labels",
    ),
    plt.Line2D(
        [],
        [],
        marker="D",
        linestyle="",
        color=CLEANED,
        markersize=9,
        label="cleaned labels",
    ),
    plt.Line2D(
        [], [], color=BAR, linewidth=1.2, linestyle=":", label="precision 0.95 bar"
    ),
]
fig.legend(
    handles=handles,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=14,
    bbox_to_anchor=(0.5, 0.975),
)

fig.savefig(OUT)
print("wrote", OUT)
