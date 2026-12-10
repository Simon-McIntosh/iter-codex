"""Draw the two measured populations the repairs key on."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1f1f1f"
GREY = "#929292"
SUBJECT = "#2e8b57"
SECOND = "#3d6fb5"

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
    }
)

fig, (left, right) = plt.subplots(
    1,
    2,
    figsize=(31.1 / 2.54, 16 / 2.54),
    gridspec_kw={"wspace": 0.30, "width_ratios": [1.45, 1.0]},
)

# --- panel a: the derived label's own population ---------------------------
labels = ["scaffold only", "generation-backed", "unproduced"]
values = [461, 18, 40]
colours = [GREY, SUBJECT, GREY]
y = range(len(labels))
left.barh(list(y), values, color=colours, height=0.62)
left.set_yticks(list(y), labels)
left.invert_yaxis()
left.set_xlabel("names carrying origin = derived")
left.set_xlim(0, 520)
for index, value in enumerate(values):
    left.text(value + 8, index, str(value), va="center", fontsize=14, color=INK)
left.spines["left"].set_visible(False)
left.tick_params(axis="y", length=0)

# --- panel b: the origin cohort the reconcile selects ---------------------
arms = ["base", "head"]
pipeline = [0, 797]
derived = [0, 8]
x = range(len(arms))
right.barh(list(x), pipeline, color=SECOND, height=0.5, label="recovered pipeline")
right.barh(
    list(x), derived, left=pipeline, color=SUBJECT, height=0.5,
    label="recovered derived",
)
right.set_yticks(list(x), arms)
right.invert_yaxis()
right.set_xlabel("identities whose origin is written")
right.set_xlim(0, 900)
right.text(797 / 2, 1, "797", va="center", ha="center", fontsize=14, color="white")
right.text(825, 1, "8 derived", va="center", fontsize=14, color=SUBJECT)
right.text(12, 0, "0", va="center", fontsize=14, color=INK)
right.spines["left"].set_visible(False)
right.tick_params(axis="y", length=0)
fig.legend(
    handles=[
        plt.Rectangle((0, 0), 1, 1, color=SECOND),
        plt.Rectangle((0, 0), 1, 1, color=SUBJECT),
    ],
    labels=["recovered pipeline", "recovered derived"],
    loc="upper center",
    ncol=2,
    bbox_to_anchor=(0.5, 1.02),
)

here = Path(__file__).parent
fig.savefig(
    here / "sn-pipeline-hygiene-s13.svg",
    bbox_inches="tight",
    pad_inches=0.05,
)
print("wrote", here / "sn-pipeline-hygiene-s13.svg")