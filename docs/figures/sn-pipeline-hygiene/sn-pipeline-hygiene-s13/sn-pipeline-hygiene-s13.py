"""Draw the two measured populations the repairs key on.

Both panels share one count scale and one width, so a bar's length means the
same number of names or identities in either. Each colour names one thing:
the generation-backed names in the left panel, and the two recovered origins
in the right, which are labelled at their bars.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1f1f1f"
GREY = "#929292"
SUBJECT = "#2e8b57"
SECOND = "#3d6fb5"
BACKED = "#7a4fa3"
SCALE = 900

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
    gridspec_kw={"wspace": 0.42, "width_ratios": [1.0, 1.0]},
)

# --- panel a: the derived label's own population ---------------------------
labels = ["scaffold only", "generation-backed", "unproduced"]
values = [461, 18, 40]
colours = [GREY, BACKED, GREY]
y = range(len(labels))
left.barh(list(y), values, color=colours, height=0.62)
left.set_yticks(list(y), labels)
left.invert_yaxis()
left.set_xlabel("names carrying origin = derived")
left.set_xlim(0, SCALE)
for index, value in enumerate(values):
    left.text(
        value + 12,
        index,
        str(value),
        va="center",
        fontsize=14,
        color=BACKED if colours[index] == BACKED else INK,
    )
left.spines["left"].set_visible(False)
left.tick_params(axis="y", length=0)

# --- panel b: the origin cohort the reconcile selects ---------------------
arms = ["base", "head"]
pipeline = [0, 797]
derived = [0, 8]
x = range(len(arms))
right.barh(list(x), pipeline, color=SECOND, height=0.5)
right.barh(
    list(x),
    derived,
    left=pipeline,
    color=SUBJECT,
    height=0.5,
)
right.set_yticks(list(x), arms)
right.invert_yaxis()
right.set_xlabel("identities whose origin is written")
right.set_xlim(0, SCALE)
right.text(
    797 / 2,
    1,
    "797 recovered pipeline",
    va="center",
    ha="center",
    fontsize=14,
    color="white",
)
# Eight identities are a hairline at this scale: the label carries the count.
right.text(
    805,
    0.62,
    "8 recovered derived",
    va="center",
    ha="right",
    fontsize=14,
    color=SUBJECT,
)
right.text(12, 0, "0", va="center", fontsize=14, color=INK)
right.spines["left"].set_visible(False)
right.tick_params(axis="y", length=0)
here = Path(__file__).parent
fig.savefig(
    here / "sn-pipeline-hygiene-s13.svg",
    bbox_inches="tight",
    pad_inches=0.05,
)
print("wrote", here / "sn-pipeline-hygiene-s13.svg")
