"""Draw the audited defect classes before and after the repair pass.

Before counts are the members carrying that class in the first reading, taken
as repaired + still + made worse from the sealed comparison. After counts are
the second blind adjudication's class counts. Run from the repository root with
MPLCONFIGDIR pointed at a config directory that holds the data-ink style sheet.
"""

import matplotlib.pyplot as plt

CLASSES = [
    ("definition_contradicts_source", 52, 6),
    ("name_omits_source", 52, 1),
    ("name_definition_disagree", 14, 2),
    ("name_contradicts_source", 13, 0),
    ("unit_wrong", 4, 2),
    ("wrong_physics_domain", 3, 0),
    ("duplicate_of_live_name", 3, 3),
    ("locus_without_owner", 1, 1),
]

OUT = (
    "docs/figures/sn-audited-group-release/sn-audited-group-release-s4/"
    "defect-classes-before-and-after.svg"
)

plt.style.use("data-ink")

labels = [name.replace("_", " ") for name, _, _ in CLASSES]
before = [b for _, b, _ in CLASSES]
after = [a for _, _, a in CLASSES]

fig, ax = plt.subplots(figsize=(14, 7.2))
y = range(len(labels))
height = 0.36

ax.barh(
    [i + height / 2 for i in y],
    before,
    height=height,
    color="#929292",
    label="before repair",
    zorder=2,
)
ax.barh(
    [i - height / 2 for i in y],
    after,
    height=height,
    color="#2166ac",
    label="after repair",
    zorder=3,
)

for i, (b, a) in enumerate(zip(before, after, strict=True)):
    ax.text(b + 0.8, i + height / 2, str(b), va="center", fontsize=14, color="#5a5a5a")
    ax.text(a + 0.8, i - height / 2, str(a), va="center", fontsize=14, color="#2166ac")

ax.set_yticks(list(y))
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("members carrying the class [count]")
ax.set_xlim(0, max(before) * 1.12)
ax.set_ylim(len(labels) - 0.5, -0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="lower right", fontsize=14)
fig.tight_layout()
fig.savefig(OUT)
print(f"wrote {OUT}")
