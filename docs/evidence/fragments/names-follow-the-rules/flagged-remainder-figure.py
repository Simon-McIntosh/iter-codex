"""Draw the measured effect of the settled repairs.

Left panel: each reader's break share over the repaired names before the
repair and after it, with Wilson intervals. Right panel: the paired
difference (after minus before) with its bootstrap interval for the repaired
names, the repaired names whose new spelling no ruling quotes, and the
untouched control names. A zero line makes an interval that excludes zero
readable at a glance.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting import style

R = Path(__file__).resolve().parent
FRAGMENT = R / "flagged-remainder-settled.json"
FIG_DIR = (
    Path(__file__).resolve().parents[3]
    / "figures/names-follow-the-rules/names-follow-the-rules-s11"
)

READER_LABEL = {"chat": "chat reader", "whole": "whole-rule reader"}


def load() -> dict:
    return json.loads(FRAGMENT.read_text())


def main() -> int:
    data = load()
    style.use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=style.CANVAS, gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    before = data["before"]["repaired_arm"]
    after = data["after"]["repaired_arm"]
    for reader in ("chat", "whole"):
        b, a = before[reader], after[reader]
        base = 0 if reader == "chat" else 1
        colour = style.SUBJECT if reader == "chat" else "#1f4e63"
        x_before, x_after = base - 0.10, base + 0.10
        left.plot(
            [x_before, x_after],
            [b["share"], a["share"]],
            color=style.REFERENCE,
            linewidth=1.0,
            zorder=1,
        )
        for x, share in ((x_before, b), (x_after, a)):
            left.plot([x, x], share["wilson_95"], color=colour, linewidth=1.2, zorder=2)
        left.plot(
            [x_before],
            [b["share"]],
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor=colour,
            markeredgewidth=1.4,
            zorder=3,
            linestyle="none",
        )
        left.plot(
            [x_after],
            [a["share"]],
            marker="o",
            markersize=7,
            color=colour,
            zorder=3,
            linestyle="none",
        )
        left.annotate(
            f"{a['share']:.0%}",
            (x_after, a["share"]),
            textcoords="offset points",
            xytext=(9, 0),
            va="center",
            fontsize=14,
            color=colour,
        )
        left.annotate(
            f"{b['share']:.0%}",
            (x_before, b["share"]),
            textcoords="offset points",
            xytext=(-9, 0),
            va="center",
            ha="right",
            fontsize=14,
            color=colour,
        )
    left.set_xticks([0, 1], [READER_LABEL["chat"], READER_LABEL["whole"]])
    left.set_ylabel("names breaking a rule [%]")
    left.set_ylim(0, 1.12)
    left.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    left.set_xlim(-0.55, 1.55)
    handle_before = left.plot(
        [],
        [],
        marker="o",
        markersize=7,
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor=style.REFERENCE,
        markeredgewidth=1.4,
        label="before",
    )[0]
    handle_after = left.plot(
        [],
        [],
        marker="o",
        markersize=7,
        linestyle="none",
        color=style.REFERENCE,
        label="after",
    )[0]
    left.legend(
        handles=[handle_before, handle_after],
        frameon=False,
        fontsize=14,
        loc="lower left",
        handletextpad=0.4,
        borderaxespad=0.2,
    )

    paired = data["paired_difference"]
    arms = [
        ("repaired names", paired["repaired_names"]["either_reader"]),
        (
            "not quoted in a ruling",
            paired["repaired_names"]["not_quoted_in_a_ruling"]["either_reader"],
        ),
        ("untouched control", paired["control_names"]["either_reader"]),
    ]
    spans = [measure["bootstrap_95"] for _, measure in arms]
    label_column = max(hi for _, hi in spans) + 0.05
    for y, (_label, measure) in enumerate(arms):
        lo, hi = measure["bootstrap_95"]
        estimate = measure["difference"]
        colour = style.SUBJECT if y < 2 else style.REFERENCE
        right.plot([lo, hi], [y, y], color=colour, linewidth=1.6, zorder=2)
        right.plot([estimate], [y], marker="o", markersize=7, color=colour, zorder=3)
        right.text(
            label_column,
            y,
            f"{estimate:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
            ha="left",
            va="center",
            fontsize=14,
            color=colour,
        )
    right.axvline(0, color=style.REFERENCE, linewidth=1.0, linestyle=(0, (1, 2)))
    right.set_yticks(range(len(arms)), [a[0] for a in arms])
    right.set_xlabel("paired change in break share [fraction of names]")
    right.set_xlim(min(lo for lo, _ in spans) - 0.06, label_column + 0.62)
    right.set_ylim(-0.6, len(arms) - 0.4)

    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=14)
        axis.xaxis.label.set_size(16)
        axis.yaxis.label.set_size(16)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    receipt = style.save_figure(figure, FIG_DIR / "paired-effect.svg")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
