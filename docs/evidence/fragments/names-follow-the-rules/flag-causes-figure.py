"""Draw what the cause repairs did to each reader's flag rate.

Left panel: the kept names, before the rules and detector changed and after,
per reader, with the paired difference above each pair. Middle panel: the
held-out control names read in the same two readings, so a fall that came from
the fixes rather than from drift in the population reads beside one that did
not. Right panel: every flag the two readers raised, by the cause it was traced
to, with the place the cause was fixed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting import style

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "flag-causes-diagnosed.json"
FIG_DIR = (
    Path(__file__).resolve().parents[3]
    / "figures/names-follow-the-rules/names-follow-the-rules-s13"
)

READER_LABEL = {"chat": "chat", "whole": "whole-rule"}
READER_COLOUR = {"chat": style.SUBJECT, "whole": "#2e8b57"}
# Interval text is secondary to the marks but is still text a reader must read.
INTERVAL_TEXT = "#4a4a4a"
CAUSE_LABEL = {
    "rules_text": ("settled exception missing from the rules text", "rules text"),
    "detector_allowed_spelling": (
        "detector rule fired on an allowed spelling",
        "detector",
    ),
    "reader_context": ("reader lacked what the definition states", "reader context"),
    "real_defect": ("the name itself is wrong", "the name"),
}


def differences(panel, reader: str) -> str:
    measure = panel["paired_reread_to_after"][reader]
    lo, hi = measure["bootstrap_95"]
    return f"{measure['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def draw_shift(axis, arm: dict, title: str) -> None:
    """One before/after pair of shares per reader, with the paired interval."""
    for base, reader in enumerate(("chat", "whole")):
        colour = READER_COLOUR[reader]
        before = arm["before_reread"][reader]
        after = arm["after"][reader]
        x_before, x_after = base - 0.11, base + 0.11
        axis.plot(
            [x_before, x_after],
            [before["share"], after["share"]],
            color=style.REFERENCE,
            linewidth=1.0,
            zorder=1,
        )
        axis.plot(
            [x_before],
            [before["share"]],
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor=colour,
            markeredgewidth=1.4,
            linestyle="none",
            zorder=3,
        )
        axis.plot(
            [x_after],
            [after["share"]],
            marker="o",
            markersize=7,
            color=colour,
            linestyle="none",
            zorder=3,
        )
        # The before count sits above its marker and the after count to the
        # right of its own, so neither reaches the axis or the other reader.
        for x, stage, offset, ha, va in (
            (x_before, before, (0, 9), "center", "bottom"),
            (x_after, after, (10, -2), "left", "center"),
        ):
            axis.annotate(
                f"{stage['flagged']}  {stage['flagged'] / stage['names']:.0%}",
                (x, stage["share"]),
                textcoords="offset points",
                xytext=offset,
                ha=ha,
                va=va,
                fontsize=14,
                color=colour,
            )
    axis.set_xticks([0, 1], [READER_LABEL["chat"], READER_LABEL["whole"]])
    axis.set_xlim(-0.7, 1.95)
    axis.set_ylim(0, 0.95)
    pieces = []
    for reader in ("chat", "whole"):
        measure = arm["paired_reread_to_after"][reader]
        lo, hi = measure["bootstrap_95"]
        pieces.append(
            f"{READER_LABEL[reader]} {measure['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        )
    axis.text(
        0.04,
        0.98,
        "\n".join(pieces),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        color=INTERVAL_TEXT,
        linespacing=1.2,
    )
    axis.set_yticks([0, 0.2, 0.4, 0.6], ["0", "20", "40", "60"])
    axis.set_ylabel("names flagged [%]")
    read = arm["after"]["chat"]["names"]
    axis.set_title(title.format(read=read), fontsize=14, loc="left")


def main() -> int:
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    measured = data["measured"]
    style.use_style()
    figure, (kept, control, causes) = plt.subplots(
        1,
        3,
        figsize=style.CANVAS,
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.35], "wspace": 0.3},
    )

    draw_shift(kept, measured["stays"], "kept names ({read} of 110 read)")
    draw_shift(control, measured["control"], "held-out control ({read})")
    control.set_ylabel("")
    handle_before = kept.plot(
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
    handle_after = kept.plot(
        [],
        [],
        marker="o",
        markersize=7,
        linestyle="none",
        color=style.REFERENCE,
        label="after",
    )[0]
    figure.legend(
        handles=[handle_before, handle_after],
        frameon=False,
        fontsize=14,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.34, -0.02),
    )

    counts = data["counts_by_cause"]
    order = ["rules_text", "detector_allowed_spelling", "reader_context", "real_defect"]
    for row, cause in enumerate(order):
        count = counts[cause]
        _description, fixed_in = CAUSE_LABEL[cause]
        causes.barh(row, count, height=0.55, color=style.SUBJECT, zorder=2)
        causes.text(
            count + 3,
            row,
            f"{count}   {fixed_in}",
            ha="left",
            va="center",
            fontsize=14,
            color=style.SUBJECT,
        )
    causes.set_xlim(0, max(counts[c] for c in order) + 62)
    causes.set_ylim(len(order) - 0.4, -0.6)
    causes.set_yticks([])
    causes.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    causes.set_xlabel("flags raised [count]")
    causes.set_title("every flag, by diagnosed cause", fontsize=14, loc="left")

    for axis in (kept, control, causes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=14)
        axis.xaxis.label.set_size(16)
        axis.yaxis.label.set_size(16)
    causes.spines[["left"]].set_visible(False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    receipt = style.save_figure(figure, FIG_DIR / "flag-causes.svg")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
