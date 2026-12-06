"""Draw the per-domain count of dangling and missing ``name:`` links.

Dangling links are ``name:`` targets the live graph no longer carries (each
resolves to a refined successor). Missing links are prose mentions of another
live catalog quantity that the text does not link. One row per physics domain,
domains ordered by the number of prose mentions found in their documentation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from iter_codex.plotting.style import SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
RECORD = HERE / "decision-reading-lifts-sn-quality-s8.json"
OUT = (
    Path(__file__).resolve().parents[3]
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s8"
    / "per-domain-link-gaps.svg"
)

DANGLING_COLOUR = "#2e8b57"
DOCUMENTATION_COLOUR = SUBJECT
DESCRIPTION_COLOUR = "#7b52a8"
LABEL_SIZE = 11
AXIS_LABEL_SIZE = 13
CANVAS = (14, 11)


def main() -> None:
    record = json.loads(RECORD.read_text())
    rows = [row for row in record["by_domain"] if row["mentions"] or row["dangling"]]
    rows.sort(key=lambda row: (row["mentions"], row["dangling"], row["domain"]))

    use_style(
        **{
            "font.size": LABEL_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": LABEL_SIZE,
            "ytick.labelsize": LABEL_SIZE,
        }
    )
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=CANVAS,
        sharey=True,
        gridspec_kw={"width_ratios": [1, 2.2], "wspace": 0.06},
    )

    y = list(range(len(rows)))

    dangling_counts = [row["dangling"] for row in rows]
    dangling_top = max(dangling_counts) if any(dangling_counts) else 1
    bars = left.barh(
        y,
        dangling_counts,
        height=0.72,
        color=DANGLING_COLOUR,
        edgecolor="none",
        zorder=2,
    )
    for bar, count in zip(bars, dangling_counts, strict=True):
        if count:
            left.text(
                bar.get_width() + dangling_top * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{count:,}",
                va="center",
                ha="left",
                fontsize=LABEL_SIZE,
                color=DANGLING_COLOUR,
                zorder=3,
            )
    left.set_xlim(0, dangling_top * 1.18)
    left.set_xlabel("dangling links")

    documentation_counts = [row["documentation_mentions"] for row in rows]
    description_counts = [row["description_mentions"] for row in rows]
    totals = [
        a + b for a, b in zip(documentation_counts, description_counts, strict=True)
    ]
    mentions_top = max(totals) if any(totals) else 1
    right.barh(
        y,
        documentation_counts,
        height=0.72,
        color=DOCUMENTATION_COLOUR,
        edgecolor="none",
        zorder=2,
    )
    right.barh(
        y,
        description_counts,
        left=documentation_counts,
        height=0.72,
        color=DESCRIPTION_COLOUR,
        edgecolor="none",
        zorder=2,
    )
    for row_index, total in zip(y, totals, strict=True):
        if total:
            right.text(
                total + mentions_top * 0.015,
                row_index,
                f"{total:,}",
                va="center",
                ha="left",
                fontsize=LABEL_SIZE,
                color=DOCUMENTATION_COLOUR,
                zorder=3,
            )
    right.set_xlim(0, mentions_top * 1.24)
    right.set_xlabel("prose mentions not linked")

    for axis in (left, right):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="y", length=0)

    left.set_yticks(y, [row["domain"] for row in rows])
    left.invert_yaxis()
    figure.legend(
        handles=[
            Patch(color=DANGLING_COLOUR, label="dangling links"),
            Patch(color=DOCUMENTATION_COLOUR, label="mentions in documentation"),
            Patch(color=DESCRIPTION_COLOUR, label="mentions in descriptions"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=LABEL_SIZE,
        bbox_to_anchor=(0.5, 0.995),
    )
    figure.subplots_adjust(left=0.245, right=0.945, top=0.955, bottom=0.115)
    figure.text(
        0.01,
        0.036,
        "dangling: name: targets the graph no longer carries, each resolving to a "
        "refined successor",
        fontsize=LABEL_SIZE,
        color="#444444",
        ha="left",
        va="bottom",
    )
    figure.text(
        0.01,
        0.004,
        "missing: prose mentions of another live quantity left unlinked, in its "
        "documentation or its description",
        fontsize=LABEL_SIZE,
        color="#444444",
        ha="left",
        va="bottom",
    )
    print(json.dumps(save_figure(figure, OUT), indent=2))


if __name__ == "__main__":
    main()
