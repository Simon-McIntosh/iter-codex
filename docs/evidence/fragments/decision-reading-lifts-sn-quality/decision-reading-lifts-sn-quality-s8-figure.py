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
    for axis, field, colour in (
        (left, "dangling", DANGLING_COLOUR),
        (right, "mentions", SUBJECT),
    ):
        counts = [row[field] for row in rows]
        top = max(counts) if any(counts) else 1
        bars = axis.barh(y, counts, height=0.72, color=colour, edgecolor="none", zorder=2)
        for bar, count in zip(bars, counts, strict=True):
            if count:
                axis.text(
                    bar.get_width() + top * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{count:,}",
                    va="center",
                    ha="left",
                    fontsize=LABEL_SIZE,
                    color=colour,
                    zorder=3,
                )
        axis.set_xlim(0, top * 1.16)
        axis.set_xlabel(
            "dangling links" if field == "dangling" else "prose mentions not linked"
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="y", length=0)

    left.set_yticks(y, [row["domain"] for row in rows])
    left.invert_yaxis()
    figure.subplots_adjust(left=0.245, right=0.962, top=0.99, bottom=0.085)
    figure.text(
        0.01,
        0.004,
        "dangling: name: targets the live graph no longer carries, all resolving to a "
        "refined successor  ·  missing: prose mentions of another live quantity left unlinked",
        fontsize=LABEL_SIZE,
        color="#444444",
        ha="left",
        va="bottom",
    )
    print(json.dumps(save_figure(figure, OUT), indent=2))


if __name__ == "__main__":
    main()