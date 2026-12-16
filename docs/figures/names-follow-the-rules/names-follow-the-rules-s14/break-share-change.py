"""Draw the paired change in break share for the regenerated names and the control.

Reads the section's analysis record, one paired difference per reader and group,
and draws each with its percentile bootstrap interval against a zero line. The
regenerated names are the subject, drawn in the feature colour; the untouched
control names are drawn in grey because the figure exists to show that they did
not move. Every row's label sits in one column to the right of all the
intervals, so none crosses the zero rule, and it prints the interval's bounds,
so an interval of zero width reads as measured and not as missing. The row
names carry the grouping, so there is no legend.

    uv run python docs/figures/names-follow-the-rules/names-follow-the-rules-s14/
        break-share-change.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

ANALYSIS = (
    ROOT / "docs/evidence/fragments/names-follow-the-rules/gap-names-regenerated.json"
)

# Text naming a grey series: darker than the marks, so it reads as body text.
NEUTRAL_TEXT = "#5a5a5a"

ROWS = [
    ("decided", "chat", "regenerated names · chat seat"),
    ("decided", "whole", "regenerated names · whole-rule seat"),
    ("control", "chat", "untouched names · chat seat"),
    ("control", "whole", "untouched names · whole-rule seat"),
]


def main() -> int:
    record = json.loads(ANALYSIS.read_text())
    paired = record["paired"]

    use_style()
    figure, axis = plt.subplots(figsize=CANVAS)
    ys = list(range(len(ROWS)))[::-1]
    paint: list[object] = []

    drawn = []
    for y, (group, reader, label) in zip(ys, ROWS, strict=True):
        row = paired[group][reader]
        drawn.append(
            {
                "y": y,
                "group": group,
                "label": label,
                "value": row["paired_difference"] * 100,
                "low": row["interval_95"][0] * 100,
                "high": row["interval_95"][1] * 100,
                "n": row["n"],
                "before_share": row["before_share"],
                "after_share": row["after_share"],
            }
        )

    zero = axis.axvline(0, color=REFERENCE, linewidth=1.2, linestyle=(0, (2, 2)))
    # Only the zero rule is paint; the whiskers are the data and stay checked.
    paint.append(zero)
    label_x = max(max(item["high"], item["value"]) for item in drawn) + 4
    for item in drawn:
        y, group, value = item["y"], item["group"], item["value"]
        low, high = item["low"], item["high"]
        colour = SUBJECT if group == "decided" else REFERENCE
        axis.plot(
            [low, high],
            [y, y],
            color=colour,
            linewidth=2.6,
            solid_capstyle="round",
        )
        axis.plot([value], [y], marker="o", markersize=9, color=colour, zorder=3)
        axis.annotate(
            f"{value:+.1f} pp  [{low:+.1f}, {high:+.1f}]  (n={item['n']})\n"
            f"{item['before_share']:.0%} → {item['after_share']:.0%} break",
            xy=(label_x, y),
            va="center",
            fontsize=14,
            color=SUBJECT if group == "decided" else NEUTRAL_TEXT,
        )

    axis.set_yticks(ys)
    axis.set_yticklabels([item["label"] for item in drawn])
    axis.set_ylim(-0.7, len(ROWS) - 0.3)
    axis.set_xlabel("change in share read as breaking a rule [percentage points]")
    # Limits leave room at the right for the direct labels, and stop at round
    # values the tick locator can label inside the canvas.
    lo = min(min(item["low"], item["value"]) for item in drawn)
    hi = max(max(item["high"], item["value"]) for item in drawn)
    axis.set_xlim(lo - 12, hi + 58)
    # Ticks are named explicitly so none is placed outside the view, which the
    # export check counts as clipped text.
    step = 20
    first = int((lo - 12) // step + 1) * step
    last = int(hi // step + 1) * step
    axis.set_xticks(list(range(first, last + 1, step)))

    figure.tight_layout()
    out = Path(__file__).with_suffix(".svg")
    receipt = save_figure(figure, out, decoration=paint)
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
