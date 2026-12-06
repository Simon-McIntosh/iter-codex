"""Draw where the vocabulary-gap paths end, before and after the words exist.

Left: the 74 paths whose upstream decision adds or reuses a token, composed on
the previous grammar pin and on the release that carries the new vocabulary,
each arm split into named / remaining gap / refusal. Right: the blind break
rate of the names the new pin composed, with its 95% Wilson interval against
the 0.20 bound set for freshly composed names.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, save_figure, use_style

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
RECORD = HERE / "gap-paths-named-on-new-vocabulary.json"
OUT_DIR = (
    REPO_ROOT
    / "docs/figures/decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s25"
)
OUT = OUT_DIR / "gap-paths.svg"

NAMED = "#2e8b57"
GAP = "#c65a12"
REFUSED = REFERENCE
INK = "#1d1d1d"
GREY_TEXT = "#6a6a6a"
BOUND = 0.20
OVER = "#c0392b"


def counts(arm: dict, total: int) -> list[tuple[str, int, str]]:
    named = arm["counts"].get("named", 0)
    gap = arm["counts"].get("vocabulary", 0)
    refused = arm["counts"].get("refused", 0)
    other = total - named - gap - refused
    rows = [("named", named, NAMED)]
    if gap:
        rows.append(("remaining gap", gap, GAP))
    if refused:
        rows.append(("refusal", refused, REFUSED))
    if other:
        rows.append(("unclassified", other, INK))
    return rows


def draw(record: dict) -> None:
    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS, width_ratios=(1.5, 1))
    figure.set_size_inches(*CANVAS)

    total = record["recomposed"]["paths"]
    arms = [
        (
            "previous pin",
            record["recomposed"]["old_arm"],
        ),
        (f"release\n{record['grammar_release']}", record["recomposed"]["new_arm"]),
    ]
    ys = [1.0, 0.0]
    for y, (_label, arm) in zip(ys, arms, strict=True):
        start = 0
        for _name, value, colour in counts(arm, total):
            if value:
                left.barh(
                    y,
                    value,
                    left=start,
                    height=0.42,
                    color=colour,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
                # A one-path segment is too narrow to carry a legible label;
                # its count is in the table beside the figure.
                if value >= 5:
                    left.text(
                        start + value / 2,
                        y,
                        str(value),
                        ha="center",
                        va="center",
                        fontsize=14,
                        color="white" if colour != REFERENCE else INK,
                        zorder=4,
                    )
            start += value
    left.set_yticks(ys)
    left.set_yticklabels([label for label, _ in arms])
    left.set_xlim(0, total)
    left.set_xlabel(f"paths recomposed (of {total})")
    for side in ("top", "right"):
        left.spines[side].set_visible(False)

    series: dict[str, str] = {}
    for _label, arm in arms:
        for name, _value, colour in counts(arm, total):
            series.setdefault(name, colour)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in series.values()]
    labels = list(series)
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        fontsize=14,
        bbox_to_anchor=(0.5, 1.02),
    )

    reading = record["reading"]
    rate = reading["rate"] or 0.0
    low, high = reading["wilson_95"] or (0.0, 0.0)
    colour = OVER if high > BOUND else NAMED
    right.barh(0, rate, height=0.4, color=colour, zorder=3)
    right.plot([low, high], [0, 0], color=INK, lw=1.2, zorder=4)
    for x in (low, high):
        right.plot([x, x], [-0.11, 0.11], color=INK, lw=1.2, zorder=4)
    right.axvline(BOUND, color=REFERENCE, lw=1.2, ls=":", zorder=2)
    right.set_yticks([0])
    right.set_yticklabels([f"{reading['read']} names read"])
    right.set_xlim(0, 0.6)
    right.set_ylim(-0.45, 0.55)
    right.set_xlabel("break rate (dotted: 0.20 bound)")
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    right.text(
        rate, 0.25, f"{rate:.1%}", ha="center", va="bottom", fontsize=14, color=colour
    )

    save_figure(figure, OUT)
    print(json.dumps({"path": str(OUT), "rate": rate, "wilson": [low, high]}))


if __name__ == "__main__":
    draw(json.loads(RECORD.read_text()))
