"""Draw how far apart the two readers separate the labelled controls.

Reads the committed reading record only, so the figure can be redrawn from the
repository without the run's scratch directory.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

RECORD = (
    Path(__file__).resolve().parents[4]
    / "docs/evidence/fragments/decision-reading-lifts-sn-quality"
    / "both-readers-calibrated.json"
)
OUT = (
    Path(__file__).resolve().parents[4]
    / "docs/figures/decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s26"
    / "floor-separation.svg"
)

MISSED = "#b03a2e"
TEXT = "#1a1a1a"
CHAT_BAR = 0.15
OLD_BAR = 0.17218027452442722
FLOOR_DEFECTS = 15
FLOOR_ALARMS = 2
NO_SCORE_X = -0.07
JITTER_STEP = 0.022


def scores(record: dict) -> list[dict]:
    return record["floor_scores"]


def spread(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Nudge coincident marks apart, so every control is visible.

    Several controls share a chat score, and the conforming ones cluster against
    the left edge. A small fixed offset keeps each mark readable without moving
    a mark far enough to suggest a score it does not have.
    """
    seen: dict[tuple[float, float], int] = {}
    out = []
    for point in points:
        key = (round(point[0], 3), round(point[1], 3))
        index = seen.get(key, 0)
        seen[key] = index + 1
        if index == 0:
            out.append(point)
            continue
        ring = (index + 1) // 2
        angle = (index % 4) * (math.pi / 2) + (ring % 2) * (math.pi / 4)
        out.append(
            (
                point[0] + ring * JITTER_STEP * math.cos(angle),
                point[1] + ring * JITTER_STEP * math.sin(angle),
            )
        )
    return out


def panel_controls(axis, rows: list[dict]) -> None:
    unscored = [row for row in rows if row["chat"] is None]
    scored = [row for row in rows if row["chat"] is not None]
    detected = [
        row
        for row in scored
        if row["label"] == "real_defects" and row["chat"] >= CHAT_BAR
    ]
    missed = [
        row
        for row in scored
        if row["label"] == "real_defects" and row["chat"] < CHAT_BAR
    ]
    clean = [row for row in scored if row["label"] != "real_defects"]
    for group, colour, label in (
        (clean, REFERENCE, "conforms"),
        (detected, SUBJECT, "defect, flagged"),
        (missed, MISSED, "defect, missed"),
    ):
        points = spread([(row["chat"], row["decisions"]) for row in group])
        axis.scatter(
            [x for x, _ in points],
            [y for _, y in points],
            s=42,
            color=colour,
            edgecolor="white",
            linewidth=0.6,
            label=label,
            zorder=3,
        )
    axis.scatter(
        [NO_SCORE_X for _ in unscored],
        [row["decisions"] for row in unscored],
        s=42,
        marker="D",
        facecolor="white",
        edgecolor=MISSED,
        linewidth=1.0,
        label="missed, no chat score",
        zorder=4,
    )
    for bar, style in ((CHAT_BAR, ":"), (OLD_BAR, "--")):
        axis.axvline(bar, color=REFERENCE, linewidth=1.2, linestyle=style, zorder=1)
    axis.axhline(OLD_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.set_xlim(-0.16, 1.02)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_xlabel("chat score")
    axis.set_ylabel("whole-rule score")


def panel_counts(axis, counts: list[dict], total: int) -> list:
    axis.bar(
        [row["probability"] for row in counts],
        [row["count"] for row in counts],
        width=0.045,
        color=REFERENCE,
        zorder=2,
    )
    tallest = max(row["count"] for row in counts)
    low = next(row for row in counts if row["count"] == 1)
    axis.text(
        low["probability"],
        low["count"] + tallest * 0.06,
        "1 name",
        ha="center",
        va="bottom",
        fontsize=12,
        color=TEXT,
        zorder=4,
    )
    bars = [
        axis.axvline(CHAT_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1),
        axis.axvline(OLD_BAR, color=REFERENCE, linewidth=1.2, linestyle="--", zorder=1),
    ]
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(0, tallest * 1.1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_yticks([0, 50, 100, 150, 200])
    axis.set_xlabel("chat score")
    axis.set_ylabel(f"names [{total}]")
    axis.annotate(
        "the reader never scores here",
        xy=(0.58, tallest * 0.75),
        ha="center",
        fontsize=12,
        color=TEXT,
    )
    return bars


def panel_curve(axis, rows: list[dict]) -> None:
    scored = [row for row in rows if row["chat"] is not None]
    positives = [row for row in scored if row["label"] == "real_defects"]
    negatives = [row for row in scored if row["label"] != "real_defects"]
    grid = sorted({row["chat"] for row in scored}, reverse=True)
    alarms, defects = [], []
    for bar in grid:
        alarms.append(sum(1 for row in negatives if row["chat"] >= bar))
        defects.append(sum(1 for row in positives if row["chat"] >= bar))
    axis.plot(
        alarms, defects, color=SUBJECT, linewidth=3.0, zorder=3, drawstyle="steps-post"
    )
    axis.axhline(FLOOR_DEFECTS, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.axvline(
        FLOOR_ALARMS + 0.5, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1
    )
    axis.set_xlim(-0.5, len(negatives) + 0.5)
    axis.set_ylim(0, 18)
    axis.set_xticks([0, 5, 10])
    axis.set_yticks([0, 5, 10, 15])
    axis.set_xlabel(f"non-defect alarms [{len(negatives)}]")
    axis.set_ylabel(f"real defects flagged [{len(positives)}]")


def main() -> int:
    record = json.loads(RECORD.read_text())
    rows = scores(record)
    counts = record["chat_score_counts"]
    use_style()
    figure, axes = plt.subplots(1, 3, figsize=(14, 7.2), layout="constrained")
    panel_controls(axes[0], rows)
    bars = panel_counts(axes[1], counts, record["sample"]["scored"])
    panel_curve(axes[2], rows)
    axes[0].legend(
        loc="lower right",
        frameon=False,
        fontsize=14,
        markerscale=1.4,
        handletextpad=0.2,
        borderpad=0.1,
        labelspacing=0.2,
    )
    save_figure(figure, OUT, decoration=bars)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
