"""Draw how far apart the two readers separate the labelled controls.

Reads the committed reading record only, so the figure can be redrawn from the
repository without the run's scratch directory.
"""

from __future__ import annotations

import json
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
CHAT_BAR = 0.1
OLD_BAR = 0.17218027452442722
FLOOR_DEFECTS = 15
FLOOR_ALARMS = 2


def scores(record: dict) -> list[dict]:
    return record["floor_scores"]


def panel_controls(axis, rows: list[dict]) -> None:
    detected = [
        row
        for row in rows
        if row["label"] == "real_defects"
        and row["chat"] is not None
        and row["chat"] >= CHAT_BAR
    ]
    missed = [
        row
        for row in rows
        if row["label"] == "real_defects"
        and (row["chat"] is None or row["chat"] < CHAT_BAR)
    ]
    clean = [row for row in rows if row["label"] != "real_defects"]
    for group, colour, label in (
        (clean, REFERENCE, "conforms"),
        (detected, SUBJECT, "defect, flagged"),
        (missed, MISSED, "defect, missed"),
    ):
        axis.scatter(
            [row["chat"] for row in group],
            [row["decisions"] for row in group],
            s=42,
            color=colour,
            edgecolor="white",
            linewidth=0.6,
            label=label,
            zorder=3,
        )
    for bar, style in ((CHAT_BAR, ":"), (OLD_BAR, "--")):
        axis.axvline(bar, color=REFERENCE, linewidth=1.2, linestyle=style, zorder=1)
    axis.axhline(OLD_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.set_xlim(-0.02, 1.02)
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
    bars = [
        axis.axvline(CHAT_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1),
        axis.axvline(OLD_BAR, color=REFERENCE, linewidth=1.2, linestyle="--", zorder=1),
    ]
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(0, max(row["count"] for row in counts) * 1.1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_yticks([0, 50, 100, 150, 200])
    axis.set_xlabel("chat score")
    axis.set_ylabel(f"names [{total}]")
    axis.annotate(
        "the reader never scores here",
        xy=(0.55, 0.35 * max(row["count"] for row in counts)),
        ha="center",
        color=REFERENCE,
    )
    return bars


def panel_curve(axis, rows: list[dict]) -> None:
    positives = [row for row in rows if row["label"] == "real_defects"]
    negatives = [row for row in rows if row["label"] != "real_defects"]
    grid = sorted(
        {row["chat"] for row in positives + negatives if row["chat"] is not None},
        reverse=True,
    )
    alarms, defects = [], []
    for bar in grid:
        alarms.append(sum(1 for row in negatives if (row["chat"] or 0) >= bar))
        defects.append(sum(1 for row in positives if (row["chat"] or 0) >= bar))
    axis.plot(
        alarms, defects, color=SUBJECT, linewidth=3.0, zorder=3, drawstyle="steps-post"
    )
    axis.axhline(FLOOR_DEFECTS, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    axis.axvline(
        FLOOR_ALARMS + 0.5, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1
    )
    axis.set_xlim(-0.5, len(negatives) + 0.5)
    axis.set_ylim(0, len(positives) + 1.5)
    axis.set_xticks([0, 5, 10])
    axis.set_yticks([0, 5, 10, 15])
    axis.set_xlabel(f"non-defect alarms [{len(negatives)}]")
    axis.set_ylabel(f"real defects flagged [{len(positives)}]")
    axis.annotate(
        f"ceiling {max(defects)} of {len(positives)}",
        xy=(max(alarms), max(defects)),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=SUBJECT,
    )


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
        loc="upper center",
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
