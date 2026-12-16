"""Draw the 32 recorded source paths by how they read back after both reversals.

Each folded pair is one row, named in the vocabulary the names themselves use
(first and second local tangential). A path counts as correct when every live
name bound to it is the name the fold split requires. Two paths of the second
pair were kept rather than restored: the reversal left them on the detector
name that a later supersede gave them, so they are drawn apart from the paths
that returned to the aperture name. The counts come from the record's live
read-back.

    uv run python docs/figures/names-follow-the-rules/\
names-follow-the-rules-s16/readback_outcome.py --out <svg>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    REFERENCE,
    save_figure,
    use_style,
)

RECORD = (
    REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules/locus-folds-split.json"
)
KEPT = "#2e8b57"
TEXT = "#1a1a1a"
PAIR_LABELS = {
    2: "first local tangential coordinate\nreversal applied",
    10: "second local tangential width\nreversal applied",
}
DETECTOR_NAME = "second_local_tangential_width_of_detector"


def _segment(row: dict) -> str:
    """Which bar segment a path belongs to."""
    if not row["correct"]:
        return "blocked"
    if DETECTOR_NAME in (row.get("bound_names") or []):
        return "kept"
    return "correct"


def draw(rows: list[dict]):
    use_style()
    figure, axes = plt.subplots(figsize=(14, 5.4))
    figure.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.18)
    pairs = sorted({row["pair"] for row in rows})
    positions = list(range(len(pairs)))
    colours = {"correct": REFERENCE, "kept": KEPT, "blocked": "#c0392b"}
    for position, pair in zip(positions, pairs, strict=True):
        counts = {"correct": 0, "kept": 0, "blocked": 0}
        for row in rows:
            if row["pair"] == pair:
                counts[_segment(row)] += 1
        left = 0
        for segment in ("correct", "blocked", "kept"):
            width = counts[segment]
            if not width:
                continue
            axes.barh(position, width, left=left, color=colours[segment], height=0.46)
            axes.text(
                left + width / 2,
                position - 0.34,
                str(width),
                ha="center",
                va="bottom",
                fontsize=14,
                color=TEXT,
            )
            left += width
    axes.set_yticks(positions, [PAIR_LABELS[pair] for pair in pairs])
    axes.invert_yaxis()
    axes.set_xlim(0, 19)
    axes.set_xticks(range(0, 20, 4))
    axes.set_xlabel("recorded source paths [count]")
    figure.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=colours[key])
            for key in ("correct", "kept")
        ],
        labels=[
            "on its required live name",
            f"kept on {DETECTOR_NAME}",
        ],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        fontsize=13,
    )
    return figure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    figure = draw(record["readback"]["rows"])
    save_figure(figure, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())