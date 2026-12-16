"""Draw the 32 recorded source paths by whether they read back on their name.

Each folded pair is one row, named in the vocabulary the names themselves use
(first and second local tangential). A path counts as correct when every live
name bound to it is the name the fold split requires. A blocked path is split
by cause: one still bound to the optical-element survivor, whose reversal was
refused, and one held by an exhausted name, which no live name claims. The
counts come from the record's live read-back.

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
ON_SURVIVOR = "#c0392b"
ON_EXHAUSTED = "#7b4fa0"
TEXT = "#1a1a1a"
PAIR_LABELS = {
    2: "first local tangential coordinate\nreversal applied",
    10: "second local tangential width\nreversal refused",
}
EXHAUSTED_HOLDER = "height_of_soft_xray_detector"


def _blocked_cause(row: dict) -> str:
    """Which of the two causes left a path off its required live name."""
    if EXHAUSTED_HOLDER in (row.get("bound_names") or []):
        return "exhausted"
    return "survivor"


def draw(rows: list[dict]):
    use_style()
    figure, axes = plt.subplots(figsize=(14, 5.4))
    figure.subplots_adjust(left=0.24, right=0.97, top=0.78, bottom=0.18)
    pairs = sorted({row["pair"] for row in rows})
    positions = list(range(len(pairs)))
    colours = {
        "correct": REFERENCE,
        "survivor": ON_SURVIVOR,
        "exhausted": ON_EXHAUSTED,
    }
    for position, pair in zip(positions, pairs, strict=True):
        counts = {"correct": 0, "survivor": 0, "exhausted": 0}
        for row in rows:
            if row["pair"] != pair:
                continue
            counts["correct" if row["correct"] else _blocked_cause(row)] += 1
        left = 0
        for segment in ("correct", "survivor", "exhausted"):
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
            for key in ("correct", "survivor", "exhausted")
        ],
        labels=[
            "on its required live name",
            "still on the optical-element survivor (reversal refused)",
            "held by an exhausted name (no live holder)",
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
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
