"""Draw the 32 recorded source paths by whether they read back on their name.

Each pair is one row. A path counts as correct when every live name bound to it
is the name the fold split requires; a blocked path is one still bound to an
optical-element identity, or, for the single soft-X-ray detector width, to an
exhausted name. The counts come from the record's live read-back.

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
BLOCKED = "#c0392b"
# The pair label carries both folded names' measured quantity; the row is the
# pair, not the fold change, so this names what the paths measure.
PAIR_LABELS = {
    2: "outline X1 coordinate",
    10: "second tangential width",
}
PAIR_OUTCOME = {
    2: "reversal applied",
    10: "reversal refused",
}


def draw(rows: list[dict]):
    use_style()
    figure, axes = plt.subplots(figsize=(14, 5.4))
    figure.subplots_adjust(left=0.20, right=0.97, top=0.80, bottom=0.18)
    pairs = sorted({row["pair"] for row in rows})
    positions = list(range(len(pairs)))
    for position, pair in zip(positions, pairs, strict=True):
        pair_rows = [row for row in rows if row["pair"] == pair]
        correct = sum(1 for row in pair_rows if row["correct"])
        blocked = len(pair_rows) - correct
        axes.barh(position, correct, color=REFERENCE, height=0.5)
        axes.barh(position, blocked, left=correct, color=BLOCKED, height=0.5)
        axes.text(
            correct / 2,
            position,
            str(correct),
            ha="center",
            va="center",
            fontsize=14,
            color="white",
        )
        label = f"{blocked} blocked" if blocked else "all bound"
        axes.text(
            correct + blocked + 0.35,
            position,
            label,
            va="center",
            fontsize=14,
            color=BLOCKED if blocked else REFERENCE,
        )
    axes.set_yticks(
        positions,
        [f"{PAIR_LABELS[pair]}\n{PAIR_OUTCOME[pair]}" for pair in pairs],
    )
    axes.invert_yaxis()
    axes.set_xlim(0, 20)
    axes.set_xticks(range(0, 21, 4))
    axes.set_xlabel("recorded source paths [count]")
    figure.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=REFERENCE),
            plt.Rectangle((0, 0), 1, 1, color=BLOCKED),
        ],
        labels=["on its required live name", "not on its required live name"],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=14,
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
