"""Draw the 32 recorded source paths before the split and after both reversals.

Each folded pair is two rows, named in the vocabulary the names themselves use
(first and second local tangential): how its source paths were bound before
any repair, and how they read back after both reversals. A path is on its own
name when every live name bound to it is the name its locus calls for: the
aperture name for an aperture path, the detector name for a detector path, the
optical-element name for an optical-element path. Before the repair most paths
of each pair sat on the optical-element name whatever their locus. The counts
come from the record's per-path before and after bindings, so a path that did
not reach its own name would be drawn and labelled as such.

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
WRONG = "#c0392b"
TEXT = "#1a1a1a"
PAIR_LABELS = {
    2: "first local tangential coordinate",
    10: "second local tangential width",
}
STATES = (("before", "before the repair"), ("after", "after both reversals"))


def _on_own_name(row: dict, state: str) -> bool:
    """Whether every live name bound to the path is the one its locus calls for."""
    names = set(row.get(f"{state}_live_names") or [])
    return names == {row["expected_name"]}


def draw(rows: list[dict]):
    use_style()
    figure, axes = plt.subplots(figsize=(14, 7.2))
    figure.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.14)
    pairs = sorted({row["pair"] for row in rows})
    colours = {True: REFERENCE, False: WRONG}
    ticks, labels = [], []
    position = 0.0
    for pair in pairs:
        members = [row for row in rows if row["pair"] == pair]
        for state, state_label in STATES:
            counts = {True: 0, False: 0}
            for row in members:
                counts[_on_own_name(row, state)] += 1
            left = 0
            for own in (True, False):
                width = counts[own]
                if not width:
                    continue
                axes.barh(position, width, left=left, color=colours[own], height=0.5)
                axes.text(
                    left + width / 2,
                    position - 0.3,
                    str(width),
                    ha="center",
                    va="bottom",
                    fontsize=14,
                    color=TEXT,
                )
                left += width
            ticks.append(position)
            labels.append(f"{PAIR_LABELS[pair]}\n{state_label}")
            position += 1.0
        position += 0.6
    axes.set_yticks(ticks, labels)
    axes.invert_yaxis()
    axes.set_xlim(0, 19)
    axes.set_xticks(range(0, 20, 4))
    axes.set_xlabel("recorded source paths [count]")
    figure.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=colours[key]) for key in (True, False)
        ],
        labels=[
            "on the name its own locus calls for",
            "on another locus's name",
        ],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        fontsize=14,
    )
    return figure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    figure = draw(record["rows"])
    save_figure(figure, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
