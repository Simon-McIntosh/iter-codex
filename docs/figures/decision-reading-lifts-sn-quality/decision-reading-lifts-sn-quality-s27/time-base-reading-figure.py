"""Draw what the catalog keeps on the shared time name and what the reader found.

Left: every DD 4.1.1 temporal record (unit ``s``), split by leaf spelling, into
the paths bound to the one shared ``time`` name and the paths passed as time
quantities. Right: the two error directions of the blind read on a fresh draw,
each as its Wilson 95% interval against the 10% bound the design is measured
against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
RECORD = (
    Path(__file__).resolve().parents[3]
    / "evidence"
    / "fragments"
    / "decision-reading-lifts-sn-quality"
    / "time-axes-share-one-name.json"
)
OUT = HERE / "time-base-reading.svg"

BOUND = 0.10
LIMIT = "#b8327e"
TEXT = "#4d4d4d"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also write a PNG preview here")
    args = parser.parse_args()

    record = json.loads(RECORD.read_text(encoding="utf-8"))
    kept = record["catalog"]["kept"]
    borrowed = record["catalog"]["borrowed_time_records_passed_to_composition"]
    leaf_kept = sum(1 for row in kept if row["path"].endswith("/time"))

    # DD 4.1.1 censuses 808 unit-s temporal leaves: 495 spelled "time" and 313
    # spelled otherwise (the record holds the bound and borrowed counts).
    leaf_total = 495
    other_total = 808 - leaf_total
    leaf_bound = leaf_kept
    other_bound = len(kept) - leaf_kept
    other_borrowed = len(borrowed)
    other_quantity = other_total - other_bound - other_borrowed

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    figure.subplots_adjust(left=0.18, right=0.975, top=0.86, bottom=0.16, wspace=0.42)

    rows = [
        ("leaf “time”", [(leaf_bound, SUBJECT), (leaf_total - leaf_bound, REFERENCE)]),
        (
            "other temporal leaves",
            [
                (other_bound, SUBJECT),
                (other_borrowed, "#7f9fb5"),
                (other_quantity, REFERENCE),
            ],
        ),
    ]
    for y, (label, segments) in enumerate(rows):
        start = 0
        for index, (width, colour) in enumerate(segments):
            left.barh(y, width, left=start, height=0.5, color=colour)
            if width >= 40:
                left.text(
                    start + width / 2,
                    y,
                    f"{width}",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="white" if colour == SUBJECT else TEXT,
                )
            elif index == len(segments) - 1:
                left.text(
                    start + width + 6,
                    y,
                    f"{width}",
                    ha="left",
                    va="center",
                    fontsize=14,
                    color=TEXT,
                )
            else:
                left.text(
                    start + width / 2,
                    y - 0.36,
                    f"{width}",
                    ha="center",
                    va="bottom",
                    fontsize=14,
                    color=colour if colour != REFERENCE else TEXT,
                )
            start += width
    left.set_yticks(range(len(rows)))
    left.set_yticklabels([label for label, _ in rows])
    left.set_xlabel("DD 4.1.1 records with unit s [count]")
    left.set_xlim(0, 520)
    left.invert_yaxis()
    left.spines["left"].set_visible(False)
    left.set_axisbelow(True)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=SUBJECT),
        plt.Rectangle((0, 0), 1, 1, color="#7f9fb5"),
        plt.Rectangle((0, 0), 1, 1, color=REFERENCE),
    ]
    figure.legend(
        handles,
        ["bound to the shared time name", "time quantity, taken from another record", "time quantity"],
        loc="lower left",
        bbox_to_anchor=(0.13, 0.925),
        ncol=3,
        frameon=False,
        fontsize=14,
    )

    errors = record["reading"]["errors"]
    directions = [
        ("time base read as quantity", errors["time_base_read_as_quantity"]),
        ("quantity read as time base", errors["quantity_read_as_time_base"]),
    ]
    for y, (label, entry) in enumerate(directions):
        low, high = entry["wilson_95"]
        point = entry["n"] / entry["of"] if entry["of"] else 0.0
        right.plot([low * 100, high * 100], [y, y], color=SUBJECT, linewidth=2.6)
        right.plot([point * 100], [y], marker="o", markersize=9, color=SUBJECT)
        right.text(
            11.4,
            y,
            f"{entry['n']} of {entry['of']}  ·  ≤{high * 100:.1f}%",
            va="center",
            fontsize=14,
            color=TEXT,
        )
    limit = right.axvline(
        BOUND * 100, color=LIMIT, linestyle=(0, (3, 3)), linewidth=1.2
    )
    right.text(
        BOUND * 100 - 0.6,
        -0.62,
        "10% bound",
        ha="right",
        va="bottom",
        fontsize=14,
        color=LIMIT,
    )
    right.set_yticks(range(len(directions)))
    right.set_yticklabels([label for label, _ in directions])
    right.set_xlabel("error rate [%]")
    right.set_xlim(0, 20)
    right.set_ylim(1.4, -0.9)
    right.spines["left"].set_visible(False)

    save_figure(figure, OUT, decoration=[limit])
    if args.png:
        save_figure(figure, args.png, decoration=[limit])
    print(OUT)


if __name__ == "__main__":
    main()