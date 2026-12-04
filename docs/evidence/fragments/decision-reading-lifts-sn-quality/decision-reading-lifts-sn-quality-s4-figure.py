"""Draw the name-definition hold measured against the whole-rule reader.

Left: detection curves over the settled blind-reader labels. The current
five-class seat's verdict is one operating point, so its curve is the two
segments through that point. The reader returns a probability, so its curve is
the full trace, with its two refusals drawn as never-flagged. Right: each arm's
detection-curve area with its bootstrap interval, and the paired difference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
RECORD = HERE / "decision-reading-lifts-sn-quality-s4.json"
POPULATION = HERE / "decision-reading-lifts-sn-quality-s4-population.json"
READER = HERE / "decision-reading-lifts-sn-quality-s4-reader.json"
OUT = (
    Path(__file__).resolve().parents[3]
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s4"
    / "reader-versus-name-definition-seat.svg"
)

READER_COLOUR = SUBJECT
SEAT_COLOUR = REFERENCE


def curve(labels: list[int], scores: list[float]) -> tuple[list[float], list[float]]:
    """False-alarm and detection rates as the threshold sweeps down."""

    positives = sum(labels)
    negatives = len(labels) - positives
    thresholds = sorted(set(scores), reverse=True)
    xs = [0.0]
    ys = [0.0]
    for threshold in thresholds:
        flags = [score >= threshold for score in scores]
        tp = sum(
            1 for label, flag in zip(labels, flags, strict=True) if label == 1 and flag
        )
        fp = sum(
            1 for label, flag in zip(labels, flags, strict=True) if label == 0 and flag
        )
        xs.append(fp / negatives)
        ys.append(tp / positives)
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--population",
        type=Path,
        default=POPULATION,
        help="population record; rebuild it with the measure script's population mode",
    )
    parser.add_argument("--png", type=Path, help="also write a PNG preview here")
    args = parser.parse_args()

    record = json.loads(RECORD.read_text())
    population = json.loads(args.population.read_text())
    reader = json.loads(READER.read_text())

    names = [item["name"] for item in population["items"]]
    labels = [item["label"] for item in population["items"]]
    reader_scores = [
        -1.0 if reader["probabilities"][name] is None else reader["probabilities"][name]
        for name in names
    ]
    seat_scores = [
        1.0 if item["stored_current_verdict"] == "flag" else 0.0
        for item in population["items"]
    ]

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.55}
    )

    reader_x, reader_y = curve(labels, reader_scores)
    left.plot(
        reader_x,
        reader_y,
        color=READER_COLOUR,
        linewidth=3.0,
        zorder=3,
        label="whole-rule reader",
    )
    seat_x, seat_y = curve(labels, seat_scores)
    left.step(
        seat_x,
        seat_y,
        where="post",
        color=SEAT_COLOUR,
        linewidth=2.6,
        zorder=2,
        label="name-definition seat",
    )

    seat_point = record["matched_false_alarms"]["current_chat_seat"]
    reader_point = record["matched_false_alarms"]["measured_whole_rule_reader"]
    left.scatter(
        [seat_point["false_alarm"]["rate"]],
        [seat_point["recall"]["rate"]],
        s=90,
        color=SEAT_COLOUR,
        zorder=4,
        edgecolor="white",
        linewidth=1.2,
    )
    left.scatter(
        [reader_point["false_alarm"]["rate"]],
        [reader_point["recall"]["rate"]],
        s=90,
        color=READER_COLOUR,
        zorder=4,
        edgecolor="white",
        linewidth=1.2,
    )
    left.set_xlabel("false-alarm rate")
    left.set_ylabel("detection rate")
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)
    left.legend(frameon=False, loc="lower right", fontsize=14)

    # Right panel: areas and the paired difference on one scale.
    rows = [
        (
            "name-definition seat",
            record["arms"]["current-chat-seat"]["area"],
            SEAT_COLOUR,
        ),
        (
            "whole-rule reader",
            record["arms"]["measured-whole-rule-reader"]["area"],
            READER_COLOUR,
        ),
    ]
    for y, (_, area, colour) in enumerate(rows):
        right.plot(area["bootstrap_95"], [y, y], color=colour, linewidth=2.6, zorder=2)
        right.scatter([area["value"]], [y], s=90, color=colour, zorder=3)
        right.text(
            area["bootstrap_95"][1] + 0.03,
            y,
            f"{area['value']:.3f}",
            va="center",
            ha="left",
            fontsize=13,
            color=colour,
        )

    difference = record["decision"]
    right.plot(
        difference["interval"], [2, 2], color=SEAT_COLOUR, linewidth=2.6, zorder=2
    )
    right.scatter([difference["difference"]], [2], s=90, color=SEAT_COLOUR, zorder=3)
    right.text(
        difference["interval"][1] + 0.03,
        2,
        f"{difference['difference']:+.3f}",
        va="center",
        ha="left",
        fontsize=13,
        color="#000000",
    )
    zero_line = right.axvline(
        0.0, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1
    )
    right.set_yticks([0, 1, 2])
    right.set_yticklabels(["seat", "reader", "difference"])
    right.set_ylim(-0.6, 2.6)
    right.set_xlim(-0.34, 1.02)
    right.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    right.set_xlabel("detection-curve area")

    print(json.dumps(save_figure(figure, OUT, decoration=(zero_line,)), indent=2))
    if args.png:
        print(
            json.dumps(save_figure(figure, args.png, decoration=(zero_line,)), indent=2)
        )


if __name__ == "__main__":
    main()
