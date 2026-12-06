"""Draw the three stage drop counts and the blind read of what still drops.

Left: how many paths each stage drops in a fresh draw, before the repair and
after it. Right: on everything the time stage still drops, the share a reader
finds carrying a nameable physical quantity, with its Wilson interval, for the
calibrated metered reader and for the decision seat that fails the labelled
control set. The bound the repair was measured against is drawn as a limit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
BLIND = HERE / "qualification-stages-name-quantities-blind.json"
CLASSIFICATION = HERE / "qualification-stages-name-quantities-classification.json"
OUT = (
    Path(__file__).resolve().parents[3]
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s24"
    / "stage-drops-and-blind-read.svg"
)

STAGES = (
    ("temporal_coordinate", "time axis"),
    ("local_coordinate_frame", "local-frame component"),
    ("configurable_meaning", "process slot"),
)
BOUND = 0.10
LIMIT = "#b8327e"
# Value labels are text, which needs a darker grey than the reference marks.
TEXT = "#4d4d4d"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also write a PNG preview here")
    args = parser.parse_args()

    classification = json.loads(CLASSIFICATION.read_text(encoding="utf-8"))
    blind = json.loads(BLIND.read_text(encoding="utf-8"))

    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7.2))
    figure.subplots_adjust(left=0.21, right=0.975, top=0.90, bottom=0.17, wspace=0.52)

    labels = [name for _, name in STAGES]
    before = [classification["before_counts"].get(key, 0) for key, _ in STAGES]
    after = [classification["stage_drops_after"].get(key, 0) for key, _ in STAGES]
    positions = list(range(len(labels)))
    offset = 0.19
    left.barh(
        [value - offset for value in positions],
        before,
        height=0.34,
        color=REFERENCE,
        label="before",
    )
    left.barh(
        [value + offset for value in positions],
        after,
        height=0.34,
        color=SUBJECT,
        label="after",
    )
    span = max(before)
    for index, (was, now) in enumerate(zip(before, after, strict=True)):
        left.text(was + span * 0.012, index - offset, f"{was}", va="center", color=TEXT)
        left.text(
            now + span * 0.012, index + offset, f"{now}", va="center", color=SUBJECT
        )
    left.set_yticks(positions, labels)
    left.set_ylim(-0.6, len(labels) - 0.4)
    left.set_xlim(0, span * 1.16)
    left.set_xlabel("paths dropped in the fresh draw")
    left.set_title("Stage drops before and after the repair", loc="left")
    left.legend(frameon=False, loc="upper right")

    rows = [
        ("metered reader", blind["pooled_metered_reader"], SUBJECT),
        (
            "decision seat\n(not calibrated\nfor this question)",
            blind["pooled_decider_reader"],
            REFERENCE,
        ),
    ]
    rows = [row for row in rows if row[1].get("share") is not None]
    for index, (_name, reading, colour) in enumerate(rows):
        low, high = reading["wilson_95"]
        right.plot([low * 100, high * 100], [index, index], color=colour, lw=2.4)
        right.plot([reading["share"] * 100], [index], "o", color=colour, ms=9)
        right.text(
            96,
            index,
            f"{reading['share'] * 100:.1f} %",
            va="center",
            ha="right",
            color=TEXT if colour == REFERENCE else colour,
        )
    right.axvline(BOUND * 100, color=LIMIT, ls=":", lw=1.2)
    right.set_yticks(list(range(len(rows))), [row[0] for row in rows])
    right.set_ylim(-0.6, len(rows) - 0.4)
    # A little negative margin keeps the 0 % point and its interval visible
    # clear of the spine.
    right.set_xlim(-8, 100)
    right.set_xlabel(
        "share of the still-dropped paths carrying\n a nameable quantity [%]"
    )
    right.set_title(
        f"Blind read of {blind['pooled_metered_reader']['read']} still-dropped paths",
        loc="left",
    )
    right.legend(
        handles=[Line2D([], [], color=LIMIT, ls=":", label="10 % upper bound")],
        frameon=False,
        loc="lower right",
    )

    save_figure(figure, OUT)
    if args.png:
        save_figure(figure, args.png)
    print(json.dumps({"figure": str(OUT)}))


if __name__ == "__main__":
    main()
