"""Draw the sampled quality rates before and after the repair, and the paired differences.

Left: the name break rate and the description defect rate on the seeded sample,
each with its Wilson 95% interval, before and after the repair. The after name
reading is drawn open because its two readers disagreed above the 15% gate, and
the plan calls such a reading not reliably labelled. Right: the paired
difference in each rate over the whole sample beside the same difference over
the sampled names the repair did not touch, which is the plan's negative
control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from iter_codex.plotting.style import CANVAS, REFERENCE, save_figure, use_style

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
RECORD = HERE / "catalog-repair.json"
OUT = (
    REPO_ROOT
    / "docs/figures/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s20"
    / "sampled-quality-before-and-after.svg"
)

NAME = "#2878a5"
NAME_LIGHT = "#3f86af"
DESCRIPTION = "#2e8b57"
DESCRIPTION_LIGHT = "#3f9168"

CONTRAST_FLOOR = 3.0


def contrast_on_white(colour: str) -> float:
    """Return the WCAG contrast ratio of ``colour`` against white."""
    channels = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in to_rgb(colour)
    ]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return 1.05 / (luminance + 0.05)


def assert_marks_readable() -> None:
    """Every mark that carries a value must hold the contrast floor on white."""
    for colour in (NAME, NAME_LIGHT, DESCRIPTION, DESCRIPTION_LIGHT):
        ratio = contrast_on_white(colour)
        if ratio < CONTRAST_FLOOR:
            raise ValueError(
                f"{colour} is {ratio:.2f}:1 on white, below the {CONTRAST_FLOOR:.1f}:1 floor"
            )


def _bar(axis, value, low, high, row, colour, *, open_marker=False):
    axis.plot(
        [low, high],
        [row, row],
        "-",
        color=colour,
        linewidth=2.6,
        solid_capstyle="butt",
        zorder=2,
    )
    for edge in (low, high):
        axis.plot(
            [edge, edge],
            [row - 0.10, row + 0.10],
            "-",
            color=colour,
            linewidth=1.2,
            zorder=2,
        )
    axis.plot(
        [value],
        [row],
        "o",
        color="white" if open_marker else colour,
        markeredgecolor=colour,
        markeredgewidth=2.2,
        markersize=11,
        zorder=3,
    )


def draw_rates(axis, record: dict):
    names = record["rates"]["name_breaks"]
    descriptions = record["rates"]["description_defects_consensus"]
    rows = [
        (3, names["before"], NAME, "before", False),
        (2, names["after"], NAME, "after", True),
        (1, descriptions["before"], DESCRIPTION, "before", False),
        (0, descriptions["after"], DESCRIPTION, "after", False),
    ]
    for row, rate, colour, label, open_marker in rows:
        _bar(
            axis,
            rate["point"],
            rate["low"],
            rate["high"],
            row,
            colour,
            open_marker=open_marker,
        )
        axis.text(
            rate["high"] + 0.012,
            row,
            f"{label}  {rate['point'] * 100:.1f}%",
            va="center",
            fontsize=14,
            color=colour,
            zorder=4,
        )
    separator = axis.axhline(1.5, color=REFERENCE, linewidth=1.2, zorder=1)
    axis.set_yticks([3, 2, 1, 0])
    axis.set_yticklabels(
        [
            "name breaks\nbefore",
            "name breaks\nafter",
            "description\ndefects before",
            "description\ndefects after",
        ]
    )
    axis.set_ylim(-0.6, 3.6)
    axis.set_xlim(0, 0.44)
    axis.set_xlabel("flagged share of 300 sampled names [%]")
    axis.xaxis.set_major_formatter(lambda value, _pos: f"{value * 100:.0f}")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    return separator


def draw_differences(axis, record: dict):
    named = record["rates"]["name_breaks"]["paired_difference"]
    control = record["negative_control"]
    description = record["rates"]["description_defects_consensus"]["paired_difference"]
    rows = [
        (3, named, NAME, "names, whole sample\n(not reliably\nlabelled)"),
        (
            2,
            control["name_paired_difference"],
            NAME_LIGHT,
            "names, untouched\n(control)",
        ),
        (1, description, DESCRIPTION, "descriptions,\nwhole sample"),
        (
            0,
            control["description_paired_difference"],
            DESCRIPTION_LIGHT,
            "descriptions,\nuntouched (control)",
        ),
    ]
    for row, data, colour, _label in rows:
        _bar(axis, data["point"], data["low"], data["high"], row, colour)
        # A negative interval meets the zero line at its high end, so its
        # label goes beyond the far (low) end, right-aligned; a positive one
        # goes beyond its high end. Either way the text never crosses zero.
        if data["point"] < 0:
            x, align = data["low"] - 0.006, "right"
        else:
            x, align = data["high"] + 0.006, "left"
        axis.text(
            x,
            row,
            f"{data['point'] * 100:+.1f}",
            va="center",
            ha=align,
            fontsize=14,
            color=colour,
            zorder=4,
        )
    zero = axis.axvline(0.0, color=REFERENCE, linewidth=1.2, zorder=1)
    axis.set_yticks([3, 2, 1, 0])
    axis.set_yticklabels([label for _row, _data, _colour, label in rows])
    axis.set_ylim(-0.6, 3.6)
    axis.set_xlim(-0.125, 0.10)
    axis.set_xticks([-0.10, -0.05, 0.0, 0.05, 0.10])
    axis.set_xlabel("after minus before [% points]")
    axis.xaxis.set_major_formatter(
        lambda value, _pos: "0" if value == 0 else f"{value * 100:+.0f}"
    )
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    return zero


def assert_labels_clear_of_zero(figure, axis) -> None:
    """A difference label must not straddle the zero reference line.

    The zero line is paint rather than data, so ``save_figure`` accepts a label
    laid over it. Read the laid-out extents instead: a label whose text box
    spans zero is where a reader loses the sign of the row.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    inverse = axis.transData.inverted()
    for label in axis.texts:
        if not label.get_text().strip():
            continue
        box = label.get_window_extent(renderer=renderer)
        edges = inverse.transform([[box.x0, box.y0], [box.x1, box.y1]])
        low, high = sorted(edge[0] for edge in edges)
        if low < 0.0 < high:
            raise ValueError(
                f"difference label {label.get_text()} spans the zero line: "
                f"[{low:+.4f}, {high:+.4f}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=RECORD)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())

    assert_marks_readable()
    use_style()
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=CANVAS,
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.85},
    )
    figure.subplots_adjust(left=0.12, right=0.97, top=0.94, bottom=0.14)
    separator = draw_rates(left, record)
    zero = draw_differences(right, record)
    assert_labels_clear_of_zero(figure, right)
    print(json.dumps(save_figure(figure, args.out, decoration=(separator, zero))))


if __name__ == "__main__":
    main()
