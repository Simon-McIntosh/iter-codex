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
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.lines import Line2D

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


def contrast_on_white(colour: str | tuple[float, ...]) -> float:
    """Return the WCAG contrast ratio of ``colour`` against white."""
    channels = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in to_rgb(colour)
    ]
    luminance = 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    return 1.05 / (luminance + 0.05)


def _mark_colours(mark):
    if isinstance(mark, Line2D):
        yield mark.get_color()
        if mark.get_marker() not in ("", "None", "none"):
            yield mark.get_markerfacecolor()
            yield mark.get_markeredgecolor()
    else:
        yield mark.get_color()


def assert_marks_readable(figure) -> None:
    """Every colour a visible mark is drawn in must hold the floor on white.

    The check reads the finished figure rather than the palette constants, so a
    row or a label drawn in a colour outside the palette is measured too. A
    white marker fill and near-black rules are structure rather than series ink
    and are skipped.
    """
    ratios: dict[str, float] = {}
    for axis in figure.axes:
        for mark in (*axis.lines, *axis.texts):
            if not mark.get_visible():
                continue
            for colour in _mark_colours(mark):
                red, green, blue, alpha = to_rgba(colour)
                if alpha == 0.0 or (red, green, blue) in {
                    (1.0, 1.0, 1.0),
                    (0.0, 0.0, 0.0),
                }:
                    continue
                ratios[to_hex(colour)] = contrast_on_white(colour)
    weak = sorted((c, r) for c, r in ratios.items() if r < CONTRAST_FLOOR)
    if weak:
        detail = ", ".join(f"{colour} {ratio:.2f}:1" for colour, ratio in weak)
        raise ValueError(
            f"marks below the {CONTRAST_FLOOR:.1f}:1 floor on white: {detail}"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=RECORD)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())

    use_style()
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=CANVAS,
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.85},
    )
    figure.subplots_adjust(left=0.12, right=0.97, top=0.94, bottom=0.14)
    separator = draw_rates(left, record)
    draw_differences(right, record)
    assert_marks_readable(figure)
    # The zero line is left out of ``decoration`` on purpose: ``save_figure``
    # already refuses a label whose box meets a visible line, and a difference
    # label laid over zero is exactly the defect that guard catches.
    print(json.dumps(save_figure(figure, args.out, decoration=(separator,))))


if __name__ == "__main__":
    main()
