"""Draw the pass's two figures from the measured record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text
from matplotlib.gridspec import GridSpec

STYLE = Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle"
GREY = "#929292"
FEATURE = "#3a6fb0"
TEXT = "#1b1b1b"

WIDTH_IN = 31.1 / 2.54
HEIGHT_IN = 16.0 / 2.54

READERS = [
    ("chat", "chat reader"),
    ("whole", "whole-rule reader"),
    ("string", "rules reader"),
]
PAIRED_READERS = [
    ("either_reader", "either reader (pooled)"),
    ("chat", "chat reader"),
    ("whole", "whole-rule reader"),
]


def apply_style() -> None:
    if STYLE.exists():
        plt.style.use(str(STYLE))
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
        }
    )


def text_problem(fig) -> str:
    """Return a complaint when text leaves the canvas or two labels collide.

    A tick label whose tick lies outside the visible limits is not drawn, so it
    is not a collision candidate.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = fig.get_size_inches()[0] * fig.dpi
    height = fig.get_size_inches()[1] * fig.dpi
    hidden = set()
    for axis in fig.axes:
        low_x, high_x = sorted(axis.get_xlim())
        low_y, high_y = sorted(axis.get_ylim())
        for tick_label in axis.get_xticklabels():
            position = tick_label.get_position()[0]
            if position < low_x or position > high_x:
                hidden.add(id(tick_label))
        for tick_label in axis.get_yticklabels():
            position = tick_label.get_position()[1]
            if position < low_y or position > high_y:
                hidden.add(id(tick_label))
    boxes = []
    problems = []
    for artist in fig.findobj(matplotlib.text.Text):
        if not artist.get_visible() or id(artist) in hidden:
            continue
        label = artist.get_text().strip()
        if not label:
            continue
        box = artist.get_window_extent(renderer=renderer)
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > width + 0.5
            or box.y1 > height + 0.5
        ):
            problems.append(label + " leaves the canvas")
        boxes.append((label, box))
    for index in range(len(boxes)):
        first_label, first_box = boxes[index]
        for second_label, second_box in boxes[index + 1 :]:
            if first_box.overlaps(second_box):
                problems.append(first_label + " overlaps " + second_label)
    return "; ".join(problems)


def save(fig, out: Path) -> None:
    problem = text_problem(fig)
    if problem:
        raise SystemExit(str(out) + ": " + problem)
    fig.savefig(out, format="svg", metadata={"Date": None})
    plt.close(fig)
    print("wrote", out)


def fig_share(record: dict, out: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(WIDTH_IN, HEIGHT_IN))
    ys = list(range(len(READERS)))[::-1]
    for y, (key, _label) in zip(ys, READERS, strict=True):
        before = record["before"][key]
        after = record["after"][key]
        for measure, colour, offset, name in (
            (before, GREY, 0.14, "before"),
            (after, FEATURE, -0.14, "after"),
        ):
            low, high = measure["wilson_95"]
            ax.plot(
                [low * 100, high * 100],
                [y + offset, y + offset],
                color=colour,
                lw=1.4,
                zorder=3,
            )
            ax.plot(
                [low * 100, low * 100],
                [y + offset - 0.05, y + offset + 0.05],
                color=colour,
                lw=1.4,
                zorder=3,
            )
            ax.plot(
                [high * 100, high * 100],
                [y + offset - 0.05, y + offset + 0.05],
                color=colour,
                lw=1.4,
                zorder=3,
            )
            ax.plot(
                [measure["share"] * 100],
                [y + offset],
                "o",
                ms=9,
                color=colour,
                markeredgecolor="white",
                markeredgewidth=1.6,
                zorder=4,
            )
            ax.text(
                high * 100 + 0.4,
                y + offset,
                f"{measure['share'] * 100:.2f}% {name}",
                color=FEATURE if name == "after" else "#5c5c5c",
                va="center",
                ha="left",
                fontsize=11,
            )
    ax.set_yticks(ys)
    ax.set_yticklabels([label for _key, label in READERS])
    ax.set_ylim(-0.75, len(READERS) - 0.25)
    ax.set_xlabel("share of live names that break a rule [%]")
    widest = max(record["after"][key]["wilson_95"][1] for key, _label in READERS)
    ax.set_xlim(0, widest * 100 + 13.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    save(fig, out)


def draw_interval(
    ax, measure: dict, y: float, colour: str, outside: bool = False
) -> None:
    low, high = (value * 100 for value in measure["bootstrap_95"])
    ax.plot([low, high], [y, y], color=colour, lw=2.0, zorder=3)
    for end in (low, high):
        ax.plot([end, end], [y - 0.11, y + 0.11], color=colour, lw=1.6, zorder=3)
    delta = measure["difference"] * 100
    ax.plot(
        [measure["difference"] * 100],
        [y],
        "o",
        ms=9,
        color=colour,
        markeredgecolor="white",
        markeredgewidth=1.6,
        zorder=4,
    )
    if outside:
        anchor, offset, align, valign = (high, y), (7, 0), "left", "center"
    else:
        anchor, offset, align, valign = (delta, y), (0, 9), "center", "bottom"
    ax.annotate(
        f"{delta:+.2f} pp",
        anchor,
        xytext=offset,
        textcoords="offset points",
        color=colour,
        va=valign,
        ha=align,
        fontsize=11,
    )


def paired_panel(axis, table, pad: float) -> None:
    axis.axvline(0, color="#5c5c5c", lw=1.0, ls=":", zorder=1)
    axis.set_yticks([row[0] for row in table])
    axis.set_yticklabels([row[1] for row in table])
    axis.set_ylim(min(row[0] - 0.8 for row in table), 0.8)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    low = min(row[2]["bootstrap_95"][0] * 100 for row in table)
    high = max(row[2]["bootstrap_95"][1] * 100 for row in table)
    axis.set_xlim(low - pad, high + pad)
    axis.set_xlabel("paired change in break share [percentage points]")


def fig_paired(record: dict, out: Path) -> None:
    apply_style()
    paired = record["paired_difference"]
    panels = (
        ("whole catalog", "all_names", GREY, 0.12),
        ("names repaired", "repaired_names", FEATURE, 5.0),
        ("control: untouched names", "untouched_names", GREY, 0.30),
    )
    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN), layout="constrained")
    grid = GridSpec(len(panels), 1, figure=fig)
    for index, (title, key, colour, pad) in enumerate(panels):
        axis = fig.add_subplot(grid[index, 0])
        table = []
        y = 0.0
        for reader_key, reader_label in PAIRED_READERS:
            table.append((y, reader_label, paired[key][reader_key], colour))
            y -= 1.0
        for ypos, _label, measure, row_colour in table:
            draw_interval(axis, measure, ypos, row_colour, key == "untouched_names")
        paired_panel(axis, table, pad)
        axis.set_title(title, loc="left", fontsize=12, pad=8)
    save(fig, out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_share(record, args.out_dir / "break-share.svg")
    fig_paired(record, args.out_dir / "paired-difference.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
