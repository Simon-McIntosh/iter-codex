"""Draw the pass's two figures from the measured record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from iter_codex.plotting.style import (
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

GREY = REFERENCE
FEATURE = SUBJECT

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


def fig_share(record: dict, out: Path) -> None:
    use_style()
    fig, ax = plt.subplots(figsize=CANVAS)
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
    upper = widest * 100 + 13.0
    ax.set_xlim(0, upper)
    ax.set_xticks(range(0, int(upper) // 5 * 5 + 1, 5))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    save_figure(fig, out)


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
    lower, upper = axis.get_xlim()
    axis.set_xticks([tick for tick in axis.get_xticks() if lower <= tick <= upper])
    axis.set_xlabel("paired change in break share [percentage points]")


def fig_paired(record: dict, out: Path) -> None:
    use_style()
    paired = record["paired_difference"]
    panels = (
        ("whole catalog", "all_names", GREY, 0.12),
        ("names repaired", "repaired_names", FEATURE, 5.0),
        ("control: untouched names", "untouched_names", GREY, 0.30),
    )
    fig = plt.figure(figsize=CANVAS, layout="constrained")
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
    save_figure(fig, out)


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
