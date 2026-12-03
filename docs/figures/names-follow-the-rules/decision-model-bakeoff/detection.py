"""Draw each measured model's detection curve from the committed report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)


def draw(report, output):
    use_style()
    figure, axes = plt.subplots(2, 4, figsize=CANVAS, sharex=True, sharey=True)
    figure.subplots_adjust(
        left=0.085, right=0.985, bottom=0.12, top=0.83, hspace=0.45, wspace=0.22
    )
    point = report["current_reader"]["fixed_operating_point"]
    labels = (
        "Jev",
        "Gemini",
        "GPT-6 Luna",
        "Liquid",
        "Perplexity",
        "Drex",
        "Bison",
        "Microsoft",
    )
    for axis, (_model, result), label in zip(
        axes.flat, report["models"].items(), labels, strict=True
    ):
        excluded = result["refusals_excluded"]["curve"]
        axis.plot(
            excluded["false_alarm"],
            excluded["detection"],
            color=SUBJECT,
            linewidth=2.6,
            linestyle="--",
            zorder=2,
        )
        curve = result["curve"]
        axis.plot(
            curve["false_alarm"],
            curve["detection"],
            color=SUBJECT,
            linewidth=3,
            zorder=3,
        )
        axis.plot(
            point["false_alarm"]["rate"],
            point["detection"]["rate"],
            "o",
            color=REFERENCE,
            markersize=7,
            zorder=4,
        )
        axis.set_xlim(-0.025, 1.025)
        axis.set_ylim(-0.025, 1.025)
        axis.set_xticks([0, 0.5, 1], ["0", "50", "100"])
        axis.set_yticks([0, 0.5, 1], ["0", "50", "100"])
        axis.text(0.0, 1.06, label, transform=axis.transAxes, fontsize=14)
    figure.supxlabel("false alarms [% of conforming names]", fontsize=16)
    figure.supylabel("detection [% of broken names]", fontsize=16)
    figure.legend(
        handles=[
            Line2D([], [], color=SUBJECT, linewidth=3, label="refusals unflagged"),
            Line2D(
                [],
                [],
                color=SUBJECT,
                linewidth=2.6,
                linestyle="--",
                label="refusals excluded",
            ),
            Line2D(
                [],
                [],
                color=REFERENCE,
                marker="o",
                linestyle="none",
                label="current reader",
            ),
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )
    receipt = save_figure(figure, output)
    print(json.dumps(receipt))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text()), args.output)


if __name__ == "__main__":
    main()
