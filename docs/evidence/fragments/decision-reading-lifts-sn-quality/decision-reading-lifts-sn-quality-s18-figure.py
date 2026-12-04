"""Draw the per-rule attribution threshold and the two refine forms' repair rates.

Left: on the labelled development names, the share of conforming names that
draw at least one named rule and the share of breaking names that draw one, as
the attribution threshold sweeps. The chosen threshold is marked. Right: the
share of refined candidates the blind reader still finds breaking a rule, for
the form given the named rules and the form given the bare veto, each with its
Wilson interval, and the paired difference with its bootstrap interval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
CALIBRATION = HERE / "decision-reading-lifts-sn-quality-s18-calibration.json"
SCORE = HERE / "decision-reading-lifts-sn-quality-s18-repair-score.json"
OUT = (
    Path(__file__).resolve().parents[3]
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s18"
    / "threshold-and-repair.svg"
)

NAMED = SUBJECT
BARE = REFERENCE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also write a PNG preview here")
    args = parser.parse_args()

    calibration = json.loads(CALIBRATION.read_text())
    score = json.loads(SCORE.read_text())
    curve = calibration["threshold_choice"]["curve"]
    chosen = calibration["threshold_choice"]["chosen"]

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.42}
    )

    thresholds = [row["threshold"] for row in curve]
    conforming = [row["conforming_flag_rate"] for row in curve]
    attributed = [row["break_attribution_rate"] for row in curve]
    left.plot(thresholds, conforming, color=NAMED, linewidth=3.0, zorder=3)
    left.plot(thresholds, attributed, color=BARE, linewidth=2.6, zorder=2)
    left.scatter(
        [chosen["threshold"]],
        [chosen["conforming_flag_rate"]],
        s=90,
        color=NAMED,
        zorder=4,
        edgecolor="white",
        linewidth=1.2,
    )
    left.text(
        thresholds[-1],
        conforming[-1],
        "conforming names\nwith a named rule",
        color=NAMED,
        fontsize=14,
        ha="right",
        va="bottom",
    )
    left.text(
        thresholds[0],
        attributed[0],
        "breaking names\nwith a named rule",
        color=BARE,
        fontsize=14,
        ha="left",
        va="bottom",
    )
    left.set_xlabel("attribution threshold [probability]")
    left.set_ylabel("share of labelled names")
    left.set_xlim(0.0, 1.0)
    left.set_ylim(0.0, 1.0)
    left.axvline(
        chosen["threshold"], color=REFERENCE, linewidth=1.2, linestyle=":", zorder=0
    )

    forms = score["forms"]
    order = ["named", "bare"]
    labels = {"named": "named rules", "bare": "bare veto"}
    colours = {"named": NAMED, "bare": BARE}
    for index, form in enumerate(order):
        row = forms[form]
        low, high = row["wilson_low"], row["wilson_high"]
        right.errorbar(
            [index],
            [row["break_rate"]],
            yerr=[[row["break_rate"] - low], [high - row["break_rate"]]],
            fmt="o",
            markersize=10,
            color=colours[form],
            capsize=8,
            linewidth=2.6,
            zorder=3,
        )
        right.text(
            index,
            high,
            f"{row['breaks']} of {row['names']}",
            color=colours[form],
            fontsize=14,
            ha="center",
            va="bottom",
        )
    right.set_xticks([0, 1])
    right.set_xticklabels([labels[form] for form in order])
    right.set_ylabel("share still breaking a rule")
    right.set_ylim(0.0, 1.0)
    right.set_xlim(-0.6, 1.6)

    paired = score["paired"]
    right.text(
        0.98,
        0.04,
        (
            f"paired difference (bare − named) {paired['point']:+.3f}\n"
            f"95% interval [{paired['interval_low']:+.3f}, "
            f"{paired['interval_high']:+.3f}] over {paired['names']} names"
        ),
        transform=right.transAxes,
        fontsize=14,
        ha="right",
        va="bottom",
        color="#000000",
    )

    receipt = save_figure(figure, OUT)
    print(json.dumps(receipt, indent=1))
    if args.png:
        figure.savefig(args.png, dpi=200)


if __name__ == "__main__":
    main()
