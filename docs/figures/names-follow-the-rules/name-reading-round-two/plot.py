"""Draw name-reading area and paired-gain intervals from the saved report."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FormatStrFormatter,
    FuncFormatter,
)

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    STYLE,
    SUBJECT,
    save_figure,
    use_style,
)

REPORT_PATH = (
    ROOT / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.json"
)
FIGURE_PATH = Path(__file__).with_name("area-and-gain.svg")
ARM_LABELS = {
    "perplexity/pplx-decider-v1.3:free": "PPLX Decider 1.3",
    "perplexity/pplx-decider-v1.2": "PPLX Decider 1.2",
    "nace-ai/drex-max": "Drex Max",
    "microsoft/microsoft-decision-1.1": "Microsoft Decision 1.1",
    "top_three_average": "Top-three average",
}


def interval_limits(
    report: dict, key: str, field: str, defaults: tuple[float, float]
) -> tuple[float, float]:
    endpoints = [
        float(endpoint)
        for arm in report["arms"].values()
        for endpoint in arm[key][field]
    ]
    lower = min(defaults[0], min(endpoints))
    upper = max(defaults[1], max(endpoints))
    if lower < defaults[0] or upper > defaults[1]:
        padding = (upper - lower) * 0.03
        return lower - padding, upper + padding
    return defaults


def build_figure(report: dict):
    use_style(**{**STYLE, "svg.fonttype": "path"})
    figure, axes = plt.subplots(2, 1, figsize=CANVAS, sharey=True)
    figure.subplots_adjust(left=0.27, right=0.95, bottom=0.11, top=0.98, hspace=0.48)

    arms = report["arms_order"]
    labels = [ARM_LABELS[arm] for arm in arms]
    y_values = list(range(len(arms) - 1, -1, -1))
    for axis, key, field, defaults, locator, formatter, axis_label in (
        (
            axes[0],
            "area",
            "bootstrap_95",
            (0.85, 1.0),
            0.05,
            FormatStrFormatter("%.2f"),
            "Detection-curve area [AUC]",
        ),
        (
            axes[1],
            "paired_gain_over_baseline",
            "paired_bootstrap_95",
            (-0.04, 0.04),
            0.02,
            FuncFormatter(
                lambda value, _: (
                    "0.00" if abs(value) < 1e-12 else f"{value:+.2f}".replace("-", "−")
                )
            ),
            "Paired AUC gain [ΔAUC]",
        ),
    ):
        for arm, y in zip(arms, y_values, strict=True):
            result = report["arms"][arm][key]
            low, high = result[field]
            center = result["value"]
            axis.errorbar(
                center,
                y,
                xerr=[[center - low], [high - center]],
                fmt="o",
                color=SUBJECT if arm == "top_three_average" else REFERENCE,
                markersize=7,
                linewidth=2.6,
                capsize=3,
                zorder=3,
            )
        lower, upper = interval_limits(report, key, field, defaults)
        axis.set_xlim(lower, upper)
        first_tick = math.ceil((lower - 1e-10) / locator) * locator
        ticks = []
        tick = first_tick
        while tick <= upper + 1e-10:
            ticks.append(round(tick, 10))
            tick += locator
        axis.set_xticks(ticks)
        axis.xaxis.set_major_formatter(formatter)
        axis.set_yticks(y_values, labels)
        axis.set_ylim(-0.5, len(arms) - 0.5)
        axis.set_xlabel(axis_label)

    axes[1].axvline(0.0, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    return figure, axes


def draw(report: dict, output: Path, preview: Path | None = None) -> list[dict]:
    figure, _ = build_figure(report)
    receipts = [save_figure(figure, output)]
    if preview is not None:
        receipts.append(save_figure(figure, preview))
    plt.close(figure)
    print(json.dumps(receipts))
    return receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--output", type=Path, default=FIGURE_PATH)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text(encoding="utf-8")), args.output, args.preview)


if __name__ == "__main__":
    main()
