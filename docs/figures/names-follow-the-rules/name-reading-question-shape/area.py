"""Draw per-model detection-curve areas for the question arms."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

ARMS = ("A", "B", "C", "D", "E")


def model_label(model: str) -> str:
    provider = model.split("/", maxsplit=1)[0]
    return {
        "perplexity": "Perplexity",
        "nace-ai": "Drex",
        "microsoft": "Microsoft",
    }.get(provider, provider)


def draw(report: dict, output: Path) -> dict:
    use_style()
    figure, axes = plt.subplots(1, 3, figsize=CANVAS, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.79, wspace=0.18)
    for axis, model in zip(axes, report["models_order"], strict=True):
        areas = [report["models"][model][arm]["auc"] for arm in ARMS]
        values = [area["value"] for area in areas]
        lower = [area["value"] - area["bootstrap_95"][0] for area in areas]
        upper = [area["bootstrap_95"][1] - area["value"] for area in areas]
        for index, arm in enumerate(ARMS):
            axis.errorbar(
                index,
                values[index],
                yerr=[[lower[index]], [upper[index]]],
                fmt="o",
                color=REFERENCE if arm == "A" else SUBJECT,
                markersize=7,
                linewidth=1.2,
                capsize=3,
                zorder=3,
            )
        axis.set_xticks(range(len(ARMS)), ARMS)
        axis.set_ylim(0.3, 1.02)
        axis.text(0.0, 1.1, model_label(model), transform=axis.transAxes, fontsize=14)
    figure.supxlabel("question arm", fontsize=16)
    figure.supylabel("detection-curve area", fontsize=16)
    receipt = save_figure(figure, output)
    plt.close(figure)
    print(json.dumps(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text()), args.output)


if __name__ == "__main__":
    main()
