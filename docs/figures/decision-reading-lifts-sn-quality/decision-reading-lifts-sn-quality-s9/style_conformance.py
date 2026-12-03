"""Draw the house-style census and the reader's held-out agreement.

The left panel counts the live descriptions the census found non-conforming,
by style rule, separating the three rules one description can break from the
catalog-wide term check for the boundary rule. The right panel shows the
reader's held-out recall and specificity under seed rotation, so each seed
contributes a threshold fitted elsewhere and its own out-of-sample result.

    uv run python docs/figures/decision-reading-lifts-sn-quality/\
decision-reading-lifts-sn-quality-s9/style_conformance.py --out <svg>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

EVIDENCE = REPO_ROOT / "docs/evidence/fragments/decision-reading-lifts-sn-quality"
CENSUS_NAME = "style-census-summary.json"
MEASUREMENT_NAME = "style-measurement-per-item-rules.json"

RULE_LABELS = {
    "HS-1": "HS-1 opening",
    "HS-2": "HS-2 specification",
    "HS-3": "HS-3 term",
    "HS-4": "HS-4 padding",
}


def load() -> tuple[dict, dict]:
    census = json.loads((EVIDENCE / CENSUS_NAME).read_text())
    measurement = json.loads((EVIDENCE / MEASUREMENT_NAME).read_text())
    return census, measurement


def draw(census: dict, measurement: dict):
    use_style()
    figure, (counts, rates) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    figure.subplots_adjust(left=0.17, right=0.97, top=0.82, bottom=0.17, wspace=0.30)

    rules = ["HS-1", "HS-2", "HS-3", "HS-4"]
    values = [
        census["by_rule"][rule]["count"]
        if rule != "HS-3"
        else census["hs3_catalog_check"]["non_conforming_against_name_term"]
        for rule in rules
    ]
    colours = [SUBJECT if rule != "HS-3" else REFERENCE for rule in rules]
    positions = list(range(len(rules)))
    counts.barh(positions, values, color=colours, height=0.55)
    counts.set_yticks(positions, [RULE_LABELS[rule] for rule in rules])
    counts.invert_yaxis()
    counts.set_xlim(0, max(values) * 1.18)
    counts.set_xlabel("non-conforming descriptions [count]")
    for position, value in zip(positions, values, strict=True):
        counts.text(
            value + max(values) * 0.015,
            position,
            str(value),
            va="center",
            fontsize=14,
            color="#333333",
        )
    union = census["non_conforming_union"]
    counts.text(
        0.0,
        1.03,
        f"{union['count']} distinct descriptions of "
        f"{census['population_size']:,} ({100 * union['fraction']:.1f}%)",
        transform=counts.transAxes,
        fontsize=13,
        color="#333333",
        va="bottom",
    )

    arm = measurement["arms"]["sn-prose-adjudicator@medium"]
    rotations = arm["rotations"]
    seeds = [rotation["calibration_seed"] for rotation in rotations]
    x = list(range(len(rotations)))
    recall = [rotation["held_out"]["recall"] for rotation in rotations]
    specificity = [rotation["held_out"]["specificity"] for rotation in rotations]
    for series, colour, label in (
        (recall, SUBJECT, "held-out recall"),
        (specificity, REFERENCE, "held-out specificity"),
    ):
        for index, entry in enumerate(series):
            low, high = entry["wilson_95"]
            rates.plot(
                [index, index],
                [low, high],
                color=colour,
                linewidth=2.2,
                solid_capstyle="butt",
            )
            rates.plot(
                [index],
                [entry["rate"]],
                marker="o",
                markersize=6,
                color=colour,
                linestyle="none",
                label=label if index == 0 else None,
            )
    rates.set_xticks(x, [f"{seed % 100:02d}" for seed in seeds])
    rates.set_xlabel("calibration seed day (December 2026)")
    rates.set_ylim(-0.03, 1.03)
    rates.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    rates.set_ylabel("rate on held-out seeds [1]")
    rates.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=13,
        handlelength=1.4,
        columnspacing=1.2,
        borderaxespad=0.2,
    )

    for axis in (counts, rates):
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    return figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    census, measurement = load()
    figure = draw(census, measurement)
    receipt = save_figure(figure, arguments.out)
    print(json.dumps(receipt, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
