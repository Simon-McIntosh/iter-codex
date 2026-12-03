"""Draw each checker's recall and specificity on the hand-labelled samples.

The development sample is the one the deterministic check was built against;
the holdout and validation samples were labelled blind, so the pooled pair is
the out-of-sample measurement the checkers are chosen by.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)
from iter_codex.standard_names.benchmark import wilson_interval  # noqa: E402

FRAGMENTS = ROOT / "docs/evidence/fragments/decision-reading-lifts-sn-quality"
ARMS = (
    ("head_dimension", "head dimension"),
    ("decision_reader", "decision reader"),
    ("combined", "combined"),
    ("reader_settled_veto", "reader, settled veto"),
)
ADOPTED = "reader_settled_veto"
SAMPLES = (
    (("dev",), "dev, in sample"),
    (("holdout",), "holdout, blind"),
    (("validate",), "validation, blind"),
)


def load(samples: tuple[str, ...]) -> list[dict]:
    """Pooled recall and specificity for each arm over *samples*."""
    records = [
        json.loads(
            (
                FRAGMENTS / f"decision-reading-lifts-sn-quality-s6-{name}-measure.json"
            ).read_text()
        )
        for name in samples
    ]
    rows = []
    for arm, label in ARMS:
        true_positive = positives = true_negative = negatives = 0
        for record in records:
            for item in record["per_item"]:
                verdict = bool(item[arm])
                if item["label"]:
                    positives += 1
                    true_positive += verdict
                else:
                    negatives += 1
                    true_negative += not verdict
        recall = wilson_interval(true_positive, positives)
        specificity = wilson_interval(true_negative, negatives)
        rows.append(
            {
                "label": label,
                "adopted": arm == ADOPTED,
                "recall": (recall, true_positive, positives),
                "specificity": (specificity, true_negative, negatives),
            }
        )
    return rows


def draw(groups: list[tuple[str, list[dict]]]):
    use_style()
    figure, (recalls, specificities) = plt.subplots(
        1, 2, figsize=(CANVAS[0], 9.0), sharey=True
    )
    figure.subplots_adjust(left=0.33, right=0.93, top=0.86, bottom=0.14, wspace=0.12)

    centres: dict[tuple[str, str], float] = {}
    ticks: list[float] = []
    names: list[str] = []
    offset = 0.0
    for sample, rows in groups:
        for row in rows:
            centres[(sample, row["label"])] = offset
            ticks.append(offset)
            names.append(f"{sample} · {row['label']}")
            offset -= 1.0
        offset -= 0.8

    panels = (
        (
            recalls,
            "recall",
            "recall [1]",
            (0.0, 1.32),
            [0.0, 0.25, 0.5, 0.75, 1.0],
            1.06,
        ),
        (
            specificities,
            "specificity",
            "specificity [1]",
            (0.86, 1.10),
            [0.90, 0.95, 1.00],
            1.012,
        ),
    )
    for sample, rows in groups:
        for row in rows:
            centre = centres[(sample, row["label"])]
            colour = SUBJECT if row["adopted"] else REFERENCE
            for axis, key, _label, _limits, _ticks, label_x in panels:
                (low, high), hits, total = row[key]
                axis.plot(
                    [low, high],
                    [centre, centre],
                    color=colour,
                    linewidth=2.6,
                    solid_capstyle="butt",
                )
                axis.plot(
                    [hits / total],
                    [centre],
                    marker="o",
                    markersize=6,
                    color=colour,
                    linestyle="none",
                )
                axis.annotate(
                    f"{hits / total:.2f} ({hits}/{total})",
                    (label_x, centre),
                    fontsize=14,
                    color=colour,
                    ha="left",
                    va="center",
                )

    for axis, _key, label, limits, ticks_at, _label_x in panels:
        axis.set_xlim(*limits)
        axis.set_xticks(ticks_at)
        axis.set_xlabel(label)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    recalls.set_yticks(ticks, names)
    recalls.set_ylim(min(ticks) - 0.6, max(ticks) + 0.6)
    figure.legend(
        handles=[
            plt.Line2D([], [], color=SUBJECT, linewidth=2.6),
            plt.Line2D([], [], color=REFERENCE, linewidth=2.6),
        ],
        labels=["adopted checker", "other checkers"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False,
    )
    return figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    groups = [(name, load(samples)) for samples, name in SAMPLES]
    for name, rows in groups:
        for row in rows:
            print(
                f"{name:14s} {row['label']:20s} "
                f"recall {row['recall'][1]}/{row['recall'][2]} "
                f"{row['recall'][0][0]:.3f}-{row['recall'][0][1]:.3f} "
                f"specificity {row['specificity'][1]}/{row['specificity'][2]} "
                f"{row['specificity'][0][0]:.3f}-{row['specificity'][0][1]:.3f}"
            )
    figure = draw(groups)
    receipt = save_figure(figure, arguments.out)
    print(json.dumps({"receipt": receipt}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
