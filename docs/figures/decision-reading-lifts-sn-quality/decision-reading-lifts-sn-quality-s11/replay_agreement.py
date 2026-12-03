"""Draw the bake-off replay against the record it reproduces.

The left panel puts each arm's published area and bootstrap interval beside
the harness's replay of the same saved probabilities. The right panel shows
the largest gap between the two bootstrap bounds against the 0.01 tolerance
the replay is judged on.

    uv run python docs/figures/decision-reading-lifts-sn-quality/\
decision-reading-lifts-sn-quality-s11/replay_agreement.py \
        --out docs/figures/.../replay_agreement.svg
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
from iter_codex.standard_names.reader_measurement import (  # noqa: E402
    ArmScores,
    LabelSet,
    Population,
    QuestionForm,
    measure,
)

RECORD = (
    REPO_ROOT
    / "docs/evidence/fragments/names-follow-the-rules/decision-model-bakeoff.json"
)
TOLERANCE = 0.01


def replay(record: dict) -> dict:
    samples = record["samples"]
    arms = [
        ArmScores(
            model,
            tuple(result["probabilities"]),
            spend_usd=result["usd"],
            served_models=tuple(result["served_models"]),
        )
        for model, result in record["models"].items()
    ]
    best = record["best_model"]
    reader = [sample["reader_flag"] for sample in samples]
    arms.append(
        ArmScores(
            "combined",
            tuple(
                1.0 if flagged else probability
                for flagged, probability in zip(
                    reader, record["models"][best]["probabilities"], strict=True
                )
            ),
        )
    )
    arms.append(ArmScores("current_reader", tuple(float(flag) for flag in reader)))
    return measure(
        population=Population(
            names=tuple(sample["name"] for sample in samples),
            seeds=tuple(sample["seed"] for sample in samples),
        ),
        question=QuestionForm(
            "noul", record["question"]["breaks"]["instructions"], asked=False
        ),
        labels=LabelSet(
            tuple(sample["broken"] for sample in samples),
            "; ".join(
                f"{entry['path']} rules {entry['rules_version']}"
                for entry in record["label_inputs"]
            ),
        ),
        arms=tuple(arms),
        negative_control=LabelSet(
            tuple(sample["broken"] for sample in samples),
            f"labels produced by {best}",
        ),
        replicates=2000,
        pair_replicates=2,
    )


def comparison(record: dict, replay_record: dict) -> list[dict]:
    published = list(record["models"].items()) + [
        ("combined", record["combined"]),
        ("current_reader", record["current_reader"]),
    ]
    rows = []
    for name, figure in published:
        area = replay_record["arms"][name]["area"]
        record_bounds = figure["auc"]["bootstrap_95"]
        rows.append(
            {
                "arm": name,
                "record_area": figure["auc"]["value"],
                "record_bounds": record_bounds,
                "replay_area": area["value"],
                "replay_bounds": area["bootstrap_95"],
                "area_gap": abs(area["value"] - figure["auc"]["value"]),
                "bound_gap": max(
                    abs(left - right)
                    for left, right in zip(
                        area["bootstrap_95"], record_bounds, strict=True
                    )
                ),
            }
        )
    return rows


def draw(rows: list[dict]):
    use_style()
    figure, (areas, gaps) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [2.1, 1]}
    )
    figure.subplots_adjust(left=0.26, right=0.96, top=0.84, bottom=0.19, wspace=0.5)

    labels = [row["arm"] for row in rows]
    centres = list(range(len(rows)))
    for index, row in enumerate(rows):
        centre = index * 2
        for offset, value, bounds, colour, style, width, label in (
            (
                -0.34,
                row["record_area"],
                row["record_bounds"],
                REFERENCE,
                "--",
                2.4,
                "published record",
            ),
            (
                0.34,
                row["replay_area"],
                row["replay_bounds"],
                SUBJECT,
                "-",
                2.6,
                "harness replay",
            ),
        ):
            low, high = bounds
            areas.plot(
                [low, high],
                [centre + offset, centre + offset],
                color=colour,
                linestyle=style,
                linewidth=width,
                solid_capstyle="butt",
                label=label if index == 0 else None,
            )
            areas.plot(
                [value],
                [centre + offset],
                marker="o",
                markersize=5.5,
                color=colour,
                linestyle="none",
            )

    areas.set_yticks([index * 2 for index in centres], labels)
    areas.set_ylim(-1.4, len(rows) * 2 - 0.6)
    areas.set_xlabel("detection-curve area [1]")
    areas.set_xlim(
        min(min(row["record_bounds"] + row["replay_bounds"]) for row in rows) - 0.01,
        max(max(row["record_bounds"] + row["replay_bounds"]) for row in rows) + 0.01,
    )
    areas.spines[["top", "right"]].set_visible(False)

    for index, row in enumerate(rows):
        gaps.plot(
            [row["bound_gap"]],
            [index * 2],
            marker="o",
            markersize=6,
            color=SUBJECT,
            linestyle="none",
        )
        gaps.annotate(
            f"{row['bound_gap']:.4f}",
            (row["bound_gap"], index * 2 + 0.22),
            fontsize=11,
            color=SUBJECT,
            ha="center",
        )
    gaps.axvline(
        TOLERANCE,
        color=REFERENCE,
        linestyle=":",
        linewidth=1.2,
        label="replay tolerance",
    )
    gaps.set_yticks([index * 2 for index in centres], [])
    gaps.set_ylim(-1.4, len(rows) * 2 - 0.6)
    gaps.set_xlim(0.0, TOLERANCE * 1.05)
    gaps.set_xticks([0.0, 0.005, TOLERANCE])
    gaps.set_xticklabels(["0", "0.005", "0.010"])
    gaps.set_xlabel("largest bootstrap bound gap [1]")
    for axis in (areas, gaps):
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    areas.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    return figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    record = json.loads(RECORD.read_text())
    rows = comparison(record, replay(record))
    figure = draw(rows)
    receipt = save_figure(figure, arguments.out)
    print(json.dumps({"receipt": receipt, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
