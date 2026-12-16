"""Fit and read the source-text seat's bar on the labelled planted sources.

The population is `contradiction-labelled-sources.json`: sources whose own text
contradicts itself and sources whose text is consistent, labelled by
construction, with the sound half carrying its own strata — plain consistent
text, text that restates its unit, and line-integrated or chord-averaged text
whose declared unit is the unit of the integral. The set is split into a
calibration half and a validation half by ranking a seeded hash of each
source's id within its stratum, so both halves hold equal numbers of every
class, the split is reproducible, and it cannot be tuned by looking at the
answers. The bar is fitted on the calibration half alone — the lowest
probability at which at most one in twenty sound sources is refused — and read
on the held-out half, which reports the detection rate, the false-alarm rate
and the balanced accuracy with their Wilson intervals at that bar.

The decisions endpoint does not return the same probability twice, so a bar is
read more than once: the first reading fits, and later readings pass the same
bar with `--bar` and report the held-out half again. Nothing is refitted on a
repeat, and no bar is moved after a held-out reading.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \
        python docs/evidence/fragments/sn-full-dd-continuation/contradiction-fit.py \
        --out contradiction-fit-results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "contradiction-labelled-sources.json"

CONTRADICTORY = "contradictory"
SOUND = "sound"


def assign_splits(sources: list[dict]) -> dict[str, str]:
    """Split each stratum in half by a seeded hash of the source id.

    Stratified on the subclass rather than the label alone, so a class that
    must be represented in the held-out half — the sound sources that restate
    their unit, and the line-integrated and chord-averaged sound sources — is
    split evenly rather than by luck. The assignment is a function of the id
    alone and is made before any answer is seen, so no half can be chosen by
    looking at the probabilities.
    """
    by_stratum: dict[str, list[str]] = {}
    for source in sources:
        stratum = source.get("stratum") or source["label"]
        by_stratum.setdefault(stratum, []).append(source["id"])
    assignment: dict[str, str] = {}
    for ids in by_stratum.values():
        ranked = sorted(
            ids,
            key=lambda source_id: hashlib.sha256(
                f"source-text-seat:{source_id}".encode()
            ).hexdigest(),
        )
        for index, source_id in enumerate(ranked):
            assignment[source_id] = "calibration" if index % 2 == 0 else "validation"
    return assignment


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """The Wilson score interval for a proportion, as (low, high)."""
    if total == 0:
        return [0.0, 1.0]
    phat = successes / total
    denominator = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    spread = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    return [
        round(max(0.0, (centre - spread) / denominator), 4),
        round(min(1.0, (centre + spread) / denominator), 4),
    ]


def fit_bar(rows: list[dict], max_false_alarm: float = 1 / 20) -> dict:
    """The lowest bar at which at most ``max_false_alarm`` of sound sources flag."""
    sound = [row["probability"] for row in rows if row["label"] == SOUND]
    contradictory = [
        row["probability"] for row in rows if row["label"] == CONTRADICTORY
    ]
    candidates = sorted({0.0, 1.0, *(round(row["probability"], 6) for row in rows)})
    fitted = None
    for bar in candidates:
        false_alarms = sum(1 for p in sound if p >= bar)
        if sound and false_alarms / len(sound) <= max_false_alarm:
            fitted = {
                "bar": bar,
                "sound": len(sound),
                "false_alarms": false_alarms,
                "false_alarm_rate": round(false_alarms / len(sound), 4),
                "contradictory": len(contradictory),
                "caught": sum(1 for p in contradictory if p >= bar),
                "recall": round(
                    sum(1 for p in contradictory if p >= bar) / len(contradictory), 4
                )
                if contradictory
                else None,
            }
            break
    return fitted or {}


def read_at(rows: list[dict], bar: float) -> dict:
    """The reading of one half at one bar: recall, false alarm, balanced accuracy."""
    contradictory = [row for row in rows if row["label"] == CONTRADICTORY]
    sound = [row for row in rows if row["label"] == SOUND]
    caught = sum(1 for row in contradictory if row["probability"] >= bar)
    false_alarms = sum(1 for row in sound if row["probability"] >= bar)
    recall = caught / len(contradictory) if contradictory else 0.0
    specificity = 1 - false_alarms / len(sound) if sound else 0.0
    return {
        "names": len(rows),
        "contradictory": len(contradictory),
        "caught": caught,
        "recall": round(recall, 4),
        "recall_interval": wilson(caught, len(contradictory)),
        "sound": len(sound),
        "false_alarms": false_alarms,
        "false_alarm_rate": round(false_alarms / len(sound), 4) if sound else None,
        "false_alarm_interval": wilson(false_alarms, len(sound)),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round((recall + specificity) / 2, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="contradiction-fit-results.json")
    ap.add_argument(
        "--bar",
        type=float,
        default=None,
        help="read both halves at this bar instead of the one fitted here, which "
        "is what a repeated reading of the held-out half does",
    )
    args = ap.parse_args()

    from iter_codex.standard_names import source_contradiction as sc

    payload = json.loads(SOURCES.read_text(encoding="utf-8"))
    sources = payload["sources"]
    states = [
        {
            "path": source["path"],
            "description": source["description"],
            "documentation": source["documentation"],
            "unit": source["declared_unit"],
        }
        for source in sources
    ]
    decisions, cost = sc.decide_source_texts_for(states)
    by_path = {decision.source_id: decision for decision in decisions}
    splits = assign_splits(sources)
    rows = []
    for source in sources:
        decision = by_path[source["path"]]
        rows.append(
            {
                "id": source["id"],
                "path": source["path"],
                "label": source["label"],
                "stratum": source.get("stratum") or source["label"],
                "kind": source["kind"],
                "split": splits[source["id"]],
                "probability": decision.probability,
                "undecided_reason": decision.undecided_reason,
            }
        )

    calibration = [row for row in rows if row["split"] == "calibration"]
    validation = [row for row in rows if row["split"] == "validation"]
    fitted = fit_bar(calibration)
    bar = args.bar if args.bar is not None else fitted.get("bar", 0.5)
    strata: dict[str, dict] = {}
    for half, half_rows in (("calibration", calibration), ("validation", validation)):
        for row in half_rows:
            stratum = row["stratum"]
            entry = strata.setdefault(stratum, {"calibration": 0, "validation": 0})
            entry[half] += 1
    result = {
        "seat": sc.SEAT,
        "model": sc.SOURCE_CONTRADICTION_SEAT.model,
        "question_sha256": sc.question_sha256(),
        "instructions": sc.INSTRUCTIONS,
        "criteria": sc.CRITERIA,
        "population": {
            "sources": len(rows),
            "contradictory": sum(1 for row in rows if row["label"] == CONTRADICTORY),
            "sound": sum(1 for row in rows if row["label"] == SOUND),
            "calibration": len(calibration),
            "validation": len(validation),
            "unreadable": sum(1 for row in rows if row["probability"] is None),
            "by_stratum": strata,
        },
        "cost_usd": round(cost, 6),
        # A read at a given bar re-fits the calibration half as a by-product,
        # and that by-product moves between calls. It is kept under its own
        # name so it can never be mistaken for the bar this text was fitted to.
        (
            "fitted_on_calibration"
            if args.bar is None
            else "refit_on_calibration_this_read"
        ): fitted,
        "bar": bar,
        "bar_source": "given" if args.bar is not None else "fitted_here",
        "calibration_at_bar": read_at(calibration, bar),
        "validation_at_bar": read_at(validation, bar),
        "rows": rows,
    }
    (HERE / args.out).write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "population",
                    "bar",
                    "bar_source",
                    "calibration_at_bar",
                    "validation_at_bar",
                    "cost_usd",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
