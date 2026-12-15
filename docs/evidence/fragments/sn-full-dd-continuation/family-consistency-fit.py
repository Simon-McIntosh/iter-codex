"""Fit the family-break seat's bars on the blind-labelled family sample.

The seat asks, per member and dimension, the probability that the member breaks
the family; a family's probability on a dimension is its largest member's. Each
dimension carries its own bar, because the three are three different questions
whose base rates range from 5 in 66 (quantity) to 39 in 66 (template). One bar
over the largest of the three would decide mostly on whichever dimension runs
hottest, and a fit of that shape was measured to flag the whole population.

Protocol, per dimension:

- a seeded half split, repeated. Each repeat splits the broken and the sound
  families separately so neither half runs out of positives, fits the bar on one
  half at a stated false-alarm bound, and scores the other half; the halves
  swap and the repeat is scored both ways. A single half split leaves two or
  three quantity positives in each half, so one draw says almost nothing, and
  the repeats report a spread as well as a mean.
- the shuffle control runs the identical pipeline -- permute the labels, split,
  fit, score -- and reports the 95th percentile of its across-repeat mean, which
  is what the real across-repeat mean must clear.
- the AUC over the whole population is reported beside it because it involves
  no bar at all, and its own shuffle null is reported the same way.
- Wilson intervals on the recall and specificity of the deployed bar.
- a leak guard: a bar attained by a held-out half's own score and by no tuning
  score was fitted on the half it scores, and is refused.

The deployed bar is the median of the fitted bars across repeats; every fitted
bar is recorded, so the spread is visible rather than implied.

Usage:
    python family-consistency-fit.py --study family-consistency-study-member.json \
        --planted-study family-consistency-study-planted.json \
        --arm microsoft-decision-1.14 --level definition \
        --out family-consistency-seat-fit-microsoft.json [--negative-control]
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / "decision-reading-lifts-sn-quality/family-verdicts-labels.json"
DIMENSIONS = ("quantity", "spelling", "template")
PLANTED_KINDS = ("sound", "base", "unit", "template")
REPEATS = 20
SHUFFLES = 200
SEED = 123
ARM_MODELS = {
    "jev-1.14": "typesafe/jev-1.14",
    "pplx-decider-v1.3": "perplexity/pplx-decider-v1.3:free",
    "pplx-decider-v1.2": "perplexity/pplx-decider-v1.2",
    "drex-max": "nace-ai/drex-max",
    "microsoft-decision-1.14": "microsoft/microsoft-decision-1.1",
    "n-max": "nace-ai/n-max",
}


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _labels() -> dict[str, dict[str, bool]]:
    """True when the hand read found that dimension consistent."""
    return {
        item["family"]: {dimension: bool(item[dimension]) for dimension in DIMENSIONS}
        for item in json.loads(LABELS.read_text())["items"]
    }


def rows_for(
    study: dict, arm: str, level: str, *, kind: str | None = None
) -> list[dict]:
    """One study's rows for an arm and level, natural or planted."""
    labels = _labels() if kind is None else {}
    prefix = (
        None if kind is None else ("sound:" if kind == "sound" else f"plant-{kind}:")
    )
    rows = []
    for row in study["rows"]:
        if row["arm"] != arm or row["level"] != level:
            continue
        if prefix is None:
            if row["name"] not in labels:
                continue
        elif not row["name"].startswith(prefix):
            continue
        entry = {
            "family": row["name"],
            "per_dimension": {
                dimension: row["probabilities"].get(dimension)
                for dimension in DIMENSIONS
            },
        }
        if kind is None:
            entry["label"] = labels[row["name"]]
        rows.append(entry)
    rows.sort(key=lambda item: item["family"])
    return rows


def _pairs(rows: list[dict], dimension: str) -> list[tuple[float, int]]:
    """(score, broken) for every row that answered that dimension."""
    pairs = []
    for row in rows:
        value = row["per_dimension"].get(dimension)
        if value is None:
            continue
        pairs.append((float(value), 0 if row["label"][dimension] else 1))
    return pairs


def _metrics(pairs: list[tuple[float, int]], bar: float) -> dict:
    positives = sorted(score for score, broken in pairs if broken)
    negatives = sorted(score for score, broken in pairs if not broken)
    true_positive = len(positives) - bisect.bisect_left(positives, bar)
    false_positive = len(negatives) - bisect.bisect_left(negatives, bar)
    recall = true_positive / len(positives) if positives else None
    specificity = (
        (len(negatives) - false_positive) / len(negatives) if negatives else None
    )
    return {
        "n": len(pairs),
        "broken": len(positives),
        "sound": len(negatives),
        "bar": bar,
        "flagged": true_positive + false_positive,
        "recall": recall,
        "recall_interval": wilson(true_positive, len(positives)) if positives else None,
        "specificity": specificity,
        "false_alarm": None if specificity is None else 1 - specificity,
        "specificity_interval": wilson(len(negatives) - false_positive, len(negatives))
        if negatives
        else None,
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
    }


def _candidates(pairs: list[tuple[float, int]]) -> list[float]:
    return sorted({round(score, 4) for score, _ in pairs} | {0.0})


def choose_bar(pairs: list[tuple[float, int]], false_alarm_bound: float) -> dict:
    """The smallest bar whose tuning false alarm stays within the bound."""
    curve = [_metrics(pairs, bar) for bar in _candidates(pairs)]
    usable = [item for item in curve if item["false_alarm"] is not None]
    feasible = [item for item in usable if item["false_alarm"] <= false_alarm_bound]
    chosen = (
        feasible[0]
        if feasible
        else min(usable, key=lambda item: item["false_alarm"], default=None)
    )
    return {"chosen": chosen, "feasible": bool(feasible), "curve": curve}


def _auc(pairs: list[tuple[float, int]]) -> float | None:
    positives = [score for score, broken in pairs if broken]
    negatives = [score for score, broken in pairs if not broken]
    if not positives or not negatives:
        return None
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _split(pairs: list[tuple[float, int]], rng: random.Random) -> tuple[list, list]:
    """Split broken and sound members separately so neither half starves."""
    broken = [pair for pair in pairs if pair[1]]
    sound = [pair for pair in pairs if not pair[1]]
    rng.shuffle(broken)
    rng.shuffle(sound)
    return broken[0::2] + sound[0::2], broken[1::2] + sound[1::2]


def _half_split_scores(
    pairs: list[tuple[float, int]], false_alarm_bound: float, rng: random.Random
) -> dict:
    """Fit on each half and score the other; both directions, one draw."""
    first, second = _split(pairs, rng)
    out = {"bars": [], "held_out": [], "tuning": []}
    for tuning, held in ((first, second), (second, first)):
        got = choose_bar(tuning, false_alarm_bound)
        if got["chosen"] is None:
            continue
        bar = got["chosen"]["bar"]
        out["bars"].append(bar)
        out["tuning"].append(_metrics(tuning, bar))
        out["held_out"].append(_metrics(held, bar))
    return out


def _mean(values: list[float]) -> float | None:
    usable = [value for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def repeated_split(
    pairs: list[tuple[float, int]], false_alarm_bound: float, *, label_offset: int = 0
) -> dict:
    """The seeded half-split protocol, repeated; labels may be permuted first."""
    import copy

    scores = [score for score, _ in pairs]
    base_labels = [broken for _, broken in pairs]
    rng = random.Random(SEED + label_offset)
    if label_offset:
        rng.shuffle(base_labels)
    working = list(zip(scores, base_labels, strict=True))
    held_out: list[dict] = []
    bars: list[float] = []
    for repeat in range(REPEATS):
        got = _half_split_scores(
            copy.copy(working), false_alarm_bound, random.Random(SEED + repeat)
        )
        bars.extend(got["bars"])
        held_out.extend(got["held_out"])
    bas = [item["balanced_accuracy"] for item in held_out if item["balanced_accuracy"]]
    return {
        "repeats": REPEATS,
        "folds": len(held_out),
        "mean_balanced_accuracy": _mean(bas),
        "min_balanced_accuracy": min(bas) if bas else None,
        "max_balanced_accuracy": max(bas) if bas else None,
        "bars": bars,
        "median_bar": statistics.median(bars) if bars else None,
        "bar_low": min(bars) if bars else None,
        "bar_high": max(bars) if bars else None,
        "recall": _mean([item["recall"] for item in held_out]),
        "specificity": _mean([item["specificity"] for item in held_out]),
    }


def _shuffle_null(
    pairs: list[tuple[float, int]], false_alarm_bound: float, dimension: str
) -> dict:
    """The same pipeline on permuted labels, plus the bar-free AUC null."""
    means = []
    aucs = []
    for draw in range(SHUFFLES):
        got = repeated_split(pairs, false_alarm_bound, label_offset=draw + 1)
        means.append(got["mean_balanced_accuracy"])
        aucs.append(_auc(_permuted(pairs, draw)))
    ordered_means = sorted(value for value in means if value is not None)
    ordered_aucs = sorted(value for value in aucs if value is not None)
    return {
        "draws": len(ordered_means),
        "dimension": dimension,
        "mean_balanced_accuracy_median": ordered_means[len(ordered_means) // 2]
        if ordered_means
        else None,
        "mean_balanced_accuracy_p95": ordered_means[
            int(0.95 * (len(ordered_means) - 1))
        ]
        if ordered_means
        else None,
        "auc_median": ordered_aucs[len(ordered_aucs) // 2] if ordered_aucs else None,
        "auc_p95": ordered_aucs[int(0.95 * (len(ordered_aucs) - 1))]
        if ordered_aucs
        else None,
    }


def _permuted(pairs: list[tuple[float, int]], seed: int) -> list[tuple[float, int]]:
    scores = [score for score, _ in pairs]
    labels = [broken for _, broken in pairs]
    random.Random(SEED + seed).shuffle(labels)
    return list(zip(scores, labels, strict=True))


def _or_decision(rows: list[dict], bars: dict[str, float]) -> dict:
    """A family is flagged when any dimension clears its own bar."""
    true_positive = false_positive = broken = sound = 0
    for row in rows:
        flagged = any(
            row["per_dimension"].get(dimension) is not None
            and row["per_dimension"][dimension] >= bars[dimension]
            for dimension in DIMENSIONS
        )
        inconsistent = not all(row["label"][dimension] for dimension in DIMENSIONS)
        if inconsistent:
            broken += 1
            true_positive += int(flagged)
        else:
            sound += 1
            false_positive += int(flagged)
    recall = true_positive / broken if broken else None
    specificity = (sound - false_positive) / sound if sound else None
    return {
        "n": len(rows),
        "inconsistent": broken,
        "consistent": sound,
        "recall": recall,
        "recall_interval": wilson(true_positive, broken) if broken else None,
        "specificity": specificity,
        "specificity_interval": wilson(sound - false_positive, sound)
        if sound
        else None,
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
    }


def _or_protocol(
    rows: list[dict], false_alarm_bound: float, *, seed: int = SEED
) -> dict:
    """Fit every dimension's bar on one half, then OR-flag the other half."""
    rng = random.Random(seed)
    broken = [row for row in rows if not all(row["label"].values())]
    sound = [row for row in rows if all(row["label"].values())]
    rng.shuffle(broken)
    rng.shuffle(sound)
    first = broken[0::2] + sound[0::2]
    second = broken[1::2] + sound[1::2]
    folds = []
    for tuning, held in ((first, second), (second, first)):
        bars = {}
        for dimension in DIMENSIONS:
            got = choose_bar(_pairs(tuning, dimension), false_alarm_bound)
            if got["chosen"] is not None:
                bars[dimension] = got["chosen"]["bar"]
        if bars:
            folds.append(_or_decision(held, bars))
    return {
        "folds": len(folds),
        "recall": _mean([fold["recall"] for fold in folds]),
        "specificity": _mean([fold["specificity"] for fold in folds]),
        "mean_balanced_accuracy": _mean([fold["balanced_accuracy"] for fold in folds]),
    }


def _or_shuffle_null(
    rows: list[dict], false_alarm_bound: float, draws: int = SHUFFLES
) -> dict:
    """The same OR pipeline under independently permuted dimension labels."""
    means = []
    for draw in range(draws):
        rng = random.Random(SEED + draw + 1)
        permuted = []
        per_dimension_labels = {
            dimension: [row["label"][dimension] for row in rows]
            for dimension in DIMENSIONS
        }
        for values in per_dimension_labels.values():
            rng.shuffle(values)
        for index, row in enumerate(rows):
            permuted.append(
                {
                    "per_dimension": row["per_dimension"],
                    "label": {
                        dimension: per_dimension_labels[dimension][index]
                        for dimension in DIMENSIONS
                    },
                }
            )
        got = _or_protocol(permuted, false_alarm_bound, seed=SEED + draw)
        means.append(got["mean_balanced_accuracy"])
    ordered = sorted(value for value in means if value is not None)
    return {
        "draws": len(ordered),
        "median": ordered[len(ordered) // 2] if ordered else None,
        "p95": ordered[int(0.95 * (len(ordered) - 1))] if ordered else None,
    }


def _or_repeated(
    rows: list[dict], false_alarm_bound: float, seeds: int = REPEATS
) -> dict:
    """The OR pipeline over the seeded half splits, reporting its spread."""
    folds = []
    for seed in range(seeds):
        rng = random.Random(SEED + seed)
        broken = [row for row in rows if not all(row["label"].values())]
        sound = [row for row in rows if all(row["label"].values())]
        rng.shuffle(broken)
        rng.shuffle(sound)
        first = broken[0::2] + sound[0::2]
        second = broken[1::2] + sound[1::2]
        for tuning, held in ((first, second), (second, first)):
            bars = {}
            for dimension in DIMENSIONS:
                got = choose_bar(_pairs(tuning, dimension), false_alarm_bound)
                if got["chosen"] is not None:
                    bars[dimension] = got["chosen"]["bar"]
            if bars:
                folds.append(_or_decision(held, bars))
    bas = [fold["balanced_accuracy"] for fold in folds if fold["balanced_accuracy"]]
    return {
        "seeds": seeds,
        "folds": len(folds),
        "recall": _mean([fold["recall"] for fold in folds]),
        "specificity": _mean([fold["specificity"] for fold in folds]),
        "mean_balanced_accuracy": _mean(bas),
        "min_balanced_accuracy": min(bas) if bas else None,
        "max_balanced_accuracy": max(bas) if bas else None,
    }


def _planted(study: dict, arm: str, level: str, bars: dict[str, float]) -> dict:
    """Detection and false alarm at the deployed bars, by kind of planted break."""
    out = {}
    for kind in PLANTED_KINDS:
        rows = rows_for(study, arm, level, kind=kind)
        if not rows:
            continue
        out[kind] = {}
        for dimension in DIMENSIONS:
            values = [
                float(row["per_dimension"][dimension])
                for row in rows
                if row["per_dimension"].get(dimension) is not None
            ]
            out[kind][dimension] = {
                "n": len(values),
                "median": sorted(values)[len(values) // 2] if values else None,
                "flag_rate_at_bar": (
                    sum(1 for value in values if value >= bars[dimension]) / len(values)
                    if values
                    else None
                ),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--planted-study", type=Path, default=None)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--false-alarm-bound", type=float, default=0.20)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()

    study = json.loads(args.study.read_text())
    rows = rows_for(study, args.arm, args.level)
    if not rows:
        print("no rows for that arm and level")
        return 2

    per_dimension: dict[str, dict] = {}
    for dimension in DIMENSIONS:
        pairs = _pairs(rows, dimension)
        if not pairs:
            continue
        if args.negative_control:
            # A bar planted where only one half attains it was fitted on the
            # half it scores. The guard must refuse it.
            left, right = _split(pairs, random.Random(SEED))
            planted = sorted({round(score, 4) for score, _ in right})[-1]
            if not any(abs(score - planted) < 0.00005 for score, _ in left):
                print(
                    "REFUSED: the planted bar "
                    f"{planted:.4f} for {dimension} is attained by a held-out "
                    "half's own score and by no tuning score, so it was fitted "
                    "on the half it scores"
                )
                return 1
            per_dimension[dimension] = {"bar": planted, "planted": True}
            continue
        pipeline = repeated_split(pairs, args.false_alarm_bound)
        null = _shuffle_null(pairs, args.false_alarm_bound, dimension)
        auc = _auc(pairs)
        bar = pipeline["median_bar"]
        per_dimension[dimension] = {
            "bar": bar,
            "broken": sum(1 for _, broken in pairs if broken),
            "sound": sum(1 for _, broken in pairs if not broken),
            "auc": auc,
            "auc_p95": null["auc_p95"],
            "pipeline": pipeline,
            "shuffle": null,
            "margin_over_shuffle_p95": (
                pipeline["mean_balanced_accuracy"] - null["mean_balanced_accuracy_p95"]
            ),
            "margin_auc_over_shuffle_p95": (
                auc - null["auc_p95"] if auc is not None and null["auc_p95"] else None
            ),
            "full_population_at_bar": _metrics(pairs, bar),
        }
    if args.negative_control:
        args.out.write_text(
            json.dumps(
                {
                    "schema": "family-consistency-seat-fit",
                    "negative_control": True,
                    "per_dimension": per_dimension,
                },
                indent=1,
            )
            + "\n"
        )
        return 0

    bars = {
        dimension: value["bar"]
        for dimension, value in per_dimension.items()
        if value.get("bar") is not None
    }
    planted = {}
    if args.planted_study is not None and args.planted_study.exists():
        planted = _planted(
            json.loads(args.planted_study.read_text()), args.arm, args.level, bars
        )

    summary_key = f"{args.arm}|member|{args.level}"
    summary = study["summary"].get(summary_key, {})
    payload = {
        "schema": "family-consistency-seat-fit",
        "question_sha256": study.get("question_sha256"),
        "corpus_sha256": study.get("corpus_sha256"),
        "arm": args.arm,
        "model": ARM_MODELS.get(args.arm, "unknown"),
        "level": args.level,
        "population": str(LABELS.relative_to(HERE.parent.parent.parent)),
        "repeats": REPEATS,
        "shuffles": SHUFFLES,
        "seed": SEED,
        "protocol": (
            "stratified half split, repeated; bar fitted on one half at the "
            "false-alarm bound and scored on the other, both directions"
        ),
        "false_alarm_bound": args.false_alarm_bound,
        "bars": bars,
        "per_dimension": per_dimension,
        "family_decision_full_population": _or_decision(rows, bars),
        "stability": summary.get("stability"),
        "planted": planted,
    }
    or_repeated = _or_repeated(rows, args.false_alarm_bound)
    or_null = _or_shuffle_null(rows, args.false_alarm_bound)
    payload["family_decision_held_out"] = or_repeated
    payload["family_decision_shuffle"] = or_null
    payload["family_decision_margin"] = (
        or_repeated["mean_balanced_accuracy"] - or_null["p95"]
        if or_repeated["mean_balanced_accuracy"] is not None and or_null["p95"]
        else None
    )
    payload["abstentions"] = sorted(
        row["family"]
        for row in rows
        if any(value is None for value in row["per_dimension"].values())
    )
    payload["unanswered"] = sorted(
        item["family"]
        for item in json.loads(LABELS.read_text())["items"]
        if item["family"] not in {row["family"] for row in rows}
    )
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    for dimension, value in per_dimension.items():
        pipeline = value["pipeline"]
        print(
            f"{dimension:9s} n {value['broken']}/{value['broken'] + value['sound']} "
            f"auc {value['auc']:.4f} (null p95 {value['auc_p95']:.4f}) "
            f"bar {value['bar']:.4f} "
            f"[{pipeline['bar_low']:.4f}..{pipeline['bar_high']:.4f}] "
            f"held-out {pipeline['mean_balanced_accuracy']:.4f} "
            f"[{pipeline['min_balanced_accuracy']:.3f}.."
            f"{pipeline['max_balanced_accuracy']:.3f}] "
            f"null p95 {value['shuffle']['mean_balanced_accuracy_p95']:.4f} "
            f"margin {value['margin_over_shuffle_p95']:+.4f}"
        )
    family = payload["family_decision_full_population"]
    print(
        "family OR full "
        f"recall {family['recall']:.3f} spec {family['specificity']:.3f} "
        f"balanced {family['balanced_accuracy']:.4f}"
    )
    print(
        "family OR held-out "
        f"{or_repeated['mean_balanced_accuracy']:.4f} "
        f"[{or_repeated['min_balanced_accuracy']:.3f}.."
        f"{or_repeated['max_balanced_accuracy']:.3f}] "
        f"null p95 {or_null['p95']:.4f} "
        f"margin {payload['family_decision_margin']:+.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
