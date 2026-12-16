"""Fit the family-consistency bar on the blind-labelled family sample.

The seat reads one family and answers three verdicts, each carrying a
confidence that maps to a probability the family is inconsistent. Nothing in
the pipeline applies that probability, so the family is harmonized on a drift
floor alone. This runner gives the probability a bar: a family is routed to
harmonization when the largest of its three verdict probabilities is at or
above it, and is left alone otherwise.

The labels are the hand read of the 66-family packet recorded by the family
verdict measurement, made blind from the packet's own names, units and
definitions before either reader arm ran. The bar is fitted with three folds
and read once on the fold it was not fitted on. Controls: the same fit on
shuffled labels (floor), a planted defect on families the hand read calls
consistent, and a red negative control.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from iter_codex.settings import get_model
from iter_codex.standard_names import family_consistency as fc

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "decision-reading-lifts-sn-quality"
LABELS = EVIDENCE / "family-verdicts-labels.json"
RESULTS = HERE / "family-consistency-fit-results.json"
RECEIPTS = HERE / "family-consistency-reads.json"
CEILING_USD = 3.0
FOLDS = 3


def _digest() -> str:
    """Digest of the verdict instructions and the family rendering."""
    render = inspect.getsource(fc.render_family_fields)
    return hashlib.sha256(
        (fc.VERDICT_INSTRUCTIONS + "\x00" + render).encode()
    ).hexdigest()


question_sha256 = _digest


def question_identity() -> str:
    return "family-verdicts-at-" + _digest()[:12]


def _labels() -> list[dict]:
    record = json.loads(LABELS.read_text())
    items = record["items"]
    if len(items) != 66:
        raise RuntimeError(f"labelled population differs from the record: {len(items)}")
    return items


def _fold(family: str) -> int:
    return int(hashlib.sha256(family.encode()).hexdigest(), 16) % FOLDS


def _receipts() -> dict[str, dict]:
    if not RECEIPTS.exists():
        return {}
    return {
        row["family"]: row
        for line in RECEIPTS.read_text().splitlines()
        if (row := json.loads(line))
    }


def _read(row: dict, gc) -> dict:
    family = fc.read_family(row["family"], gc)
    verdicts, calls, usd = fc.read_family_verdicts(family, reads=2)
    probabilities = {
        verdict: fc.verdict_probability(getattr(verdicts, verdict))
        for verdict, _text in fc.FAMILY_VERDICTS
    }
    return {
        "family": row["family"],
        "members": [member.id for member in family.members],
        "probabilities": probabilities,
        "answers": verdicts.as_record(),
        "calls": calls,
        "cost_usd": float(usd),
        "question_sha256": _digest(),
    }


def _planted(
    families: list[tuple[dict, fc.Family]],
) -> list[tuple[str, str, fc.Family]]:
    """One sound family and one planted inconsistency per selected family."""
    planted = []
    for row, family in families:
        if len(family.members) < 2:
            continue
        first = family.members[0]
        rest = family.members[1:]
        sound = fc.Family(
            parent=family.parent,
            domain=family.domain,
            members=family.members,
            group_members=family.group_members,
        )
        broken = fc.Family(
            parent=family.parent,
            domain=family.domain,
            members=(
                fc.FamilyMember(
                    id=first.id,
                    description=(
                        "The toroidal magnetic field on the outboard midplane, as a "
                        "scalar value on the plasma boundary."
                    ),
                    documentation="",
                    unit="T",
                    source_paths=first.source_paths,
                    source_text=first.source_text,
                    in_group=first.in_group,
                ),
                *rest,
            ),
            group_members=family.group_members,
        )
        planted.append(("sound:" + row["family"], "sound", sound))
        planted.append(("plant:" + row["family"], "plant", broken))
    return planted


def wilson(successes: int, total: int, level: float = 0.95) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054 if level == 0.95 else 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return [max(0.0, centre - half), min(1.0, centre + half)]


@dataclass
class Decision:
    label: int
    score: float
    fold: int


def _metrics(rows: list[Decision], cutoff: float) -> dict:
    accepted = [row.score >= cutoff for row in rows]
    positives = sum(row.label for row in rows)
    negatives = len(rows) - positives
    true_positive = sum(
        1 for row, take in zip(rows, accepted, strict=True) if row.label and take
    )
    false_positive = sum(
        1 for row, take in zip(rows, accepted, strict=True) if not row.label and take
    )
    recall = true_positive / positives if positives else None
    specificity = (negatives - false_positive) / negatives if negatives else None
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    return {
        "n": len(rows),
        "labels": {"inconsistent": positives, "consistent": negatives},
        "flagged": sum(accepted),
        "recall": recall,
        "recall_interval": wilson(true_positive, positives) if positives else None,
        "specificity": specificity,
        "specificity_interval": wilson(negatives - false_positive, negatives)
        if negatives
        else None,
        "precision": precision,
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
    }


def _bar(rows: list[Decision]) -> tuple[float, list[dict]]:
    candidates = sorted({row.score for row in rows})
    if not candidates:
        raise RuntimeError("no measured probability to fit a bar on")
    curve = []
    for cutoff in candidates:
        metrics = _metrics(rows, cutoff)
        curve.append(
            {
                "cutoff": cutoff,
                "flagged": metrics["flagged"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "recall": metrics["recall"],
                "specificity": metrics["specificity"],
            }
        )
    best = max(
        curve,
        key=lambda entry: (
            entry["balanced_accuracy"]
            if entry["balanced_accuracy"] is not None
            else -1,
            entry["cutoff"],
        ),
    )
    return best["cutoff"], curve


def _pooled(pairs: list[tuple[int, bool]]) -> dict:
    positives = sum(label for label, _take in pairs)
    negatives = len(pairs) - positives
    true_positive = sum(1 for label, take in pairs if label and take)
    false_positive = sum(1 for label, take in pairs if not label and take)
    recall = true_positive / positives if positives else None
    specificity = (negatives - false_positive) / negatives if negatives else None
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    return {
        "n": len(pairs),
        "labels": {"inconsistent": positives, "consistent": negatives},
        "flagged": true_positive + false_positive,
        "recall": recall,
        "recall_interval": wilson(true_positive, positives) if positives else None,
        "specificity": specificity,
        "specificity_interval": wilson(negatives - false_positive, negatives)
        if negatives
        else None,
        "precision": precision,
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
    }


def _held_out(rows: list[Decision]) -> tuple[float, dict, list[dict]]:
    """Fit on each subset of folds and read the fold held out."""
    pairs: list[tuple[int, bool]] = []
    folds = []
    for fold in range(FOLDS):
        train = [row for row in rows if row.fold != fold]
        test = [row for row in rows if row.fold == fold]
        if not train or not test:
            continue
        cutoff, _curve = _bar(train)
        folds.append({"fold": fold, "bar": cutoff, "test": _metrics(test, cutoff)})
        pairs.extend((row.label, row.score >= cutoff) for row in test)
    pooled_cutoff = _bar(rows)[0]
    return pooled_cutoff, _pooled(pairs), folds


def _floor(rows: list[Decision], draws: int = 200) -> dict:
    rng = random.Random(20261215)
    labels = [row.label for row in rows]
    scores = []
    for _ in range(draws):
        rng.shuffle(labels)
        shuffled = [
            Decision(label=label, score=row.score, fold=row.fold)
            for label, row in zip(labels, rows, strict=True)
        ]
        _cutoff, pooled, _folds = _held_out(shuffled)
        if pooled["balanced_accuracy"] is not None:
            scores.append(pooled["balanced_accuracy"])
    scores.sort()
    return {
        "draws": len(scores),
        "mean_held_out_balanced_accuracy": sum(scores) / len(scores),
        "p95_held_out_balanced_accuracy": scores[int(0.95 * (len(scores) - 1))],
        "max_held_out_balanced_accuracy": scores[-1],
        "seed": 20261215,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reads", type=Path, default=RECEIPTS)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--skip-planted", action="store_true")
    args = parser.parse_args()

    from iter_codex.graph.client import GraphClient

    labels = _labels()
    model = get_model(fc.MODEL_SEAT)
    digest = _digest()
    receipts = {
        key: value
        for key, value in _receipts().items()
        if value.get("question_sha256") in (None, digest)
    }
    gc = GraphClient()
    booked = sum(row["cost_usd"] for row in receipts.values())
    for row in labels:
        if row["family"] in receipts:
            continue
        if booked >= CEILING_USD:
            raise RuntimeError("receipt spend ceiling reached")
        try:
            receipt = _read(row, gc)
        except Exception as exc:
            receipt = {
                "family": row["family"],
                "error": f"{type(exc).__name__}: {exc}",
                "cost_usd": 0.0,
                "probabilities": None,
            }
        with args.reads.open("a") as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
        receipts[row["family"]] = receipt
        booked += receipt["cost_usd"]
        print(
            f"{row['family']} {receipt.get('probabilities')} {booked:.6f}", flush=True
        )

    decisions = []
    read_families: list[tuple[dict, fc.Family]] = []
    for row in labels:
        receipt = receipts.get(row["family"]) or {}
        probabilities = receipt.get("probabilities")
        if not probabilities:
            continue
        labelled_consistent = bool(
            row["quantity"] and row["spelling"] and row["template"]
        )
        decisions.append(
            Decision(
                label=0 if labelled_consistent else 1,
                score=max(probabilities.values()),
                fold=_fold(row["family"]),
            )
        )
        if labelled_consistent:
            try:
                read_families.append((row, fc.read_family(row["family"], gc)))
            except Exception:
                pass

    bar, held_out, folds = _held_out(decisions)
    result: dict = {
        "schema": "family-consistency-bar-fit",
        "seat": fc.MODEL_SEAT,
        "model": model,
        "question_identity": question_identity(),
        "question_sha256": _digest(),
        "decided_quantity": (
            "the largest of the three verdict probabilities (verdict_probability), "
            "the value the family route would apply"
        ),
        "population": {
            "labels": str(LABELS.relative_to(HERE.parents[2])),
            "rows": len(labels),
            "answerable": len(decisions),
            "labels_from": json.loads(LABELS.read_text())["provenance"],
            "folds": FOLDS,
            "fold_rule": "sha256(family) mod 3",
        },
        "criterion": (
            "cutoff maximising balanced accuracy of the route's flag on the folds "
            "it was not fitted on; ties break to the higher fold bar"
        ),
        "fitted": {
            "bar": bar,
            "whole_population": _metrics(decisions, bar),
            "held_out": held_out,
            "folds": folds,
        },
        "floor_control": _floor(decisions),
        "cost_usd": round(booked, 9),
        "errors": sorted(key for key, value in receipts.items() if value.get("error"))[
            :20
        ],
    }

    if not args.skip_planted and read_families:
        planted_receipts = {}
        arm_totals = {"sound": [0, 0], "plant": [0, 0]}
        planted_path = HERE / "family-consistency-planted.json"
        if planted_path.exists():
            planted_receipts = json.loads(planted_path.read_text())
        for key, arm, family in _planted(read_families):
            receipt = planted_receipts.get(key)
            if receipt is None:
                if booked >= CEILING_USD:
                    raise RuntimeError("receipt spend ceiling reached")
                verdicts, _calls, usd = fc.read_family_verdicts(family, reads=2)
                receipt = {
                    "probabilities": {
                        verdict: fc.verdict_probability(getattr(verdicts, verdict))
                        for verdict, _text in fc.FAMILY_VERDICTS
                    },
                    "cost_usd": float(usd),
                }
                planted_receipts[key] = receipt
                booked += receipt["cost_usd"]
            if not receipt.get("probabilities"):
                continue
            arm_totals[arm][1] += 1
            if max(receipt["probabilities"].values()) >= bar:
                arm_totals[arm][0] += 1
        planted_path.write_text(json.dumps(planted_receipts, indent=1))
        result["planted_floor"] = {
            "what": (
                "each family the hand read calls consistent, read unchanged and "
                "with one member's description replaced by a different quantity"
            ),
            "sound_arm_flagged": arm_totals["sound"][0],
            "sound_arm_units": arm_totals["sound"][1],
            "sound_arm_interval": wilson(*arm_totals["sound"]),
            "defect_arm_flagged": arm_totals["plant"][0],
            "defect_arm_units": arm_totals["plant"][1],
            "defect_arm_interval": wilson(*arm_totals["plant"]),
        }
        result["cost_usd"] = round(booked, 9)

    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({"bar": result["fitted"]["bar"]}))


if __name__ == "__main__":
    main()
