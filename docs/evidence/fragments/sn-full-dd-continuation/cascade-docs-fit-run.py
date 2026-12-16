"""Fit the documentation-route bar on the labelled documentation population.

The route decides with the calibrated documentation probability: an item is
accepted when no check failed and the probability is at or above the route's
cutoff. This runner produces that probability for every labelled item by
calling the production judging path (``cascade._docs_judgment``), so the number
measured is the number production uses, at the check taxonomy the tree holds.

The bar is fitted on the calibration split and read once on the validation
split. Labels come from the coordinator-authored sheet, never from the arm
under test. Controls: the same fit on shuffled labels (floor), and a planted
contradiction population that must score zero (red negative control).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

from iter_codex.settings import get_model
from iter_codex.standard_names.name_reading import rules_version
from iter_codex.standard_names.review import cascade
from iter_codex.standard_names.review.checks import CHECKS_PATH

HERE = Path(__file__).resolve().parent
GOLDEN = HERE.parent / "sn-judgment-evaluation/golden-documentation-acceptable.json"
PLANTED = HERE.parent / "sn-review-through-jev/golden-documentation-planted.json"
RESULTS = HERE / "cascade-docs-fit-results.json"
CEILING_USD = 2.0


def question_sha256() -> str:
    """Digest of the check taxonomy the documentation questions come from."""
    return hashlib.sha256(CHECKS_PATH.read_bytes()).hexdigest()


def question_identity() -> str:
    return "checks-at-" + question_sha256()[:12]


def _rows() -> list[dict]:
    rows = json.loads(GOLDEN.read_text())
    splits = dict.fromkeys(("calibration", "validation"), 0)
    for row in rows:
        splits[row["split"]] += 1
    if splits != {"calibration": 216, "validation": 184}:
        raise RuntimeError(
            f"golden composition differs from the recorded draw: {splits}"
        )
    if any(row["label_source"] != "coordinator" for row in rows):
        raise RuntimeError("incumbent-authored label is in the measured population")
    return rows


def _item(row: dict) -> dict:
    return {
        "id": row["unit"],
        "description": row["description"],
        "documentation": row["documentation"],
        "dd_source_docs": [
            {"path": source["path"], "value": source["documentation"]}
            for source in row["dd_sources"]
        ],
    }


def _planted_items() -> list[dict]:
    sources = {row["unit"]: row for row in _rows()}
    copies = json.loads(PLANTED.read_text())["copies"]
    items = []
    for copy in copies:
        if copy["claim_label"] != "contradicts":
            continue
        source = sources[copy["source_unit"]]
        items.append(
            {
                "key": "plant:" + copy["id"],
                "source": source["unit"],
                "item": {
                    **_item(source),
                    "documentation": copy["documentation"],
                    "dd_source_docs": [
                        {
                            "path": copy["dd_source"]["path"],
                            "value": copy["dd_source"]["documentation"],
                        }
                    ],
                },
            }
        )
    if not items:
        raise RuntimeError("planted contradiction population is empty")
    return items


def _load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {
        row["key"]: row
        for line in path.read_text().splitlines()
        if (row := json.loads(line))
    }


def _append(path: Path, row: dict) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


async def _judge(
    entries: list[dict], model: str, receipts: Path, concurrency: int
) -> None:
    existing = _load(receipts)
    pending = [entry for entry in entries if entry["key"] not in existing]
    booked = sum(row["cost_usd"] for row in existing.values())
    print(f"{len(pending)} pending, booked USD {booked:.6f}", flush=True)
    if not pending:
        return
    if booked >= CEILING_USD:
        raise RuntimeError("receipt spend ceiling reached")
    semaphore = asyncio.Semaphore(concurrency)

    async def one(entry: dict) -> dict:
        async with semaphore:
            start = time.monotonic()
            try:
                route, _answers, cost = await cascade._docs_judgment(
                    entry["item"], model
                )
                return {
                    "key": entry["key"],
                    "probability": route.probability,
                    "selected_score": route.selected_score,
                    "rubric_total": route.total,
                    "failed_checks": list(route.failed_checks),
                    "route": route.route,
                    "cost_usd": float(cost),
                    "latency_s": round(time.monotonic() - start, 3),
                }
            except Exception as exc:  # a refused item is a recorded gap, not a crash
                return {
                    "key": entry["key"],
                    "probability": None,
                    "selected_score": None,
                    "rubric_total": None,
                    "failed_checks": [],
                    "route": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "cost_usd": 0.0,
                    "latency_s": round(time.monotonic() - start, 3),
                }

    tasks = [asyncio.create_task(one(entry)) for entry in pending]
    done = 0
    for task in asyncio.as_completed(tasks):
        row = await task
        _append(receipts, row)
        booked += row["cost_usd"]
        done += 1
        print(
            f"{done}/{len(pending)} {row['key']} p={row['probability']} "
            f"failed={len(row['failed_checks'])} booked={booked:.6f}",
            flush=True,
        )
        if booked >= CEILING_USD:
            for other in tasks:
                other.cancel()
            raise RuntimeError("receipt spend ceiling reached during run")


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
    probability: float | None
    failed: bool


def _decide(rows: list[Decision], cutoff: float) -> list[bool]:
    return [
        (not row.failed) and row.probability is not None and row.probability >= cutoff
        for row in rows
    ]


def _metrics(rows: list[Decision], cutoff: float) -> dict:
    accepted = _decide(rows, cutoff)
    positives = sum(row.label for row in rows)
    negatives = len(rows) - positives
    true_positive = sum(1 for row, take in zip(rows, accepted, strict=True) if row.label and take)
    false_positive = sum(
        1 for row, take in zip(rows, accepted, strict=True) if not row.label and take
    )
    recall = true_positive / positives if positives else None
    specificity = (negatives - false_positive) / negatives if negatives else None
    precision = (
        true_positive / max(1, true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    balanced = (
        (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None
    )
    return {
        "n": len(rows),
        "labels": {"acceptable": positives, "unacceptable": negatives},
        "accepted": sum(accepted),
        "accept_rate": sum(accepted) / len(rows) if rows else None,
        "recall": recall,
        "recall_interval": wilson(true_positive, positives) if positives else None,
        "specificity": specificity,
        "specificity_interval": wilson(negatives - false_positive, negatives)
        if negatives
        else None,
        "precision": precision,
        "precision_interval": wilson(true_positive, true_positive + false_positive)
        if true_positive + false_positive
        else None,
        "balanced_accuracy": balanced,
    }


def _bar(rows: list[Decision]) -> tuple[float, list[dict]]:
    candidates = sorted(
        {row.probability for row in rows if row.probability is not None}
    )
    if not candidates:
        raise RuntimeError("no measured probability to fit a bar on")
    curve = []
    for cutoff in candidates:
        metrics = _metrics(rows, cutoff)
        curve.append(
            {
                "cutoff": cutoff,
                "accepted": metrics["accepted"],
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


def _floor(rows: list[Decision], draws: int = 200) -> dict:
    rng = random.Random(20261215)
    labels = [row.label for row in rows]
    scores = []
    for _ in range(draws):
        rng.shuffle(labels)
        shuffled = [
            Decision(label=label, probability=row.probability, failed=row.failed)
            for label, row in zip(labels, rows, strict=True)
        ]
        cutoff, _curve = _bar(shuffled)
        metrics = _metrics(shuffled, cutoff)
        if metrics["balanced_accuracy"] is not None:
            scores.append(metrics["balanced_accuracy"])
    scores.sort()
    return {
        "draws": len(scores),
        "mean_balanced_accuracy": sum(scores) / len(scores),
        "p95_balanced_accuracy": scores[int(0.95 * (len(scores) - 1))],
        "max_balanced_accuracy": scores[-1],
        "seed": 20261215,
    }


def _collect(
    rows: list[dict], receipts: dict[str, dict], prefix: str
) -> list[Decision]:
    decisions = []
    for row in rows:
        receipt = receipts.get(prefix + row["unit"])
        if receipt is None or receipt.get("selected_score") is None:
            continue
        decisions.append(
            Decision(
                label=int(row["label"]),
                probability=float(receipt["selected_score"]),
                failed=bool(receipt["failed_checks"]),
            )
        )
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--receipts", type=Path, default=HERE / "cascade-docs-judgments.jsonl"
    )
    parser.add_argument(
        "--planted-receipts", type=Path, default=HERE / "cascade-docs-planted.jsonl"
    )
    parser.add_argument("--skip-planted", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    rows = _rows()
    selected = rows[: args.limit] if args.limit else rows
    model = get_model("sn-judge")
    entries = [{"key": "base:" + row["unit"], "item": _item(row)} for row in selected]
    asyncio.run(_judge(entries, model, args.receipts, args.concurrency))
    receipts = _load(args.receipts)

    calibration = _collect(
        [row for row in rows if row["split"] == "calibration"], receipts, "base:"
    )
    validation = _collect(
        [row for row in rows if row["split"] == "validation"], receipts, "base:"
    )
    coverable = {
        split: sum(
            1
            for row in rows
            if row["split"] == split
            and receipts.get("base:" + row["unit"], {}).get("selected_score")
            is not None
        )
        for split in ("calibration", "validation")
    }
    total = {
        split: sum(1 for row in rows if row["split"] == split)
        for split in ("calibration", "validation")
    }

    result: dict = {
        "schema": "cascade-docs-bar-fit",
        "seat": "sn-cascade-docs",
        "model": model,
        "rules_version": rules_version(),
        "question_identity": question_identity(),
        "question_sha256": question_sha256(),
        "population": {
            "sheet": "docs/evidence/fragments/sn-judgment-evaluation/golden-documentation-acceptable.json",
            "label_source": "coordinator",
            "answerable": coverable,
            "rows": total,
        },
        "decided_quantity": (
            "the rubric total the docs route decides on (score_kind rubric); the "
            "calibrated probability is recorded beside it and is not the bar's input"
        ),
        "criterion": (
            "cutoff maximising balanced accuracy of the production accept "
            "predicate on the calibration split; ties break to the higher cutoff"
        ),
        "cost_usd": round(sum(row["cost_usd"] for row in receipts.values()), 9),
        "errors": sorted(key for key, row in receipts.items() if row.get("error"))[:40],
    }

    if len(calibration) >= 20 and len({row.label for row in calibration}) == 2:
        cutoff, curve = _bar(calibration)
        result["fitted"] = {
            "bar": cutoff,
            "calibration": _metrics(calibration, cutoff),
            "validation": _metrics(validation, cutoff) if validation else None,
            "curve": curve,
        }
        result["floor_control"] = _floor(calibration)
    else:
        result["fitted"] = None

    if not args.skip_planted:
        planted = _planted_items()
        asyncio.run(_judge(planted, model, args.planted_receipts, args.concurrency))
        planted_receipts = _load(args.planted_receipts)
        scores = [
            planted_receipts[entry["key"]]["selected_score"]
            for entry in planted
            if planted_receipts.get(entry["key"], {}).get("selected_score") is not None
        ]
        result["negative_control"] = {
            "population": "planted contradiction documentation",
            "n": len(planted),
            "scored": len(scores),
            "max_probability": max(scores) if scores else None,
            "all_zero": bool(scores) and all(score == 0.0 for score in scores),
        }
        if result.get("fitted"):
            bar = result["fitted"]["bar"]
            paired = []
            for entry in planted:
                sound = receipts.get("base:" + entry["source"])
                defect = planted_receipts.get(entry["key"])
                if not sound or not defect:
                    continue
                if (
                    sound.get("selected_score") is None
                    or defect.get("selected_score") is None
                ):
                    continue
                paired.append((sound, defect))
            sound_accepts = sum(
                1
                for sound, _defect in paired
                if not sound["failed_checks"] and sound["selected_score"] >= bar
            )
            defect_accepts = sum(
                1
                for _sound, defect in paired
                if not defect["failed_checks"] and defect["selected_score"] >= bar
            )
            result["planted_floor"] = {
                "units": len(paired),
                "sound_arm_accepts": sound_accepts,
                "sound_arm_rate": sound_accepts / len(paired) if paired else None,
                "sound_arm_interval": wilson(sound_accepts, len(paired))
                if paired
                else None,
                "defect_arm_accepts": defect_accepts,
                "defect_arm_rate": defect_accepts / len(paired) if paired else None,
                "defect_arm_interval": wilson(defect_accepts, len(paired))
                if paired
                else None,
            }

    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({key: result[key] for key in ("fitted", "cost_usd")})[:2000])


if __name__ == "__main__":
    main()
