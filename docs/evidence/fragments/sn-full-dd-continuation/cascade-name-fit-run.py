"""Fit the name route's bar on the labelled name population.

The name route decides with the calibrated name score (``score_kind:
logistic``): an item is accepted when no check failed and the score is at or
above the route's cutoff. This runner produces that score for every labelled
name by calling the production judging and scoring functions, so
the quantity measured is the quantity the route applies, at the check taxonomy
and naming rules the tree holds.

Candidates come from the graph by name id; the labels come from the
coordinator-authored sheet and never from the arm under test. The bar is fitted
on the calibration split and read once on the validation split. Controls: the
same fit on shuffled labels (floor), and a planted pair per name — the name as
written, and the same record under a name whose quantity term contradicts its
description.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from iter_codex.settings import get_model
from iter_codex.standard_names.review import cascade

HERE = Path(__file__).resolve().parent
GOLDEN = HERE.parent / "sn-judgment-evaluation/golden-name-acceptable.json"
RESULTS = HERE / "cascade-name-fit-results.json"
CEILING_USD = 3.0

#: One quantity term replaced by another keeps the name parseable while making
#: it disagree with a description that still measures the first one.
SWAPS = (
    ("temperature", "pressure"),
    ("pressure", "temperature"),
    ("density", "temperature"),
    ("energy", "power"),
    ("power", "energy"),
    ("mass", "charge"),
    ("charge", "mass"),
    ("velocity", "acceleration"),
    ("frequency", "wavelength"),
    ("current", "voltage"),
    ("voltage", "current"),
)


def question_sha256() -> str:
    """Digest of the check taxonomy the name questions come from."""
    from iter_codex.standard_names.review.checks import CHECKS_PATH

    return hashlib.sha256(CHECKS_PATH.read_bytes()).hexdigest()


def question_identity() -> str:
    from iter_codex.standard_names.name_reading import rules_version

    return "checks-at-" + question_sha256()[:12] + "-rules-" + rules_version()


def _rows() -> list[dict]:
    rows = json.loads(GOLDEN.read_text())
    splits = dict.fromkeys(("calibration", "validation"), 0)
    for row in rows:
        splits[row["split"]] += 1
    if splits != {"calibration": 380, "validation": 357}:
        raise RuntimeError(
            f"golden composition differs from the recorded draw: {splits}"
        )
    if any(row["label_source"] == "jev" for row in rows):
        raise RuntimeError("arm-authored label is in the measured population")
    return rows


_CONTEXT_QUERY = """
UNWIND $ids AS id
MATCH (sn:StandardName {id: id})
OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
OPTIONAL MATCH (source)-[:FROM_DD_PATH]->(path:IMASNode)
WITH sn, collect(DISTINCT {
    id: path.id,
    documentation: path.documentation,
    units: path.units
}) AS sources
RETURN sn.id AS id, sn.description AS description,
       sn.documentation AS documentation, sn.unit AS unit, sn.kind AS kind,
       sources
"""


def _graph_context(names: list[str]) -> dict[str, dict]:
    """Read each candidate's record from the graph, bounded by the id list."""
    from iter_codex.graph.client import GraphClient

    graph = GraphClient()
    found: dict[str, dict] = {}
    for start in range(0, len(names), 80):
        chunk = names[start : start + 80]
        for result in graph.query(_CONTEXT_QUERY, ids=chunk):
            found[result["id"]] = result
    return found


def _source_docs(sources: list[Mapping]) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for source in sources or ():
        path = source.get("id")
        documentation = source.get("documentation") or ""
        if not path or not documentation:
            continue
        units = source.get("units")
        if isinstance(units, list):
            units = units[0] if units else None
        key = (str(path), documentation, units)
        group = groups.setdefault(
            key,
            {
                "id": str(path),
                "ids": [],
                "unit": units,
                "description": documentation[:280],
                "documentation": documentation,
            },
        )
        if path not in group["ids"]:
            group["ids"].append(path)
    return list(groups.values())


def _item(name_id: str, record: Mapping, row: Mapping) -> dict:
    from iter_codex.standard_names.graph_store.graph_foundation import (
        strict_review_grammar_context,
    )

    item = {
        "id": name_id,
        "description": record.get("description") or row.get("description") or "",
        "documentation": record.get("documentation"),
        "unit": record.get("unit") or row.get("unit"),
        "kind": record.get("kind"),
    }
    try:
        item.update(strict_review_grammar_context(name_id))
    except Exception:
        pass
    item["dd_source_docs"] = _source_docs(record.get("sources") or [])
    item["source_bindings"] = [
        {
            "id": group["id"],
            "source_id": group["id"],
            "dd_path": group["id"],
            "source_type": "dd",
            "dd_unit": group["unit"],
            "dd_documentation": group["documentation"],
        }
        for group in item["dd_source_docs"]
    ]
    return item


def _items(rows: list[dict], context: dict[str, dict]) -> list[dict]:
    return [
        {
            "key": "base:" + row["canonical_unit"],
            "item": _item(
                row["canonical_unit"], context.get(row["canonical_unit"]) or {}, row
            ),
        }
        for row in rows
    ]


def _planted_items(rows: list[dict], context: dict[str, dict]) -> list[dict]:
    """A sound name and a name that contradicts the same description."""
    from iter_codex.standard_names.grammar_adapter import parse_canonical_name

    planted = []
    seen: set[str] = set()
    for row in rows:
        if int(row["label"]) != 1:
            continue
        name_id = row["canonical_unit"]
        if name_id in seen:
            continue
        record = context.get(name_id) or {}
        if not record.get("description"):
            continue
        tokens = name_id.split("_")
        for source, target in SWAPS:
            if source not in tokens or target in tokens:
                continue
            candidate = "_".join(
                target if token == source else token for token in tokens
            )
            try:
                parse_canonical_name(candidate)
            except Exception:
                continue
            seen.add(name_id)
            planted.append(
                {
                    "key": "plant:" + name_id,
                    "source": name_id,
                    "item": _item(candidate, record, row),
                }
            )
            break
    return planted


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


def _spend(path: Path) -> float:
    """Count every paid observation, including repeated identity keys."""
    if not path.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in path.read_text().splitlines())


async def observe(item: Mapping, model: str) -> tuple[float, list[str], float]:
    """Collect scores for fitting without deciding on an unmeasured bar.

    Production routing refuses a stale calibration. Fitting needs the raw
    observations that precede that decision, using the same semantic reader
    and logistic as production. The check failures are diagnostic only; the
    whole-rule reader's veto is the name route's independent refusal.
    """
    from iter_codex.standard_names.review.jev_review import review_names

    result = await review_names([item], model=model)
    if not result.items or not result.items[0].get("answered"):
        raise ValueError("no usable judgment for name review")
    judgment = result.items[0]
    cost = float(result.cost)
    failed = []
    if cascade.name_semantic_reader() != "incumbent":
        probability, reader_cost, stamp = await asyncio.to_thread(
            cascade.whole_rule_semantic, item
        )
        cost += reader_cost
        judgment = cascade.apply_semantic_break_probability(judgment, probability)
        if cascade.reader_refuses(probability, stamp["threshold"]):
            failed.append(cascade.READER_REFUSAL_CHECK)
    score = cascade.score_name_review(judgment)
    if score is None:
        raise ValueError("no complete name score to fit")
    return score, failed, cost


async def _judge(
    entries: list[dict], model: str, receipts: Path, concurrency: int
) -> None:
    existing = _load(receipts)
    pending = [entry for entry in entries if entry["key"] not in existing]
    booked = _spend(receipts)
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
                score, failed, cost = await observe(entry["item"], model)
                return {
                    "key": entry["key"],
                    "selected_score": score,
                    "failed_checks": failed,
                    "cost_usd": float(cost),
                    "latency_s": round(time.monotonic() - start, 3),
                }
            except Exception as exc:
                return {
                    "key": entry["key"],
                    "probability": None,
                    "selected_score": None,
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
            f"{done}/{len(pending)} {row['key']} score={row['selected_score']} "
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
    score: float | None
    failed: bool


def _metrics(rows: list[Decision], cutoff: float) -> dict:
    accepted = [
        (not row.failed) and row.score is not None and row.score >= cutoff
        for row in rows
    ]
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
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
    }


def _bar(rows: list[Decision]) -> tuple[float, list[dict]]:
    candidates = sorted({row.score for row in rows if row.score is not None})
    if not candidates:
        raise RuntimeError("no measured score to fit a bar on")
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
            Decision(label=label, score=row.score, failed=row.failed)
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


def _collect(rows: list[dict], receipts: dict[str, dict]) -> list[Decision]:
    decisions = []
    for row in rows:
        receipt = receipts.get("base:" + row["canonical_unit"])
        if receipt is None or receipt.get("selected_score") is None:
            continue
        decisions.append(
            Decision(
                label=int(row["label"]),
                score=float(receipt["selected_score"]),
                failed=bool(receipt["failed_checks"]),
            )
        )
    return decisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument(
        "--receipts", type=Path, default=HERE / "cascade-name-judgments.jsonl"
    )
    parser.add_argument(
        "--planted-receipts", type=Path, default=HERE / "cascade-name-planted.jsonl"
    )
    parser.add_argument("--skip-planted", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--max-exclusions", type=int, default=5)
    parser.add_argument("--refresh-spend", action="store_true")
    args = parser.parse_args()

    if args.refresh_spend:
        result = json.loads(args.out.read_text())
        result["cost_usd"] = round(
            _spend(args.receipts) + _spend(args.planted_receipts), 9
        )
        args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
        print(json.dumps({"cost_usd": result["cost_usd"]}))
        return

    from iter_codex.standard_names.name_reading import whole_rule_question
    from iter_codex.standard_names.seat_fitting import isolate_population

    rows, isolation = isolate_population(
        _rows(),
        "canonical_unit",
        whole_rule_question()["breaks"]["instructions"],
        args.max_exclusions,
    )
    selected = rows[: args.limit] if args.limit else rows
    context = _graph_context(sorted({row["canonical_unit"] for row in selected}))
    model = get_model("sn-judge")
    entries = [
        entry for entry in _items(selected, context) if entry["item"]["description"]
    ]
    skipped_no_context = [
        name
        for name in {row["canonical_unit"] for row in selected}
        if not (context.get(name) or {}).get("description")
    ]
    asyncio.run(_judge(entries, model, args.receipts, args.concurrency))
    receipts = _load(args.receipts)

    calibration = _collect(
        [row for row in rows if row["split"] == "calibration"], receipts
    )
    validation = _collect(
        [row for row in rows if row["split"] == "validation"], receipts
    )
    total = {
        split: sum(1 for row in rows if row["split"] == split)
        for split in ("calibration", "validation")
    }
    answerable = {
        split: sum(
            1
            for row in rows
            if row["split"] == split
            and receipts.get("base:" + row["canonical_unit"], {}).get("selected_score")
            is not None
        )
        for split in ("calibration", "validation")
    }

    result: dict = {
        "schema": "cascade-name-bar-fit",
        "seat": "sn-cascade-name",
        "model": model,
        "question_identity": question_identity(),
        "question_sha256": question_sha256(),
        "population": {
            "isolation": isolation,
            "sheet": "docs/evidence/fragments/sn-judgment-evaluation/golden-name-acceptable.json",
            "rows": total,
            "answerable": answerable,
            "labels_from": (
                "coordinator-authored sheet built from independent review rows; "
                "no judgement of the arm under test contributed a label"
            ),
            "graph_context_missing": sorted(skipped_no_context)[:20],
            "graph_context_missing_count": len(skipped_no_context),
        },
        "decided_quantity": (
            "route.selected_score, the calibrated name score (score_kind logistic)"
        ),
        "criterion": (
            "cutoff maximising balanced accuracy of the production accept "
            "predicate on the calibration split; ties break to the higher cutoff"
        ),
        "cost_usd": round(_spend(args.receipts), 9),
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
        carried = 0.32447569396775017
        result["carried_bar_at_this_question"] = {
            "bar": carried,
            "calibration": _metrics(calibration, carried),
            "validation": _metrics(validation, carried) if validation else None,
        }
    else:
        result["fitted"] = None

    if not args.skip_planted and result.get("fitted"):
        planted = _planted_items(rows, context)
        asyncio.run(_judge(planted, model, args.planted_receipts, args.concurrency))
        planted_receipts = _load(args.planted_receipts)
        bar = result["fitted"]["bar"]
        sound_accepts = defect_accepts = units = 0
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
            units += 1
            if not sound["failed_checks"] and sound["selected_score"] >= bar:
                sound_accepts += 1
            if not defect["failed_checks"] and defect["selected_score"] >= bar:
                defect_accepts += 1
        result["planted_floor"] = {
            "units": units,
            "what": (
                "the same record judged under its own name and under a name whose "
                "quantity term contradicts its description"
            ),
            "sound_arm_accepts": sound_accepts,
            "sound_arm_rate": sound_accepts / units if units else None,
            "sound_arm_interval": wilson(sound_accepts, units) if units else None,
            "defect_arm_accepts": defect_accepts,
            "defect_arm_rate": defect_accepts / units if units else None,
            "defect_arm_interval": wilson(defect_accepts, units) if units else None,
        }
        result["cost_usd"] = round(
            _spend(args.receipts) + _spend(args.planted_receipts), 9
        )

    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({"bar": result["fitted"] and result["fitted"]["bar"]}))
    if args.apply:
        fitted = result["fitted"]
        if (
            not fitted
            or fitted["validation"]["balanced_accuracy"]
            <= result["floor_control"]["p95_balanced_accuracy"]
            or fitted["validation"]["balanced_accuracy"]
            <= result["carried_bar_at_this_question"]["validation"]["balanced_accuracy"]
            or result.get("planted_floor", {}).get("defect_arm_accepts") != 0
        ):
            raise RuntimeError("the refitted name route misses its measured floor")
        from iter_codex.standard_names.seat_fitting import apply_fit

        apply_fit(
            fallback_accessor="get_sn_cascade_name_threshold",
            section=result["seat"],
            source=Path(cascade.__file__),
            symbol="NAME_ROUTE_SEAT",
            threshold=fitted["bar"],
            rules_version=result["question_identity"],
            question_sha256=result["question_sha256"],
        )


if __name__ == "__main__":
    main()
