"""Measure the physics-domain seat on names of a quantity at a measurement position.

The population is every live standard name backed by a Data Dictionary path
that ends at a diagnostic's measurement position. Each name is labelled blind
by two readers that are not the seat, neither of which is shown the name's
stored domain or its source paths' domains: a name both readers place in the
same domain takes that domain as its label, and a name they disagree on, or
one where either reader returns a domain outside the list, is excluded and the
exclusion is recorded with its reason.

The seat then answers its own question over the candidates the Data Dictionary
supplies for each name, at the instructions and bar it carries in
``domain_decision``. The labelled set is split in half — stratified by label,
by a hash of the name so the split cannot be chosen by looking at the answers
— and the held-out half reports the balanced accuracy (the mean of the recall
of each label present), the plain accuracy, the coverage at the carried bar,
each with its interval.

A label outside the candidates is counted and excluded from the scored set:
the seat is offered only the domains the name's DD sources supply, so a label
it is never shown cannot be chosen and does not measure it.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \\
        python docs/evidence/fragments/sn-full-dd-continuation/measurement-position-seat.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from datetime import UTC, datetime
from pathlib import Path

from iter_codex.standard_names import domain_decision as dd

HERE = Path(__file__).resolve().parent
SHEET = HERE / "measurement-position-reader-sheet.json"
TRUTH = HERE / "measurement-position-truth.json"
READERS = {
    "gemini": HERE / "measurement-position-labels-gemini.json",
    "mistral": HERE / "measurement-position-labels-mistral.json",
}
OUT = HERE / "measurement-position-seat-results.json"

CONCURRENCY = 8
BOOTSTRAP_ROUNDS = 4000


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_labels(domains: list[str]) -> tuple[dict[str, str], list[dict]]:
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))["items"]
    answers = {}
    for reader, path in READERS.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        answers[reader] = {
            row["id"]: (row.get("domain") or "").strip() for row in payload["answers"]
        }
    agreed: dict[str, str] = {}
    excluded: list[dict] = []
    for item_id in truth:
        labels = {reader: answers[reader].get(item_id) for reader in READERS}
        if any(not label for label in labels.values()):
            excluded.append(
                {
                    "id": item_id,
                    "name": truth[item_id]["name"],
                    "reason": "a reader returned no domain",
                    "labels": labels,
                }
            )
            continue
        if len(set(labels.values())) > 1:
            excluded.append(
                {
                    "id": item_id,
                    "name": truth[item_id]["name"],
                    "reason": "the two readers name different domains",
                    "labels": labels,
                }
            )
            continue
        label = next(iter(labels.values()))
        if label not in domains:
            excluded.append(
                {
                    "id": item_id,
                    "name": truth[item_id]["name"],
                    "reason": "a reader's domain is outside the list",
                    "labels": labels,
                }
            )
            continue
        agreed[item_id] = label
    return agreed, excluded


def assign_splits(labels: dict[str, str]) -> dict[str, str]:
    """Split each label in half by a seeded hash of the name, so it is fixed."""
    by_label: dict[str, list[str]] = {}
    for item_id, label in labels.items():
        by_label.setdefault(label, []).append(item_id)
    assignment: dict[str, str] = {}
    for ids in by_label.values():
        ranked = sorted(
            ids,
            key=lambda item_id: hashlib.sha256(
                f"measurement-position-seat:{item_id}".encode()
            ).hexdigest(),
        )
        for index, item_id in enumerate(ranked):
            assignment[item_id] = "calibration" if index % 2 == 0 else "validation"
    return assignment


async def measure(items: list[dict]) -> dict:
    ids_map = dd.ids_domain_map()
    asked = []
    records: dict[str, dict] = {}
    for item in items:
        options = dd.candidate_domains(item["sources"], ids_map)
        record = {
            "id": item["id"],
            "name": item["name"],
            "label": item["label"],
            "split": item["split"],
            "stored_domain": item["stored_domain"],
            "source_domains": item["sources"],
            "candidates": list(options),
            "label_reachable": item["label"] in options,
        }
        records[item["id"]] = record
        if len(options) <= 1:
            record.update(
                {
                    "choice": options[0] if options else None,
                    "probability": 1.0 if options else None,
                    "measured": False,
                }
            )
            continue
        asked.append(item)
    # The question carries the candidate options, so names sharing a candidate
    # set share a question and are asked together; a name's own options are
    # exactly the domains the Data Dictionary supplies for it.
    groups: dict[tuple[str, ...], list[dict]] = {}
    for item in asked:
        groups.setdefault(tuple(records[item["id"]]["candidates"]), []).append(item)
    cost = 0.0
    for options, items in groups.items():
        results, spent = await dd.decide_batch(
            [
                dd.build_state(
                    item["name"],
                    item["description"],
                    item["sources"],
                    ids_map,
                    options,
                )
                for item in items
            ],
            dd.build_question(options),
            model=dd.NAME_DOMAIN_SEAT.model,
            service=dd.SERVICE_TAG,
            concurrency=CONCURRENCY,
        )
        cost += spent or 0.0
        for item, result in zip(items, results, strict=True):
            answer = None
            if result and result[0]:
                answers = result[0]
                if isinstance(answers, dict):
                    answer = answers.get(dd.QUESTION)
            choice = answer.get("choice") if isinstance(answer, dict) else None
            probabilities = (
                {
                    str(k): float(v)
                    for k, v in (answer.get("probabilities") or {}).items()
                }
                if isinstance(answer, dict)
                else {}
            )
            records[item["id"]].update(
                {
                    "choice": choice,
                    "probability": probabilities.get(str(choice)),
                    "measured": True,
                }
            )
    for record in records.values():
        record["correct"] = (
            record["choice"] is not None and record["choice"] == record["label"]
        )
    return {"cost_usd": cost, "records": list(records.values())}


def balanced_accuracy(
    rows: list[dict],
) -> tuple[float | None, dict[str, float], dict[str, int]]:
    by_label: dict[str, list[bool]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(bool(row["correct"]))
    if not by_label:
        return None, {}, {}
    recalls = {label: sum(hits) / len(hits) for label, hits in by_label.items()}
    counts = {label: len(hits) for label, hits in by_label.items()}
    return sum(recalls.values()) / len(recalls), recalls, counts


def bootstrap_balanced(rows: list[dict], seed: int = 20261216) -> tuple[float, float]:
    """Percentile interval, resampling names within each label."""
    rng = random.Random(seed)
    by_label: dict[str, list[bool]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(bool(row["correct"]))
    draws = []
    for _ in range(BOOTSTRAP_ROUNDS):
        recalls = []
        for hits in by_label.values():
            sample = [hits[rng.randrange(len(hits))] for _ in hits]
            recalls.append(sum(sample) / len(sample))
        draws.append(sum(recalls) / len(recalls))
    draws.sort()
    low = draws[int(0.025 * len(draws))]
    high = draws[int(0.975 * len(draws)) - 1]
    return (round(low, 4), round(high, 4))


def summarise(records: list[dict], bar: float) -> dict:
    scored = [
        r for r in records if r["label_reachable"] and r["probability"] is not None
    ]
    out: dict = {}
    for split in ("calibration", "validation", None):
        rows = [r for r in scored if r["split"] == split]
        if not rows:
            continue
        decided = [r for r in rows if (r["probability"] or 0.0) >= bar]
        correct = [r for r in rows if r["correct"]]
        decided_correct = [r for r in decided if r["correct"]]
        balanced, recalls, counts = balanced_accuracy(rows)
        low, high = wilson(len(correct), len(rows))
        dlow, dhigh = bootstrap_balanced(rows) if balanced is not None else (0.0, 1.0)
        out[split or "all"] = {
            "names": len(rows),
            "correct": len(correct),
            "accuracy": round(len(correct) / len(rows), 4),
            "accuracy_interval": [round(low, 4), round(high, 4)],
            "balanced_accuracy": round(balanced, 4) if balanced is not None else None,
            "balanced_accuracy_interval": [dlow, dhigh],
            "recall_by_label": {k: round(v, 4) for k, v in recalls.items()},
            "count_by_label": counts,
            "decided": len(decided),
            "decided_correct": len(decided_correct),
            "accuracy_decided": round(len(decided_correct) / len(decided), 4)
            if decided
            else None,
            "coverage": round(len(decided) / len(rows), 4),
        }
    return out


def main() -> None:
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))["items"]
    domains = list(sheet["domains"])
    labels, excluded = load_labels(domains)
    splits = assign_splits(labels)
    items = []
    for row in sheet["items"]:
        if row["id"] not in labels:
            continue
        items.append(
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "documentation": row["documentation"],
                "sources": dict(truth[row["id"]]["source_domains"]),
                "stored_domain": truth[row["id"]]["stored_domain"],
                "label": labels[row["id"]],
                "split": splits[row["id"]],
            }
        )
    if len(items) < 30:
        raise SystemExit(f"only {len(items)} agreed labels, need at least 30")
    measured = asyncio.run(measure(items))
    records = measured["records"]
    bar = dd.NAME_DOMAIN_SEAT.threshold
    payload = {
        "seat": dd.SEAT,
        "model": dd.NAME_DOMAIN_SEAT.model,
        "bar": bar,
        "question_sha256": dd.question_sha256(),
        "guidance_sha256": dd.guidance_sha256(),
        "rules_version": dd.NAME_DOMAIN_SEAT.rules_version,
        "instructions": dd.INSTRUCTIONS,
        "ran_at": datetime.now(UTC).isoformat(),
        "population": {
            "sheet": len(sheet["items"]),
            "agreed_labels": len(items),
            "excluded": len(excluded),
            "labels": {
                label: sum(1 for item in items if item["label"] == label)
                for label in sorted({item["label"] for item in items})
            },
            "calibration": sum(1 for item in items if item["split"] == "calibration"),
            "validation": sum(1 for item in items if item["split"] == "validation"),
            "label_outside_candidates": sum(
                1 for record in records if not record["label_reachable"]
            ),
        },
        "reference": {
            "source": "docs/evidence/fragments/sn-full-dd-continuation/name-domain-fit-results.json",
            "seat_overall_accuracy_decided": 0.9167,
            "seat_overall": "88 of 96 decided names across the calibration, validation and unsplit halves",
            "held_out_accuracy_decided": 0.9333,
        },
        "excluded": excluded,
        "readings": summarise(records, bar),
        "cost_usd": round(measured["cost_usd"], 6),
        "records": records,
    }
    OUT.write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "population": payload["population"],
                "readings": payload["readings"],
                "cost_usd": payload["cost_usd"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
