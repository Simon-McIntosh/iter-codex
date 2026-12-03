"""Measure description rules against fresh paired decision readings.

Historical sheet text supplies the comparable aggregate cohort. Only records
whose descriptions still match the pinned live snapshot supply rule development
and paired evaluation. Scores, question digests and response receipts survive
in the JSON record; the append-only transport ledger also lives in the run.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from iter_codex.discovery.base.llm import acall_decisions  # noqa: E402
from iter_codex.standard_names.reader_measurement import (  # noqa: E402
    ArmScores,
    LabelSet,
    Population,
    QuestionForm,
    measure,
    validate_question,
)

HERE = Path(__file__).parent
OUTPUT = HERE / "description-reading-round-two.json"
MODELS = (
    "liquid/d1.3-ultra",
    "perplexity/pplx-decider-v1.2",
    "microsoft/microsoft-decision-1.1",
)
CEILING = 10.0
RESERVATION = 0.05


def load_previous():
    spec = importlib.util.spec_from_file_location(
        "description_reading", HERE / "description-reading.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    if path == OUTPUT and "receipts" in value:
        value = compact_record(value)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temporary.replace(path)


def compact_record(record):
    """Keep every probability and cost without repeating names or releases."""
    record = dict(record)
    names = sorted({n for rows in record["receipts"].values() for n in rows})
    indices = {n: i for i, n in enumerate(names)}
    releases = sorted(
        {r[2] for rows in record["receipts"].values() for r in rows.values() if r[2]}
    )
    costs = sorted(
        {r[1] for rows in record["receipts"].values() for r in rows.values()}
    )
    compressed = {}
    for arm, rows in record["receipts"].items():
        ordered = sorted(rows)
        compressed[arm] = {
            "indices": [indices[n] for n in ordered],
            "values": [
                [
                    rows[n][0],
                    costs.index(rows[n][1]),
                    releases.index(rows[n][2]) if rows[n][2] else None,
                ]
                for n in ordered
            ],
            "faults": {str(indices[n]): rows[n][4] for n in ordered if rows[n][4]},
        }
    record["receipt_names"] = names
    record["receipt_releases"] = releases
    record["receipt_costs_usd"] = costs
    record["receipt_columns"] = ["probability", "cost_index", "served_release_index"]
    record["receipts"] = compressed
    if "items" in record:
        record["item_columns"] = [
            "receipt_name_index",
            "label",
            "rotation",
            "unchanged",
        ]
        record["items"] = [
            [indices[i["name"]], i["label"], i["rotation"], i["unchanged"]]
            for i in record["items"]
        ]
    if "published" in record:
        record["published"] = [
            {k: v for k, v in a.items() if k != "curve"} for a in record["published"]
        ]
    return record


def read_record():
    record = json.loads(OUTPUT.read_text())
    if "receipt_names" not in record:
        return record
    receipts = {}
    names, releases = record["receipt_names"], record["receipt_releases"]
    for arm, data in record["receipts"].items():
        rows = {}
        for index, value in zip(data["indices"], data["values"], strict=True):
            p, cost, release = value
            if "receipt_costs_usd" in record:
                cost = record["receipt_costs_usd"][cost]
            rows[names[index]] = [
                p,
                cost,
                releases[release] if release is not None else None,
                "",
                data["faults"].get(str(index), ""),
            ]
        receipts[arm] = rows
    record["receipts"] = receipts
    if "item_columns" in record:
        record["items"] = [
            {
                "name": names[i],
                "label": label,
                "rotation": rotation,
                "unchanged": unchanged,
            }
            for i, label, rotation, unchanged in record["items"]
        ]
    return record


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inputs():
    previous = load_previous()
    labels = json.loads((HERE / "description-reading-labels.json").read_text())
    sheets, _ = previous.load_sheets()
    live = previous.load_live()
    items = []
    for label in labels:
        name = label["name"]
        row = sheets[name]
        current = live.get(name)
        unchanged = current is not None and " ".join(
            row["description"].split()
        ) == " ".join(current["description"].split())
        state = {"record": previous._row_text(row)}
        items.append({**label, "unchanged": unchanged, "state_sha256": sha(state)})
    return previous, items, sheets


def original_question():
    previous = load_previous()
    return previous.question_set()["defect"]["instructions"].split(
        "\n\nDescription rules:\n"
    )[0]


def report(items, receipts, question, *, replay=False):
    population = Population(
        names=tuple(i["name"] for i in items),
        seeds=tuple(i["rotation"] for i in items),
    )
    labels = LabelSet(
        labels=tuple(i["label"] for i in items),
        provenance="Committed independent two-reader blind sheet consensus labels",
    )
    arms = tuple(
        ArmScores(
            name=key,
            probabilities=tuple(rows[i["name"]][0] for i in items),
            spend_usd=sum(rows[i["name"]][1] for i in items),
        )
        for key, rows in receipts.items()
    )
    return measure(
        population=population,
        question=QuestionForm(
            kind="description-agreement", text=question, asked=not replay
        ),
        labels=labels,
        arms=arms,
        negative_control=LabelSet(
            labels=labels.labels, provenance=f"planted labels from {arms[0].name}"
        ),
        pair_replicates=500,
    )


async def score(run, arm, question, items, sheets):
    previous = load_previous()
    validate_question(
        Population(
            names=tuple(i["name"] for i in items),
            seeds=tuple(i["rotation"] for i in items),
            texts=tuple(sheets[i["name"]]["description"] for i in items),
        ),
        QuestionForm(kind="description-agreement", text=question),
    )
    path = run / "transport.jsonl"
    ledger = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    cache = {r["request_sha256"]: r for r in ledger}
    spent = sum(r["usd"] for r in ledger)
    questions = {"defect": {"type": "noul", "instructions": question}}
    results = {}
    pending = 0.0
    limit = asyncio.Semaphore(8)
    for model in MODELS:
        rows = {}

        async def one(item, model=model, rows=rows):
            nonlocal spent, pending
            name = item["name"]
            state = {"record": previous._row_text(sheets[name])}
            request_hash = sha({"model": model, "state": state, "questions": questions})
            cached = cache.get(request_hash)
            if cached is None:
                if spent + pending + RESERVATION > CEILING:
                    raise RuntimeError(f"Budget reservation refused at USD {spent:.6f}")
                pending += RESERVATION
                releases = []
                try:
                    answers, cost = await acall_decisions(
                        model,
                        state,
                        questions,
                        service="standard-names",
                        max_retries=1,
                        record_release=releases.append,
                    )
                    probability = answers["defect"].get("noul")
                    fault = "" if probability is not None else "provider refusal"
                except Exception as exc:
                    probability, cost, fault = None, 0.0, f"{type(exc).__name__}: {exc}"
                cached = {
                    "arm": arm,
                    "model": model,
                    "name": name,
                    "request_sha256": request_hash,
                    "question_sha256": sha(question),
                    "state_sha256": item["state_sha256"],
                    "probability": probability,
                    "usd": float(cost),
                    "release": releases[-1] if releases else None,
                    "fault": fault,
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                with path.open("a") as handle:
                    handle.write(json.dumps(cached) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                cache[request_hash] = cached
                spent += cost
                pending -= RESERVATION
                if cost > RESERVATION:
                    raise RuntimeError(
                        "Provider cost exceeded reserved request exposure"
                    )
                if fault:
                    print(f"REFUSED {model} {name}: {fault}", flush=True)
                    # Check a model's first refusal before spending on its whole cohort.
                    if not rows:
                        raise RuntimeError(f"First request refused: {fault}")
            rows[name] = [
                cached["probability"],
                cached["usd"],
                cached["release"],
                cached["request_sha256"],
                cached["fault"],
            ]

        async def bounded(item, one=one):
            async with limit:
                await one(item)

        await one(items[0])
        await asyncio.gather(*(bounded(item) for item in items[1:]))
        results[f"{arm}: {model}"] = rows
        print(f"{arm} {model}: {len(rows)} rows; total USD {spent:.6f}", flush=True)
        record = read_record() if OUTPUT.exists() else {}
        record.setdefault("receipts", {}).update(results)
        record.setdefault("questions", {})[arm] = {
            "text": question,
            "sha256": sha(question),
        }
        write_json(OUTPUT, record)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "rules", "summarize"))
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    previous, items, sheets = inputs()
    unchanged = [i for i in items if i["unchanged"]]
    if args.mode == "baseline":
        question = original_question()
        receipts = asyncio.run(score(args.run, "baseline", question, items, sheets))
        record = read_record()
        record.update(
            {
                "status": "baseline-complete",
                "items": items,
                "receipt_columns": [
                    "probability",
                    "usd",
                    "served_release",
                    "request_sha256",
                    "fault",
                ],
                "baseline_full": report(items, receipts, question),
                "baseline_unchanged": report(unchanged, receipts, question),
                "exclusions": {
                    "changed": 314,
                    "absent": 69,
                    "unchanged": len(unchanged),
                },
                "published": json.loads(
                    (HERE / "description-reading.json").read_text()
                )["arms"],
                "comparison_note": "Fresh baseline uses the original question without rules on all 995 historical sheet records. Rule development and paired gain exclude 314 changed and 69 absent records. Published results used composition rules; fresh results omit them as authorized.",
            }
        )
        write_json(OUTPUT, record)
        rotations = record["baseline_unchanged"]["arms"]
        disagreements = []
        for item in unchanged:
            events = []
            for model, result in receipts.items():
                p = result[item["name"]][0]
                for rotation in rotations[model]["rotations"]:
                    if rotation["calibration_seed"] == item["rotation"]:
                        continue
                    flag = p is not None and p >= rotation["threshold"]
                    if flag != bool(item["label"]):
                        events.append(
                            [
                                model,
                                rotation["calibration_seed"],
                                p,
                                "miss" if item["label"] else "false_alarm",
                            ]
                        )
            if events:
                disagreements.append(
                    {
                        "name": item["name"],
                        "label": item["label"],
                        "kind": item["kind"],
                        "events": events,
                        "record": sheets[item["name"]],
                        "provenance": item["provenance"],
                    }
                )
        write_json(args.run / "disagreement-inputs.json", disagreements)
        print(
            f"DISAGREEMENTS {len(disagreements)} distinct unchanged items", flush=True
        )
    elif args.mode == "rules":
        from iter_codex.standard_names.prose_policy import description_rules_text

        question = original_question() + "\n\n" + description_rules_text()
        asyncio.run(score(args.run, "rules", question, unchanged, sheets))
    else:
        record = read_record()
        record["paired"] = report(
            unchanged, record["receipts"], record["questions"]["rules"]["text"]
        )
        record["status"] = "complete"
        record["spend_usd"] = sum(
            r[1] for rows in record["receipts"].values() for r in rows.values()
        )
        write_json(OUTPUT, record)
        print(
            json.dumps({"status": record["status"], "spend_usd": record["spend_usd"]})
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
