"""Replay production extraction and audit blind quantity judgments without graph writes."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import logging
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/r-20261204T180625279329-why-paths-get-no-name"
)
INPUT = Path("/home/ITER/mcintos/.cache/imas-codex-s17-evidence")
PREFIX = "decision-reading-lifts-sn-quality-s17"
OUT = Path(__file__).with_suffix(".json")
SEED = 20261204


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def interval(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [centre - half, centre + half]


def replay():
    from iter_codex.standard_names.sources import dd

    logging.getLogger(dd.__name__).setLevel(logging.WARNING)
    source = json.loads((INPUT / f"{PREFIX}.json").read_text())
    original = source["dispositions"]
    rows = {}
    drops = {}
    events = []
    target_functions = {
        "_apply_typed_dd_resolutions",
        "_apply_unit_overrides",
        "_qualify_sources",
        "enrich_paths",
    }

    def trace(frame, event, result):
        name = frame.f_code.co_name
        filename = frame.f_code.co_filename
        if not filename.endswith(
            ("/sources/dd.py", "/sources/dd_qualifier.py", "/enrichment.py")
        ):
            return None
        if event == "return" and name == "qualify_dd" and result is not None:
            candidate = frame.f_locals["candidate"]
            if not result.eligible:
                drops.setdefault(
                    candidate.source_id,
                    {
                        "stage": "qualification",
                        "reason": result.reason_code,
                        "detail": result.reason_detail,
                        "code": "iter_codex/standard_names/sources/dd_qualifier.py",
                        "line": frame.f_lineno,
                    },
                )
        if event == "call" and name in target_functions:
            incoming = frame.f_locals.get("results", frame.f_locals.get("paths", []))
            for row in incoming:
                rows.setdefault(row["path"], dict(row))
        if event == "return" and name in target_functions and isinstance(result, list):
            incoming = frame.f_locals.get("results", frame.f_locals.get("paths", []))
            kept = {row["path"] for row in result}
            for row in incoming:
                if row["path"] not in kept and row["path"] not in drops:
                    detail = frame.f_locals.get("skip_records", [])
                    reason = next(
                        (r for r in detail if r.get("source_id") == row["path"]), {}
                    )
                    drops[row["path"]] = {
                        "stage": name,
                        "reason": reason.get("skip_reason", name),
                        "detail": reason.get(
                            "skip_reason_detail",
                            "Removed by production stage; see raw trace",
                        ),
                        "code": "iter_codex/standard_names/sources/dd.py",
                        "line": frame.f_lineno,
                    }
            events.append(
                {
                    "function": name,
                    "input_unique": len({r["path"] for r in incoming}),
                    "output_unique": len(kept),
                }
            )
        return trace

    yielded = set()
    sys.settrace(trace)
    try:
        paths = list(original)
        for start in range(0, len(paths), 40):
            batches = dd.extract_dd_candidates(
                explicit_paths=paths[start : start + 40],
                force=True,
                write_skipped=False,
                max_batch_size=25,
            )
            yielded.update(item["path"] for batch in batches for item in batch.items)
            write(
                RUN / "replay-progress.json",
                {
                    "processed": start + len(paths[start : start + 40]),
                    "dropped": len(drops),
                    "yielded": len(yielded),
                },
            )
    finally:
        sys.settrace(None)
    raw_skips = json.loads((INPUT / f"{PREFIX}-compose-skips.json").read_text())
    composer = collections.defaultdict(list)
    for batch in raw_skips["raw"]:
        for item in batch["raw"]:
            composer[item["source_id"]].append(item["reason"])
    batch = json.loads((INPUT / f"{PREFIX}-batch.json").read_text())
    for b in batch["batches"]:
        for item in b["items"]:
            rows.setdefault(item["path"], item)
    records = []
    for path, disposition in original.items():
        if disposition == "qualifies":
            continue
        attribution = drops.get(path)
        if disposition == "dropped_by_composition" and path in yielded:
            attribution = {
                "stage": "composition",
                "reason": "composer_skip",
                "detail": composer.get(path, []),
                "provenance": "original production composition receipts supplied as evidence; extraction replay confirms admission",
            }
        records.append(
            {
                "path": path,
                "original": disposition,
                "attribution": attribution,
                "replayed_extraction_yields": path in yielded,
            }
        )
    controls = [
        p
        for p, d in original.items()
        if d == "qualifies" and p in yielded and p not in drops
    ]
    result = {
        "revision": __import__("subprocess")
        .check_output(["git", "rev-parse", "HEAD"], text=True)
        .strip(),
        "seed": SEED,
        "pool_size": 3018,
        "draw_size": 1400,
        "graph_writes": False,
        "spend_usd": 0,
        "records": records,
        "negative_control": {
            "path": controls[0] if controls else None,
            "drop_stage": None,
            "passes": bool(controls),
        },
        "trace": events,
        "input_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in INPUT.glob("*.json")
        },
        "extraction_reproduced": sum(
            p in drops
            for p, d in original.items()
            if d == "dropped_by_dd_qualification"
        ),
        "unattributed": sum(r["attribution"] is None for r in records),
    }
    write(RUN / "production-rows.json", rows)
    write(OUT, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ["extraction_reproduced", "unattributed", "negative_control"]
            }
        ),
        flush=True,
    )


async def read_blind():
    from iter_codex.discovery.base.llm import acall_decisions
    from iter_codex.settings import get_model

    data = json.loads(OUT.read_text())
    rows = json.loads((RUN / "production-rows.json").read_text())
    groups = collections.defaultdict(list)
    for record in data["records"]:
        if record["attribution"]:
            groups[record["attribution"]["reason"]].append(record["path"])
    rng = random.Random(SEED)
    sampled = []
    for reason in sorted(groups):
        sampled.extend(rng.sample(sorted(groups[reason]), min(20, len(groups[reason]))))
    rng.shuffle(sampled)
    packet = [
        {
            k: rows[p].get(k)
            for k in [
                "path",
                "description",
                "documentation",
                "unit",
                "data_type",
                "parent_description",
            ]
        }
        for p in sampled
    ]
    write(RUN / "blind-packet.json", packet)
    judgments = []
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(8)
    question = {
        "nameable": {
            "type": "noul",
            "instructions": "Does this record carry a physical quantity a standard name should state? Answer the probability of yes. Physical quantities include engineering geometry, durations, counts, dimensionless physical parameters, and plasma observables. Exclude identifiers, topology bookkeeping, generic configurable slots with no determinate physical meaning, and axes used only to index data. Decide from the definition and context, not merely the spelling. No dropping-stage information is available.",
        }
    }

    async def one(row):
        async with sem:
            if data["spend_usd"] >= 4:
                raise RuntimeError(
                    "USD 4 spend stop leaves USD 1 headroom for in-flight calls"
                )
            answers, cost = await acall_decisions(
                get_model("sn-name-reading-whole-rule"),
                {"record": json.dumps(row)},
                question,
                service="standard-names",
            )
            probability = answers["nameable"]["noul"]
            async with lock:
                data["spend_usd"] += float(cost or 0)
                judgments.append(
                    {
                        "path": row["path"],
                        "probability_nameable": probability,
                        "nameable": probability >= 0.5,
                        "cost_usd": cost,
                    }
                )
                write(RUN / "blind-judgments.json", judgments)
                write(OUT, data)

    await asyncio.gather(*(one(row) for row in packet))
    data["blind_reader"] = {
        "model": get_model("sn-name-reading-whole-rule"),
        "threshold": 0.5,
        "sample_unit": "qualification reason or composer stage",
        "question": question,
        "judgments": judgments,
        "blind": "only production path/description/documentation/unit/type/parent definition; no stage or reason",
    }
    by_path = {r["path"]: r for r in judgments}
    summary = []
    for reason, paths in sorted(groups.items()):
        selected = [by_path[p] for p in paths if p in by_path]
        wrong = sum(r["nameable"] for r in selected)
        ci = interval(wrong, len(selected))
        row = {
            "reason": reason,
            "count": len(paths),
            "sample_n": len(selected),
            "wrong_n": wrong,
            "wrong_share": wrong / len(selected),
            "wilson_95": ci,
            "extrapolated_pool_wrong_count": 3018
            * len(paths)
            / 1400
            * wrong
            / len(selected),
            "pool_interval": [3018 * len(paths) / 1400 * x for x in ci],
        }
        if ci[0] > 0.1:
            row["causes"] = [
                r
                for r in data["records"]
                if r["path"] in by_path
                and by_path[r["path"]]["nameable"]
                and r["path"] in paths
            ][:3]
        summary.append(row)
    data["summary"] = summary
    data["completed"] = data["unattributed"] == 0 and all(
        r["sample_n"] == min(20, r["count"]) for r in summary
    )
    write(OUT, data)
    print(
        json.dumps(
            {
                "attributed": len(data["records"]) - data["unattributed"],
                "blind_read": len(judgments),
                "spend_usd": data["spend_usd"],
                "summary": summary,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        replay()
    elif sys.argv[1] == "read":
        asyncio.run(read_blind())
