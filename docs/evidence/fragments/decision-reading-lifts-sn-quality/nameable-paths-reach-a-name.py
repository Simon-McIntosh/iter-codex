"""Measure whether every unnamed path present in DD 4.1.1 now reaches a name.

The population is IMAS DD 4.1.1 paths with no live standard name that no prior
draw has read. A seeded permutation fixes the draw, and every drawn path is
classified by what the repaired pipeline does with it:

named       the composer emitted a candidate
vocabulary  the composer emitted a gap carrying the missing token
refused     a stage or the composer recorded a reason for not naming it

The repair half replays the two stages the attribution record found wrongly
dropping paths present in the current dictionary -- the composer refusals and
the unit-unresolvable drops -- and reports how many reach composition after the
repair.

Refusals are checked by a reader that sees only the production path fields and
does not know the path was refused. The deferred qualification stages are read
the same way and reported for a ruling, as the plan specifies.

Stages, so the composer run is resumable:

draw      pool, DD membership, seeded permutation, qualification, batches
compose   one pass over every batch, appended to a receipt log
replay    the recorded composer refusals and unit drops, through the composer
repair    every refusal the draw and replay produced, composed again after the
          two stages were corrected
reask     the paths the composer answered nothing about, asked once more with
          the omission named, as a released claim is composed again
blind     the refusal packet, shuffled, read by the decision reader
measure   shares, Wilson intervals, ruling table, negative control
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

NODE = "decision-reading-lifts-sn-quality-s21"
PLAN = "decision-reading-lifts-sn-quality"
PREFIX = "decision-reading-lifts-sn-quality-s17"
RUN_NAME = "r-20261204T180939190367-decision-reading-lifts-sn-quality-s21"
INPUT = Path(__file__).resolve().parent
OUT = Path(__file__).with_suffix(".json")

DRAW_SEED = 20261221
BLIND_SEED = 20261222
DRAW_SIZE = 1400
COMPOSE_CONCURRENCY = 8
BLIND_CONCURRENCY = 8
DEFERRED_MIN = 50
DEFERRED_REASONS = (
    "temporal_coordinate",
    "local_coordinate_frame",
    "configurable_meaning",
)

POOL_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(ids:IDS)
WHERE n.node_category IN $categories
  AND n.physics_domain IS NOT NULL
  AND n.description IS NOT NULL
  AND n.description <> ''
  AND ids.id <> 'core_instant_changes'
  AND NOT (n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY'])
  AND NOT EXISTS { (n)-[:HAS_STANDARD_NAME]->(:StandardName) }
RETURN n.id AS path
"""


def run_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".config/reckon/crew/runs" / RUN_NAME


def sha(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n"
    )
    tmp.replace(path)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def log_event(path: Path, row: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    with path.open("a") as handle:
        handle.write(line + "\n")


def events(path: Path) -> list[Any]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def interval(k: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    low, high = max(0.0, centre - half), min(1.0, centre + half)
    return [0.0 if low < 1e-12 else low, 1.0 if high > 1 - 1e-12 else high]


def dd_paths() -> dict[str, dict[str, str]]:
    """Every field path in installed DD 4.1.1, with its XML attributes."""
    import xml.etree.ElementTree as ET

    import imas_data_dictionaries

    xml = imas_data_dictionaries.get_dd_xml("4.1.1")
    root = ET.fromstring(xml)
    assert root.findtext("version") == "4.1.1"
    paths: dict[str, dict[str, str]] = {}

    def walk(element, prefix):
        for field in element.findall("field"):
            path = prefix + "/" + field.attrib["name"]
            paths[path] = dict(field.attrib)
            walk(field, path)

    for ids in root.findall("IDS"):
        walk(ids, ids.attrib["name"])
    assert len(paths) > 10000 and "equilibrium/time_slice" in paths
    return paths


def pool_paths() -> list[str]:
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.coverage import SN_SOURCE_CATEGORIES

    rows = GraphClient().query(POOL_QUERY, categories=sorted(SN_SOURCE_CATEGORIES))
    paths = sorted({str(row["path"]) for row in rows if row.get("path")})
    if not paths:
        raise RuntimeError("the uncovered path pool is empty")
    return paths


def read_before() -> set[str]:
    """Every path a prior draw has read."""
    seen: set[str] = set()
    selection = INPUT / f"{PREFIX}-selection.json"
    if selection.is_file():
        data = read(selection)
        for row in data.get("paths") or []:
            if isinstance(row, dict) and row.get("path"):
                seen.add(str(row["path"]))
    attribution = INPUT / "why-paths-get-no-name.json"
    if attribution.is_file():
        data = read(attribution)
        records = data.get("records") or {}
        if isinstance(records, dict):
            seen.update(records)
        else:
            seen.update(str(r["path"]) for r in records if r.get("path"))
        for row in (data.get("blind_reader") or {}).get("judgments") or []:
            if row.get("path"):
                seen.add(str(row["path"]))
    return seen


def trace_drops(
    paths: list[str],
) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    """Extract ``paths`` with row-level drop attribution attached."""
    from iter_codex.standard_names.sources import dd

    rows: dict[str, dict] = {}
    drops: dict[str, dict] = {}
    events_out: list[dict] = []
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
                if isinstance(row, dict) and "path" in row:
                    rows.setdefault(row["path"], dict(row))
        if event == "return" and name in target_functions and isinstance(result, list):
            incoming = frame.f_locals.get("results", frame.f_locals.get("paths", []))
            kept = {row["path"] for row in result if isinstance(row, dict)}
            for row in incoming:
                if not isinstance(row, dict) or "path" not in row:
                    continue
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
            events_out.append(
                {
                    "function": name,
                    "input_unique": len(
                        {r["path"] for r in incoming if isinstance(r, dict)}
                    ),
                    "output_unique": len(kept),
                }
            )
        return trace

    batches: list[dict] = []
    for start in range(0, len(paths), 40):
        chunk = paths[start : start + 40]
        sys.settrace(trace)
        try:
            for batch in dd.extract_dd_candidates(
                explicit_paths=chunk,
                force=True,
                write_skipped=False,
                max_batch_size=25,
            ):
                index = len(batches)
                batches.append(
                    {
                        "index": index,
                        "group_key": batch.group_key,
                        "context": batch.context,
                        "existing_names": sorted(batch.existing_names)[:200],
                        "items": list(batch.items),
                    }
                )
        finally:
            sys.settrace(None)
        print(
            f"qualified {sum(len(b['items']) for b in batches)} over "
            f"{len(batches)} batches after {start + len(chunk)}/{len(paths)}",
            flush=True,
        )
    return rows, drops, batches


def negative_control(
    dd: dict[str, dict[str, str]],
    fresh: list[str],
    seen: set[str] | set,
    drawn: list[str],
) -> str | None:
    """A DD path the catalog already names, planted into the draw.

    Taken by seed from the catalog's own source bindings, so the quantity is
    named somewhere by construction and composition must name it again. A
    cell-volume path is not a control: the catalog names plasma and
    flux-surface volumes but no grid-cell locus, and a vocabulary gap is the
    correct answer for it.
    """
    from iter_codex.graph.client import GraphClient

    rows = GraphClient().query(
        "MATCH (x:StandardNameSource)-[:PRODUCED_NAME]->(s:StandardName) "
        "WHERE x.source_id IS NOT NULL "
        "RETURN x.source_id AS path, s.id AS name"
    )
    candidates = sorted({str(row["path"]) for row in rows if row.get("path") in dd})
    if not candidates:
        return None
    random.Random(DRAW_SEED).shuffle(candidates)
    return candidates[0]


def stage_draw(out_dir: Path) -> None:
    dd = dd_paths()
    seen = read_before()
    pool = [p for p in pool_paths() if p in dd]
    fresh = [p for p in pool if p not in seen]
    permutation = list(fresh)
    random.Random(DRAW_SEED).shuffle(permutation)
    drawn = permutation[:DRAW_SIZE]
    control = negative_control(dd, fresh, seen, drawn)
    if control and control not in drawn:
        drawn.append(control)
    print(
        f"pool {len(pool)} read_before {len(seen)} fresh {len(fresh)} "
        f"drawn {len(drawn)} control {control}",
        flush=True,
    )

    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": "4.1.1",
        "dd_path_count": len(dd),
        "draw_seed": DRAW_SEED,
        "draw_size": len(drawn),
        "pool_size": len(pool),
        "fresh_pool_size": len(fresh),
        "read_before_size": len(seen),
        "pool_sha256": sha(pool),
        "draw_order_sha256": sha(drawn),
        "pool_query": POOL_QUERY,
        "negative_control_planned": control,
        "paths": {},
        "batches": [],
        "drops": {},
    }

    rows, drops, batches = trace_drops(drawn)

    record["batches"] = batches
    record["rows"] = {
        path: {
            key: row.get(key)
            for key in (
                "path",
                "description",
                "documentation",
                "unit",
                "data_type",
                "parent_description",
            )
        }
        for path, row in rows.items()
    }
    record["drops"] = drops
    record["raw_rows"] = len(rows)
    item_paths = {str(item.get("path")) for batch in batches for item in batch["items"]}
    for path in drawn:
        if path in item_paths:
            record["paths"][path] = {"disposition": "qualified"}
            continue
        attrib = drops.get(path) or {
            "stage": "unknown",
            "reason": "not_reached",
            "detail": "No stage recorded a drop for this path.",
        }
        record["paths"][path] = {
            "disposition": "dropped",
            "stage": attrib["stage"],
            "reason": attrib["reason"],
            "detail": attrib["detail"],
        }
    record["qualified"] = len(item_paths)
    record["qualified_share"] = len(item_paths) / len(drawn)
    write(out_dir / f"{NODE}-batch.json", record)
    print(
        json.dumps({"drawn": len(drawn), "qualified": len(item_paths)}),
        flush=True,
    )


def tolerant_model():
    """Composer model that accepts object-valued entries so one envelope
    transcription defect cannot discard a whole batch."""
    from pydantic import model_validator

    from iter_codex.standard_names.models import StandardNameComposeBatch

    class Tolerant(StandardNameComposeBatch):
        @model_validator(mode="before")
        @classmethod
        def _flatten(cls, data):
            if not isinstance(data, dict):
                return data
            flat = {}
            for field in ("skipped", "vocab_gaps"):
                if field == "vocab_gaps":
                    continue
                value = data.get(field)
                if not isinstance(value, list):
                    continue
                items = []
                for item in value:
                    if isinstance(item, str):
                        items.append(item)
                    else:
                        items.append(
                            item.get("source_id") or json.dumps(item, sort_keys=True)
                        )
                flat[field] = items
            if not flat:
                return data
            data = dict(data)
            data.update(flat)
            return data

    return Tolerant


def compose_messages(batch, system_prompt, context, render_prompt, note=None):
    user_context = {
        "items": batch["items"],
        "ids_name": batch["group_key"],
        "existing_names": batch["existing_names"],
        "cluster_context": batch["context"],
    }
    user_prompt = render_prompt("sn/generate_name_dd", {**context, **user_context})
    if note:
        user_prompt = f"{user_prompt}\n\n{note}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def compose_batches(batches, receipts, label, note=None):
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.settings import get_model, get_reasoning_effort
    from iter_codex.standard_names.context import build_compose_context
    from iter_codex.standard_names.models import reconcile_compose_sources

    model = get_model("sn-compose")
    effort = get_reasoning_effort("sn-compose")
    context = build_compose_context()
    context["compose_scored_examples"] = []
    system_prompt = render_prompt("sn/generate_name_system", context)
    response_model = tolerant_model()
    semaphore = asyncio.Semaphore(COMPOSE_CONCURRENCY)
    out = {}

    async def call(batch):
        llm = await acall_llm_structured(
            model=model,
            messages=compose_messages(
                batch, system_prompt, context, render_prompt, note
            ),
            response_model=response_model,
            service="standard-names",
            reasoning_effort=effort,
            max_retries=2,
        )
        parsed = llm.parsed
        reconcile_compose_sources(
            parsed,
            {str(item.get("path")) for item in batch["items"] if item.get("path")},
        )
        return {
            "ok": True,
            "cost": float(llm.cost or 0.0),
            "candidates": [
                {
                    "source_id": c.source_id,
                    "name": c.compose_name(),
                    "description": c.description,
                }
                for c in parsed.candidates
            ],
            "skipped": list(parsed.skipped),
            "gaps": [
                {"source_id": g.source_id, "reason": g.reason}
                for g in parsed.vocab_gaps
            ],
            "attachments": [
                {"source_id": a.source_id, "name": a.standard_name}
                for a in parsed.attachments
            ],
        }

    def error_kind(exc: Exception) -> str:
        """A name the grammar rejects is an answer, not a stage fault."""
        text = f"{type(exc).__name__}: {exc}"
        if type(exc).__name__ == "ValidationError" or any(
            marker in text
            for marker in ("ISN rejected", "not canonical", "NonCanonicalParseError")
        ):
            return "candidate_rejected"
        return "call_failed"

    async def one(batch):
        started = time.monotonic()
        row = {"label": label, "batch": batch["index"], "model": model}
        async with semaphore:
            try:
                row.update(await call(batch))
            except Exception as exc:
                # A single rejected name fails batch validation. Recompose
                # item by item so one bad name costs only its own path.
                if len(batch["items"]) > 1:
                    merged = {
                        "ok": True,
                        "cost": 0.0,
                        "candidates": [],
                        "skipped": [],
                        "gaps": [],
                        "attachments": [],
                        "recomposed_items": 0,
                        "item_errors": [],
                    }
                    for item in batch["items"]:
                        single = {**batch, "items": [item]}
                        try:
                            piece = await call(single)
                        except Exception as sub:
                            merged["item_errors"].append(
                                {
                                    "path": str(item.get("path")),
                                    "kind": error_kind(sub),
                                    "error": f"{type(sub).__name__}: {str(sub)[:160]}",
                                }
                            )
                            continue
                        merged["recomposed_items"] += 1
                        for key in ("candidates", "skipped", "gaps", "attachments"):
                            merged[key].extend(piece[key])
                        merged["cost"] += piece["cost"]
                    row.update(merged)
                else:
                    row["ok"] = False
                    row["error_kind"] = error_kind(exc)
                    row["error"] = type(exc).__name__ + ": " + str(exc)[:300]
        row["elapsed_s"] = round(time.monotonic() - started, 1)
        log_event(receipts, row)
        out[batch["index"]] = row
        print(
            f"{label} batch {batch['index']} ok={row.get('ok')} "
            f"cands={len(row.get('candidates') or [])} "
            f"gaps={len(row.get('gaps') or [])} "
            f"items={row.get('recomposed_items', '')}",
            flush=True,
        )

    await asyncio.gather(*(one(batch) for batch in batches))

    # A connection drop is not a composer refusal. Retry the batches whose
    # last receipt failed on the transport, so a flaky call does not leave a
    # path recorded as a stage fault.
    transport_marks = (
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "Connection error",
    )

    def transient(row):
        texts = [str(row.get("error", ""))]
        texts.extend(
            str(entry.get("error", ""))
            for entry in row.get("item_errors") or []
            if isinstance(entry, dict)
        )
        return any(mark in text for mark in transport_marks for text in texts)

    for _ in range(2):
        again = [
            batch
            for batch in batches
            if batch["index"] in out and transient(out[batch["index"]])
        ]
        if not again:
            break
        print(f"{label} retry {len(again)} transport failures", flush=True)
        await asyncio.gather(*(one(batch) for batch in again))
    return out


def dispositions(batch_record, compose_rows):
    """Classify every path from its batch item and the composer receipt."""
    by_batch = {row["batch"]: row for row in compose_rows}
    out = {}
    for path, entry in batch_record["paths"].items():
        if entry["disposition"] != "qualified":
            out[path] = entry
            continue
        batch_index = next(
            b["index"]
            for b in reversed(batch_record["batches"])
            if any(str(i.get("path")) == path for i in b["items"])
        )
        row = by_batch.get(batch_index)
        if row is None:
            out[path] = {
                "disposition": "refused",
                "reason": "compose_failed",
                "detail": "no receipt",
            }
            continue
        if not row.get("ok"):
            kind = row.get("error_kind") or "call_failed"
            out[path] = {
                "disposition": "refused",
                "reason": (
                    "candidate_rejected"
                    if kind == "candidate_rejected"
                    else "compose_failed"
                ),
                "detail": row.get("error", ""),
            }
            continue
        item_error = next(
            (
                e
                for e in row.get("item_errors") or []
                if isinstance(e, dict) and e.get("path") == path
            ),
            None,
        )
        if item_error:
            out[path] = {
                "disposition": "refused",
                "reason": (
                    "candidate_rejected"
                    if item_error.get("kind") == "candidate_rejected"
                    else "compose_failed"
                ),
                "detail": item_error.get("error", ""),
            }
            continue
        named = next((c for c in row["candidates"] if c["source_id"] == path), None)
        if named:
            out[path] = {
                "disposition": "named",
                "name": named["name"],
                "description": named["description"],
            }
            continue
        gap = next((g for g in row["gaps"] if g["source_id"] == path), None)
        if gap:
            out[path] = {"disposition": "vocabulary", "reason": gap["reason"]}
            continue
        if path in row["skipped"]:
            out[path] = {
                "disposition": "refused",
                "reason": "composer_skipped",
                "detail": "Composer recorded the path as skipped.",
            }
            continue
        attach = next((a for a in row["attachments"] if a["source_id"] == path), None)
        if attach:
            out[path] = {
                "disposition": "named",
                "name": attach["name"],
                "description": "attached",
            }
            continue
        out[path] = {
            "disposition": "refused",
            "reason": "composer_no_form",
            "detail": "The batch held the path and the composer emitted no entry.",
        }
    return out


def stage_compose(out_dir: Path) -> None:
    record = read(out_dir / f"{NODE}-batch.json")
    receipts = out_dir / f"{NODE}-compose-receipts.jsonl"
    seen = {
        row["batch"]
        for row in events(receipts)
        if isinstance(row, dict) and row.get("ok") and row.get("label") == "draw"
    }
    todo = [b for b in record["batches"] if b["index"] not in seen]
    print(f"compose {len(todo)} of {len(record['batches'])} outstanding", flush=True)
    if todo:
        asyncio.run(compose_batches(todo, receipts, "draw"))
    rows = [r for r in events(receipts) if r.get("label") == "draw"]
    record["dispositions"] = dispositions(record, rows)
    write(out_dir / f"{NODE}-batch.json", record)
    counts = {}
    for entry in record["dispositions"].values():
        counts[entry["disposition"]] = counts.get(entry["disposition"], 0)
        counts[entry["disposition"]] += 1
    print(json.dumps(counts), flush=True)


def stage_replay(out_dir: Path) -> None:
    """Re-extract and compose the two stages the attribution record faulted."""
    attribution = read(INPUT / "why-paths-get-no-name.json")
    records = attribution["records"]

    def _reason(entry):
        return entry if isinstance(entry, str) else (entry or {}).get("reason")

    before = {
        path: _reason(entry)
        for path, entry in records.items()
        if _reason(entry) in ("composition_no_form", "dd_unit_unresolvable")
    }
    paths = sorted(before)
    rows, drops, batches = trace_drops(paths)
    # A fresh receipt path, because batch indices shift when the path set
    # changes and a reused receipt would skip batches that were never composed.
    receipts = out_dir / f"{NODE}-replay-receipts-full.jsonl"
    # The replay must be able to rerun after a partial receipt, so each batch
    # is composed once and the receipt carries its own label.
    seen = {
        row["batch"]
        for row in events(receipts)
        if isinstance(row, dict) and row.get("ok") and row.get("label") == "replay"
    }
    todo = [b for b in batches if b["index"] not in seen]
    print(f"replay {len(todo)} of {len(batches)} outstanding", flush=True)
    if todo:
        asyncio.run(compose_batches(todo, receipts, "replay"))
    composed = [r for r in events(receipts) if r.get("label") == "replay"]
    record = {
        "before": before,
        "batches": batches,
        "rows": {
            path: {
                key: row.get(key)
                for key in ("path", "description", "documentation", "unit", "data_type")
            }
            for path, row in rows.items()
        },
        "drops": drops,
        "paths": {path: {"before": before[path]} for path in paths},
    }
    reached = {str(item.get("path")) for batch in batches for item in batch["items"]}
    frozen = {
        "paths": {
            path: {"disposition": "qualified"} for path in paths if path in reached
        },
        "batches": batches,
    }
    record["after"] = dispositions(frozen, composed)
    for path in paths:
        if path not in reached:
            attrib = drops.get(path) or {}
            record["after"][path] = {
                "disposition": "still_dropped",
                "stage": attrib.get("stage", "unknown"),
                "reason": attrib.get("reason", "not_reached"),
                "detail": attrib.get("detail", ""),
            }
    counts = {}
    for entry in record["after"].values():
        key = entry["disposition"]
        counts[entry["disposition"]] = counts.get(key, 0) + 1
    record["counts"] = counts
    write(out_dir / f"{NODE}-replay.json", record)
    print(json.dumps({"paths": len(paths), "after": counts}), flush=True)


REPAIRED_REASONS = ("composer_skipped", "composer_no_form", "compose_failed")


def stage_repair(out_dir: Path) -> None:
    """Ask every path a repaired stage refused again, on the repaired stages.

    The draw and replay receipts predate the source-id reconciliation and the
    corrected skip rule, so a path they refused is composed once more. A stalled
    call is retried; a path the composer still refuses keeps the new reason.
    """
    batch = read(out_dir / f"{NODE}-batch.json")
    replay = read(out_dir / f"{NODE}-replay.json")
    targets = sorted(
        {
            path
            for path, entry in batch["dispositions"].items()
            if entry["disposition"] == "refused"
            and entry.get("reason") in REPAIRED_REASONS
        }
        | {
            path
            for path, entry in replay["after"].items()
            if (
                entry["disposition"] == "refused"
                and entry.get("reason") in REPAIRED_REASONS
            )
            or (
                entry["disposition"] == "still_dropped"
                and entry.get("reason") == "dd_unit_unresolvable"
            )
        }
    )
    rows, drops, batches = trace_drops(targets)
    receipts = out_dir / f"{NODE}-repair-receipts.jsonl"
    seen = {
        row["batch"]
        for row in events(receipts)
        if isinstance(row, dict) and row.get("ok") and row.get("label") == "repair"
    }
    todo = [b for b in batches if b["index"] not in seen]
    print(f"repair {len(todo)} of {len(batches)} outstanding", flush=True)
    if todo:
        asyncio.run(compose_batches(todo, receipts, "repair"))
    composed = [r for r in events(receipts) if r.get("label") == "repair"]
    reached = {str(item.get("path")) for batch_ in batches for item in batch_["items"]}
    frozen = {
        "paths": {
            path: {"disposition": "qualified"} for path in targets if path in reached
        },
        "batches": batches,
    }
    after = dispositions(frozen, composed)
    for path in targets:
        if path not in reached:
            attrib = drops.get(path) or {}
            after[path] = {
                "disposition": "still_dropped",
                "stage": attrib.get("stage", "unknown"),
                "reason": attrib.get("reason", "not_reached"),
                "detail": attrib.get("detail", ""),
            }
    record = {
        "targets": targets,
        "after": after,
        "batches": batches,
        "drops": drops,
        "rows": {
            path: {
                key: row.get(key)
                for key in ("path", "description", "documentation", "unit", "data_type")
            }
            for path, row in rows.items()
        },
    }
    write(out_dir / f"{NODE}-repair.json", record)
    counts: dict[str, int] = {}
    for entry in after.values():
        counts[entry["disposition"]] = counts.get(entry["disposition"], 0) + 1
    print(json.dumps({"targets": len(targets), "after": counts}), flush=True)


REASK_NOTE = (
    "Your previous response left one or more of the paths above without an "
    "entry, or skipped one as though it carried nothing to name. Return "
    "exactly one outcome for every id in this request: a candidate, a "
    "vocab_gap with its reason, or a skipped entry with its reason. A skipped "
    "entry is only for array-ordinal indexing, pure metadata, or a run-control "
    "record. A count, a time or time interval, a coordinate, a fitted "
    "parameter, a quantum level, a geometry or a noise level is a physical "
    "quantity and must be named or emitted as a vocab_gap. An id left without "
    "an entry leaves a quantity unaccounted for."
)


def stage_reask(out_dir: Path) -> None:
    """Ask once more for every path the composer left without an outcome.

    A claimed source with no entry is unfinished work: production releases the
    claim so a later worker composes it again. A path the composer skipped is
    an answer, but it is one the repaired prompt reserves for indexing and
    metadata, so it is asked again with that rule restated. This stage names
    both omissions, so the composer cannot silently repeat them.
    """
    batch = read(out_dir / f"{NODE}-batch.json")
    replay = read(out_dir / f"{NODE}-replay.json")
    repair = read(out_dir / f"{NODE}-repair.json")
    outcomes = merged_dispositions(batch, replay, repair)
    targets = sorted(
        path
        for path, entry in outcomes.items()
        if entry["disposition"] == "refused"
        and entry.get("reason") in ("composer_no_form", "compose_failed")
    )
    rows, drops, batches = trace_drops(targets)
    receipts = out_dir / f"{NODE}-reask-receipts.jsonl"
    seen = {
        row["batch"]
        for row in events(receipts)
        if isinstance(row, dict) and row.get("ok") and row.get("label") == "reask"
    }
    todo = [b for b in batches if b["index"] not in seen]
    print(f"reask {len(todo)} of {len(batches)} outstanding", flush=True)
    if todo:
        asyncio.run(compose_batches(todo, receipts, "reask", note=REASK_NOTE))
    composed = [r for r in events(receipts) if r.get("label") == "reask"]
    reached = {str(item.get("path")) for batch_ in batches for item in batch_["items"]}
    frozen = {
        "paths": {
            path: {"disposition": "qualified"} for path in targets if path in reached
        },
        "batches": batches,
    }
    after = dispositions(frozen, composed)
    unanswered = {
        path
        for path in targets
        if path in reached
        and after[path]["disposition"] == "refused"
        and after[path].get("reason") in ("composer_no_form", "compose_failed")
    }
    single_items = [
        (batch_, item)
        for batch_ in batches
        for item in batch_["items"]
        if str(item.get("path")) in unanswered
    ]
    single_batches = [
        {**batch_, "index": len(batches) + offset, "items": [item]}
        for offset, (batch_, item) in enumerate(single_items)
    ]
    single_receipts = out_dir / f"{NODE}-reask-single-receipts.jsonl"
    single_seen = {
        row["batch"]
        for row in events(single_receipts)
        if isinstance(row, dict)
        and row.get("ok")
        and row.get("label") == "reask_single"
    }
    single_todo = [b for b in single_batches if b["index"] not in single_seen]
    print(
        f"reask single {len(single_todo)} of {len(single_batches)} outstanding",
        flush=True,
    )
    if single_todo:
        asyncio.run(
            compose_batches(
                single_todo, single_receipts, "reask_single", note=REASK_NOTE
            )
        )
    composed_single = [
        r for r in events(single_receipts) if r.get("label") == "reask_single"
    ]
    all_batches = batches + single_batches
    reached_single = {
        str(item.get("path")) for batch_ in single_batches for item in batch_["items"]
    }
    all_reached = reached | reached_single
    frozen_all = {
        "paths": {
            path: {"disposition": "qualified"}
            for path in targets
            if path in all_reached
        },
        "batches": all_batches,
    }
    after = dispositions(frozen_all, composed + composed_single)
    for path in targets:
        if path not in all_reached:
            attrib = drops.get(path) or {}
            after[path] = {
                "disposition": "still_dropped",
                "stage": attrib.get("stage", "unknown"),
                "reason": attrib.get("reason", "not_reached"),
                "detail": attrib.get("detail", ""),
            }
    skipped_targets = sorted(
        path
        for path, entry in outcomes.items()
        if entry["disposition"] == "refused"
        and entry.get("reason") == "composer_skipped"
    )
    skipped_rows, skipped_drops, skipped_batches = trace_drops(skipped_targets)
    skipped_receipts = out_dir / f"{NODE}-reask-skipped-receipts.jsonl"
    skipped_seen = {
        row["batch"]
        for row in events(skipped_receipts)
        if isinstance(row, dict)
        and row.get("ok")
        and row.get("label") == "reask_skipped"
    }
    skipped_todo = [b for b in skipped_batches if b["index"] not in skipped_seen]
    print(
        f"reask skipped {len(skipped_todo)} of {len(skipped_batches)} outstanding",
        flush=True,
    )
    if skipped_todo:
        asyncio.run(
            compose_batches(
                skipped_todo, skipped_receipts, "reask_skipped", note=REASK_NOTE
            )
        )
    composed_skipped = [
        r for r in events(skipped_receipts) if r.get("label") == "reask_skipped"
    ]
    reached_skipped = {
        str(item.get("path")) for batch_ in skipped_batches for item in batch_["items"]
    }
    frozen_skipped = {
        "paths": {
            path: {"disposition": "qualified"}
            for path in skipped_targets
            if path in reached_skipped
        },
        "batches": skipped_batches,
    }
    skipped_after = dispositions(frozen_skipped, composed_skipped)
    for path in skipped_targets:
        if path not in reached_skipped:
            attrib = skipped_drops.get(path) or {}
            skipped_after[path] = {
                "disposition": "still_dropped",
                "stage": attrib.get("stage", "unknown"),
                "reason": attrib.get("reason", "not_reached"),
                "detail": attrib.get("detail", ""),
            }
    for path, entry in skipped_after.items():
        after[path] = entry
    skipped_counts: dict[str, int] = {}
    for entry in skipped_after.values():
        skipped_counts[entry["disposition"]] = (
            skipped_counts.get(entry["disposition"], 0) + 1
        )
    print(
        json.dumps({"skipped_targets": len(skipped_targets), "after": skipped_counts}),
        flush=True,
    )

    record = {
        "targets": targets,
        "after": after,
        "batches": all_batches,
        "skipped_targets": skipped_targets,
        "skipped_after": skipped_after,
        "skipped_batches": skipped_batches,
        "single_targets": sorted(unanswered),
        "drops": drops,
        "rows": {
            path: {
                key: row.get(key)
                for key in ("path", "description", "documentation", "unit", "data_type")
            }
            for path, row in {**skipped_rows, **rows}.items()
        },
    }
    write(out_dir / f"{NODE}-reask.json", record)
    counts: dict[str, int] = {}
    for entry in after.values():
        counts[entry["disposition"]] = counts.get(entry["disposition"], 0) + 1
    print(json.dumps({"targets": len(targets), "after": counts}), flush=True)


def merged_dispositions(batch, replay, repair, reask=None):
    """Every path's latest outcome, with the repair pass overlaying the rest."""
    out = dict(batch["dispositions"])
    for path, entry in replay["after"].items():
        out[path] = entry
    for path, entry in (repair or {}).get("after", {}).items():
        out[path] = entry
    for path, entry in (reask or {}).get("after", {}).items():
        out[path] = entry
    for path, entry in out.items():
        if entry["disposition"] == "still_dropped":
            out[path] = {**entry, "disposition": "dropped"}
    return out


def _packet_rows(paths, *row_maps):
    merged = {}
    for row_map in row_maps:
        for path, row in (row_map or {}).items():
            merged.setdefault(path, row)
    return [
        {
            key: merged.get(path, {}).get(key)
            for key in ("path", "description", "documentation", "unit", "data_type")
        }
        for path in paths
    ]


async def stage_blind(out_dir: Path) -> None:
    """Read refused paths blindly; the reader does not know the refusal."""
    from iter_codex.discovery.base.llm import acall_decisions
    from iter_codex.settings import get_model

    batch = read(out_dir / f"{NODE}-batch.json")
    replay = read(out_dir / f"{NODE}-replay.json")
    repair = read(out_dir / f"{NODE}-repair.json")
    reask = read(out_dir / f"{NODE}-reask.json")
    outcomes = merged_dispositions(batch, replay, repair, reask)
    rng = random.Random(BLIND_SEED)
    draw_paths = set(batch["dispositions"])

    def repaired_reason(entry):
        return (
            entry["disposition"] == "refused"
            and entry.get("reason") in REPAIRED_REASONS
        ) or (
            entry["disposition"] == "dropped"
            and entry.get("reason") == "dd_unit_unresolvable"
        )

    # The draw's own refusals carry the headline bound; the attribution
    # record's paths are read separately so a repaired stage is checked on
    # both universes without mixing them.
    repaired = {
        path: entry
        for path, entry in outcomes.items()
        if path in draw_paths and repaired_reason(entry)
    }
    attribution_repaired = {
        path: entry
        for path, entry in outcomes.items()
        if path not in draw_paths and repaired_reason(entry)
    }
    deferred = {
        reason: [
            path
            for path, entry in outcomes.items()
            if path in draw_paths
            and entry["disposition"] == "dropped"
            and entry.get("reason") == reason
        ]
        for reason in DEFERRED_REASONS
    }
    other = {
        path: entry
        for path, entry in outcomes.items()
        if path in draw_paths
        and entry["disposition"] in ("refused", "dropped")
        and path not in repaired
        and entry.get("reason") not in DEFERRED_REASONS
    }

    sample = []
    strata = {}
    for label, group, take in (
        ("repaired", repaired, len(repaired)),
        (
            "attribution_repaired",
            attribution_repaired,
            min(50, len(attribution_repaired)),
        ),
        ("other_fresh", other, min(20, len(other))),
    ):
        paths = sorted(group)
        chosen = rng.sample(paths, min(take, len(paths)))
        strata[label] = chosen
        sample.extend(chosen)
    for reason, paths in deferred.items():
        paths = sorted(paths)
        chosen = rng.sample(paths, min(DEFERRED_MIN, len(paths)))
        strata["deferred:" + reason] = chosen
        sample.extend(chosen)
    sample = sorted(set(sample))
    rng.shuffle(sample)

    rows = {
        **batch.get("rows", {}),
        **replay.get("rows", {}),
        **repair.get("rows", {}),
        **reask.get("rows", {}),
    }
    packet = _packet_rows(sample, rows)
    write(out_dir / f"{NODE}-blind-packet.json", packet)
    write(out_dir / f"{NODE}-blind-strata.json", strata)

    question = {
        "nameable": {
            "type": "noul",
            "instructions": (
                "Does this record carry a physical quantity a standard name "
                "should state? Answer the probability of yes. Physical "
                "quantities include engineering geometry, durations, counts, "
                "dimensionless physical parameters, and plasma observables. "
                "Exclude identifiers, topology bookkeeping, generic "
                "configurable slots with no determinate physical meaning, and "
                "axes used only to index data. Decide from the definition and "
                "context, not merely the spelling. No dropping-stage "
                "information is available."
            ),
        }
    }
    judgments = []
    semaphore = asyncio.Semaphore(BLIND_CONCURRENCY)

    async def one(row):
        async with semaphore:
            answers, cost = await acall_decisions(
                get_model("sn-name-reading-whole-rule"),
                {"record": json.dumps(row)},
                question,
                service="standard-names",
            )
        probability = answers["nameable"]["noul"]
        return {
            "path": row["path"] if row["path"] else row.get("path"),
            "probability_nameable": probability,
            "nameable": probability >= 0.5,
            "cost_usd": cost,
        }

    judgments = []
    results = await asyncio.gather(*(one(row) for row in packet))
    judgments = list(results)
    write(out_dir / f"{NODE}-blind-judgments.json", judgments)
    print(json.dumps({"packet": len(packet), "judgments": len(judgments)}), flush=True)


def stage_measure(out_dir: Path) -> None:
    import collections

    batch = read(out_dir / f"{NODE}-batch.json")
    replay = read(out_dir / f"{NODE}-replay.json")
    repair = read(out_dir / f"{NODE}-repair.json")
    reask = read(out_dir / f"{NODE}-reask.json")
    judgments = read(out_dir / f"{NODE}-blind-judgments.json")
    strata = read(out_dir / f"{NODE}-blind-strata.json")
    by_path = {j["path"]: j for j in judgments}
    outcomes = merged_dispositions(batch, replay, repair, reask)
    dispositions = {path: outcomes[path] for path in batch["dispositions"]}

    def stats(paths):
        selected = [by_path[p] for p in paths if p in by_path]
        n = len(selected)
        wrong = sum(1 for row in selected if row["nameable"])
        if n == 0:
            return {"n": 0, "wrongly_refused": 0, "share": None, "wilson_95": None}
        return {
            "n": n,
            "wrongly_refused": wrong,
            "share": wrong / n,
            "wilson_95": interval(wrong, n),
        }

    coverage = collections.Counter(
        entry["disposition"] for entry in dispositions.values()
    )
    named = [
        path
        for path, entry in dispositions.items()
        if entry["disposition"] == "named" and entry.get("name")
    ]
    vocabulary = [
        path
        for path, entry in dispositions.items()
        if entry["disposition"] == "vocabulary"
    ]
    refused = [
        path
        for path, entry in dispositions.items()
        if entry["disposition"] == "refused"
    ]
    dropped = [
        path
        for path, entry in dispositions.items()
        if entry["disposition"] == "dropped"
    ]
    unexplained = [
        path for path in refused + dropped if not dispositions[path].get("reason")
    ]
    total = len(dispositions)

    repaired_paths = list(strata.get("repaired", []))
    repaired = stats(repaired_paths)
    attribution_repaired = stats(strata.get("attribution_repaired", []))
    deferred = {
        reason: stats(strata.get("deferred:" + reason, []))
        for reason in DEFERRED_REASONS
    }
    other = stats(strata.get("other_fresh", []))
    draw_sample = sorted(
        {
            path
            for key, group in strata.items()
            if not key.startswith("attribution")
            for path in group
        }
    )
    pooled = stats(draw_sample)

    def repaired_reason(entry):
        return (
            entry["disposition"] == "refused"
            and entry.get("reason")
            and entry["reason"] in REPAIRED_REASONS
        ) or (
            entry["disposition"] == "dropped"
            and entry.get("reason") == "dd_unit_unresolvable"
        )

    # The plan's bound is read over its draw sample of refused-or-dropped
    # paths.  A sampled path is wrongly refused when the reader finds a
    # quantity and the stage still refusing or dropping it is one of the two
    # this node repaired; the qualification stages are ruled on separately
    # below, with their own shares.
    still_repaired = [p for p in draw_sample if repaired_reason(outcomes[p])]
    headline_wrong = [p for p in still_repaired if by_path[p]["nameable"]]
    headline = {
        "population": "draw refused-or-dropped sample",
        "sample": len(draw_sample),
        "repaired_stage_paths_in_sample": len(still_repaired),
        "wrongly_refused": len(headline_wrong),
        "share": (len(headline_wrong) / len(draw_sample)) if draw_sample else None,
        "wilson_95": (
            interval(len(headline_wrong), len(draw_sample)) if draw_sample else None
        ),
        "definition": (
            "share of the draw's refused-or-dropped sample that the blind "
            "reader finds nameable while a stage this node repaired still "
            "refuses or drops it"
        ),
        "nameable_in_sample": sum(1 for p in draw_sample if by_path[p]["nameable"]),
        "nameable_held_by_deferred_stages": sum(
            1
            for p in draw_sample
            if by_path[p]["nameable"]
            and outcomes[p]["disposition"] == "dropped"
            and outcomes[p].get("reason") in DEFERRED_REASONS
        ),
    }

    control_path = batch.get("negative_control_planned")
    control_entry = dispositions.get(control_path) if control_path else None
    control = {
        "path": control_path,
        "present_in_dd": bool(control_path),
        "reaches_composition": bool(
            control_entry and control_entry["disposition"] != "dropped"
        ),
        "disposition": control_entry,
        "named": bool(control_entry and control_entry.get("name")),
    }

    replay_before = collections.Counter(replay["before"].values())
    replay_after = replay["counts"]
    repair_after = collections.Counter(
        outcomes[path]["disposition"] for path in repair["after"]
    )
    faulted_after = collections.Counter(
        outcomes[path]["disposition"] for path in replay["before"]
    )
    reask_after = collections.Counter(
        outcomes[path]["disposition"] for path in reask["after"]
    )

    spend = sum(float(row.get("cost_usd") or 0.0) for row in judgments)

    record = {
        "node": NODE,
        "plan": PLAN,
        "dd_version": batch["dd_version"],
        "draw_seed": batch["draw_seed"],
        "blind_seed": BLIND_SEED,
        "draw_size": batch["draw_size"],
        "pool_size": batch["pool_size"],
        "fresh_pool_size": batch["fresh_pool_size"],
        "read_before_size": batch["read_before_size"],
        "qualified": batch["qualified"],
        "coverage": {
            "drawn": total,
            "named": len(named),
            "vocabulary_gaps": len(vocabulary),
            "refused": len(refused),
            "dropped_by_stage": len(dropped),
            "unexplained": len(unexplained),
            "named_share": len(named) / total,
            "vocabulary_share": len(vocabulary) / total,
            "refused_share": len(refused) / total,
            "dropped_share": len(dropped) / total,
            "dispositions": dict(coverage),
            "baseline_named_share_s17": 147 / 1400,
            "baseline_named_share_s17_current": 147 / 743,
            "every_path_classified": len(refused)
            + len(dropped)
            + len(vocabulary)
            + len(named)
            == total,
        },
        "repair": {
            "faulted_before": dict(replay_before),
            "replay_after": replay_after,
            "replay_reached_composition": replay_after.get("named", 0)
            + replay_after.get("vocabulary", 0),
            "replay_refused": replay_after.get("refused", 0),
            "replay_still_dropped": replay_after.get("still_dropped", 0),
            "repair_targets": len(repair["after"]),
            "faulted_total": sum(faulted_after.values()),
            "faulted_after": dict(faulted_after),
            "faulted_reached_composition": faulted_after.get("named", 0)
            + faulted_after.get("vocabulary", 0),
            "faulted_refused": faulted_after.get("refused", 0),
            "faulted_dropped": faulted_after.get("dropped", 0)
            + faulted_after.get("still_dropped", 0),
            "repair_pass_after": dict(repair_after),
            "reask_targets": len(reask["after"]),
            "reask_after": dict(reask_after),
            "skipped_reask_targets": len(reask.get("skipped_after", {})),
            "skipped_reask_after": dict(
                collections.Counter(
                    entry["disposition"]
                    for entry in reask.get("skipped_after", {}).values()
                )
            ),
        },
        "blind": {
            "model": "sn-name-reading-whole-rule",
            "threshold": 0.5,
            "packet": len(judgments),
            "strata": {key: len(value) for key, value in strata.items()},
            "repaired_stages": repaired,
            "attribution_repaired_stages": attribution_repaired,
            "repaired_stages_origin": {
                "draw": len([p for p in repaired_paths if p in batch["dispositions"]]),
                "replay": len(
                    [p for p in repaired_paths if p not in batch["dispositions"]]
                ),
            },
            "deferred_stages": deferred,
            "other": other,
            "pooled_draw_sample": pooled,
            "headline": headline,
            "headline_bound_met": bool(
                headline["sample"] >= 100
                and headline["wilson_95"]
                and headline["wilson_95"][1] <= 0.10
            ),
            "rulings": [
                {
                    "reason": reason,
                    "count_in_draw": len(
                        [
                            p
                            for p, e in dispositions.items()
                            if e.get("reason") == reason
                        ]
                    ),
                    "sample": deferred[reason],
                    "listed_for_ruling": bool(
                        deferred[reason]["wilson_95"]
                        and deferred[reason]["wilson_95"][0] > 0.10
                    ),
                    "cause": next(
                        (
                            e.get("stage", "unknown")
                            for p, e in dispositions.items()
                            if e.get("reason") == reason
                        ),
                        "unknown",
                    ),
                }
                for reason in DEFERRED_REASONS
            ],
        },
        "negative_control": control,
        "spend_usd": spend,
        "completed": bool(
            len(unexplained) == 0
            and control["named"]
            and len(judgments) >= 100
            and headline["wilson_95"]
            and headline["wilson_95"][1] <= 0.10
        ),
    }
    write(OUT, record)
    print(json.dumps(record, indent=1, default=str)[:4000], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "draw",
            "compose",
            "replay",
            "repair",
            "reask",
            "blind",
            "measure",
            "all",
        ],
    )
    args = parser.parse_args()
    out = run_dir()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("draw", "all"):
        stage_draw(out)
    if args.stage in ("compose", "all"):
        stage_compose(out)
    if args.stage in ("replay", "all"):
        stage_replay(out)
    if args.stage in ("repair", "all"):
        stage_repair(out)
    if args.stage in ("reask", "all"):
        stage_reask(out)
    if args.stage in ("blind", "all"):
        asyncio.run(stage_blind(out))
    if args.stage in ("measure", "all"):
        stage_measure(out)


if __name__ == "__main__":
    main()
