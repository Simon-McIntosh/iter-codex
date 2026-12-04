"""Measure whether composing several candidates raises the names that conform.

The population is data-dictionary paths with no live standard name, drawn by a
recorded seed. Each is put through the production composer more than once: the
first pass is the name production writes today, and the whole set of passes is
the candidate pool. Four forms are compared on the same paths:

current   the first pass, which is the single composition production runs;
select    the pool member the adopted decision reader gives the lowest break
          probability, ties broken by composition order;
seeded    a pool member drawn by a recorded seed, so the reader's judgement is
          separated from the mere fact of having a choice;
control   the pool member with the highest reader probability. It is not a
          competing form but the negative control, and it must not read better
          than the current form.

Every composed name is pooled, de-duplicated and shuffled into a blind packet,
then read by a chat reader outside the decision endpoint. The coordinating
session reads a second time and adjudicates; the decision reader that selects
in the select form never labels anything, so the form is not measured against
its own judgement.

Stages, so the long composition run is resumable:

draw       pool, seeded permutation, DD qualification, batch records
compose    passes over every batch, appended to a receipt log
selecting  reader probabilities and the four form choices per path
packet     blind packet, shuffled, plus the second-reading request
reading    the chat reader's blind verdicts
measure    agreement, break rates, paired differences, adoption decision

Every interval is owned elsewhere: Wilson by
iter_codex.standard_names.benchmark.wilson_interval, the paired bootstrap by
iter_codex.discovery.base.evaluation.bootstrap_interval, and Cohen's kappa by
iter_codex.discovery.base.evaluation.cohen_kappa.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

NODE = "decision-reading-lifts-sn-quality-s17"
PLAN = "decision-reading-lifts-sn-quality"

DRAW_SEED = 20261204
SHUFFLE_SEED = 20261205
SEEDED_PICK_SEED = 20261206
BOOTSTRAP_SEED = 20261207

# Passes over each batch. The first is the current composition; the whole set
# is the candidate pool.
PASSES = 4
# Composition calls in flight, kept well below the composer's own default.
COMPOSE_CONCURRENCY = 8
# DD paths drawn before qualification, in seeded order. The permutation is
# fixed, so a larger prefix extends the same draw rather than redrawing it.
DRAW_SIZE = 1400
# Paths needed with a candidate in every form.
TARGET_PATHS = 100
# Reader calls in flight.
READER_CONCURRENCY = 8

# The chat reader that produces the first blind reading. It is not the seat
# that selects in the supported form, so that form is not scored by the reader
# that chose its candidate.
BLIND_READER_MODEL = "openrouter/openai/gpt-6.1-sol"

# A second, different reader over the same blind packet. Its output is a draft
# for the coordinating session's adjudicating second reading, never the
# reference itself: the measure stage never consumes this file.
DRAFT_READER_MODEL = "deepseek-v4.1-flash"
DRAFT_READER_CONCURRENCY = 2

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


def _sha(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n"
    )
    tmp.replace(path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _log_event(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    with path.open("a") as handle:
        handle.write(line + "\n")


def _events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _item_row(item: dict[str, Any]) -> dict[str, Any]:
    """The record a name is read from: name, unit, definition, sources."""
    return {
        "sn_id": item.get("name"),
        "unit": item.get("unit"),
        "description": item.get("definition"),
        "source_descriptions": list(item.get("sources") or []),
    }


def _item_key(item: dict[str, Any]) -> str:
    return _sha(
        {
            "name": item.get("name"),
            "unit": item.get("unit") or "",
            "definition": item.get("definition") or "",
            "sources": list(item.get("sources") or []),
        }
    )


# ---------------------------------------------------------------------------
# draw


def _pool_paths() -> list[str]:
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.coverage import SN_SOURCE_CATEGORIES

    rows = GraphClient().query(POOL_QUERY, categories=sorted(SN_SOURCE_CATEGORIES))
    paths = sorted({str(row["path"]) for row in rows if row.get("path")})
    if not paths:
        raise RuntimeError("the uncovered path pool is empty")
    return paths


def stage_draw(out_dir: Path) -> None:
    from iter_codex.standard_names.sources.dd import extract_dd_candidates

    pool = _pool_paths()
    permutation = list(pool)
    random.Random(DRAW_SEED).shuffle(permutation)
    drawn = permutation[:DRAW_SIZE]
    record: dict[str, Any] = {
        "node": NODE,
        "plan": PLAN,
        "draw_seed": DRAW_SEED,
        "draw_size": len(drawn),
        "pool_size": len(pool),
        "pool_sha256": _sha(pool),
        "draw_order_sha256": _sha(drawn),
        "pool_query": POOL_QUERY,
        "paths": {},
        "batches": [],
    }
    items_by_path: dict[str, dict[str, Any]] = {}
    batch_of_path: dict[str, int] = {}
    batches_out: list[dict[str, Any]] = []
    for start in range(0, len(drawn), 40):
        chunk = drawn[start : start + 40]
        for batch in extract_dd_candidates(
            explicit_paths=chunk,
            force=True,
            write_skipped=False,
            max_batch_size=25,
        ):
            index = len(batches_out)
            batches_out.append(
                {
                    "index": index,
                    "source": batch.source,
                    "group_key": batch.group_key,
                    "mode": batch.mode,
                    "context": batch.context,
                    "existing_names": sorted(batch.existing_names)[:200],
                    "items": list(batch.items),
                    "paths": [str(item.get("path")) for item in batch.items],
                }
            )
            for item in batch.items:
                path = str(item.get("path"))
                items_by_path[path] = item
                batch_of_path[path] = index
        print(
            f"qualified {len(items_by_path)} items over {len(batches_out)} batches "
            f"after {start + len(chunk)}/{len(drawn)} drawn",
            flush=True,
        )
    record["batches"] = batches_out
    for path in drawn:
        if path in items_by_path:
            record["paths"][path] = {
                "disposition": "qualifies",
                "batch": batch_of_path[path],
            }
        else:
            record["paths"][path] = {"disposition": "dropped_by_dd_qualification"}
    _write(out_dir / f"{NODE}-batch.json", record)
    print(
        json.dumps(
            {
                "drawn": len(drawn),
                "pool": len(pool),
                "qualifying": len(items_by_path),
                "batches": len(batches_out),
            }
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# compose


def _compose_messages(batch: dict[str, Any]) -> list[dict[str, str]]:
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.standard_names.context import build_compose_context

    context = build_compose_context()
    context["compose_scored_examples"] = []
    system_prompt = render_prompt("sn/generate_name_system", context)
    user_context = {
        "items": batch["items"],
        "ids_name": batch["group_key"],
        "existing_names": batch["existing_names"],
        "cluster_context": batch["context"],
    }
    user_prompt = render_prompt("sn/generate_name_dd", {**context, **user_context})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


_SKIPPED_REPAIRS: list[dict[str, Any]] = []


def _tolerant_compose_model():
    """Composer response model that accepts object-valued skip entries.

    The local composer sometimes reports a skipped source as an object
    (``{"source_id": ..., "reason": ...}``) where the production schema
    requires a bare source-id string. That shape is a transcription defect in
    the *skipped* envelope only: the candidate list is untouched. Flatten each
    object to its source id so one envelope field cannot discard a whole
    batch, and keep the raw entries for the evidence record.
    """
    from pydantic import model_validator

    from iter_codex.standard_names.models import StandardNameComposeBatch

    class TolerantComposeBatch(StandardNameComposeBatch):
        @model_validator(mode="before")
        @classmethod
        def _flatten_skipped(cls, data: Any) -> Any:
            if not isinstance(data, dict):
                return data
            skipped = data.get("skipped")
            if not isinstance(skipped, list):
                return data
            flat: list[str] = []
            repaired = 0
            for item in skipped:
                if isinstance(item, str):
                    flat.append(item)
                else:
                    repaired += 1
                    value = None
                    if isinstance(item, dict):
                        value = (
                            item.get("source_id") or item.get("path") or item.get("id")
                        )
                    flat.append(
                        str(value) if value else json.dumps(item, sort_keys=True)
                    )
            if repaired:
                _SKIPPED_REPAIRS.append({"repaired": repaired, "raw": skipped})
            data = dict(data)
            data["skipped"] = flat
            return data

    return TolerantComposeBatch


async def stage_compose(out_dir: Path) -> None:
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.settings import get_model, get_reasoning_effort

    tolerant_batch = _tolerant_compose_model()

    record = _read(out_dir / f"{NODE}-batch.json")
    receipts = out_dir / f"{NODE}-compose-receipts.jsonl"
    by_index = {batch["index"]: batch for batch in record["batches"]}
    done = {
        (row["batch"], row["pass"])
        for row in _events(receipts)
        if row.get("ok")
        and row["batch"] in by_index
        and by_index[row["batch"]]["group_key"] == row.get("group_key")
    }
    model = get_model("sn-compose")
    effort = get_reasoning_effort("sn-compose")
    todo = [
        (batch, pass_index)
        for batch in record["batches"]
        for pass_index in range(PASSES)
        if (batch["index"], pass_index) not in done
    ]
    print(f"compose {len(todo)} calls outstanding over {PASSES} passes", flush=True)
    semaphore = asyncio.Semaphore(COMPOSE_CONCURRENCY)
    lock = asyncio.Lock()
    counter = {"done": 0, "failed": 0}

    async def one(batch: dict[str, Any], pass_index: int) -> None:
        messages = _compose_messages(batch)
        started = time.monotonic()
        row: dict[str, Any] = {
            "batch": batch["index"],
            "pass": pass_index,
            "model": model,
            "group_key": batch["group_key"],
        }
        async with semaphore:
            try:
                result, cost, _tokens = await acall_llm_structured(
                    model=model,
                    messages=messages,
                    response_model=tolerant_batch,
                    service="standard-names",
                    reasoning_effort=effort,
                    max_retries=2,
                )
                row["ok"] = True
                row["cost"] = float(cost or 0.0)
                row["candidates"] = [
                    {
                        "source_id": candidate.source_id,
                        "name": candidate.compose_name(),
                        "description": candidate.description,
                        "kind": candidate.kind,
                        "dd_paths": list(candidate.dd_paths),
                        "segments": candidate.segments.model_dump(mode="python"),
                    }
                    for candidate in result.candidates
                ]
                row["skipped"] = len(result.skipped)
                row["gaps"] = len(result.vocab_gaps)
                row["attachments"] = len(result.attachments)
            except Exception as exc:
                row["ok"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"[:500]
        row["elapsed_s"] = round(time.monotonic() - started, 1)
        async with lock:
            _log_event(receipts, row)
            counter["done"] += 1
            if not row.get("ok"):
                counter["failed"] += 1
            if counter["done"] % 20 == 0 or counter["done"] == len(todo):
                print(
                    f"compose {counter['done']}/{len(todo)} "
                    f"failed={counter['failed']} batch={batch['index']} pass={pass_index}",
                    flush=True,
                )

    await asyncio.gather(*(one(batch, pass_index) for batch, pass_index in todo))
    if _SKIPPED_REPAIRS:
        _write(
            out_dir / f"{NODE}-compose-skips.json",
            {
                "batches_repaired": len(_SKIPPED_REPAIRS),
                "entries_repaired": sum(r["repaired"] for r in _SKIPPED_REPAIRS),
                "raw": _SKIPPED_REPAIRS,
            },
        )


# ---------------------------------------------------------------------------
# selecting


def _form_entry(candidate: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": candidate["name"],
        "unit": item.get("unit"),
        "definition": candidate["description"],
        "sources": [item.get("description") or ""],
        "pass": candidate["pass"],
    }


async def stage_selecting(out_dir: Path) -> None:
    from iter_codex.settings import get_sn_name_reading_threshold
    from iter_codex.standard_names import name_reading

    record = _read(out_dir / f"{NODE}-batch.json")
    receipts = _events(out_dir / f"{NODE}-compose-receipts.jsonl")
    threshold = get_sn_name_reading_threshold()
    items = {
        str(item.get("path")): item
        for batch in record["batches"]
        for item in batch["items"]
    }
    pools: dict[str, list[dict[str, Any]]] = {path: [] for path in items}
    for row in sorted(receipts, key=lambda event: (event["pass"], event["batch"])):
        if not row.get("ok"):
            continue
        batch = record["batches"][row["batch"]]
        paths = set(batch["paths"])
        for order, candidate in enumerate(row["candidates"]):
            covered = [candidate["source_id"]]
            covered.extend(path for path in candidate["dd_paths"] if path in paths)
            for path in covered:
                if path in pools:
                    pools[path].append(
                        {"pass": row["pass"], "order": order, **candidate}
                    )
    for path, pool in pools.items():
        pool.sort(key=lambda entry: (entry["pass"], entry["order"]))
        distinct: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for entry in pool:
            if entry["name"] in seen_names:
                continue
            seen_names.add(entry["name"])
            distinct.append(entry)
        pools[path] = distinct
    current = {
        path: next((entry for entry in pool if entry["pass"] == 0), None)
        for path, pool in pools.items()
    }

    reader_receipts = out_dir / f"{NODE}-reader-receipts.jsonl"
    asked = {row["item_sha"]: row for row in _events(reader_receipts)}
    wanted: dict[str, dict[str, Any]] = {}
    for path, pool in pools.items():
        for entry in pool:
            form = _form_entry(entry, items[path])
            wanted.setdefault(_item_key(form), form)
    missing = [(key, form) for key, form in wanted.items() if key not in asked]
    print(f"reader calls outstanding {len(missing)} of {len(wanted)}", flush=True)
    semaphore = asyncio.Semaphore(READER_CONCURRENCY)

    async def ask(key: str, form: dict[str, Any]) -> None:
        async with semaphore:
            probability, cost = await asyncio.to_thread(
                name_reading.ask_adopted, _item_row(form)
            )
        _log_event(
            reader_receipts,
            {
                "item_sha": key,
                "probability": probability,
                "cost": round(float(cost or 0.0), 8),
            },
        )

    await asyncio.gather(*(ask(key, form) for key, form in missing))
    asked = {row["item_sha"]: row for row in _events(reader_receipts)}

    paths_out: list[dict[str, Any]] = []
    for path in record["paths"]:
        if record["paths"][path]["disposition"] != "qualifies":
            continue
        pool = pools.get(path) or []
        if not pool or current[path] is None:
            record["paths"][path]["disposition"] = "dropped_by_composition"
            continue
        item = items[path]
        scored = []
        for entry in pool:
            form = _form_entry(entry, item)
            receipt = asked.get(_item_key(form)) or {}
            scored.append(
                {
                    **form,
                    "probability": receipt.get("probability"),
                    "cost": receipt.get("cost"),
                }
            )
        if any(entry["probability"] is None for entry in scored):
            record["paths"][path]["disposition"] = "dropped_by_reader_refusal"
            continue
        by_probability = sorted(
            scored,
            key=lambda entry: (entry["probability"], entry["pass"]),
        )
        pick = random.Random(f"{SEEDED_PICK_SEED}:{path}").choice(scored)
        paths_out.append(
            {
                "path": path,
                "batch": record["paths"][path]["batch"],
                "current": next(entry for entry in scored if entry["pass"] == 0),
                "select": by_probability[0],
                "seeded": pick,
                "control": by_probability[-1],
                "pool": scored,
            }
        )
    _write(
        out_dir / f"{NODE}-selection.json",
        {
            "node": NODE,
            "plan": PLAN,
            "draw_seed": DRAW_SEED,
            "seeded_pick_seed": SEEDED_PICK_SEED,
            "reader_seat": name_reading.ADOPTED_SEAT,
            "reader_model": name_reading.ADOPTED_MODEL,
            "reader_threshold": threshold,
            "rules_version": name_reading.rules_version(),
            "paths": paths_out,
            "dispositions": {
                path: entry["disposition"] for path, entry in record["paths"].items()
            },
            "paths_with_a_form": len(paths_out),
        },
    )
    print(
        json.dumps(
            {
                "paths_with_a_form": len(paths_out),
                "candidates": sum(len(row["pool"]) for row in paths_out),
                "reader_usd": round(
                    sum(float(row.get("cost") or 0) for row in asked.values()), 6
                ),
            }
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# packet


def stage_packet(out_dir: Path) -> None:
    from iter_codex.standard_names import name_reading

    selection = _read(out_dir / f"{NODE}-selection.json")
    forms = ("current", "select", "seeded", "control")
    unique: dict[str, dict[str, Any]] = {}
    for row in selection["paths"]:
        for form in forms:
            unique.setdefault(_item_key(row[form]), row[form])
    ordered = sorted(unique.items(), key=lambda pair: pair[0])
    random.Random(SHUFFLE_SEED).shuffle(ordered)
    items_out: list[dict[str, Any]] = []
    id_by_key: dict[str, str | None] = {}
    for number, (key, entry) in enumerate(ordered, 1):
        item_id = f"n{number:04d}"
        id_by_key[key] = item_id
        items_out.append(
            {
                "id": item_id,
                "name": entry["name"],
                "unit": entry.get("unit"),
                "definition": entry.get("definition"),
                "sources": list(entry.get("sources") or []),
            }
        )
    for row in selection["paths"]:
        row["item_ids"] = {form: id_by_key[_item_key(row[form])] for form in forms}
    packet = {
        "node": NODE,
        "plan": PLAN,
        "rules_version": name_reading.rules_version(),
        "question": name_reading.ADOPTED_QUESTION_PREFIX,
        "shuffle_seed": SHUFFLE_SEED,
        "batch_size": len(items_out),
        "items": items_out,
        "items_sha256": _sha(items_out),
    }
    _write(out_dir / f"{NODE}-packet.json", packet)
    _write(out_dir / f"{NODE}-selection.json", selection)
    request = out_dir / f"{NODE}-second-reading-request.md"
    request.write_text(
        "# Second blind reading\n\n"
        f"Packet: `{out_dir / (NODE + '-packet.json')}`\n"
        f"Rules version: {name_reading.rules_version()}\n"
        f"Items: {len(items_out)}\n\n"
        "Read every item blind against the question in the packet's `question`\n"
        "field and the rules text at that version. An item carries a name, unit,\n"
        "definition and source descriptions; nothing in it says which composition\n"
        "form it came from.\n\n"
        "Write one JSON object to\n"
        f"`{out_dir / (NODE + '-reading-b.json')}` with shape\n\n"
        '    {"items": [{"id": "n0001", "breaks": 0.0, "label": 0, "reason": ""}]}\n\n'
        "label every item, `label` being 1 when the name breaks a rule.\n\n"
        "Then adjudicate every disagreement with the first reading: add\n"
        "`adjudicated_label` (0 or 1) and `adjudication_reason` to that item's\n"
        "entry. The adjudicated labels are the reference the forms are scored\n"
        "against.\n",
    )
    print(
        json.dumps(
            {
                "items": len(items_out),
                "request": str(request),
                "shuffle_seed": SHUFFLE_SEED,
            }
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# reading


async def _run_reader(out_dir: Path, model: str, out_name: str) -> None:
    from iter_codex.discovery.base.llm import acall_llm
    from iter_codex.standard_names import name_reading

    packet = _read(out_dir / f"{NODE}-packet.json")
    threshold = name_reading.adopted_threshold()
    instruction = (
        name_reading.ADOPTED_QUESTION_PREFIX
        + "\n\n"
        + name_reading.reading_rules_text()
        + "\n\nReply with one JSON object and nothing else: "
        '{"breaks": <number between 0 and 1>}'
    )
    semaphore = asyncio.Semaphore(
        READER_CONCURRENCY if model == BLIND_READER_MODEL else DRAFT_READER_CONCURRENCY
    )

    def parse(text: str) -> float | None:
        body = text.strip()
        if body.startswith("```"):
            parts = body.split("```")
            body = (
                parts[1].split("\n", 1)[1]
                if len(parts) > 1 and "\n" in parts[1]
                else ""
            )
        try:
            value = float(json.loads(body)["breaks"])
        except (ValueError, KeyError, TypeError, IndexError):
            return None
        return min(1.0, max(0.0, value))

    async def one(item: dict[str, Any]) -> dict[str, Any]:
        row = _item_row(item)
        probability, cost, raw, error = None, 0.0, "", ""
        async with semaphore:
            for attempt in range(3):
                try:
                    response, spent = await acall_llm(
                        model,
                        [
                            {"role": "system", "content": instruction},
                            {"role": "user", "content": name_reading._row_text(row)},
                        ],
                        max_tokens=400 if model == BLIND_READER_MODEL else 2000,
                        temperature=0.0,
                        service="standard-names",
                    )
                    cost += float(spent or 0.0)
                    raw = response.choices[0].message.content or ""
                    probability = parse(raw)
                except Exception as exc:
                    probability = None
                    error = f"{type(exc).__name__}: {exc}"[:300]
                if probability is not None:
                    break
                await asyncio.sleep(2 * (attempt + 1))
        return {
            "id": item["id"],
            "probability": probability,
            "label": None if probability is None else int(probability >= threshold),
            "cost": round(cost, 8),
            "raw": raw[:200],
            "error": error,
        }

    results = await asyncio.gather(*(one(item) for item in packet["items"]))
    refused = [row["id"] for row in results if row["probability"] is None]
    _write(
        out_dir / out_name,
        {
            "node": NODE,
            "plan": PLAN,
            "reader": "chat",
            "model": model,
            "rules_version": name_reading.rules_version(),
            "threshold": threshold,
            "packet_sha256": packet["items_sha256"],
            "items": results,
            "refused": refused,
            "usd": round(sum(row["cost"] for row in results), 6),
        },
    )
    print(
        json.dumps(
            {
                "items": len(results),
                "flagged": sum(1 for row in results if row["label"] == 1),
                "refused": len(refused),
                "usd": round(sum(row["cost"] for row in results), 6),
            }
        ),
        flush=True,
    )


async def stage_reading(out_dir: Path) -> None:
    await _run_reader(out_dir, BLIND_READER_MODEL, f"{NODE}-reading-a.json")


async def stage_reading_draft(out_dir: Path) -> None:
    await _run_reader(out_dir, DRAFT_READER_MODEL, f"{NODE}-reading-b-draft.json")


# ---------------------------------------------------------------------------
# measure


def _wilson(successes: int, total: int) -> list[float]:
    from iter_codex.standard_names.benchmark import wilson_interval

    low, high = wilson_interval(successes, total)
    return [round(low, 4), round(high, 4)]


def _paired(a: list[int], b: list[int]) -> dict[str, Any]:
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    draw = bootstrap_interval(
        [index % 2 for index in range(len(a))],
        [float(value) for value in a],
        scores_b=[float(value) for value in b],
        copy_groups=list(range(len(a))),
        n_resamples=2000,
        seed=BOOTSTRAP_SEED,
        statistic=lambda _labels, scores: float(np.mean(scores)),
    )
    return {
        "difference": round(float(np.mean(a)) - float(np.mean(b)), 4),
        "interval": [round(draw["lower"], 4), round(draw["upper"], 4)],
        "level": draw["level"],
        "seed": draw["seed"],
        "resamples": draw["n_resamples"],
    }


def _reading_labels(path: Path) -> dict[str, dict[str, Any]]:
    payload = _read(path)
    return {row["id"]: row for row in payload["items"]}


def _agreement(
    reading_a: dict[str, dict[str, Any]], reading_b: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    from iter_codex.discovery.base.evaluation import cohen_kappa

    common = sorted(set(reading_a) & set(reading_b))
    both = [
        item
        for item in common
        if reading_a[item].get("label") is not None
        and reading_b[item].get("label") is not None
    ]
    agree = [
        item for item in both if reading_a[item]["label"] == reading_b[item]["label"]
    ]
    disagree = [item for item in both if item not in set(agree)]
    rate = 1.0 - len(agree) / len(both) if both else 1.0
    return {
        "items_read_twice": len(both),
        "agree": len(agree),
        "disagree": len(disagree),
        "disagreement_rate": round(rate, 4),
        "kappa": round(
            cohen_kappa(
                [reading_a[item]["label"] for item in both],
                [reading_b[item]["label"] for item in both],
            ),
            4,
        )
        if both
        else None,
        "disagreements": disagree,
    }


# ---------------------------------------------------------------------------
# measure


def stage_measure(out_dir: Path, write_paths: Path) -> None:
    selection = _read(out_dir / f"{NODE}-selection.json")
    packet = _read(out_dir / f"{NODE}-packet.json")
    reading_a = _reading_labels(out_dir / f"{NODE}-reading-a.json")
    second_path = out_dir / f"{NODE}-reading-b.json"
    record: dict[str, Any] = {
        "node": NODE,
        "plan": PLAN,
        "rules_version": selection["rules_version"],
        "draw_seed": DRAW_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "seeded_pick_seed": SEEDED_PICK_SEED,
        "paths_with_a_form": len(selection["paths"]),
        "items_blind": len(packet["items"]),
        "dispositions": selection["dispositions"],
        "reading_a": {
            "model": BLIND_READER_MODEL,
            "threshold": selection["reader_threshold"],
            "flagged": sum(1 for row in reading_a.values() if row.get("label") == 1),
        },
    }
    if not second_path.is_file():
        record["labels_reliable"] = False
        descriptive = _describe_record(
            selection, reading_a, out_dir / f"{NODE}-reading-b-draft.json"
        )
        record["descriptive"] = {
            key: descriptive.get(key)
            for key in (
                "basis",
                "paths_scored",
                "forms",
                "comparisons",
                "draft",
                "agreement_a_vs_draft",
            )
        }
        draft = descriptive.get("draft") or {}
        record["labels_note"] = (
            "the coordinating session's second reading was not delivered, so "
            "agreement could not be measured and nothing was adopted; the local "
            f"draft second reading parsed {draft.get('parsed', 0)} of "
            f"{draft.get('items', 0)} items, below the 100 the plan needs"
        )
        record["adoption"] = {"adopted": False, "reason": record["labels_note"]}
        _write(write_paths / f"{NODE}.json", record)
        print(json.dumps({"adopted": False, "reason": "second reading missing"}))
        return

    reading_b = _reading_labels(second_path)
    agreement = _agreement(reading_a, reading_b)
    record["agreement"] = {
        key: value for key, value in agreement.items() if key != "disagreements"
    }
    adjudicated = {
        item: reading_b[item].get("adjudicated_label")
        for item in agreement["disagreements"]
    }
    unadjudicated = [item for item, label in adjudicated.items() if label not in (0, 1)]
    reliable = (
        agreement["items_read_twice"] >= 100
        and agreement["disagreement_rate"] <= 0.15
        and not unadjudicated
    )
    record["labels_reliable"] = reliable
    record["unadjudicated"] = len(unadjudicated)
    if not reliable:
        record["labels_note"] = (
            "the two readings do not meet the agreement rule, so no reference "
            "labels exist and composition is left unchanged"
        )
        record["adoption"] = {"adopted": False, "reason": record["labels_note"]}
        _write(write_paths / f"{NODE}.json", record)
        print(json.dumps({"adopted": False, "reason": "labels not reliable"}))
        return

    # The first reading labels every item; the second reading and its
    # adjudication correct the ones it covers. An item read once keeps its
    # first label, which is the reading the first reader gave blind.
    reference: dict[str, int] = {
        item: int(row["label"])
        for item, row in reading_a.items()
        if row.get("label") is not None
    }
    for item in agreement["disagreements"]:
        reference[item] = int(adjudicated[item])
    _write(write_paths / f"{NODE}.json", record)

    paths = [
        row
        for row in selection["paths"]
        if all(
            row["item_ids"][form] in reference
            for form in ("current", "select", "seeded", "control")
        )
    ]
    record["paths_scored"] = len(paths)
    if len(paths) < TARGET_PATHS:
        record["labels_note"] = (
            f"only {len(paths)} paths carry all four forms in the reference labels, "
            f"below the {TARGET_PATHS} the measure needs"
        )
        record["adoption"] = {"adopted": False, "reason": record["labels_note"]}
        _write(write_paths / f"{NODE}.json", record)
        print(json.dumps({"adopted": False, "reason": "too few paths"}))
        return

    receipts = _events(out_dir / f"{NODE}-compose-receipts.jsonl")
    compose_usd = sum(
        float(row.get("cost") or 0.0) for row in receipts if row.get("ok")
    )
    compose_per_pass = compose_usd / PASSES
    reader_usd = sum(
        float(row.get("cost") or 0.0)
        for row in _events(out_dir / f"{NODE}-reader-receipts.jsonl")
    )

    def form_measure(form: str) -> dict[str, Any]:
        labels = [int(reference[row["item_ids"][form]]) for row in paths]
        breaks = sum(labels)
        accepted = len(labels) - breaks
        compose_part = compose_per_pass if form == "current" else compose_usd
        select_part = reader_usd if form in ("select", "control") else 0.0
        spend = compose_part + select_part
        return {
            "paths": len(labels),
            "breaks": breaks,
            "break_rate": round(breaks / len(labels), 4),
            "wilson": _wilson(breaks, len(labels)),
            "accepted": accepted,
            "spend": {
                "compose_usd": round(compose_part, 6),
                "select_usd": round(select_part, 6),
                "usd_per_accepted_name": round(spend / accepted, 6)
                if accepted
                else None,
            },
            "labels": labels,
        }

    forms = {
        form: form_measure(form) for form in ("current", "select", "seeded", "control")
    }
    select_vs_current = _paired(forms["select"]["labels"], forms["current"]["labels"])
    select_vs_seeded = _paired(forms["select"]["labels"], forms["seeded"]["labels"])
    adopted = (
        select_vs_current["interval"][1] < 0 and select_vs_seeded["interval"][1] < 0
    )
    record["forms"] = {
        form: {key: value for key, value in data.items() if key != "labels"}
        for form, data in forms.items()
    }
    record["comparisons"] = {
        "select_minus_current": select_vs_current,
        "select_minus_seeded": select_vs_seeded,
    }
    record["negative_control"] = {
        "control_break_rate": forms["control"]["break_rate"],
        "current_break_rate": forms["current"]["break_rate"],
        "control_no_lower_than_current": forms["control"]["break_rate"]
        >= forms["current"]["break_rate"],
    }
    record["adoption"] = {
        "rule": (
            "adopt candidate selection only when both paired intervals lie "
            "wholly below zero"
        ),
        "adopted": adopted,
    }
    record["spend"] = {
        "compose_usd_total": round(compose_usd, 6),
        "compose_usd_per_pass": round(compose_per_pass, 6),
        "reader_selection_usd": round(reader_usd, 6),
        "reader_a_usd": _read(out_dir / f"{NODE}-reading-a.json").get("usd"),
        "total_usd": round(
            compose_usd
            + reader_usd
            + float(_read(out_dir / f"{NODE}-reading-a.json").get("usd") or 0.0),
            6,
        ),
    }
    for name in ("batch", "selection", "packet", "reading-a", "reading-b"):
        source = out_dir / f"{NODE}-{name}.json"
        if source.is_file():
            _write(write_paths / source.name, _read(source))
    _write(write_paths / f"{NODE}.json", record)
    print(
        json.dumps(
            {
                "paths": len(paths),
                "break_rate": {form: forms[form]["break_rate"] for form in forms},
                "select_vs_current": select_vs_current,
                "select_vs_seeded": select_vs_seeded,
                "adopted": adopted,
                "negative_control": record["negative_control"],
            }
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# describe


def _describe_record(
    selection: dict[str, Any],
    reading_a: dict[str, dict[str, Any]],
    draft_path: Path,
) -> dict[str, Any]:
    """Per-form rates from the first reading alone, with the draft agreement.

    These rates are a reading of the instrument, not an adoption: the plan
    requires a second reading and its adjudication before a form can be scored.
    """
    record: dict[str, Any] = {
        "node": NODE,
        "plan": PLAN,
        "basis": (
            "first blind reading alone; descriptive only, not an adoption. "
            "the plan requires a second reading and its adjudication before a "
            "form can be scored"
        ),
        "paths_with_a_form": len(selection["paths"]),
        "reader_a_flagged": sum(
            1 for row in reading_a.values() if row.get("label") == 1
        ),
    }
    if draft_path.is_file():
        draft_payload = _read(draft_path)
        draft_rows = _reading_labels(draft_path)
        record["draft"] = {
            "model": draft_payload.get("model"),
            "items": len(draft_rows),
            "parsed": sum(
                1 for row in draft_rows.values() if row.get("label") is not None
            ),
            "refused": len(draft_payload.get("refused") or []),
            "usd": draft_payload.get("usd"),
        }
        record["agreement_a_vs_draft"] = {
            key: value
            for key, value in _agreement(reading_a, draft_rows).items()
            if key != "disagreements"
        }
    paths = [
        row
        for row in selection["paths"]
        if all(
            row["item_ids"][form] in reading_a
            for form in ("current", "select", "seeded", "control")
        )
    ]
    forms = {}
    for form in ("current", "select", "seeded", "control"):
        labels = [int(reading_a[row["item_ids"][form]]["label"]) for row in paths]
        breaks = sum(labels)
        forms[form] = {
            "paths": len(labels),
            "breaks": breaks,
            "break_rate": round(breaks / len(labels), 4),
            "wilson": _wilson(breaks, len(labels)),
        }
    record["forms"] = forms
    record["paths_scored"] = len(paths)
    if len(paths) >= 2:
        select_labels = [
            int(reading_a[row["item_ids"]["select"]]["label"]) for row in paths
        ]
        current_labels = [
            int(reading_a[row["item_ids"]["current"]]["label"]) for row in paths
        ]
        seeded_labels = [
            int(reading_a[row["item_ids"]["seeded"]]["label"]) for row in paths
        ]
        record["comparisons"] = {
            "select_minus_current": _paired(select_labels, current_labels),
            "select_minus_seeded": _paired(select_labels, seeded_labels),
        }
    return record


def stage_describe(out_dir: Path, write_paths: Path) -> None:
    """Write the descriptive record described above."""
    selection = _read(out_dir / f"{NODE}-selection.json")
    reading_a = _reading_labels(out_dir / f"{NODE}-reading-a.json")
    record = _describe_record(
        selection, reading_a, out_dir / f"{NODE}-reading-b-draft.json"
    )
    _write(write_paths / f"{NODE}-descriptive.json", record)
    print(
        json.dumps({"paths": record["paths_scored"], "forms": record["forms"]}),
        flush=True,
    )


# ---------------------------------------------------------------------------
# entry point


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "draw",
            "compose",
            "selecting",
            "packet",
            "reading",
            "reading-draft",
            "measure",
            "describe",
        ),
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--write-paths", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "draw":
        stage_draw(args.out_dir)
    elif args.stage == "compose":
        asyncio.run(stage_compose(args.out_dir))
    elif args.stage == "selecting":
        asyncio.run(stage_selecting(args.out_dir))
    elif args.stage == "packet":
        stage_packet(args.out_dir)
    elif args.stage == "reading":
        asyncio.run(stage_reading(args.out_dir))
    elif args.stage == "reading-draft":
        asyncio.run(stage_reading_draft(args.out_dir))
    elif args.stage == "measure":
        stage_measure(args.out_dir, args.write_paths)
    elif args.stage == "describe":
        stage_describe(args.out_dir, args.write_paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
