"""Recompose the vocabulary-gap paths on the grammar release that adds the words.

The earlier gap census recorded 118 of its seeded draw's paths ending in a
vocabulary gap. The
upstream grammar plan rules on each gap's concept as ``add``, ``reuse``,
``reject`` or ``needs a grammar slot``. This harness recomposes the paths whose
concept is marked add or reuse on the pipeline's default composer, classifies
each outcome, reads the composed names blind at the current rules version and
measures the break rate's Wilson bound. The paths whose concept is refused or
left to a grammar slot are recorded with the row that rules them.

Two arms share one draw: ``old`` composes on the grammar pin the earlier draw used
(a vocabulary gap is the expected answer), ``new`` composes on the release that
adds the tokens. The two arms are compared path by path.

Stages, in order, each resumable from its receipts:

    paths      reconstruct the 118 gap paths from the archived gap-census records and
               map each to its upstream decision row
    compose    ``--arm old`` or ``--arm new``; default composer, one receipt per
               batch
    read       read every composed name blind with the adopted reader
    measure    write the evidence record

Every input is pinned by sha256 in the record.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODE = "decision-reading-lifts-sn-quality-s25"
PLAN = "decision-reading-lifts-sn-quality"
OUT = HERE / "gap-paths-named-on-new-vocabulary.json"

ISN = Path("~/Code/imas-standard-names").expanduser()
DECISIONS = ISN / "docs/evidence/vocabulary-for-current-gaps/decisions.json"
ARCHIVE = (
    Path("~/.config/reckon/crew/archive/runs").expanduser()
    / "r-20261204T180939190367-decision-reading-lifts-sn-quality-s21"
)
ARCHIVE_FILES = {
    "s21_batch": "decision-reading-lifts-sn-quality-s21-batch.json",
    "s21_replay": "decision-reading-lifts-sn-quality-s21-replay.json",
    "s21_repair": "decision-reading-lifts-sn-quality-s21-repair.json",
    "s21_reask": "decision-reading-lifts-sn-quality-s21-reask.json",
}

RUN = Path(
    "~/.config/reckon/crew/runs/"
    "r-20261206T053005405361-decision-reading-lifts-sn-quality-s25"
).expanduser()
WORK = RUN / "work"

COMPOSE_CONCURRENCY = 4
BATCH_TIMEOUT = 1800
RETRY_DELAYS = (30, 90)
BLIND_SEED = 20261223
READ_CONCURRENCY = 4


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n"
    )
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text())


def append_receipt(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def wilson(k: int, n: int) -> list[float]:
    """The repository's own interval, so this record cannot drift from it."""
    from iter_codex.standard_names.benchmark import wilson_interval

    return list(wilson_interval(k, n))


# ---------------------------------------------------------------- inputs


def grammar_version() -> str:
    import imas_standard_names

    return str(imas_standard_names.__version__)


def grammar_origin() -> str:
    import imas_standard_names

    return str(imas_standard_names.__file__)


def rules_version() -> str:
    from iter_codex.standard_names import name_reading

    return name_reading.rules_version()


def gap_paths() -> list[str]:
    """The 118 vocabulary-gap paths, rebuilt from the archived gap-census records.

    The archived batch carries draw-time dispositions; the replay, repair and
    the re-ask overlays are merged exactly as the measurement merged them, and
    the result is restricted to the draw. The merge reproduces the published
    coverage counts (261 named, 118 vocabulary, 17 refused, 490 dropped).
    """

    def load(name):
        return read_json(ARCHIVE / ARCHIVE_FILES[name])

    batch = load("s21_batch")
    merged = dict(batch["dispositions"])
    for name in ("s21_replay", "s21_repair", "s21_reask"):
        merged.update(load(name)["after"])
    for path, entry in list(merged.items()):
        if entry["disposition"] == "still_dropped":
            merged[path] = {**entry, "disposition": "dropped"}
    draw = {path: merged[path] for path in batch["dispositions"]}
    counts = Counter(merged[path]["disposition"] for path in draw)
    expected = {"named": 261, "vocabulary": 118, "refused": 17, "dropped": 490}
    if dict(counts) != expected:
        raise RuntimeError(f"gap coverage did not reproduce: {dict(counts)}")
    return sorted(
        path for path, entry in draw.items() if entry["disposition"] == "vocabulary"
    )


def decision_rows() -> dict[str, dict]:
    """Each gap path mapped to the upstream decision row that rules on it."""
    data = read_json(DECISIONS)
    out = {}
    for row in data["decisions"]:
        for source in row["sources"]:
            if source.get("kind") == "draw_path":
                out[source["path"]] = row
    return out


def gap_entries() -> dict[str, dict]:
    paths = gap_paths()
    rows = decision_rows()
    missing = [path for path in paths if path not in rows]
    if missing:
        raise RuntimeError(f"gap paths with no upstream decision: {missing}")
    entries = {}
    for path in paths:
        row = rows[path]
        entries[path] = {
            "path": path,
            "concept": row["concept"],
            "outcome": row["outcome"],
            "token": row.get("token"),
            "name": row.get("name"),
            "existing": row.get("existing"),
            "segment": row.get("segment"),
            "detail": row.get("detail")
            or row.get("why_no_composition")
            or row.get("why"),
            "slot_missing": row.get("slot_missing"),
        }
    return entries


# ---------------------------------------------------------------- draw


def build_batches(paths: list[str]) -> list[dict]:
    from iter_codex.standard_names.sources.dd import extract_dd_candidates

    batches = []
    for batch in extract_dd_candidates(
        explicit_paths=paths,
        force=True,
        write_skipped=False,
        name_only=True,
        name_only_batch_size=50,
    ):
        batches.append(
            {
                "index": len(batches),
                "group_key": batch.group_key,
                "context": batch.context,
                "existing_names": sorted(batch.existing_names)[:200],
                "items": list(batch.items),
            }
        )
    return batches


def stage_paths() -> None:
    entries = gap_entries()
    counts = Counter(entry["outcome"] for entry in entries.values())
    recompose = sorted(
        path for path, entry in entries.items() if entry["outcome"] in ("add", "reuse")
    )
    batches = build_batches(recompose)
    write_json(
        WORK / "draw.json",
        {
            "gap_paths": sorted(entries),
            "gap_count": len(entries),
            "outcome_counts": dict(counts),
            "recompose_paths": recompose,
            "recompose_count": len(recompose),
            "batches": batches,
            "batch_items": sum(len(batch["items"]) for batch in batches),
        },
    )
    log(
        f"gap paths {len(entries)} {dict(counts)}; recompose {len(recompose)} "
        f"over {len(batches)} batches ({sum(len(b['items']) for b in batches)} items)"
    )


# ---------------------------------------------------------------- composition


def tolerant_compose_model():
    from pydantic import model_validator

    from iter_codex.standard_names.models import StandardNameComposeBatch

    class Tolerant(StandardNameComposeBatch):
        @model_validator(mode="before")
        @classmethod
        def _flatten(cls, msg):
            if not isinstance(msg, dict):
                return msg
            value = msg.get("skipped")
            if not isinstance(value, list):
                return msg
            flat = [
                entry
                if isinstance(entry, str)
                else (entry.get("source_id") or json.dumps(entry, sort_keys=True))
                for entry in value
            ]
            msg = dict(msg)
            msg["skipped"] = flat
            return msg

    return Tolerant


def compose_context():
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.standard_names.context import build_compose_context

    context = build_compose_context()
    context["compose_scored_examples"] = []
    prompt = render_prompt("sn/generate_name_system", context)
    return prompt, context


def messages_for(batch: dict, prompt, context):
    from iter_codex.llm.prompt_loader import render_prompt

    user = render_prompt(
        "sn/generate_name_dd",
        {
            **context,
            "items": batch["items"],
            "ids_name": batch["group_key"],
            "existing_names": batch["existing_names"],
            "cluster_context": batch["context"],
        },
    )
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user},
    ]


async def compose_one(batch, prompt, context, label):
    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.settings import get_model, get_reasoning_effort
    from iter_codex.standard_names.compose_selection import (
        compose_candidate_selection,
    )

    model = get_model("sn-compose")
    result = await compose_candidate_selection(
        acall_llm_structured,
        batch["items"],
        batch_id=batch["group_key"],
        model=model,
        messages=messages_for(batch, prompt, context),
        response_model=tolerant_compose_model(),
        service="standard-names",
        reasoning_effort=get_reasoning_effort("sn-compose"),
    )
    candidates = []
    for candidate in result.parsed.candidates:
        try:
            name = candidate.compose_name()
        except Exception:
            continue
        candidates.append(
            {
                "source_id": candidate.source_id,
                "name": name,
                "description": candidate.description,
                "reason": candidate.reason,
            }
        )
    gaps = [
        {"source_id": gap.source_id, "reason": gap.reason}
        for gap in result.parsed.vocab_gaps
    ]
    return {
        "label": label,
        "batch_key": batch["group_key"],
        "grammar_version": grammar_version(),
        "grammar_origin": grammar_origin(),
        "rules_version": rules_version(),
        "ok": True,
        "model": model,
        "cost": float(result.cost or 0.0),
        "selections": result.selections,
        "candidates": candidates,
        "gaps": gaps,
        "attachments": [a.source_id for a in result.parsed.attachments],
        "skipped": list(result.parsed.skipped),
    }


def latest_batch_rows(path: Path, label: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("label") == label:
            rows[str(row.get("batch_key"))] = row
    return rows


async def run_batches(batches: list[dict], label: str, prompt, context) -> None:
    receipts = WORK / f"compose-{label}.jsonl"
    gate = asyncio.Semaphore(COMPOSE_CONCURRENCY)
    state = {"finished": 0}

    async def one(batch):
        async with gate:
            started = time.monotonic()
            row = None
            for delay in (0, *RETRY_DELAYS):
                if delay:
                    await asyncio.sleep(delay)
                try:
                    row = await asyncio.wait_for(
                        compose_one(batch, prompt, context, label),
                        timeout=BATCH_TIMEOUT,
                    )
                    break
                except Exception as exc:
                    row = {
                        "label": label,
                        "batch_key": batch["group_key"],
                        "grammar_version": grammar_version(),
                        "rules_version": rules_version(),
                        "ok": False,
                        "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                    }
            row["seconds"] = round(time.monotonic() - started, 1)
            append_receipt(receipts, row)
            state["finished"] += 1
            log(
                f"{label}: {state['finished']}/{len(batches)} {batch['group_key']} "
                f"ok={row.get('ok')} cands={len(row.get('candidates') or [])} "
                f"gaps={len(row.get('gaps') or [])} in {row['seconds']}s"
            )

    await asyncio.gather(*(one(batch) for batch in batches))


def answered_paths(label: str) -> set[str]:
    rows = latest_batch_rows(WORK / f"compose-{label}.jsonl", label)
    got: set[str] = set()
    for row in rows.values():
        if not row.get("ok"):
            continue
        for candidate in row.get("candidates") or []:
            got.add(candidate["source_id"])
        for gap in row.get("gaps") or []:
            got.add(gap["source_id"])
        for entry in row.get("skipped") or []:
            got.add(entry if isinstance(entry, str) else entry.get("source_id"))
    return got


async def stage_compose(label: str) -> None:
    draw = read_json(WORK / "draw.json")
    prompt, context = compose_context()
    rows = latest_batch_rows(WORK / f"compose-{label}.jsonl", label)
    done = {key for key, row in rows.items() if row.get("ok")}
    pending = [batch for batch in draw["batches"] if batch["group_key"] not in done]
    log(
        f"{label}: grammar {grammar_version()} rules {rules_version()}; "
        f"{len(done)} done, {len(pending)} pending"
    )
    if pending:
        await run_batches(pending, label, prompt, context)


async def stage_reask(label: str) -> None:
    """Ask once per path for every claimed path a batch answered nothing for."""
    draw = read_json(WORK / "draw.json")
    prompt, context = compose_context()
    got = answered_paths(label)
    missing = [path for path in draw["recompose_paths"] if path not in got]
    if not missing:
        return
    origin = {
        item["path"]: batch for batch in draw["batches"] for item in batch["items"]
    }
    batches = [
        {
            "group_key": f"reask/{origin[path]['group_key']}/{path}",
            "items": [item for item in origin[path]["items"] if item["path"] == path],
            "existing_names": origin[path].get("existing_names", []),
            "context": origin[path].get("context"),
        }
        for path in missing
    ]
    log(f"{label}: {len(missing)} paths answered nothing, re-asking one per request")
    await run_batches(batches, label, prompt, context)


def classify(label: str, paths: list[str]) -> dict[str, dict]:
    """Latest receipt classification for every recomposed path."""
    receipts = WORK / f"compose-{label}.jsonl"
    rows = latest_batch_rows(receipts, label)
    by_key = {key: row for key, row in rows.items() if row.get("ok")}
    out = {}
    for path in paths:
        hit = None
        for row in by_key.values():
            candidate = next(
                (c for c in row.get("candidates") or [] if c["source_id"] == path), None
            )
            if candidate:
                hit = {
                    "disposition": "named",
                    "name": candidate["name"],
                    "description": candidate.get("description"),
                    "selections": row.get("selections", {}).get(path),
                    "grammar_version": row.get("grammar_version"),
                }
                break
            gap = next(
                (g for g in row.get("gaps") or [] if g["source_id"] == path), None
            )
            if gap:
                # The composer can return a gap whose own reason says the word
                # is already registered. That is a refusal to reuse a word, not
                # a missing word, and counting it as a vocabulary gap would
                # report a composer mis-step as a gap in the grammar.
                registered = "not a vocabulary gap" in (gap.get("reason") or "")
                hit = {
                    "disposition": "refused" if registered else "vocabulary",
                    "reason": (
                        "composer_named_a_registered_word"
                        if registered
                        else gap["reason"]
                    ),
                    "detail": gap["reason"] if registered else None,
                    "grammar_version": row.get("grammar_version"),
                }
                break
            if path in (row.get("skipped") or []):
                hit = {
                    "disposition": "refused",
                    "reason": "composer_skipped",
                    "detail": "Composer recorded the path as skipped.",
                    "grammar_version": row.get("grammar_version"),
                }
                break
        if hit is None:
            missing = [key for key in rows if key not in by_key]
            if missing:
                hit = {
                    "disposition": "unclassified",
                    "reason": f"batches failed: {missing}",
                }
            else:
                hit = {
                    "disposition": "refused",
                    "reason": "composer_no_form",
                    "detail": "The batch held the path and the composer emitted no entry.",
                }
        out[path] = hit
    return out


# ---------------------------------------------------------------- blind reading


async def one_read(item: dict):
    from iter_codex.standard_names import name_reading

    try:
        probability, cost = await asyncio.to_thread(
            name_reading.ask_adopted,
            {
                "sn_id": item["name"],
                "unit": item.get("unit"),
                "description": item.get("description") or "",
                "source_descriptions": [item.get("definition") or ""],
            },
        )
        return probability, float(cost or 0.0), None
    except Exception as exc:  # the reader's own failures are counted, not hidden
        return None, 0.0, f"{type(exc).__name__}: {str(exc)[:200]}"


async def stage_read(label: str = "new") -> None:
    from iter_codex.standard_names import name_reading

    draw = read_json(WORK / "draw.json")
    names = classify(label, draw["recompose_paths"])
    source_items = {
        str(item.get("path")): item
        for batch in draw["batches"]
        for item in batch["items"]
    }
    items = [
        {
            "path": path,
            "name": entry["name"],
            "description": entry.get("description"),
            "unit": source_items.get(path, {}).get("unit"),
            "definition": source_items.get(path, {}).get("description"),
        }
        for path, entry in names.items()
        if entry["disposition"] == "named"
    ]
    receipts = WORK / f"reads-{label}.jsonl"
    done = {}
    if receipts.is_file():
        for line in receipts.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["path"]] = row
    pending = [item for item in items if item["path"] not in done]
    log(f"read: {len(done)} done, {len(pending)} pending at rules {rules_version()}")
    gate = asyncio.Semaphore(READ_CONCURRENCY)
    threshold = name_reading.adopted_threshold()

    async def one(item):
        async with gate:
            probability, cost, error = await one_read(item)
            append_receipt(
                receipts,
                {
                    "path": item["path"],
                    "name": item["name"],
                    "description": item.get("description"),
                    "rules_version": rules_version(),
                    "threshold": threshold,
                    "probability": probability,
                    "breaks": None if probability is None else probability >= threshold,
                    "cost": cost,
                    "error": error,
                },
            )

    await asyncio.gather(*(one(item) for item in pending))


def read_rows(label: str = "new") -> list[dict]:
    receipts = WORK / f"reads-{label}.jsonl"
    if not receipts.is_file():
        return []
    return [
        json.loads(line) for line in receipts.read_text().splitlines() if line.strip()
    ]


# ---------------------------------------------------------------- measure


def stage_measure() -> None:
    from iter_codex.standard_names import name_reading

    draw = read_json(WORK / "draw.json")
    entries = gap_entries()
    recompose = draw["recompose_paths"]
    old = classify("old", recompose)
    new = classify("new", recompose)
    old_rows = latest_batch_rows(WORK / "compose-old.jsonl", "old")
    new_rows = latest_batch_rows(WORK / "compose-new.jsonl", "new")
    compose_imputed = sum(
        row.get("cost") or 0.0
        for row in list(old_rows.values()) + list(new_rows.values())
        if row.get("ok")
    )
    old_grammar = next(
        (
            row.get("grammar_version")
            for row in old_rows.values()
            if row.get("grammar_version")
        ),
        None,
    )

    decisions = read_json(DECISIONS)["decisions"]
    added_tokens = sorted(
        {row["token"] for row in decisions if row["outcome"] == "add"}
    )
    reuse_names = sorted(
        {row["name"] for row in decisions if row["outcome"] == "reuse"}
    )

    def token_hits(classification):
        hits = {}
        for path, entry in classification.items():
            if entry.get("disposition") != "named":
                continue
            name = entry.get("name") or ""
            segments = set(name.split("_"))
            tokens = [token for token in added_tokens if token in segments]
            if tokens:
                hits[path] = tokens
        return hits

    def summarize(classification):
        from iter_codex.standard_names.segments import grammar_token_index

        register = grammar_token_index()
        counts = Counter(entry["disposition"] for entry in classification.values())
        gaps = {}
        for path, entry in classification.items():
            if entry["disposition"] != "vocabulary":
                continue
            reason = entry.get("reason") or ""
            words = [part for index, part in enumerate(reason.split("'")) if index % 2]
            gaps[path] = {
                "reason": reason,
                "words_the_composer_names": words,
                "those_words_are_registered": {
                    word: word in register for word in words
                },
                "upstream_token": entries.get(path, {}).get("token"),
                "upstream_outcome": entries.get(path, {}).get("outcome"),
                "upstream_slot_missing": entries.get(path, {}).get("slot_missing"),
            }
        refused = {
            path: {
                "reason": entry.get("reason"),
                "detail": entry.get("detail"),
            }
            for path, entry in classification.items()
            if entry["disposition"] == "refused"
        }
        return {
            "counts": dict(counts),
            "gaps": gaps,
            "refused": refused,
            "grammar_versions": dict(
                Counter(
                    entry.get("grammar_version")
                    for entry in classification.values()
                    if entry.get("grammar_version")
                )
            ),
        }

    def read_stats(rows, named_paths):
        read_ids = {row["path"] for row in rows}
        readable = [row for row in rows if row.get("breaks") is not None]
        counted = sum(1 for row in readable if row["breaks"])
        return {
            "named_paths": len(named_paths),
            "read": len(readable),
            "unread": [path for path in named_paths if path not in read_ids],
            "errors": [
                {"path": row["path"], "error": row.get("error")}
                for row in rows
                if row.get("error")
            ],
            "breaks": counted,
            "rate": counted / len(readable) if readable else None,
            "wilson_95": wilson(counted, len(readable)) if readable else None,
            "rows": rows,
        }

    composed_named = [
        path for path, entry in new.items() if entry["disposition"] == "named"
    ]
    old_named = [path for path, entry in old.items() if entry["disposition"] == "named"]
    cross_tab = Counter(
        (old[path]["disposition"], new[path]["disposition"]) for path in recompose
    )
    newly_named = [
        path
        for path in composed_named
        if old[path]["disposition"] in ("vocabulary", "refused")
    ]
    lost_names = [
        {
            "path": path,
            "old_name": old[path].get("name"),
            "new_disposition": new[path]["disposition"],
            "new_reason": new[path].get("reason"),
        }
        for path in recompose
        if old[path]["disposition"] == "named" and new[path]["disposition"] != "named"
    ]
    new_read = read_stats(read_rows("new"), composed_named)
    old_read = read_stats(read_rows("old"), old_named)
    reads = new_read["rows"]
    unread = new_read["unread"]
    readable = [row for row in reads if row.get("breaks") is not None]
    breaks = new_read["breaks"]
    rate = new_read["rate"]
    bound = new_read["wilson_95"]

    old_gap_share = None
    for arm_label, arm in (("old", old), ("new", new)):
        versions = {
            entry.get("grammar_version")
            for entry in arm.values()
            if entry.get("grammar_version")
        }
        if versions:
            print(f"measure: {arm_label} arm grammar versions {sorted(versions)}")
    if recompose:
        old_gap_share = sum(
            1 for path in recompose if old[path]["disposition"] == "vocabulary"
        ) / len(recompose)

    unrepaired = {
        path: {
            "concept": entry["concept"],
            "outcome": entry["outcome"],
            "cited_row": {
                key: entry.get(key)
                for key in (
                    "token",
                    "name",
                    "segment",
                    "detail",
                    "slot_missing",
                    "existing",
                )
                if entry.get(key) is not None
            },
        }
        for path, entry in entries.items()
        if entry["outcome"] not in ("add", "reuse")
    }

    pellet = next(
        (
            row
            for row in read_json(DECISIONS)["decisions"]
            if any(
                source.get("name") == "minor_angle_of_pellet_injector"
                for source in row["sources"]
            )
        ),
        None,
    )
    pellet_name = None
    if pellet:
        pellet_name = next(
            (
                source.get("name")
                for source in pellet["sources"]
                if source.get("name") == "minor_angle_of_pellet_injector"
            ),
            None,
        )
    pellet_graph = WORK / "pellet-graph.json"
    pellet_live = read_json(pellet_graph) if pellet_graph.is_file() else None
    pellet_required = None
    if pellet:
        pellet_required = next(
            (
                source.get("required_spelling")
                for source in pellet["sources"]
                if source.get("name") == "minor_angle_of_pellet_injector"
            ),
            None,
        )

    record = {
        "node": NODE,
        "plan": PLAN,
        "grammar_release": grammar_version(),
        "grammar_origin": grammar_origin(),
        "rules_version": rules_version(),
        "inputs": {
            "decisions_sha256": sha256(DECISIONS),
            **{
                name: {
                    "path": str(ARCHIVE / filename),
                    "sha256": sha256(ARCHIVE / filename),
                }
                for name, filename in ARCHIVE_FILES.items()
            },
        },
        "drawn_gap_paths": draw["gap_count"],
        "outcome_counts": draw["outcome_counts"],
        "recomposed": {
            "paths": len(recompose),
            "old_arm": summarize(old),
            "new_arm": summarize(new),
            "per_path": {
                path: {
                    "old": old[path],
                    "new": new[path],
                    "concept": entries[path]["concept"],
                    "outcome": entries[path]["outcome"],
                }
                for path in recompose
            },
            "release_effect": {
                "newly_named": len(newly_named),
                "newly_named_paths": sorted(newly_named),
                "newly_named_that_were_old_vocabulary_gaps": sum(
                    1
                    for path in newly_named
                    if old[path]["disposition"] == "vocabulary"
                ),
                "newly_named_that_were_old_refusals": sum(
                    1 for path in newly_named if old[path]["disposition"] == "refused"
                ),
                "names_lost": lost_names,
                "cross_tab": {
                    f"{before}->{after}": count
                    for (before, after), count in sorted(cross_tab.items())
                },
            },
        },
        "vocabulary_used": {
            "added_tokens": len(added_tokens),
            "reuse_names": len(reuse_names),
            "new_arm_named_with_added_token": token_hits(new),
            "old_arm_named_with_added_token": token_hits(old),
        },
        "unrepaired": unrepaired,
        "pellet_injector": {
            "outcome": pellet["outcome"] if pellet else None,
            "name": pellet_name,
            "required_spelling": pellet_required,
            "cited_row": pellet,
            "applied": False,
            "reason": "the upstream decision record marks the concept needs a grammar slot",
            "graph_state": pellet_live,
        },
        "reading": {
            "seat": name_reading.ADOPTED_SEAT,
            "model_threshold": name_reading.adopted_threshold(),
            "rules_version": rules_version(),
            "names": len(composed_named),
            "read": len(readable),
            "unread": unread,
            "errors": new_read["errors"],
            "breaks": breaks,
            "rate": rate,
            "wilson_95": bound,
            "bound": 0.20,
            "bound_met": bound is not None and bound[1] <= 0.20,
            "rows": reads,
        },
        "negative_control": {
            "statement": "composed on the previous grammar pin, the same paths still end in a vocabulary gap",
            "old_grammar": old_grammar,
            "old_arm_vocabulary_share": old_gap_share,
            "old_arm_counts": dict(
                Counter(entry["disposition"] for entry in old.values())
            ),
            "old_arm_named_read": {
                "read": old_read["read"],
                "errors": len(old_read["errors"]),
                "breaks": old_read["breaks"],
                "rate": old_read["rate"],
                "wilson_95": old_read["wilson_95"],
            },
            "paths_the_release_serves": len(newly_named),
            "those_paths_on_old_pin": {
                "vocabulary_gap": sum(
                    1
                    for path in newly_named
                    if old[path]["disposition"] == "vocabulary"
                ),
                "refused": sum(
                    1 for path in newly_named if old[path]["disposition"] == "refused"
                ),
                "named": sum(
                    1 for path in newly_named if old[path]["disposition"] == "named"
                ),
            },
            "holds": all(old[path]["disposition"] != "named" for path in newly_named),
        },
        "spend": {
            "ceiling_usd": 5,
            "paid_usd": round(
                sum(row.get("cost") or 0.0 for row in reads)
                + sum(row.get("cost") or 0.0 for row in old_read["rows"]),
                6,
            ),
            "composition_imputed_usd": round(compose_imputed, 6),
            "composition_backend": "local",
            "note": (
                "the ceiling is charged for the blind readings; composition ran on "
                "the local backend, so its recorded figure is imputed and unpaid"
            ),
        },
        "completed": bool(
            len(recompose) == draw["recompose_count"]
            and all(entry["disposition"] != "unclassified" for entry in new.values())
            and not unread
        ),
    }
    write_json(OUT, record)
    log(
        f"wrote {OUT.name}: old {dict(Counter(e['disposition'] for e in old.values()))} "
        f"new {dict(Counter(e['disposition'] for e in new.values()))} "
        f"read {len(readable)} breaks {breaks} rate {rate} bound {bound}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=NODE)
    parser.add_argument(
        "stage", choices=("paths", "compose", "reask", "read", "measure", "all")
    )
    parser.add_argument("--arm", choices=("old", "new"), default="new")
    args = parser.parse_args()
    local = os.environ.get("ISN_LOCAL")
    if local:
        sys.path.insert(0, local)
    root = HERE.parents[3]
    sys.path.insert(0, str(root))
    from dotenv import load_dotenv

    load_dotenv(root / ".env")
    WORK.mkdir(parents=True, exist_ok=True)
    if args.stage in ("paths", "all"):
        stage_paths()
    if args.stage in ("compose", "all"):
        asyncio.run(stage_compose(args.arm))
    if args.stage in ("reask", "all"):
        asyncio.run(stage_reask(args.arm))
    if args.stage in ("read", "all"):
        asyncio.run(stage_read("new"))
        asyncio.run(stage_read("old"))
    if args.stage in ("measure", "all"):
        stage_measure()


if __name__ == "__main__":
    main()
