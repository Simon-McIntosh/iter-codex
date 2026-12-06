"""Measure whether freshly composed names follow the naming rules.

Two arms are composed over the draw recorded by the nameable-paths fragment:
the production composition path, and the same path with the naming rules
withheld from the compose prompt. Both are read blind by two independent
readers, disagreements are adjudicated per rule, and the break rates, the
multi-spelling share and the paired difference are recorded.

Stages are resumable through append-only JSONL receipts under
``$FRESH_COMPOSE_WORK``
draw, compose, control, unify, repair, read, measure.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

FRAGMENT = Path(__file__).resolve()
RUN = "r-20261204T180943099176-decision-reading-lifts-sn-quality-s22"
WORK = Path(
    os.environ.get("FRESH_COMPOSE_WORK")
    or Path.home() / ".config/reckon/crew/runs" / RUN / "work"
)

DRAW_SEED = 20261221
BLIND_SEED = 20261222
DRAW_SIZE = 1400
# The pipeline adopts one spelling per quantity only where a run asks for it,
# so the arms are read as composed. Set FRESH_COMPOSE_ADOPTION=1 to read the
# same draw with the step enabled and record it separately.
ADOPTION = os.environ.get("FRESH_COMPOSE_ADOPTION") == "1"
ADOPTION_RECORD = FRAGMENT.parent / "fresh-composition-follows-the-rules-adoption.json"
# Eight concurrent batches, because four composed 66 of the 396 drawn paths in
# the first two hours against a router that other sessions were saturating. The
# router refuses a request that waits too long in its queue, so more client
# concurrency cannot carry a peer past that bound; it only lets this run retry
# sooner.
# The second reader is a chat model, kept for a cross-reader check. It is not
# the reader the adopted threshold was fixed on, so its verdicts are reported
# beside the calibrated reading and never gate it.
CHAT_MODEL = "openrouter/openai/gpt-6.1-sol"
CONCURRENCY = 8
BATCH_TIMEOUT = 5400
ATTEMPTS = 4
RETRY_DELAYS = (60, 180, 420)
REPAIR_ROUNDS = 2


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    tmp.replace(path)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def append_receipt(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_receipts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def latest_receipts(path: Path, label: str) -> list[dict]:
    latest: dict[str, dict] = {}
    for row in read_receipts(path):
        if row.get("label") == label:
            latest[str(row.get("batch_key"))] = row
    return list(latest.values())


def did_work(row: dict) -> bool:
    return bool(row.get("ok")) or row.get("error_kind") == "candidate_rejected"


def retryable(text: str) -> bool:
    """A router overload or a dropped connection is worth retrying after a
    pause; a malformed response is not."""
    low = (text or "").lower()
    return any(
        marker in low
        for marker in (
            "529",
            "overloaded",
            "router generation",
            "timeout",
            "timed out",
            "connection",
        )
    )


# ---------------------------------------------------------------- readers


def question_prompt() -> str:
    from iter_codex.standard_names import name_reading

    return (
        name_reading.ADOPTED_QUESTION_PREFIX
        + "\n\n"
        + name_reading.reading_rules_text()
        + "\n\nReply with one JSON object and nothing else: "
        '{"breaks": <number between 0 and 1>}'
    )


def parse_breaks(text: str):
    hit = re.compile(r"\{[^{}]*\}").search((text or "").strip())
    if not hit:
        return None
    try:
        value = float(json.loads(hit.group(0))["breaks"])
    except Exception:
        return None
    return min(1.0, max(0.0, value))


def reader_row(item: dict) -> dict:
    sources = [item.get("definition") or ""]
    if item.get("cluster_description"):
        sources.append(item["cluster_description"])
    return {
        "sn_id": item["name"],
        "unit": item.get("unit"),
        "description": item.get("definition") or "",
        "source_descriptions": sources,
    }


async def chat_reading(model: str, item: dict):
    from pydantic import BaseModel, Field

    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.standard_names import name_reading

    class BreakRead(BaseModel):
        breaks: float = Field(ge=0.0, le=1.0)

    try:
        result = await acall_llm_structured(
            model,
            [
                {"role": "system", "content": question_prompt()},
                {
                    "role": "user",
                    "content": name_reading.record_text(reader_row(item)),
                },
            ],
            BreakRead,
            max_tokens=2000,
            temperature=0.0,
            service="standard-names",
            max_retries=2,
        )
        return float(result.parsed.breaks), float(result.cost or 0.0), None
    except Exception:
        return None, 0.0, "call failed"


async def decisions_reading(item: dict):
    from iter_codex.standard_names import name_reading

    try:
        value, cost = await asyncio.to_thread(
            name_reading.ask_adopted, reader_row(item)
        )
        return value, float(cost or 0.0), None
    except Exception:
        return None, 0.0, "call failed"


async def rule_reading(item: dict):
    from iter_codex.standard_names import name_rule_attribution as attribution

    try:
        read = await asyncio.to_thread(
            attribution.read_rule_probabilities, reader_row(item)
        )
        return dict(read.probabilities), float(read.cost_usd or 0.0), None
    except Exception:
        return {}, 0.0, "call failed"


# ---------------------------------------------------------------- draw


def load_prior_module():
    path = FRAGMENT.parent / "nameable-paths-reach-a-name.py"
    return path


def stage_draw() -> None:
    from iter_codex.standard_names.sources.dd import extract_dd_candidates

    path = load_prior_module()
    spec = importlib.util.spec_from_file_location("nameable_paths", path)
    prior = importlib.util.module_from_spec(spec)
    sys.modules["nameable_paths"] = prior
    spec.loader.exec_module(prior)

    dd = prior.dd_paths()
    seen = prior.read_before()
    pool = [item for item in prior.pool_paths() if item in dd]
    fresh = [item for item in pool if item not in seen]
    permutation = list(fresh)
    random.Random(DRAW_SEED).shuffle(permutation)
    drawn = permutation[:DRAW_SIZE]
    control = prior.negative_control(dd, fresh, seen, drawn)
    if control and control not in drawn:
        drawn.append(control)

    batches = []
    for batch in extract_dd_candidates(
        explicit_paths=drawn,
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
    write_json(
        WORK / "draw.json",
        {
            "draw_seed": DRAW_SEED,
            "blind_seed": BLIND_SEED,
            "pool_size": len(pool),
            "read_before_size": len(seen),
            "fresh_pool_size": len(fresh),
            "drawn": drawn,
            "control_path": control,
            "batches": batches,
            "items": sum(len(b["items"]) for b in batches),
        },
    )
    log(
        f"draw pool={len(pool)} read_before={len(seen)} fresh={len(fresh)} "
        f"drawn={len(drawn)} batches={len(batches)}"
    )


# ---------------------------------------------------------------- compose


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


def compose_context(rules: bool, rulings: bool = True):
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.standard_names.context import build_compose_context

    context = build_compose_context()
    context["compose_scored_examples"] = []
    if not rules:
        context["composition_rules"] = []
        context["composition_edge_case_rulings"] = []
    elif not rulings:
        context["composition_edge_case_rulings"] = []
    prompt = render_prompt("sn/generate_name_system", context)
    return prompt, context


def messages_for(batch: dict, prompt, context, note=None):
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
    if note:
        user = user + "\n\n" + note
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user},
    ]


async def compose_one(batch, prompt, context, label, note=None):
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
        messages=messages_for(batch, prompt, context, note),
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
    return {
        "label": label,
        "batch_key": batch["group_key"],
        "ok": True,
        "model": model,
        "cost": float(result.cost or 0.0),
        "selections": result.selections,
        "candidates": candidates,
        "attachments": [a.source_id for a in result.parsed.attachments],
        "skipped": list(result.parsed.skipped),
    }


async def run_batches(batches, label, prompt, context, note=None, note_for=None):
    receipts = WORK / f"compose-{label}.jsonl"
    done = set()
    for row in latest_receipts(receipts, label):
        if did_work(row):
            done.add(str(row.get("batch_key")))
    pending = [batch for batch in batches if batch["group_key"] not in done]
    log(f"{label}: {len(done)} done, {len(pending)} pending")
    if not pending:
        return
    gate = asyncio.Semaphore(CONCURRENCY)
    state = {"finished": 0}

    async def one(batch):
        async with gate:
            started = time.monotonic()
            row = None
            for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
                if delay:
                    log(f"{label}: retry {batch['group_key']} in {delay}s")
                    await asyncio.sleep(delay)
                try:
                    row = await asyncio.wait_for(
                        compose_one(
                            batch,
                            prompt,
                            context,
                            label,
                            note_for(batch) if note_for else note,
                        ),
                        timeout=BATCH_TIMEOUT,
                    )
                    break
                except TimeoutError:
                    row = {
                        "label": label,
                        "batch_key": batch["group_key"],
                        "ok": False,
                        "error_kind": "timeout",
                    }
                except Exception as exc:
                    row = {
                        "label": label,
                        "batch_key": batch["group_key"],
                        "ok": False,
                        "error_kind": "call_failed",
                        "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                    }
                if not retryable(row.get("error", "") or row["error_kind"]):
                    break
                row["attempts"] = attempt
            row["seconds"] = round(time.monotonic() - started, 2)
            row["items"] = len(batch["items"])
            append_receipt(receipts, row)
            state["finished"] += 1
            if state["finished"] % 5 == 0 or state["finished"] == len(pending):
                log(f"{label}: {state['finished']}/{len(pending)} batches")

    await asyncio.gather(*(one(batch) for batch in pending))


async def stage_compose(label: str, rules: bool, limit: int | None = None) -> None:
    draw = read_json(WORK / "draw.json")
    if not draw:
        raise SystemExit("run the draw stage first")
    prompt, context = compose_context(rules)
    batches = draw["batches"]
    if label == "control":
        # The paired comparison uses paths composed in both arms, so the
        # control composes a fixed half of the batches. A quantity that falls
        # entirely in the unsampled half is excluded from the comparison
        # rather than counted as agreeing.
        batches = batches[::2]
    if limit:
        batches = batches[:limit]
    await run_batches(batches, label, prompt, context)


def stage_ablate_draw() -> None:
    """Regroup the drawn paths with the domain grouping the change replaced.

    Same paths, so the ablation arm composes the same draw and the comparison
    is paired; only the batch partition differs.
    """
    from iter_codex.standard_names.sources.dd import extract_dd_candidates

    draw = read_json(WORK / "draw.json")
    if not draw:
        raise SystemExit("run the draw stage first")
    batches = []
    for batch in extract_dd_candidates(
        explicit_paths=draw["drawn"],
        force=True,
        write_skipped=False,
        name_only=False,
        max_batch_size=25,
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
    write_json(
        WORK / "draw-ablate.json",
        {
            "source": "draw.json",
            "paths": len(draw["drawn"]),
            "batches": batches,
            "items": sum(len(batch["items"]) for batch in batches),
        },
    )
    log(f"ablate draw: {len(batches)} batches over {len(draw['drawn'])} paths")


async def stage_ablate(limit: int | None = None) -> None:
    draw = read_json(WORK / "draw-ablate.json")
    if not draw:
        raise SystemExit("run the ablate-draw stage first")
    prompt, context = compose_context(True, rulings=False)
    batches = draw["batches"]
    if limit:
        batches = batches[:limit]
    await run_batches(batches, "ablate", prompt, context)
    # The arm is read only once every batch has been attempted, so a partial
    # compose never enters the comparison.
    if (
        batches
        and not limit
        and all(
            did_work(row)
            for row in latest_receipts(WORK / "compose-ablate.jsonl", "ablate")
        )
    ):
        write_json(
            WORK / "ablate-complete.json",
            {"batches": len(batches), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ")},
        )


# ---------------------------------------------------------------- arms


def draw_items() -> dict[str, dict]:
    items = {}
    for batch in read_json(WORK / "draw.json")["batches"]:
        for item in batch["items"]:
            items[item["path"]] = dict(item, batch_key=batch["group_key"])
    return items


def arm_entries(label: str) -> dict[str, dict]:
    items = draw_items()
    entries = {}
    receipts = WORK / f"compose-{label}.jsonl"
    for row in latest_receipts(receipts, label):
        if not row.get("ok"):
            continue
        for candidate in row.get("candidates") or []:
            path = candidate["source_id"]
            if path not in items:
                continue
            source = items[path]
            selection = (row.get("selections") or {}).get(path) or {}
            entries[path] = {
                "path": path,
                "name": candidate["name"],
                "definition": candidate.get("description") or "",
                "unit": source.get("unit"),
                "cluster_id": source.get("cluster_id"),
                "cluster_label": source.get("cluster_label"),
                "cluster_description": source.get("cluster_description") or "",
                "physics_domain": source.get("physics_domain"),
                "source_description": source.get("description") or "",
                "batch_key": row.get("batch_key"),
                "probability": selection.get("probability"),
                "rules_version": selection.get("rules_version"),
            }
    return entries


def quantity_groups(entries: dict[str, dict]) -> dict[tuple, list[str]]:
    from iter_codex.standard_names.name_consistency import group_quantities

    return group_quantities(entries)


def spelling_record(entries, names, vibrational_leaf="vibrational_level"):
    groups = quantity_groups(entries)
    broken = []
    vibrational = []
    for key, paths in sorted(groups.items()):
        spellings = sorted({names[path] for path in paths})
        label = entries[paths[0]].get("cluster_label") or ""
        row = {
            "quantity": key,
            "cluster_label": label,
            "population": key[3] if len(key) > 3 else None,
            "paths": len(paths),
            "spellings": spellings,
        }
        if str(key[0]) == vibrational_leaf:
            row["names"] = {path: names[path] for path in paths}
            vibrational.append(row)
        if len(spellings) > 1:
            broken.append(row)
    return {
        "multi_path_quantities": len(groups),
        "multi_spelling_quantities": len(broken),
        "share": (len(broken) / len(groups)) if groups else 0.0,
        "broken": broken,
        "vibrational": vibrational,
    }


def unify_names(entries, names) -> tuple[dict[str, str], list[dict]]:
    """Adopt one spelling per quantity, ranked by the reader's probability."""
    from iter_codex.standard_names.name_consistency import adopt_one_spelling

    return adopt_one_spelling(entries)


def stage_unify() -> None:
    entries = arm_entries("default")
    if not entries:
        raise SystemExit("compose the default arm first")
    names = {path: entry["name"] for path, entry in entries.items()}
    before = spelling_record(entries, names)
    names, changes = unify_names(entries, names)
    write_json(
        WORK / "unified.json",
        {
            "names": names,
            "changes": changes,
            "before": before,
            "after": spelling_record(entries, names),
        },
    )
    log(
        f"unify: {len(changes)} spellings rewritten; "
        f"{before['multi_spelling_quantities']}/{before['multi_path_quantities']} "
        "quantities had several spellings"
    )


# ---------------------------------------------------------------- repair


def rule_texts(rule_ids: list[str]) -> str:
    from iter_codex.standard_names import name_reading

    config = name_reading.rules_config()
    wanted = {item.get("id"): item for item in config.get("composition_rules", [])}
    lines = []
    for rule_id in rule_ids:
        rule = wanted.get(rule_id)
        if rule:
            lines.append(f"- {rule_id} {rule.get('title', '')}: {rule.get('rule', '')}")
    return "\n".join(lines)


def repair_note(flagged: dict[str, list[str]], names: dict[str, str]) -> str:
    lines = [
        "These names were read as breaking a naming rule. For each one, "
        "propose a conforming name for the same source, changing as little "
        "as possible.",
        "",
    ]
    for path, rule_ids in sorted(flagged.items()):
        texts = rule_texts(rule_ids)
        lines.append(f"Source {path} was named {names[path]}.")
        if texts:
            lines.append(texts)
        lines.append("")
    return "\n".join(lines)


def single_item_batch(batch: dict, item: dict) -> dict:
    return {
        "group_key": batch["group_key"],
        "items": [item],
        "context": batch["context"],
        "existing_names": batch["existing_names"],
    }


async def stage_repair() -> None:
    from iter_codex.standard_names import name_reading, name_rule_attribution  # noqa

    unified = read_json(WORK / "unified.json")
    if not unified:
        raise SystemExit("run the shape stage first")
    entries = arm_entries("default")
    names = dict(unified["names"])
    threshold = name_reading.adopted_threshold()
    draw = read_json(WORK / "draw.json")
    batches = {batch["group_key"]: batch for batch in draw["batches"]}
    prompt, context = compose_context(True)
    prob = {}
    for path, name in sorted(names.items()):
        value, _cost, _err = await decisions_reading(dict(entries[path], name=name))
        if value is not None:
            prob[path] = value
    accepted = []
    rejected = []
    for round_index in range(REPAIR_ROUNDS):
        flagged = {
            path: names[path] for path, value in prob.items() if value >= threshold
        }
        log(f"repair round {round_index}: {len(flagged)} flagged of {len(prob)}")
        if not flagged:
            break
        attributions = {}
        for path in flagged:
            probs, _cost, _err = await rule_reading(
                dict(entries[path], name=flagged[path])
            )
            top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            attributions[path] = [
                rule
                for rule, value in top
                if value >= name_rule_attribution.RULE_BREAK_THRESHOLD
            ][:3]
        gate = asyncio.Semaphore(CONCURRENCY)

        async def repair_item(
            path: str,
            attributions=attributions,
            gate=gate,
            round_index=round_index,
            flagged=flagged,
            prob=prob,
        ):
            batch = batches[entries[path]["batch_key"]]
            item = next((it for it in batch["items"] if it.get("path") == path), None)
            if item is None:
                return None
            note = repair_note({path: attributions[path]}, names)
            async with gate:
                try:
                    row = await asyncio.wait_for(
                        compose_one(
                            single_item_batch(batch, item),
                            prompt,
                            context,
                            f"repair{round_index}",
                            note,
                        ),
                        timeout=BATCH_TIMEOUT,
                    )
                except Exception:
                    return None
            for candidate in row.get("candidates") or []:
                if candidate["source_id"] != path:
                    continue
                value, _cost, _err = await decisions_reading(
                    dict(entries[path], name=candidate["name"])
                )
                if value is None:
                    continue
                return {
                    "round": round_index,
                    "path": path,
                    "before": flagged[path],
                    "before_probability": prob[path],
                    "after": candidate["name"],
                    "after_probability": value,
                }
            return None

        results = await asyncio.gather(*(repair_item(path) for path in flagged))
        for row in results:
            if row is None:
                continue
            if row["after_probability"] < row["before_probability"]:
                names[row["path"]] = row["after"]
                prob[row["path"]] = row["after_probability"]
                accepted.append(row)
            else:
                rejected.append(row)
        write_json(WORK / "repair.json", {"accepted": accepted, "rejected": rejected})
        log(
            f"repair round {round_index}: accepted {len(accepted)}, "
            f"kept {len(rejected)}"
        )
    write_json(
        WORK / "final.json",
        {
            "names": names,
            "probabilities": prob,
            "accepted": accepted,
            "rejected": rejected,
            "threshold": threshold,
        },
    )


# ---------------------------------------------------------------- read


def adopted_names(entries: dict[str, dict]) -> dict[str, str]:
    """The names the pipeline emits.

    Composition runs a batch at a time, so a quantity carried on paths in
    different batches can be named differently. The pipeline adopts one
    spelling per quantity only where a run enables the setting, so the arms
    are read as composed unless this measurement asks for the adoption step.
    """
    from iter_codex.standard_names.name_consistency import (
        adopt_for_run,
        adopt_one_spelling,
    )

    if ADOPTION:
        names, _changes = adopt_one_spelling(entries)
        return names
    names, _changes = adopt_for_run(entries)
    return names


def blind_items() -> list[dict]:
    default_entries = arm_entries("default")
    control_entries = arm_entries("control")
    if not default_entries:
        raise SystemExit("compose the default arm first")
    items = []
    for arm, entries, names in (
        ("default", default_entries, adopted_names(default_entries)),
        ("control", control_entries, adopted_names(control_entries)),
    ):
        for path, entry in sorted(entries.items()):
            items.append(
                {
                    "arm": arm,
                    "path": path,
                    "name": names[path],
                    "unit": entry.get("unit"),
                    "definition": entry.get("definition") or "",
                    "cluster_description": entry.get("cluster_description") or "",
                }
            )
    random.Random(BLIND_SEED).shuffle(items)
    for index, item in enumerate(items):
        item["id"] = f"i{index:04d}"
    # The ablation arm gets its own id space so the two original arms keep the
    # ids their readings were collected under.
    ablation_entries = (
        arm_entries("ablate") if (WORK / "ablate-complete.json").exists() else {}
    )
    if ablation_entries:
        names = adopted_names(ablation_entries)
        ablation = [
            {
                "arm": "ablate",
                "path": path,
                "name": names[path],
                "unit": entry.get("unit"),
                "definition": entry.get("definition") or "",
                "cluster_description": entry.get("cluster_description") or "",
            }
            for path, entry in sorted(ablation_entries.items())
        ]
        random.Random(BLIND_SEED).shuffle(ablation)
        for index, item in enumerate(ablation):
            item["id"] = f"k{index:04d}"
        items.extend(ablation)
    return items


async def stage_read(reader: str) -> None:
    items = blind_items()
    receipts = WORK / "reads.jsonl"
    seen = {
        (row["id"], row["reader"], row["name"])
        for row in read_receipts(receipts)
        if row.get("value") is not None
    }
    pending = [item for item in items if (item["id"], reader, item["name"]) not in seen]
    log(f"read {reader}: {len(seen)} done, {len(pending)} pending")
    gate = asyncio.Semaphore(16)

    async def one(item):
        async with gate:
            if reader == "chat":
                value, cost, err = await chat_reading(CHAT_MODEL, item)
            else:
                value, cost, err = await decisions_reading(item)
        append_receipt(
            receipts,
            {
                "id": item["id"],
                "arm": item["arm"],
                "path": item["path"],
                "name": item["name"],
                "reader": reader,
                "value": value,
                "cost": cost,
                "error": err,
            },
        )

    await asyncio.gather(*(one(item) for item in pending))


# ---------------------------------------------------------------- measure


async def stage_measure() -> None:
    from iter_codex.standard_names import name_reading, name_rule_attribution

    threshold = name_reading.adopted_threshold()
    items = {item["id"]: item for item in blind_items()}
    values = defaultdict(dict)
    costs = 0.0
    wanted = {item_id: item["name"] for item_id, item in items.items()}
    read_names = {}
    for row in read_receipts(WORK / "reads.jsonl"):
        costs += float(row.get("cost") or 0.0)
        if row.get("value") is not None:
            read_names.setdefault(row["id"], row.get("name"))
            if wanted.get(row["id"]) == row.get("name"):
                values[row["id"]][row["reader"]] = float(row["value"])
    # A failed compose attempt reports no cost, so this counts the calls that
    # answered; the provider does not bill a refused request.
    for receipt in (
        "compose-default.jsonl",
        "compose-control.jsonl",
        "compose-ablate.jsonl",
    ):
        costs += sum(
            float(row.get("cost") or 0.0) for row in read_receipts(WORK / receipt)
        )
    log(f"measure: {len(values)} ids read")

    # An adjudication belongs to the name it was made on: a name rewritten by
    # a change to adoption must be read again rather than inherit the verdict.
    stored = read_json(WORK / "adjudicated.json", {})
    adjudicated = {}
    for item_id, value in stored.items():
        if isinstance(value, dict):
            adjudicated[item_id] = value
        else:
            adjudicated[item_id] = {
                "name": read_names.get(item_id),
                "verdict": int(value),
            }
    disagreements = [
        item_id
        for item_id, row in values.items()
        if "chat" in row
        and "decisions" in row
        and int(row["decisions"] >= threshold) != int(row["chat"] >= threshold)
        and (
            item_id not in adjudicated
            or adjudicated[item_id]["name"] != wanted.get(item_id)
        )
    ]
    log(f"measure: {len(disagreements)} disagreements of {len(values)} read")
    gate = asyncio.Semaphore(12)
    adjudication_spend = {"usd": 0.0}

    async def adjudicate(item_id):
        async with gate:
            probs, call_cost, _err = await rule_reading(items[item_id])
            adjudication_spend["usd"] += float(call_cost or 0.0)
            top = max(probs.values()) if probs else 0.0
            adjudicated[item_id] = {
                "name": items[item_id]["name"],
                "verdict": int(top >= name_rule_attribution.RULE_BREAK_THRESHOLD),
            }

    await asyncio.gather(*(adjudicate(item_id) for item_id in disagreements))
    # Adjudication is the one call the receipts do not retain, so a second
    # measurement pass would re-report the spend without it. The ledger keeps
    # the accumulated figure across passes.
    ledger = read_json(WORK / "adjudication-spend.json", {"usd": 0.0})
    ledger["usd"] = round(
        float(ledger.get("usd") or 0.0) + adjudication_spend["usd"], 6
    )
    write_json(WORK / "adjudication-spend.json", ledger)
    costs += ledger["usd"]
    write_json(WORK / "adjudicated.json", adjudicated)

    label = {}
    for item_id, row in values.items():
        if "chat" in row and "decisions" in row:
            a = int(row["chat"] >= threshold)
            b = int(row["decisions"] >= threshold)
            stored = adjudicated.get(item_id) or {}
            if a == b:
                label[item_id] = a
            elif stored.get("name") == wanted.get(item_id):
                label[item_id] = int(stored["verdict"])
            else:
                label[item_id] = a
        elif "chat" in row:
            label[item_id] = int(row["chat"] >= threshold)
        elif "decisions" in row:
            label[item_id] = int(row["decisions"] >= threshold)

    per_arm = defaultdict(lambda: defaultdict(list))
    for item_id, item_label in label.items():
        per_arm[items[item_id]["arm"]]["adjudicated"].append(item_label)
        row = values[item_id]
        if "chat" in row:
            per_arm[items[item_id]["arm"]]["chat"].append(int(row["chat"] >= threshold))
        if "decisions" in row:
            per_arm[items[item_id]["arm"]]["decisions"].append(
                int(row["decisions"] >= threshold)
            )

    report = {}
    for arm, rows in per_arm.items():
        report[arm] = {}
        for reader, labels in rows.items():
            from iter_codex.standard_names.benchmark import wilson_interval

            low, high = wilson_interval(sum(labels), len(labels))
            report[arm][reader] = {
                "breaks": sum(labels),
                "n": len(labels),
                "rate": sum(labels) / len(labels),
                "wilson": [low, high],
            }

    arm_of = {}
    for item_id, item in items.items():
        arm_of[(item["arm"], item["path"])] = item_id
    pairs = {}
    for path_key in {item["path"] for item in items.values()}:
        control_id = arm_of.get(("control", path_key))
        default_id = arm_of.get(("default", path_key))
        if control_id in label and default_id in label:
            pairs[path_key] = (label[control_id], label[default_id])
    from iter_codex.standard_names.benchmark import (
        RecordBenchmarkRow,
        compare_record_arms,
    )

    # A conforming name is right; the paired comparison runs over the names
    # both arms composed, so a path either read in one arm only is excluded.
    rows = [
        RecordBenchmarkRow(
            member=path_key,
            arm=arm,
            verdict="wrong" if arm_label else "right",
        )
        for path_key, (control_label, default_label) in pairs.items()
        for arm, arm_label in (
            ("control", control_label),
            ("default", default_label),
        )
    ]
    comparison = compare_record_arms(rows, "control", "default")
    n_pairs = comparison["members"]
    difference = {
        "n_pairs": n_pairs,
        "control_rate": (n_pairs - comparison["right_a"]) / n_pairs,
        "default_rate": (n_pairs - comparison["right_b"]) / n_pairs,
        "difference": ((n_pairs - comparison["right_a"]) / n_pairs)
        - ((n_pairs - comparison["right_b"]) / n_pairs),
        "interval": comparison["interval"],
        "excludes_zero": comparison["called_win"],
    }

    ablation = None
    if any(item["arm"] == "ablate" for item in items.values()):
        pairs_ablate = {}
        for path_key in {item["path"] for item in items.values()}:
            ablate_id = arm_of.get(("ablate", path_key))
            default_id = arm_of.get(("default", path_key))
            if ablate_id in label and default_id in label:
                pairs_ablate[path_key] = (label[ablate_id], label[default_id])
        rows_ablate = [
            RecordBenchmarkRow(
                member=path_key,
                arm=arm,
                verdict="wrong" if arm_label else "right",
            )
            for path_key, (ablate_label, default_label) in pairs_ablate.items()
            for arm, arm_label in (
                ("ablate", ablate_label),
                ("default", default_label),
            )
        ]
        if rows_ablate:
            compared = compare_record_arms(rows_ablate, "ablate", "default")
            n = compared["members"]
            ablation = {
                "n_pairs": n,
                "ablate_rate": (n - compared["right_a"]) / n,
                "default_rate": (n - compared["right_b"]) / n,
                "difference": ((n - compared["right_a"]) / n)
                - ((n - compared["right_b"]) / n),
                "interval": compared["interval"],
                # The ablated arm lacks the rulings and the domain grouping, so
                # the changes raise the rate only when the arm WITH them breaks
                # more often than the arm without them.
                "changes_raise_the_rate": bool(
                    compared["called_win"]
                    and ((n - compared["right_b"]) / n)
                    > ((n - compared["right_a"]) / n)
                ),
            }

    both = [
        (
            items[item_id]["arm"],
            int(row["chat"] >= threshold),
            int(row["decisions"] >= threshold),
        )
        for item_id, row in values.items()
        if "chat" in row and "decisions" in row
    ]

    def disagreement_of(rows) -> dict:
        return {
            "n": len(rows),
            "disagree": sum(1 for _arm, a, b in rows if a != b),
            "rate": (
                sum(1 for _arm, a, b in rows if a != b) / len(rows) if rows else 0.0
            ),
            "gate": 0.15,
        }

    # The two arms the gate's measurement is defined over, reported apart from
    # the ablation arm, which is its own comparison.
    disagreement_primary = disagreement_of(
        [row for row in both if row[0] in ("default", "control")]
    )
    disagreement = disagreement_of(both)

    default_entries = arm_entries("default")
    control_entries = arm_entries("control")
    default_names = {path: entry["name"] for path, entry in default_entries.items()}
    control_names = {path: entry["name"] for path, entry in control_entries.items()}
    unified, unify_changes = unify_names(default_entries, default_names)
    spelling = {
        "composed": spelling_record(default_entries, default_names),
        "pipeline": spelling_record(default_entries, adopted_names(default_entries)),
        "after_unify": spelling_record(default_entries, unified),
        "control_composed": spelling_record(control_entries, control_names),
        "control_pipeline": spelling_record(
            control_entries, adopted_names(control_entries)
        ),
        "control_after_unify": spelling_record(
            control_entries, adopted_names(control_entries)
        ),
    }
    from iter_codex.standard_names.name_consistency import adopt_one_spelling

    adoption = {}
    for arm, entries in (("default", default_entries), ("control", control_entries)):
        _, changes = adopt_one_spelling(entries)
        rewritten = {change["path"] for change in changes}
        ids_by_path = {
            item["path"]: item_id
            for item_id, item in items.items()
            if item["arm"] == arm
        }
        adoption[arm] = {}
        for group, paths in (
            ("rewritten", rewritten),
            ("kept", set(entries) - rewritten),
        ):
            read = [label[ids_by_path[p]] for p in paths if ids_by_path.get(p) in label]
            adoption[arm][group] = {
                "n": len(read),
                "breaks": sum(read),
                "rate": (sum(read) / len(read)) if read else None,
            }

    catalog = read_json(FRAGMENT.parent / "catalog-repair-catalog-reading.json", {})
    catalog_counts = catalog.get("counts_by_result") or {}
    catalog_live = catalog.get("live_names")
    catalog_base = {}
    if catalog_live:
        from iter_codex.standard_names.benchmark import wilson_interval

        catalog_breaks = int(catalog_counts.get("breaks_a_rule") or 0)
        catalog_base = {
            "path": str(FRAGMENT.parent / "catalog-repair-catalog-reading.json"),
            "reader": (catalog.get("design") or {}).get("reader"),
            "rules_version": (catalog.get("design") or {}).get("rules_version"),
            "threshold": (catalog.get("design") or {}).get("threshold"),
            "live_names": int(catalog_live),
            "breaks": catalog_breaks,
            "share": catalog_breaks / int(catalog_live),
            "wilson": list(wilson_interval(catalog_breaks, int(catalog_live))),
        }

    readers = {
        "chat": {
            "model": CHAT_MODEL,
            "rules_version": name_reading.rules_version(),
            "threshold": threshold,
            "calibration": None,
            "note": (
                "the adopted threshold was fixed on the decisions reader; no "
                "calibration in this repository fixes one for the chat model, "
                "so its verdicts are reported but not gated on"
            ),
        },
        "decisions": {
            "model": name_reading.ADOPTED_MODEL,
            "rules_version": name_reading.rules_version(),
            "threshold": threshold,
            "calibration": "catalog-repair-catalog-reading.json",
        },
    }

    default_reading = report.get("default", {}).get("decisions", {})
    default_rate = default_reading.get("rate")
    default_upper = (default_reading.get("wilson") or [None, None])[1]
    vibrational_spellings = {
        row["population"]: row["spellings"]
        for row in spelling["pipeline"]["vibrational"]
    }
    vibrational_one_each = bool(vibrational_spellings) and all(
        len(spellings) == 1 for spellings in vibrational_spellings.values()
    )
    step_spellings = {
        row["population"]: row["spellings"]
        for row in spelling["after_unify"]["vibrational"]
    }
    step_one_each = bool(step_spellings) and all(
        len(spellings) == 1 for spellings in step_spellings.values()
    )
    gates = {
        "one_spelling": {
            "share": spelling["pipeline"]["share"],
            "multi_spelling_quantities": spelling["pipeline"][
                "multi_spelling_quantities"
            ],
            "multi_path_quantities": spelling["pipeline"]["multi_path_quantities"],
            "vibrational_spellings": vibrational_spellings,
            "bound": 0.05,
            "passes": bool(
                spelling["pipeline"]["multi_path_quantities"]
                and spelling["pipeline"]["share"] <= 0.05
                and vibrational_one_each
            ),
            "with_step": {
                "share": spelling["after_unify"]["share"],
                "multi_spelling_quantities": spelling["after_unify"][
                    "multi_spelling_quantities"
                ],
                "multi_path_quantities": spelling["after_unify"][
                    "multi_path_quantities"
                ],
                "vibrational_spellings": step_spellings,
                "bound": 0.05,
                "passes": bool(
                    spelling["after_unify"]["multi_path_quantities"]
                    and spelling["after_unify"]["share"] <= 0.05
                    and step_one_each
                ),
            },
        },
        "break_rate": {
            "rate": default_rate,
            "wilson_upper": default_upper,
            "bound": 0.20,
            "reference_rate": 0.469,
            "catalog_share": catalog_base.get("share"),
            "passes": bool(default_upper is not None and default_upper <= 0.20),
        },
        "readers_agree": {
            "rate": disagreement_primary["rate"],
            "rate_all_arms": disagreement["rate"],
            "bound": 0.15,
            "passes": disagreement_primary["rate"] <= 0.15,
        },
        "negative_control": {
            "difference": difference["difference"],
            "interval": difference["interval"],
            "bound": 0.0,
            "passes": bool(
                difference["excludes_zero"] and difference["difference"] > 0
            ),
        },
        "spend": {
            "usd": round(costs, 6),
            "bound": 25.0,
            "passes": costs <= 25.0,
        },
    }
    if ablation is not None:
        gates["ablation"] = {
            "difference": ablation["difference"],
            "interval": ablation["interval"],
            "bound": 0.0,
            "passes": not ablation["changes_raise_the_rate"],
        }
    record = {
        "draw": {
            key: value
            for key, value in read_json(WORK / "draw.json").items()
            if key not in ("batches", "drawn")
        },
        "rules_version": name_reading.rules_version(),
        "adopted_threshold": threshold,
        "readers": readers,
        "adoption_enabled": ADOPTION,
        "per_arm": report,
        "disagreement": disagreement,
        "disagreement_primary": disagreement_primary,
        "paired_difference": difference,
        "ablation": ablation,
        "spelling": spelling,
        "adoption": adoption,
        "catalog_base_rate": catalog_base,
        "unify_changes": len(unify_changes),
        "spend_usd": round(costs, 6),
        "gates": gates,
        "completed": True,
    }
    destination = (
        ADOPTION_RECORD
        if ADOPTION
        else FRAGMENT.parent / "fresh-composition-follows-the-rules.json"
    )
    write_json(destination, record)
    log(
        json.dumps(
            {key: value for key, value in record.items() if key != "spelling"}, indent=1
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--limit", required=False, type=int, default=None)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.stage == "draw":
        stage_draw()
    elif args.stage == "compose":
        asyncio.run(stage_compose("default", True, args.limit))
    elif args.stage == "control":
        asyncio.run(stage_compose("control", False, args.limit))
    elif args.stage == "ablate-draw":
        stage_ablate_draw()
    elif args.stage == "ablate":
        asyncio.run(stage_ablate(args.limit))
    elif args.stage == "unify":
        stage_unify()
    elif args.stage == "repair":
        asyncio.run(stage_repair())
    elif args.stage == "read-chat":
        asyncio.run(stage_read("chat"))
    elif args.stage == "read-decisions":
        asyncio.run(stage_read("decisions"))
    elif args.stage == "measure":
        asyncio.run(stage_measure())
    else:
        raise SystemExit(f"unknown stage {args.stage}")


if __name__ == "__main__":
    main()
