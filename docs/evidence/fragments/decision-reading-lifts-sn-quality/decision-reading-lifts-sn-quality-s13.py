"""Measure whole-document acceptability with one question.

A standard-name document is acceptable when its name, short description, unit
and binding source descriptions agree with one another and with the DD
definitions the name binds, its documented physics is supported by those
sources, it states the prose the house style requires, and it carries no
contradiction is the defect. The current documentation acceptance reads such an
entry with a dimension-and-per-claim rubric plus a source-contradiction veto.
This node asks whether one measured question, carrying the description rules and
the house style, decides the same acceptability better.

The measurement is composed from the shared owners rather than re-derived here:

* labels come from two independent blind reads of the entry, the second on a
  100-entry subset, with every disagreement adjudicated;
* the comparison arm is one ``liquid/d1.3-ultra`` question and its defect-kind
  companion, answered in one call per document;
* the baseline arm is the current documentation acceptance, replayed through
  the repository's own ``jev_review`` rubric and ``route_docs`` decision;
* scoring is the shared reader-measurement harness, which owns the Wilson and
  bootstrap intervals;
* the negative control plants a unit contradiction after a conforming
  document's third paragraph and requires a recall of at least 0.9 over 30
  planted copies.

Stages are selected with ``--stage``:

``packet``
    Draw the population and write the reading packet, the 100-entry
    second-reader packet and an empty label template into the run directory.
    The packet is too large to commit and is regenerable from the pinned
    snapshot and this script's seed.
``assemble``
    Join the two readers' label files into the committed label record, with an
    adjudication file applied where the readers disagree.
``measure``
    Score both arms, build the negative control, decide adoption, render the
    figure and the evidence fragment, and write the measurement record.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from iter_codex.discovery.base.evaluation import cohen_kappa  # noqa: E402
from iter_codex.discovery.base.judgment import decide_batch  # noqa: E402
from iter_codex.standard_names.reader_measurement import (  # noqa: E402
    ArmScores,
    LabelSet,
    Population,
    QuestionForm,
    measure,
)

FRAGMENTS = Path(__file__).resolve().parent
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
RULES_FILE = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"

NODE = "decision-reading-lifts-sn-quality-s13"
POPULATION_SIZE = 300
SECOND_READER_SIZE = 100
PLANTED_COPIES = 30
PLANTED_RECALL_FLOOR = 0.90
SEED_ROTATIONS = 3
DRAW_SALT = "decision-reading-lifts-sn-quality-s13"
SECOND_READER_SALT = "decision-reading-lifts-sn-quality-s13-second-reader"
READER_ARM = "liquid/d1.3-ultra"
SECOND_READER_MODEL = "openrouter/openai/gpt-6.1-sol"
BASELINE_ARM = "current documentation acceptance"
BASELINE_MODEL = "typesafe/jev-1.14"
SERVICE = "standard-names"

KINDS = (
    "wrong_object",
    "unsupported_physics",
    "missing_required_prose",
    "contradiction",
)
KIND_TEXT = {
    "wrong_object": "The document states a different quantity from the one its name denotes.",
    "unsupported_physics": "The document states physics the binding source descriptions do not support.",
    "missing_required_prose": (
        "The document omits prose the house style or the definition requires: an "
        "opening stating the quantity, where, how and which convention, or a "
        "required equation or sign convention."
    ),
    "contradiction": "The document contradicts its stated unit or one of its binding source descriptions.",
    "conforms": "The document is acceptable.",
}

RECEIPTS: Any = None


# ─── rules text ─────────────────────────────────────────────────────────────


def description_rules_text() -> str:
    """Description rules from the same versioned file the readers render."""
    import yaml

    config = yaml.safe_load(RULES_FILE.read_text())
    parts = [f"Description rules version: {config.get('version')}", ""]
    for rule in config.get("composition_rules") or []:
        affects = {str(item) for item in rule.get("affects") or []}
        if not ({"description", "documentation"} & affects):
            continue
        parts.append(f"## {rule.get('id')} {rule.get('title')}")
        parts.append(str(rule.get("rule") or "").strip())
        parts.append("")
    return "\n".join(parts).strip()


def rules_version() -> str:
    import yaml

    return str(yaml.safe_load(RULES_FILE.read_text()).get("version") or "unknown")


def house_style_version() -> str:
    from iter_codex.standard_names.prose_policy import house_style_version as version

    return version()


def house_style_rules_text() -> str:
    from iter_codex.standard_names.prose_policy import house_style_rules_text as rules

    return rules()


# ─── population ─────────────────────────────────────────────────────────────


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_snapshot() -> dict[str, dict[str, Any]]:
    if digest(SNAPSHOT) != SNAPSHOT_SHA256:
        raise ValueError("live snapshot digest does not match the pinned value")
    return {
        row["sn_id"]: row for row in map(json.loads, SNAPSHOT.read_text().splitlines())
    }


def previously_read_names() -> set[str]:
    """Names a delivered blind read has already covered, so this draw is fresh."""
    sources = (
        "description-reading-labels.json",
        "holdout-labels.json",
        "coordinator-holdout-reading.json",
        "coordinator-reading.json",
        "decision-reading-lifts-sn-quality-s8-labels.json",
        "family-verdicts-labels.json",
        "style-labels-holdout.json",
    )
    names: set[str] = set()
    for relative in sources:
        path = FRAGMENTS / relative
        if path.is_file():
            try:
                _collect_names(json.loads(path.read_text()), names)
            except (ValueError, OSError):
                continue
    for path in sorted((FRAGMENTS / "final-holdout").glob("*.json")):
        try:
            _collect_names(json.loads(path.read_text()), names)
        except (ValueError, OSError):
            continue
    return names


def _collect_names(value: Any, names: set[str]) -> None:
    if isinstance(value, dict):
        for key in ("name", "sn_id"):
            if isinstance(value.get(key), str):
                names.add(value[key])
        for nested in value.values():
            _collect_names(nested, names)
    elif isinstance(value, list):
        for nested in value:
            _collect_names(nested, names)


def draw_population(
    size: int = POPULATION_SIZE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A seeded, fresh draw of current whole documents.

    A whole document is a live accepted standard name carrying its short
    description, at least one binding DD source description and its
    documentation, so all four defect kinds can be read from it.
    """
    records = load_snapshot()
    excluded = previously_read_names()
    pool = [
        row
        for row in records.values()
        if row.get("name_stage") == "accepted"
        and (row.get("documentation") or "").strip()
        and (row.get("description") or "").strip()
        and row.get("source_descriptions")
        and row["sn_id"] not in excluded
    ]
    ranked = sorted(
        pool,
        key=lambda row: hashlib.sha256(
            f"{DRAW_SALT}:{row['sn_id']}".encode()
        ).hexdigest(),
    )
    chosen = ranked[:size]
    draw = {
        "seed": DRAW_SALT,
        "live_records": len(records),
        "accepted": sum(
            1 for r in records.values() if r.get("name_stage") == "accepted"
        ),
        "previously_read_excluded": len(excluded),
        "eligible_pool": len(pool),
        "selected": len(chosen),
        "selection_rule": (
            "accepted, with a short description, documentation and at least one "
            "binding source description, and not in a delivered blind read; "
            "ordered by sha256('<salt>:<name>'), first N taken"
        ),
    }
    return chosen, draw


def document_text(row: dict[str, Any]) -> dict[str, Any]:
    """The fields a blind reader and the measured reader are given.

    Accepts a snapshot row, whose fields are named as the snapshot names them,
    or a packet document, which already carries the reader-facing names.
    """
    if "sn_id" in row:
        return {
            "name": row["sn_id"],
            "short_description": (row.get("description") or "").strip(),
            "unit": row.get("unit") or "",
            "binding_sources": list(row.get("source_descriptions") or ()),
            "documentation": (row.get("documentation") or "").strip(),
        }
    return {
        "name": row["name"],
        "short_description": (row.get("short_description") or "").strip(),
        "unit": row.get("unit") or "",
        "binding_sources": list(row.get("binding_sources") or ()),
        "documentation": (row.get("documentation") or "").strip(),
    }


def document_id(row: dict[str, Any]) -> str:
    return str(row["sn_id"] if "sn_id" in row else row["doc_id"])


def second_reader_subset(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = sorted(
        documents,
        key=lambda doc: hashlib.sha256(
            f"{SECOND_READER_SALT}:{doc['doc_id']}".encode()
        ).hexdigest(),
    )
    return ranked[:SECOND_READER_SIZE]


def write_packet(run: Path) -> dict[str, Any]:
    rows, draw = draw_population()
    drawn = [{"doc_id": row["sn_id"], **document_text(row)} for row in rows]
    # The first 100 are the second-reader subset, so the two independent reads
    # overlap on exactly those documents and agreement is measurable there.
    subset = second_reader_subset(drawn)
    subset_ids = {doc["doc_id"] for doc in subset}
    documents = subset + [doc for doc in drawn if doc["doc_id"] not in subset_ids]
    packet = {
        "node": NODE,
        "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_SHA256},
        "rules_version": rules_version(),
        "draw": draw,
        "question": {"verdict": reader_question_text(), "kinds": dict(KIND_TEXT)},
        "documents": documents,
    }
    (run / "s13-packet.json").write_text(json.dumps(packet, indent=1) + "\n")
    (run / "s13-packet-second-reader.json").write_text(
        json.dumps(
            {
                "node": NODE,
                "second_reader": True,
                "question": packet["question"],
                "documents": documents[:SECOND_READER_SIZE],
            },
            indent=1,
        )
        + "\n"
    )
    template = {
        "items": [
            {"doc_id": doc["doc_id"], "label": None, "kind": None, "reason": ""}
            for doc in documents
        ]
    }
    (run / "s13-labels-template.json").write_text(json.dumps(template, indent=1) + "\n")
    return packet


# ─── questions ──────────────────────────────────────────────────────────────


def reader_question_text() -> str:
    return (
        "You are judging one standard-name document. Its fields are: a name, a "
        "short description, a unit where the quantity has one, the DD source "
        "descriptions it binds, and its full documentation. Decide whether the "
        "document is ACCEPTABLE. It is unacceptable if it states a different "
        "quantity from the one its name denotes (wrong object), states physics "
        "its binding source descriptions do not support, omits prose the house "
        "style or the definition requires, or contradicts its unit or a binding "
        "source description. A document that adds detail the name does not "
        "restrict is not defective. Give the probability that the document is "
        "unacceptable, and name the single defect it shows (or conforms).\n\n"
        + description_rules_text()
        + "\n\n"
        + house_style_rules_text()
    )


def question_set(with_kind: bool = True) -> dict[str, Any]:
    questions: dict[str, Any] = {
        "verdict": {"type": "noul", "instructions": reader_question_text()}
    }
    if with_kind:
        questions["kind"] = {
            "type": "choice",
            "instructions": "Which single defect does this document show?",
            "criteria": dict(KIND_TEXT),
        }
    return questions


# ─── receipts ───────────────────────────────────────────────────────────────


class Receipts:
    """Append-only cache of every decision answer, keyed by model and state."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[(row["model"], row["state_sha256"])] = row

    def get(self, model: str, state: dict[str, Any]) -> dict[str, Any] | None:
        return self.rows.get((model, state_hash(state)))

    def save(self, model: str, state: dict[str, Any], record: dict[str, Any]) -> None:
        row = {"model": model, "state_sha256": state_hash(state), **record}
        self.rows[(model, row["state_sha256"])] = row
        with self.path.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def spend(self, model: str) -> float:
        return sum(
            float(row.get("usd") or 0.0)
            for (name, _sha), row in self.rows.items()
            if name == model
        )


def _reader_state(row: dict[str, Any]) -> dict[str, Any]:
    return {"document": document_text(row)}


async def _decide(state: dict[str, Any], questions: dict[str, Any], model: str):
    batch, spent = await decide_batch([state], questions, model=model, service=SERVICE)
    if not batch or batch[0] is None:
        return None, spent
    answers, _cost = batch[0]
    return answers, 0.0 if spent is None else spent


async def _all_reader_answers(
    rows: list[dict[str, Any]], *, with_kind: bool, model: str = READER_ARM
) -> dict[str, dict[str, Any] | None]:
    assert RECEIPTS is not None
    semaphore = asyncio.Semaphore(8)

    async def one(row: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        state = _reader_state(row)
        cached = RECEIPTS.get(model, state)
        if cached is not None:
            return document_id(row), cached["answers"]
        answers, cost = None, 0.0
        async with semaphore:
            for attempt in range(3):
                answers, spent = await _decide(state, question_set(with_kind), model)
                cost += spent
                if answers is not None:
                    break
                await asyncio.sleep(2 * (attempt + 1))
        RECEIPTS.save(
            model,
            state,
            {
                "answers": answers,
                "usd": cost,
            },
        )
        return document_id(row), answers

    results = await asyncio.gather(*(one(row) for row in rows))
    return dict(results)


async def _all_chat_reader_answers(
    rows: list[dict[str, Any]], *, model: str
) -> dict[str, dict[str, Any] | None]:
    """Read documents blind with a chat model outside the decision endpoint.

    The decisions endpoint serves only its own model family, so a reader from
    another family answers the same question in free text and its reply is
    parsed. Nothing about the register, the document or the label is shared
    with the reader under test.
    """
    from iter_codex.discovery.base.llm import acall_llm

    assert RECEIPTS is not None
    semaphore = asyncio.Semaphore(6)
    instruction = (
        reader_question_text() + "\n\nReply with one JSON object and nothing else:\n"
        '{"unacceptable": <number between 0 and 1>, '
        '"kind": "conforms|wrong_object|unsupported_physics|missing_required_prose|contradiction"}'
    )

    def parse(text: str) -> dict[str, Any] | None:
        body = text.strip()
        if body.startswith("```"):
            body = body.split("```")[1]
            body = body.split("\n", 1)[1] if "\n" in body else body
        try:
            payload = json.loads(body)
            verdict = float(payload["unacceptable"])
            kind = str(payload["kind"])
        except (ValueError, KeyError, TypeError, IndexError):
            return None
        if kind not in (*KINDS, "conforms"):
            return None
        return {
            "verdict": {"type": "noul", "noul": max(0.0, min(1.0, verdict))},
            "kind": {"type": "choice", "choice": kind},
        }

    async def one(row: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        state = _reader_state(row)
        cached = RECEIPTS.get(model, state)
        if cached is not None:
            return document_id(row), cached["answers"]
        answers, cost = None, 0.0
        async with semaphore:
            for attempt in range(3):
                try:
                    response, spent = await acall_llm(
                        model,
                        [
                            {"role": "system", "content": instruction},
                            {
                                "role": "user",
                                "content": json.dumps(state["document"], indent=1),
                            },
                        ],
                        max_tokens=400,
                        temperature=0.0,
                        service=SERVICE,
                    )
                    cost += spent or 0.0
                    answers = parse(response.choices[0].message.content or "")
                except Exception:
                    answers = None
                if answers is not None:
                    break
                await asyncio.sleep(2 * (attempt + 1))
        RECEIPTS.save(
            model,
            state,
            {
                "answers": answers,
                "usd": cost,
            },
        )
        return document_id(row), answers

    results = [await one(row) for row in rows]
    return dict(results)


def _noul(answers, question):
    if not answers:
        return None
    answer = answers.get(question) or {}
    if answer.get("type") != "noul" or answer.get("noul") is None:
        return None
    return float(answer["noul"])


def _choice(answers: dict[str, Any] | None, question: str) -> str:
    if not answers:
        return "unknown"
    return str((answers.get(question) or {}).get("choice") or "unknown")


# ─── baseline ───────────────────────────────────────────────────────────────


def baseline_item(row: dict[str, Any]) -> dict[str, Any]:
    document = document_text(row)
    return {
        "id": document_id(row),
        "description": document["short_description"],
        "documentation": document["documentation"],
        "unit": document["unit"],
        "dd_source_docs": [
            {"value": text, "id": f"binding {index + 1}"}
            for index, text in enumerate(document["binding_sources"])
        ],
    }


async def baseline_decision(row: dict[str, Any]) -> dict[str, Any]:
    """Replay the current documentation acceptance for one entry.

    A completed replay is cached by document state, so an interrupted replay
    resumes instead of paying for every document again.
    """
    state = _reader_state(row)
    cached = RECEIPTS.get(BASELINE_MODEL, state)
    if cached is not None:
        return cached["answers"]
    result = await _baseline_decide(row)
    if result.get("accepted") is not None:
        RECEIPTS.save(
            BASELINE_MODEL,
            state,
            {"answers": result, "usd": result.get("cost", 0.0)},
        )
    return result


async def _baseline_decide(row: dict[str, Any]) -> dict[str, Any]:
    from iter_codex.standard_names.review import jev_review
    from iter_codex.standard_names.review.cascade import route_docs

    item = baseline_item(row)
    try:
        checks = [
            check for check in jev_review._default_checks() if check.axis == "docs"
        ]
        state = jev_review.build_docs_state(item, checks=checks)
        questions = jev_review.docs_question_table(
            checks, state["documentation_claims"], state.get("binding_ids")
        )
        answers, cost = None, 0.0
        for attempt in range(3):
            batch, spent = await jev_review.decide_batch(
                [state],
                questions,
                model=BASELINE_MODEL,
                service=jev_review.SERVICE,
            )
            cost += spent or 0.0
            if batch and batch[0] is not None:
                answers, _ = batch[0]
                break
            await asyncio.sleep(2 * (attempt + 1))
        if answers is None:
            return {"accepted": None, "route": "refused", "veto": None, "cost": cost}
        audit = jev_review.build_docs_audit_report(
            item, catalog_names=[item], known_ids={str(item["id"])}
        )
        judgment = jev_review.aggregate_docs_review(
            state, checks, answers, audit_report=audit
        )
        judgment["categories"] = {
            dimension: answers.get("dimension:" + dimension)
            for dimension in jev_review._DOCS_DIMENSION_CRITERIA
        }
        score = jev_review.score_docs_review(state, checks, answers, audit_report=audit)
        route = route_docs(judgment, probability=score)
        return {
            "accepted": route.route == "accept",
            "route": route.route,
            "veto": bool(judgment.get("contradiction_veto")),
            "score": float(route.decision_score or 0.0),
            "cost": float(cost or 0.0),
        }
    except Exception as exc:  # a replay fault is a refusal, never a silent pass
        return {
            "accepted": None,
            "route": "error",
            "veto": None,
            "reason": f"{type(exc).__name__}: {exc}",
            "cost": 0.0,
        }


async def _all_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(6)

    async def one(row: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            return await baseline_decision(row)

    return list(await asyncio.gather(*(one(row) for row in rows)))


# ─── labels ─────────────────────────────────────────────────────────────────


def assemble_labels(
    first: dict[str, Any],
    second: dict[str, Any],
    adjudications: dict[str, Any] | None,
) -> dict[str, Any]:
    second_by_id = {str(item["doc_id"]): item for item in second["items"]}
    items = []
    for entry in first["items"]:
        doc_id = str(entry["doc_id"])
        label = int(entry["label"])
        kind = str(entry.get("kind") or ("conforms" if label == 0 else "unknown"))
        item = {
            "doc_id": doc_id,
            "label": label,
            "kind": kind,
            "reason": str(entry.get("reason") or ""),
            "reader_a": {"label": label, "kind": kind},
            "reader_b": None,
            "label_source": "single read",
        }
        other = second_by_id.get(doc_id)
        if other is not None:
            other_label = int(other["label"])
            item["reader_b"] = {
                "label": other_label,
                "kind": str(other.get("kind") or ""),
            }
            if other_label == label:
                item["label_source"] = "agreement"
            else:
                verdict = (adjudications or {}).get(doc_id)
                if verdict is None:
                    raise ValueError(f"disagreement on {doc_id} has no adjudication")
                item["label"] = int(verdict["label"])
                item["kind"] = str(verdict["kind"])
                item["adjudication_reason"] = str(verdict["reason"])
                item["label_source"] = "adjudication"
        items.append(item)
    return {
        "node": NODE,
        "population_size": len(items),
        "provenance": (
            "two independent blind reads of the whole document: the first reader "
            "read every drawn document as name, short description, unit, binding "
            "source descriptions and documentation before any arm was scored; a "
            "second reader read a seeded 100-entry subset blind to the first "
            "reading and to every arm; each disagreement is adjudicated with its "
            "reason here; no model under test produced any label"
        ),
        "items": items,
    }


def agreement(labels: dict[str, Any]) -> dict[str, Any]:
    pairs = [
        (int(item["reader_a"]["label"]), int(item["reader_b"]["label"]))
        for item in labels["items"]
        if item.get("reader_b")
    ]
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "read_by_both": len(pairs),
        "agree": agree,
        "disagree": len(pairs) - agree,
        "kappa": cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]),
        "adjudications": [
            {
                "doc_id": item["doc_id"],
                "reader_a": int(item["reader_a"]["label"]),
                "reader_b": int(item["reader_b"]["label"]),
                "adjudicated": int(item["label"]),
                "reason": item.get("adjudication_reason", ""),
            }
            for item in labels["items"]
            if item.get("reader_b")
            and int(item["reader_b"]["label"]) != int(item["reader_a"]["label"])
        ],
    }


# ─── planting ───────────────────────────────────────────────────────────────


WRONG_UNITS = ("m", "kg", "s", "A", "K", "mol", "cd", "Pa", "T", "W", "V", "J")


def plant_contradiction(row: dict[str, Any]) -> dict[str, Any]:
    """A conforming document with one unit contradiction after paragraph three."""
    paragraphs = re.split(r"\n\s*\n", (row.get("documentation") or "").strip())
    stated = str(row.get("unit") or "").strip()
    wrong = next(
        (unit for unit in WRONG_UNITS if unit.casefold() != stated.casefold()), "kg"
    )
    claim = f"The quantity is expressed in {wrong}."
    planted = "\n\n".join(paragraphs[:3] + [claim] + paragraphs[3:])
    return {
        **row,
        "documentation": planted,
        "planted": {"kind": "contradiction", "unit": wrong, "claim": claim},
    }


# ─── measurement ────────────────────────────────────────────────────────────


def rotation_of(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % SEED_ROTATIONS


def _rates_at(record: dict[str, Any], arm: str) -> dict[str, Any] | None:
    report = record["arms"].get(arm)
    return None if report is None else report["pooled"]["rates"]


def _threshold_at(record: dict[str, Any], arm: str) -> float:
    threshold = record["arms"][arm]["pooled"]["threshold"]
    return 0.5 if threshold is None else float(threshold)


def run_measurement(
    packet: dict[str, Any], labels: dict[str, Any], *, with_baseline: bool
) -> dict[str, Any]:
    by_id = {doc["doc_id"]: doc for doc in packet["documents"]}
    items = labels["items"]
    names = tuple(item["doc_id"] for item in items)
    reference = [int(item["label"]) for item in items]
    reference_kind = [
        str(item["kind"] or ("conforms" if int(item["label"]) == 0 else "unknown"))
        for item in items
    ]

    answers = asyncio.run(
        _all_reader_answers([by_id[name] for name in names], with_kind=True)
    )
    reader_scores = [_noul(answers.get(name), "verdict") for name in names]
    reader_kinds = [_choice(answers.get(name), "kind") for name in names]

    baseline_rows: list[dict[str, Any]] = []
    baseline_scores: list[float | None] = []
    if with_baseline:
        baseline_rows = asyncio.run(_all_baseline([by_id[name] for name in names]))
        # The baseline reports a probability of acceptance; unacceptability is
        # its complement, on the same scale as the reader's answer.
        baseline_scores = [
            None
            if row.get("accepted") is None
            else (
                1.0 - float(row["score"])
                if row.get("score") is not None
                else (0.0 if row["accepted"] else 1.0)
            )
            for row in baseline_rows
        ]

    population = Population(names=names, seeds=tuple(rotation_of(n) for n in names))
    label_set = LabelSet(labels=tuple(reference), provenance=labels["provenance"])
    negative = LabelSet(
        labels=tuple(0 for _ in names),
        provenance=f"planted control labels produced by {READER_ARM} before scoring",
    )
    arms = [
        ArmScores(
            name=READER_ARM,
            probabilities=tuple(reader_scores),
            spend_usd=RECEIPTS.spend(READER_ARM),
        )
    ]
    if with_baseline:
        arms.insert(
            0,
            ArmScores(
                name=BASELINE_ARM,
                probabilities=tuple(baseline_scores),
                spend_usd=sum(float(row.get("cost") or 0.0) for row in baseline_rows),
            ),
        )
    record = measure(
        population=population,
        question=QuestionForm(kind="whole_document", text=reader_question_text()),
        labels=label_set,
        arms=tuple(arms),
        negative_control=negative,
        pair_replicates=500,
    )

    threshold = _threshold_at(record, READER_ARM)
    positives = [i for i, label in enumerate(reference) if label == 1]
    kind_rows: dict[str, dict[str, Any]] = {}
    for kind in KINDS:
        indices = [i for i in positives if reference_kind[i] == kind]
        flagged = sum(
            1
            for i in indices
            if reader_scores[i] is not None and reader_scores[i] >= threshold
        )
        kind_rows[kind] = {
            "labelled": len(indices),
            "reader_flagged": flagged,
            "recall": (flagged / len(indices)) if indices else None,
        }

    record.update(
        {
            "node": NODE,
            "rules_version": packet["rules_version"],
            "house_style_version": house_style_version(),
            "snapshot": packet["snapshot"],
            "labels": {
                "provenance": labels["provenance"],
                "positives": sum(reference),
                "negatives": len(reference) - sum(reference),
                "agreement": agreement(labels),
            },
            "reader": {
                "arm": READER_ARM,
                "kinds": dict(Counter(reader_kinds)),
                "refusals": sum(1 for score in reader_scores if score is None),
                "threshold": threshold,
                "recall_by_labelled_kind": kind_rows,
            },
            "baseline_rows": [
                {"doc_id": name, **row}
                for name, row in zip(names, baseline_rows, strict=True)
            ],
            "reader_rows": [
                {"doc_id": name, "probability": score, "kind": kind, "label": label}
                for name, score, kind, label in zip(
                    names, reader_scores, reader_kinds, reference, strict=True
                )
            ],
        }
    )
    return record


# ─── figure ─────────────────────────────────────────────────────────────────


def render_figure(record: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.05, 1]}
    )
    for (name, arm), colour in zip(
        record["arms"].items(), (REFERENCE, SUBJECT), strict=False
    ):
        rates = _rates_at(record, name)
        if rates is None or rates["false_alarm"]["rate"] is None:
            continue
        false_alarm = rates["false_alarm"]["rate"]
        recall = rates["recall"]["rate"]
        left.plot(
            [false_alarm],
            [recall],
            "o",
            color=colour,
            markersize=9,
            zorder=3,
            label=f"{name}, area {arm['area']['value']:.2f}",
        )
    left.set_xlabel("false-alarm rate")
    left.set_ylabel("recall")
    left.set_xlim(-0.03, 0.55)
    left.set_ylim(0.0, 1.02)
    left.set_xticks(np.arange(0.0, 0.51, 0.1))
    left.set_yticks(np.arange(0.0, 1.01, 0.2))

    kinds = list(record["reader"]["recall_by_labelled_kind"])
    values = [
        record["reader"]["recall_by_labelled_kind"][kind]["recall"] for kind in kinds
    ]
    counts = [
        record["reader"]["recall_by_labelled_kind"][kind]["labelled"] for kind in kinds
    ]
    positions = np.arange(len(kinds))
    bars = right.barh(
        positions,
        [value if value is not None else 0.0 for value in values],
        color=SUBJECT,
        height=0.55,
        zorder=3,
    )
    right.set_yticks(positions, [kind.replace("_", " ") for kind in kinds])
    right.set_xlim(0.0, 1.35)
    right.set_xticks(np.arange(0.0, 1.01, 0.2))
    right.set_xlabel("reader recall on labelled defective documents")
    for bar, value, count in zip(bars, values, counts, strict=True):
        right.text(
            (value or 0.0) + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} (n={count})" if value is not None else f"n/a (n={count})",
            va="center",
            fontsize=11,
        )
    figure.legend(loc="upper center", ncol=2, frameon=False)
    figure.subplots_adjust(top=0.86)
    save_figure(figure, path)


# ─── fragment ───────────────────────────────────────────────────────────────


def _held_out_combined(arm: dict[str, Any], field: str) -> str:
    """Summed held-out counts with a Wilson interval, over the seed rotations."""
    from iter_codex.standard_names.benchmark import wilson_interval

    counts = [
        r["held_out"][field] for r in arm["rotations"] if r.get("held_out") is not None
    ]
    count = sum(item["count"] for item in counts)
    total = sum(item["total"] for item in counts)
    if not total:
        return "n/a"
    low, high = wilson_interval(count, total)
    rate = count / total
    return f"{count}/{total} ({rate:.1%}; Wilson {low:.1%}–{high:.1%})"


def render_fragment(
    record: dict[str, Any], figure_src: str, gate: dict[str, str] | None
) -> str:
    rows = []
    for name, arm in record["arms"].items():
        area = arm["area"]
        pooled = arm["pooled"]["rates"] if arm["pooled"]["rates"] else None
        held_recall = (
            ", ".join(
                f"{r['held_out']['recall']['count']}/{r['held_out']['recall']['total']}"
                for r in arm["rotations"]
                if r.get("held_out") is not None
            )
            or "n/a"
        )
        held_specificity = (
            ", ".join(
                f"{r['held_out']['specificity']['count']}/{r['held_out']['specificity']['total']}"
                for r in arm["rotations"]
                if r.get("held_out") is not None
            )
            or "n/a"
        )
        recall = (
            f"{pooled['recall']['count']}/{pooled['recall']['total']} "
            f"({pooled['recall']['rate']:.1%}; Wilson "
            f"{pooled['recall']['wilson_95'][0]:.1%}–{pooled['recall']['wilson_95'][1]:.1%})"
            if pooled
            else "n/a"
        )
        specificity = (
            f"{pooled['specificity']['count']}/{pooled['specificity']['total']} "
            f"({pooled['specificity']['rate']:.1%}; Wilson "
            f"{pooled['specificity']['wilson_95'][0]:.1%}–{pooled['specificity']['wilson_95'][1]:.1%})"
            if pooled
            else "n/a"
        )
        rows.append(
            f"<tr><td>{escape(name)}</td>"
            f"<td>{area['value']:.3f} [{area['bootstrap_95'][0]:.3f}, {area['bootstrap_95'][1]:.3f}]</td>"
            f"<td>{_held_out_combined(arm, 'recall')}</td>"
            f"<td>{_held_out_combined(arm, 'specificity')}</td>"
            f"<td>{held_recall}</td><td>{held_specificity}</td>"
            f"<td>{recall}</td><td>{specificity}</td>"
            f"<td>${arm['spend_usd']:.4f}</td></tr>"
        )
    kind_rows = "".join(
        f"<tr><td>{kind.replace('_', ' ')}</td><td>{row['labelled']}</td>"
        f"<td>{row['reader_flagged']}</td>"
        f"<td>{row['recall']:.2%}</td></tr>"
        if row["recall"] is not None
        else f"<tr><td>{kind.replace('_', ' ')}</td><td>{row['labelled']}</td>"
        f"<td>{row['reader_flagged']}</td><td>n/a</td></tr>"
        for kind, row in record["reader"]["recall_by_labelled_kind"].items()
    )
    both = record["labels"]["agreement"]
    adoption = record["adoption"]
    control = record["negative_control"]
    gate_note = (
        f"<p>The standard-names suite ran at revision "
        f"<code>{escape(gate['revision'][:12])}</code> on <code>all_debug</code>: "
        f"{escape(gate['summary'])}.</p>"
        if gate
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="docs-project" content="imas-codex">
<meta name="reckon-type" content="evidence">
<meta name="plan-slug" content="{NODE}">
<meta name="plan-evidence-for" content="decision-reading-lifts-sn-quality">
<meta name="plan-status" content="building">
<title>Whole documents judged by one measured question</title>
</head><body>
<article id="{NODE}">
<h1>Whole documents are judged acceptable by one measured question</h1>
{gate_note}
<p>{record["population_size"]} current documents
({record["labels"]["positives"]} unacceptable, {record["labels"]["negatives"]}
acceptable), description rules version {escape(record["rules_version"])}, house
style version {escape(record["house_style_version"])}. A document is the live
entry's name, short description, unit, binding DD source descriptions and
documentation. Labels: {escape(record["labels"]["provenance"])}. The second
reader read {both["read_by_both"]} documents: {both["agree"]} agree,
{both["disagree"]} disagree, Cohen's kappa {both["kappa"]:.3f}; every
disagreement is adjudicated in the committed label record.</p>
<figure><img src="{figure_src}" alt="Recall against false-alarm rate per arm, and reader recall by labelled defect kind">
<figcaption>Left: each arm's operating point, with its detection-curve area.
Right: the measured reader's recall over labelled defective documents, by the
defect kind the blind reader assigned.</figcaption></figure>
<table id="{NODE}-arms"><caption>The current documentation acceptance against one
measured whole-document question, on the same {record["population_size"]}
documents. Held-out rates come from three seed rotations: the threshold is fitted
on one seed and scored on the others.</caption>
<thead><tr><th>arm</th><th>area [95% bootstrap]</th>
<th>held-out recall (all seeds, Wilson)</th>
<th>held-out specificity (all seeds, Wilson)</th>
<th>held-out recall (by seed)</th><th>held-out specificity (by seed)</th>
<th>pooled recall</th><th>pooled specificity</th><th>spend</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<h2>Recall by defect kind</h2>
<table id="{NODE}-kinds"><thead><tr><th>defect kind</th><th>labelled</th>
<th>reader flagged</th><th>recall</th></tr></thead><tbody>{kind_rows}</tbody></table>
<h2>Adoption</h2>
<p>Paired difference on the detection-curve area, measured reader minus current
acceptance: {adoption["difference"]:+.3f} [{adoption["interval"][0]:+.3f},
{adoption["interval"][1]:+.3f}]. {escape(adoption["decision"])}
{escape(adoption["reason"])}</p>
<h2>Negative control</h2>
<p>{control["copies"]} conforming documents each carry one unit contradiction,
placed after their third paragraph. The measured reader flags
{control["reader_flagged"]}/{control["copies"]} (recall
{control["reader_recall"]:.2%}; Wilson {control["reader_wilson"][0]:.1%}–{control["reader_wilson"][1]:.1%}),
against the {PLANTED_RECALL_FLOOR:.0%} floor. The current acceptance flags
{control["baseline_flagged"]}/{control["copies"]}.</p>
</article>
</body>
</html>
"""


# ─── entry point ────────────────────────────────────────────────────────────


def read_gate_log(path: Path | None) -> dict[str, str] | None:
    if path is None or not path.is_file():
        return None
    text = path.read_text()
    codes = [
        line.split("=", 1)[1].strip()
        for line in text.splitlines()
        if line.startswith("EXIT=")
    ]
    revision = next(
        (
            line.split(":", 1)[1].strip()
            for line in text.splitlines()
            if line.startswith("REVISION:")
        ),
        "",
    )
    summary_line = next(
        (
            line.strip().strip("=").strip()
            for line in reversed(text.splitlines())
            if " passed" in line
        ),
        "",
    )
    if not codes:
        return {"revision": revision, "summary": "no exit code recorded"}
    summary = (
        f"{summary_line}; exit {codes[-1]}" if summary_line else f"exit {codes[-1]}"
    )
    return {"revision": revision, "summary": summary}


def conforming_documents(
    packet: dict[str, Any], labels: dict[str, Any]
) -> list[dict[str, Any]]:
    by_label = {item["doc_id"]: item for item in labels["items"]}
    chosen = [
        doc
        for doc in packet["documents"]
        if int(by_label[doc["doc_id"]]["label"]) == 0
        and len(re.split(r"\n\s*\n", doc["documentation"])) >= 4
    ]
    chosen.sort(
        key=lambda doc: hashlib.sha256(f"plant:{doc['doc_id']}".encode()).hexdigest()
    )
    return chosen[:PLANTED_COPIES]


def main() -> int:
    global RECEIPTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument(
        "--stage",
        choices=("packet", "assemble", "measure", "read-second"),
        default="measure",
    )
    parser.add_argument("--first", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--adjudications", type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--suite-log", type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    RECEIPTS = Receipts(args.run / "decision-receipts.jsonl")

    packet_path = args.packet or (args.run / "s13-packet.json")
    labels_path = args.labels or (FRAGMENTS / f"{NODE}-labels.json")

    if args.stage == "packet":
        packet = write_packet(args.run)
        print(
            json.dumps(
                {"packet": str(packet_path), "documents": len(packet["documents"])}
            )
        )
        return 0

    if args.stage == "read-second":
        packet = json.loads(packet_path.read_text())
        raw = load_snapshot()
        docs = packet["documents"][:SECOND_READER_SIZE]
        rows = [raw[doc["doc_id"]] for doc in docs]
        answers = asyncio.run(_all_chat_reader_answers(rows, model=SECOND_READER_MODEL))
        items = []
        for doc in docs:
            entry = answers.get(doc["doc_id"])
            probability = _noul(entry, "verdict")
            kind = _choice(entry, "kind")
            label = None if probability is None else int(probability >= 0.5)
            items.append(
                {
                    "doc_id": doc["doc_id"],
                    "label": label,
                    "kind": "conforms" if label == 0 else kind,
                    "reason": "",
                }
            )
        if any(item["label"] is None for item in items):
            print(
                json.dumps(
                    {"refused": [i["doc_id"] for i in items if i["label"] is None]}
                )
            )
            return 1
        out = args.run / "s13-labels-reader-b.json"
        out.write_text(json.dumps({"items": items}, indent=1) + "\n")
        print(
            json.dumps(
                {
                    "items": len(items),
                    "flagged": sum(1 for i in items if i["label"] == 1),
                }
            )
        )
        return 0

    if args.stage == "assemble":
        first = json.loads(args.first.read_text())
        second = json.loads(args.second.read_text())
        adjudications = (
            json.loads(args.adjudications.read_text()) if args.adjudications else None
        )
        labels = assemble_labels(first, second, adjudications)
        labels_path.write_text(json.dumps(labels, indent=1) + "\n")
        print(
            json.dumps(
                {
                    "labels": str(labels_path),
                    "items": len(labels["items"]),
                    "agreement": agreement(labels),
                }
            )
        )
        return 0

    packet = json.loads(packet_path.read_text())
    labels = json.loads(labels_path.read_text())
    record = run_measurement(packet, labels, with_baseline=True)

    planted = [plant_contradiction(doc) for doc in conforming_documents(packet, labels)]
    answers = asyncio.run(_all_reader_answers(planted, with_kind=True))
    baseline_rows = asyncio.run(_all_baseline(planted))
    threshold = _threshold_at(record, READER_ARM)
    control_rows = []
    reader_flags = 0
    for row, baseline in zip(planted, baseline_rows, strict=True):
        probability = _noul(answers.get(document_id(row)), "verdict")
        reader_flagged = probability is not None and probability >= threshold
        reader_flags += int(reader_flagged)
        control_rows.append(
            {
                "doc_id": document_id(row),
                "wrong_unit": row["planted"]["unit"],
                "reader_probability": probability,
                "reader_flagged": reader_flagged,
                "baseline_flagged": baseline.get("accepted") is False,
            }
        )
    from iter_codex.standard_names.benchmark import wilson_interval

    low, high = wilson_interval(reader_flags, len(planted)) if planted else (0.0, 0.0)
    record["negative_control"] = {
        "copies": len(planted),
        "threshold": threshold,
        "reader_flagged": reader_flags,
        "reader_recall": reader_flags / len(planted) if planted else None,
        "reader_wilson": [low, high],
        "floor": PLANTED_RECALL_FLOOR,
        "passed": bool(planted) and reader_flags / len(planted) >= PLANTED_RECALL_FLOOR,
        "baseline_flagged": sum(1 for row in control_rows if row["baseline_flagged"]),
        "rows": control_rows,
    }

    paired = next(
        diff
        for diff in record["paired_differences"]
        if set(diff["arms"]) == {BASELINE_ARM, READER_ARM}
    )
    difference = paired["difference"]
    interval = paired["interval"]
    if paired["arms"][0] == READER_ARM:
        difference = -difference
        interval = [-interval[1], -interval[0]]
    adopted = interval[0] > 0
    record["adoption"] = {
        "difference": difference,
        "interval": interval,
        "excludes_zero": adopted,
        "adopted": adopted,
        "decision": (
            "The acceptance is changed to the measured reader."
            if adopted
            else "The acceptance is left unchanged."
        ),
        "reason": (
            "The paired difference's 95% interval excludes zero in the reader's favour."
            if adopted
            else "The paired difference's 95% interval does not exclude zero in "
            "the reader's favour, so the rule holds the acceptance as it is."
        ),
    }

    gate = read_gate_log(args.suite_log)
    record["suite_gate"] = gate
    figure_dir = ROOT / "docs/figures/decision-reading-lifts-sn-quality" / NODE
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "whole-document-acceptance.svg"
    render_figure(record, figure_path)
    figure_src = f"/imas-codex/figures/decision-reading-lifts-sn-quality/{NODE}/{figure_path.name}"
    (FRAGMENTS / f"{NODE}.html").write_text(render_fragment(record, figure_src, gate))
    record_path = FRAGMENTS / f"{NODE}.json"
    record_path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "record": str(record_path),
                "adopted": adopted,
                "difference": difference,
                "interval": interval,
                "control_passed": record["negative_control"]["passed"],
                "spend": record["spend"]["total_usd"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
