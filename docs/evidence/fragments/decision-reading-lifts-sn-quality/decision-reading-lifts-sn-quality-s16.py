"""Measure the chat reviews against the measured readers.

The chat name and docs reviews score with a language model and a numeric
rubric.  This node measures each of them, on an adjudicated reference, against
the measured reader asked one whole-rule question, and switches the score that
drives acceptance only where the paired area difference's interval excludes
zero in the reader's favour.

Every piece is taken from the owner that already implements it:

* the name population is the final name holdout's 300 names, with its
  adjudicated labels; the measured reader is asked its whole-rule question at
  the rules version in force when this node runs;
* the chat reviews are replayed through the repository's production review
  pipeline (``benchmark.score_with_reviewer``), with the profile-level quorum
  the configuration defines;
* the docs population is section 13's 300 documents, read blind against the
  description rules and the house style by two readers that are neither the
  chat docs review nor the description reader;
* interval arithmetic, the paired comparisons and the interval owners are the
  shared reader-measurement / evaluation owners.

Stages are selected with ``--stage``:

``names-read``     ask the measured reader its whole-rule question;
``names-chat``     score one slice with the profile's base pair (``--slot``);
``names-escalate`` score the disputed names with the profile's escalator seat;
``docs-packet``    build the sealed blind reading packets;
``docs-read``      read a packet with one reader (``--reader``);
``docs-measure``   report agreement and decide whether the docs readings are
                   reliable, scoring both arms only when they are;
``measure``        assemble both arms, apply the adoption rule, run the
                   held-out batch where a review is switched, build the
                   negative controls, and write the committed record.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from iter_codex.discovery.base.evaluation import (  # noqa: E402
    bootstrap_interval,
    roc_auc,
)
from iter_codex.settings import (  # noqa: E402
    get_sn_review_docs_models,
    get_sn_review_profile_models,
    get_sn_review_profile_threshold,
)
from iter_codex.standard_names.benchmark import wilson_interval  # noqa: E402

NODE = "decision-reading-lifts-sn-quality-s16"
PLAN = "decision-reading-lifts-sn-quality"
FRAGMENTS = Path(__file__).resolve().parent
RUN = Path(
    os.environ.get(
        "S16_RUN",
        "/tmp/reckon-crew-scratch/"
        "r-20261204T023217796766-decision-reading-lifts-sn-quality-s16/s16",
    )
)
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"

FINAL_HOLDOUT = FRAGMENTS / "final-holdout"
HOLDOUT_PACKET = FINAL_HOLDOUT / "holdout-packet.json"
HOLDOUT_LABELS = FINAL_HOLDOUT / "reference-labels.json"
HOLDOUT_SCORE = FINAL_HOLDOUT / "final-holdout-score.json"
FRESH_HOLDOUT = FRAGMENTS / "fresh-holdout"
FRESH_READING = FRESH_HOLDOUT / "reading-a.json"
FRESH_LABELS = FRESH_HOLDOUT / "adjudicated-reference-labels.json"
S13_LABELS = FRAGMENTS / "decision-reading-lifts-sn-quality-s13-labels.json"
RECORD = FRAGMENTS / "review-scoring.json"
FIGURE = ROOT / "docs/figures" / PLAN / NODE / "review-scoring.svg"

NAME_PROFILE = "default"
NAME_MODELS = get_sn_review_profile_models(NAME_PROFILE)
NAME_THRESHOLD = get_sn_review_profile_threshold(NAME_PROFILE)
DOCS_MODELS = get_sn_review_docs_models()
DOCS_THRESHOLD = 0.20

NAME_READER = "perplexity/pplx-decider-v1.2"
DOC_READERS = (
    "openai/gpt-6-luna-decisions",
    "google/gemini-decision-1",
)
DESCRIPTION_READER = "liquid/d1.3-ultra"

READER_FLAG_THRESHOLD = 0.5
PLANTED_COPIES = 30
PLANTED_RECALL_FLOOR = 0.80
NATURAL_FLAG_CEILING = 0.20
MATCHED_FALSE_ALARM = 0.10
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261207
FOLDS = 3
HELD_OUT_SIZE = 50
SERVICE = "standard-names"
PROBE_SPEND_USD = 1.665


# ─── shared helpers ──────────────────────────────────────────────────────────


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha_order(values: list[str], salt: str) -> list[str]:
    return sorted(
        values, key=lambda value: hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()
    )


def fold_of(name: str) -> int:
    return int(hashlib.sha256(f"{NODE}:fold:{name}".encode()).hexdigest(), 16) % FOLDS


def rate(count: int, total: int) -> dict[str, Any]:
    return {
        "count": int(count),
        "total": int(total),
        "rate": (count / total) if total else None,
        "wilson_95": None
        if not total
        else list(map(float, wilson_interval(count, total))),
    }


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, FRAGMENTS / f"decision-reading-lifts-sn-quality-{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rules_version() -> str:
    return _load("s13").rules_version()


def load_snapshot() -> dict[str, dict[str, Any]]:
    if sha256_file(SNAPSHOT) != SNAPSHOT_SHA256:
        raise ValueError("live snapshot digest does not match the pinned value")
    return {
        row["sn_id"]: row for row in map(json.loads, SNAPSHOT.read_text().splitlines())
    }


# ─── names ─────────────────────────────────────────────────────────────────


def holdout_rows() -> list[dict[str, Any]]:
    return read_json(HOLDOUT_PACKET)


def holdout_labels() -> dict[str, int]:
    rows = read_json(HOLDOUT_LABELS)["labels"]
    return {
        row["name"]: int(row["label"])
        if isinstance(row["label"], int)
        else (1 if row["label"] == "breaks_a_rule" else 0)
        for row in rows
    }


def names_read() -> dict[str, Any]:
    """Ask the measured reader its whole-holdout question at the current rules."""
    from iter_codex.standard_names.name_reading import reading_rules_text

    s14 = _load("s14")
    text = reading_rules_text()
    version = rules_version()
    if not text.startswith(f"Rules version: {version}"):
        raise ValueError(
            "the reader question does not render the rules version in force"
        )
    question = s14.question_for(text)
    names = [row["name"] for row in holdout_rows()]
    probabilities, spent = asyncio.run(
        s14.read_probabilities(names, question, (NAME_READER,))
    )
    result = {
        "reader": NAME_READER,
        "rules_version": version,
        "question_sha256": hashlib.sha256(
            json.dumps(question, sort_keys=True).encode()
        ).hexdigest(),
        "rows": [
            {"name": name, "probability": value}
            for name, value in zip(names, probabilities[NAME_READER], strict=True)
        ],
        "cost": spent,
    }
    write_json(RUN / "names-reader.json", result)
    return {
        "answered": sum(1 for row in probabilities[NAME_READER] if row is not None),
        "cost": spent,
    }


def _cohort_items(names: list[str]):
    return _load("s12")._cohort_items(names)


def _population_names(population: str) -> list[str]:
    if population == "holdout":
        return [row["name"] for row in holdout_rows()]
    return _held_out_names()


def _parts_dir(population: str) -> Path:
    return RUN / ("names-parts" if population == "holdout" else "names-heldout-parts")


def _chat_part_path(population: str, model: str, shard: int) -> Path:
    return _parts_dir(population) / f"{model.replace('/', '_')}-{shard}.json"


async def names_chat(
    model: str, shard: int, shards: int, population: str = "holdout"
) -> dict[str, Any]:
    """Score one model's shard, checkpointing the file after every batch.

    Each batch of ten names is a single review call; a process killed between
    batches resumes from the file rather than from the first name.
    """
    from iter_codex.standard_names.benchmark import score_with_reviewer

    names = _population_names(population)
    mine = [name for index, name in enumerate(names) if index % shards == shard]
    items, context = _cohort_items(mine)
    path = _chat_part_path(population, model, shard)
    if path.exists():
        out = read_json(path)
    else:
        out = {
            "model": model,
            "shard": shard,
            "shards": shards,
            "reviews": [],
            "cost": 0.0,
            "context": context,
        }
    seen = {row["name"] for row in out["reviews"]}
    pending = [
        item for item in items if (item.get("name") or item.get("id")) not in seen
    ]
    for start in range(0, len(pending), 10):
        chunk = pending[start : start + 10]
        reviews, cost = await score_with_reviewer(
            chunk, model, target="names", reasoning_effort="high"
        )
        out["reviews"].extend(reviews)
        out["cost"] = float(out["cost"]) + float(cost)
        write_json(path, out)
    return {
        "model": model,
        "shard": shard,
        "reviews": len(out["reviews"]),
        "cost": out["cost"],
        "path": str(path),
    }


def _chat_reviews(
    population: str = "holdout",
) -> tuple[dict[str, dict[str, dict[str, Any]]], float]:
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    cost = 0.0
    for path in (
        sorted(RUN.glob("names-chat-*.json")) if population == "holdout" else []
    ):
        data = read_json(path)
        cost += float(data.get("cost") or 0.0)
        for model, reviews in data["reviews"].items():
            by_model.setdefault(model, {}).update({row["name"]: row for row in reviews})
    for path in sorted(_parts_dir(population).glob("*.json")):
        data = read_json(path)
        cost += float(data.get("cost") or 0.0)
        model = data["model"]
        by_model.setdefault(model, {}).update(
            {row["name"]: row for row in data.get("reviews", [])}
        )
    return by_model, cost


def disputed_names(population: str = "holdout") -> list[str]:
    by_model, _ = _chat_reviews(population)
    if not by_model:
        raise SystemExit("no base-pair scores yet")
    primary, secondary = NAME_MODELS[:2]
    dims = ("grammar", "semantic", "convention", "completeness")
    disputed = []
    for name, first in by_model.get(primary, {}).items():
        other = by_model.get(secondary, {}).get(name)
        if other is None:
            continue
        if any(
            abs(
                float(first.get(f"{dim}_score", 0)) / 20.0
                - float(other.get(f"{dim}_score", 0)) / 20.0
            )
            > NAME_THRESHOLD
            for dim in dims
        ):
            disputed.append(name)
    return disputed


async def names_escalate(
    slot: int, slots: int, population: str = "holdout"
) -> dict[str, Any]:
    from iter_codex.standard_names.benchmark import score_with_reviewer

    disputed = disputed_names(population)
    mine = [name for index, name in enumerate(disputed) if index % slots == slot]
    if not mine:
        return {"slot": slot, "names": 0, "cost": 0.0}
    names = _population_names(population)
    by_name = {name: index for index, name in enumerate(names)}
    chosen = sorted(mine, key=lambda name: by_name[name])
    items, context = _cohort_items(chosen)
    model = NAME_MODELS[2]
    prefix = "names-escalate" if population == "holdout" else "names-heldout-escalate"
    path = RUN / f"{prefix}-{slot}.json"
    if path.exists():
        out = read_json(path)
    else:
        out = {
            "slot": slot,
            "model": model,
            "reviews": [],
            "cost": 0.0,
            "context": context,
            "escalation": "blind",
        }
    seen = {row["name"] for row in out["reviews"]}
    pending = [
        item for item in items if (item.get("name") or item.get("id")) not in seen
    ]
    for start in range(0, len(pending), 10):
        chunk = pending[start : start + 10]
        reviews, cost = await score_with_reviewer(
            chunk, model, target="names", reasoning_effort="high"
        )
        out["reviews"].extend(reviews)
        out["cost"] = float(out["cost"]) + float(cost)
        write_json(path, out)
    return {"slot": slot, "names": len(out["reviews"]), "cost": out["cost"]}


def chat_profile_scores(
    target: str, population: str = "holdout"
) -> dict[str, dict[str, Any]]:
    """The profile's overall score per item, with its own quorum aggregation."""
    models = NAME_MODELS if target == "names" else DOCS_MODELS
    threshold = NAME_THRESHOLD if target == "names" else DOCS_THRESHOLD
    dims = (
        ("grammar", "semantic", "convention", "completeness")
        if target == "names"
        else (
            "description_quality",
            "documentation_quality",
            "completeness",
            "physics_accuracy",
        )
    )
    if target == "names":
        by_model, cost = _chat_reviews(population)
    else:
        by_model = {}
        cost = 0.0
        for path in sorted(RUN.glob("docs-chat-*.json")):
            data = read_json(path)
            cost += float(data.get("cost") or 0.0)
            for model, reviews in data["reviews"].items():
                by_model.setdefault(model, {}).update(
                    {row["name"]: row for row in reviews}
                )
    escalated: dict[str, dict[str, Any]] = {}
    escalate_pattern = (
        "names-escalate-*.json" if target == "names" else "docs-escalate-*.json"
    )
    if target == "names" and population != "holdout":
        escalate_pattern = "names-heldout-escalate-*.json"
    for path in sorted(RUN.glob(escalate_pattern)):
        data = read_json(path)
        cost += float(data.get("cost") or 0.0)
        escalated.update({row["name"]: row for row in data["reviews"]})
    primary, secondary = by_model.get(models[0], {}), by_model.get(models[1], {})
    out: dict[str, dict[str, Any]] = {}
    for name, first in primary.items():
        other = secondary.get(name)
        if other is None:
            continue
        disagreed = any(
            abs(
                float(first.get(f"{dim}_score", 0)) / 20.0
                - float(other.get(f"{dim}_score", 0)) / 20.0
            )
            > threshold
            for dim in dims
        )
        if disagreed and name not in escalated:
            raise SystemExit(f"disputed item without an escalator score: {name}")
        if disagreed:
            out[name] = {
                "score": float(escalated[name]["score"]),
                "resolution": "authoritative_escalation",
            }
        else:
            out[name] = {
                "score": (float(first["score"]) + float(other["score"])) / 2.0,
                "resolution": "quorum_consensus",
            }
    out["_cost"] = cost
    return out


# ─── docs ──────────────────────────────────────────────────────────────────


def natural_documents() -> list[dict[str, Any]]:
    s13 = _load("s13")
    labels = read_json(S13_LABELS)["items"]
    snapshot = load_snapshot()
    documents = []
    for item in labels:
        row = snapshot[item["doc_id"]]
        documents.append(
            {**s13.document_text(row), "doc_id": item["doc_id"], "natural": True}
        )
    if len(documents) != 300:
        raise ValueError("section 13's population is not 300 documents")
    return documents


def planted_documents(natural: list[dict[str, Any]]) -> list[dict[str, Any]]:
    s13 = _load("s13")
    labels = {
        item["doc_id"]: int(item["label"]) for item in read_json(S13_LABELS)["items"]
    }
    conforming = [doc for doc in natural if labels[doc["doc_id"]] == 0]
    chosen = sha_order([doc["doc_id"] for doc in conforming], "s16-planted-source")[
        :PLANTED_COPIES
    ]
    by_id = {doc["doc_id"]: doc for doc in conforming}
    planted = []
    for doc_id in chosen:
        row = s13.plant_contradiction(by_id[doc_id])
        planted.append(
            {
                "doc_id": f"planted-{doc_id}",
                "name": row["name"],
                "short_description": row["short_description"],
                "unit": row["unit"],
                "binding_sources": row["binding_sources"],
                "documentation": row["documentation"],
                "natural": False,
                "planted": row["planted"],
                "source_doc_id": doc_id,
            }
        )
    return planted


def docs_packet() -> dict[str, Any]:
    s13 = _load("s13")
    natural = natural_documents()
    planted = planted_documents(natural)
    documents = natural + planted
    seal = {
        "node": NODE,
        "rules_version": rules_version(),
        "house_style_version": s13.house_style_version(),
        "question": s13.reader_question_text(),
        "natural": [{"doc_id": doc["doc_id"]} for doc in natural],
        "planted": [
            {
                "doc_id": doc["doc_id"],
                "source_doc_id": doc["source_doc_id"],
                "planted": doc["planted"],
            }
            for doc in planted
        ],
        "documents": {doc["doc_id"]: doc for doc in documents},
        "packets": {},
    }
    by_id = {doc["doc_id"]: doc for doc in documents}
    for index, reader in enumerate(DOC_READERS):
        order = sha_order([doc["doc_id"] for doc in documents], f"s16-{index}-{reader}")
        seal["packets"][reader] = order
        packet = {
            "node": NODE,
            "rules_version": rules_version(),
            "question": s13.reader_question_text(),
            "documents": [
                {
                    key: by_id[doc_id][key]
                    for key in (
                        "name",
                        "short_description",
                        "unit",
                        "binding_sources",
                        "documentation",
                    )
                }
                for doc_id in order
            ],
        }
        write_json(RUN / f"docs-packet-{reader.replace('/', '_')}.json", packet)
    write_json(RUN / "docs-seal.json", seal)
    return {"natural": len(natural), "planted": len(planted)}


def _noul(answers, question: str) -> float | None:
    if not answers:
        return None
    answer = answers.get(question) or {}
    if answer.get("type") != "noul" or answer.get("noul") is None:
        return None
    return float(answer["noul"])


async def docs_read(reader: str) -> dict[str, Any]:
    s13 = _load("s13")
    from iter_codex.discovery.base.judgment import decide_batch

    packet = read_json(RUN / f"docs-packet-{reader.replace('/', '_')}.json")
    questions = s13.question_set(with_kind=True)
    semaphore = asyncio.Semaphore(8)
    spent = 0.0

    async def one(index: int, document: dict[str, Any]):
        nonlocal spent
        state = {
            "document": {
                key: document[key]
                for key in (
                    "name",
                    "short_description",
                    "unit",
                    "binding_sources",
                    "documentation",
                )
            }
        }
        async with semaphore:
            for attempt in range(3):
                batch, cost = await decide_batch(
                    [state], questions, model=reader, service=SERVICE
                )
                spent += float(cost or 0.0)
                if batch and batch[0] is not None:
                    return {"index": index, "answers": batch[0][0]}
                await asyncio.sleep(2 * (attempt + 1))
        return {"index": index, "answers": None}

    rows = await asyncio.gather(
        *(one(i, doc) for i, doc in enumerate(packet["documents"]))
    )
    result = {
        "reader": reader,
        "rules_version": packet["rules_version"],
        "rows": sorted(rows, key=lambda row: row["index"]),
        "cost": spent,
    }
    write_json(RUN / f"docs-read-{reader.replace('/', '_')}.json", result)
    return {
        "reader": reader,
        "answered": sum(1 for row in result["rows"] if row["answers"] is not None),
        "cost": spent,
    }


def docs_readings() -> dict[str, Any]:
    seal = read_json(RUN / "docs-seal.json")
    natural_ids = {row["doc_id"] for row in seal["natural"]}
    planted_ids = {row["doc_id"] for row in seal["planted"]}
    readings: dict[str, Any] = {}
    for reader in DOC_READERS:
        order = seal["packets"][reader]
        read = read_json(RUN / f"docs-read-{reader.replace('/', '_')}.json")
        rows = []
        for doc_id, row in zip(order, read["rows"], strict=True):
            probability = _noul(row["answers"], "verdict")
            rows.append(
                {
                    "doc_id": doc_id,
                    "natural": doc_id in natural_ids,
                    "planted": doc_id in planted_ids,
                    "probability": probability,
                    "flagged": None
                    if probability is None
                    else int(probability >= READER_FLAG_THRESHOLD),
                    "kind": str(
                        (row["answers"] or {}).get("kind", {}).get("choice")
                        or "unknown"
                    ),
                }
            )
        readings[reader] = {"rows": rows}
    return readings


def _reliability(readings: dict[str, Any]) -> dict[str, Any]:
    report = {}
    for reader, data in readings.items():
        planted = [row for row in data["rows"] if row["planted"]]
        natural = [row for row in data["rows"] if row["natural"]]
        planted_flagged = sum(1 for row in planted if row["flagged"])
        natural_flagged = sum(1 for row in natural if row["flagged"])
        report[reader] = {
            "planted_flagged": rate(planted_flagged, len(planted)),
            "natural_flagged": rate(natural_flagged, len(natural)),
            "refusals": sum(1 for row in data["rows"] if row["flagged"] is None),
        }
    reliable = all(
        row["planted_flagged"]["rate"] is not None
        and row["planted_flagged"]["rate"] >= PLANTED_RECALL_FLOOR
        and row["natural_flagged"]["rate"] is not None
        and row["natural_flagged"]["rate"] <= NATURAL_FLAG_CEILING
        for row in report.values()
    )
    return {"readers": report, "reliable": reliable}


def _natural_agreement(readings: dict[str, Any]) -> dict[str, Any]:
    from iter_codex.discovery.base.evaluation import cohen_kappa

    first, second = (readings[reader]["rows"] for reader in DOC_READERS)
    by_id_second = {row["doc_id"]: row for row in second}
    pairs, rows = [], []
    for row in first:
        if not row["natural"]:
            continue
        other = by_id_second[row["doc_id"]]
        if row["flagged"] is None or other["flagged"] is None:
            continue
        pairs.append((row["flagged"], other["flagged"]))
        rows.append(
            {
                "doc_id": row["doc_id"],
                "first": row["flagged"],
                "second": other["flagged"],
                "first_kind": row["kind"],
                "second_kind": other["kind"],
            }
        )
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "documents": len(pairs),
        "agree": agree,
        "cohens_kappa": float(
            cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
        ),
        "rows": rows,
    }


def docs_measure() -> dict[str, Any]:
    readings = docs_readings()
    reliability = _reliability(readings)
    agreement = _natural_agreement(readings)
    record = {
        "rules_version": read_json(RUN / "docs-seal.json")["rules_version"],
        "house_style_version": read_json(RUN / "docs-seal.json")["house_style_version"],
        "readers": list(DOC_READERS),
        "flag_threshold": READER_FLAG_THRESHOLD,
        "planted_recall_floor": PLANTED_RECALL_FLOOR,
        "natural_flag_ceiling": NATURAL_FLAG_CEILING,
        "reliability": reliability,
        "agreement": agreement,
        "reported": (
            "reliable; the coordinating session adjudicates every disagreement"
            if reliability["reliable"]
            else "not reliably labelled; nothing is scored for docs reviews"
        ),
    }
    write_json(RUN / "docs-measure.json", record)
    return {
        "reliable": reliability["reliable"],
        "readers": reliability["readers"],
        "agreement": None
        if agreement is None
        else {k: agreement[k] for k in ("documents", "agree", "cohens_kappa")},
    }


# ─── comparison ────────────────────────────────────────────────────────────


def _threshold_at_false_alarm(labels, scores, budget: float) -> float | None:
    """Smallest score that flags at most ``budget`` of the negatives."""
    negatives = [
        score for label, score in zip(labels, scores, strict=True) if label == 0
    ]
    if not negatives:
        return None
    for threshold in sorted(set(scores)):
        false_alarms = sum(1 for score in negatives if score >= threshold)
        if false_alarms / len(negatives) <= budget:
            return float(threshold)
    return None


def _recall(labels, flags) -> tuple[int, int]:
    positives = [flag for label, flag in zip(labels, flags, strict=True) if label == 1]
    return sum(positives), len(positives)


def _matched_recall(names, labels, first, second, budget: float) -> dict[str, Any]:
    """Each arm's threshold fitted on one fold, recall measured on the others."""
    index_folds = [fold_of(str(name)) for name in names]
    folds = sorted(set(index_folds))
    flags = {"first": [0] * len(labels), "second": [0] * len(labels)}
    thresholds = {"first": [], "second": []}
    for fold in folds:
        calibration = [
            index for index, value in enumerate(index_folds) if value == fold
        ]
        held = [index for index, value in enumerate(index_folds) if value != fold]
        for key, scores in (("first", first), ("second", second)):
            calibration_labels = [labels[index] for index in calibration]
            calibration_scores = [scores[index] for index in calibration]
            threshold = _threshold_at_false_alarm(
                calibration_labels, calibration_scores, budget
            )
            thresholds[key].append(threshold)
            for index in held:
                flags[key][index] = int(
                    threshold is not None and scores[index] >= threshold
                )
    first_hits, positives = _recall(labels, flags["first"])
    second_hits, _ = _recall(labels, flags["second"])
    return {
        "false_alarm_budget": budget,
        "fold_count": len(folds),
        "thresholds": thresholds,
        "first": rate(first_hits, positives),
        "second": rate(second_hits, positives),
        "difference": (first_hits - second_hits) / positives if positives else None,
        "_flags": flags,
    }


def _paired_bootstrap(labels, flags_a, flags_b) -> dict[str, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    y = np.asarray(labels)
    a = np.asarray(flags_a)
    b = np.asarray(flags_b)
    draws = []
    attempts = 0
    while len(draws) < BOOTSTRAP_RESAMPLES and attempts < BOOTSTRAP_RESAMPLES * 100:
        attempts += 1
        idx = rng.integers(0, y.size, y.size)
        positive = y[idx] == 1
        if not positive.any():
            continue
        draws.append(float(a[idx][positive].mean() - b[idx][positive].mean()))
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return {
        "point": float(a[y == 1].mean() - b[y == 1].mean()),
        "lower": float(lower),
        "upper": float(upper),
        "level": 0.95,
        "n_resamples": len(draws),
        "seed": BOOTSTRAP_SEED,
    }


def _area(labels, first, second) -> dict[str, Any]:
    difference = bootstrap_interval(
        labels,
        first,
        scores_b=second,
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "first_auc": float(roc_auc(labels, first)),
        "second_auc": float(roc_auc(labels, second)),
        "paired_difference": difference,
    }


def _controls(labels, first, second) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
    shuffled = [int(value) for value in rng.permutation(np.asarray(labels))]
    first_area = float(roc_auc(shuffled, first))
    second_area = float(roc_auc(shuffled, second))
    inside = 0.40 <= first_area <= 0.60 and 0.40 <= second_area <= 0.60
    return {
        "shuffled_labels": True,
        "first_auc": first_area,
        "second_auc": second_area,
        "area_band": [0.40, 0.60],
        "both_inside_band": inside,
    }


def _name_population():
    labels_by_name = holdout_labels()
    rows = holdout_rows()
    names = [row["name"] for row in rows]
    labels = [labels_by_name[name] for name in names]
    reading = {
        row["name"]: row["probability"]
        for row in read_json(RUN / "names-reader.json")["rows"]
    }
    if any(reading.get(name) is None for name in names):
        missing = sum(1 for name in names if reading.get(name) is None)
        raise ValueError(
            f"the measured reader did not answer every holdout name: {missing}"
        )
    chat = chat_profile_scores("names")
    if any(name not in chat for name in names):
        raise ValueError("the chat profile did not score every holdout name")
    reader = [float(reading[name]) for name in names]
    chat_break = [1.0 - float(chat[name]["score"]) for name in names]
    return names, labels, reader, chat_break, chat


def names_arm() -> dict[str, Any]:
    names, labels, reader, chat_break, chat = _name_population()
    area = _area(labels, reader, chat_break)
    reader_matched = _matched_recall(
        names, labels, reader, chat_break, MATCHED_FALSE_ALARM
    )
    recall_difference = _paired_bootstrap(
        labels, reader_matched["_flags"]["first"], reader_matched["_flags"]["second"]
    )
    reader_matched.pop("_flags")
    switched = (
        area["paired_difference"]["lower"] is not None
        and area["paired_difference"]["lower"] > 0
    )
    return {
        "population": {
            "holdout": str(HOLDOUT_PACKET.relative_to(FRAGMENTS)),
            "labels": str(HOLDOUT_LABELS.relative_to(FRAGMENTS)),
            "documents": len(names),
            "positives": sum(labels),
        },
        "arms": {
            "measured_reader": {
                "reader": NAME_READER,
                "area": area["first_auc"],
                "accepts_below": "break probability below the operating threshold",
            },
            "chat_review": {
                "profile": NAME_PROFILE,
                "models": list(NAME_MODELS),
                "escalator": {"model": NAME_MODELS[2], "seen": "blind"},
                "area": area["second_auc"],
                "resolutions": dict(
                    Counter(
                        row["resolution"]
                        for row in chat.values()
                        if isinstance(row, dict)
                    )
                ),
                "score_is": "one minus the profile's overall score",
            },
        },
        "area": area,
        "items": [
            {
                "name": name,
                "label": label,
                "reader_probability": reading,
                "chat_score": 1.0 - chat_break_value,
            }
            for name, label, reading, chat_break_value in zip(
                names, labels, reader, chat_break, strict=True
            )
        ],
        "negative_control": _controls(labels, reader, chat_break),
        "matched_false_alarm": {
            **reader_matched,
            "difference_interval": recall_difference,
            "first_arm": "measured reader",
            "second_arm": "chat review",
        },
        "adoption": {
            "switch": bool(switched),
            "reason": (
                "the paired area difference's 95% interval excludes zero in the reader's favour"
                if switched
                else "the paired area difference's 95% interval does not exclude zero in the reader's favour"
            ),
        },
        "_cost": float(chat["_cost"]),
    }


def _docs_controls(readings: dict[str, Any]) -> dict[str, Any]:
    def copy_readings():
        return {
            reader: {"rows": [dict(row) for row in data["rows"]]}
            for reader, data in readings.items()
        }

    first = DOC_READERS[0]
    half = copy_readings()
    planted_rows = [row for row in half[first]["rows"] if row["planted"]]
    for row in planted_rows[: len(planted_rows) // 2]:
        row["flagged"] = 0
    every = copy_readings()
    for row in every[first]["rows"]:
        row["flagged"] = 1
    half_report = _reliability(half)
    every_report = _reliability(every)
    return {
        "half_planted_flagged": {
            "reliable": half_report["reliable"],
            "natural_flagged": half_report["readers"][first]["natural_flagged"]["rate"],
            "planted_flagged": half_report["readers"][first]["planted_flagged"]["rate"],
        },
        "every_document_flagged": {
            "reliable": every_report["reliable"],
            "natural_flagged": every_report["readers"][first]["natural_flagged"][
                "rate"
            ],
        },
        "both_reported_not_reliably_labelled": not half_report["reliable"]
        and not every_report["reliable"],
    }


def _write_adjudication(readings: dict[str, Any]) -> dict[str, Any]:
    """Every disagreement on a natural document, for the coordinating session."""
    first, second = (readings[reader]["rows"] for reader in DOC_READERS)
    by_id = {row["doc_id"]: row for row in second}
    disagreements = [
        {
            "doc_id": row["doc_id"],
            "first_flagged": row["flagged"],
            "second_flagged": by_id[row["doc_id"]]["flagged"],
            "first_kind": row["kind"],
            "second_kind": by_id[row["doc_id"]]["kind"],
        }
        for row in first
        if row["natural"]
        and by_id[row["doc_id"]]["flagged"] is not None
        and row["flagged"] != by_id[row["doc_id"]]["flagged"]
    ]
    record = {
        "adjudicator": "the coordinating session",
        "reason_required": True,
        "disagreements": disagreements,
    }
    write_json(RUN / "docs-adjudication.json", record)
    return record


# ─── held-out batch ────────────────────────────────────────────────────────

INDEPENDENT_READER = "liquid/d1.3-ultra"
ACCEPT_MINIMUM_SCORE = 0.75


def _held_out_names() -> list[str]:
    labels = read_json(FRESH_LABELS)["labels"]
    names = [row["name"] for row in labels]
    return sha_order(names, "s16-held-out-batch")[:HELD_OUT_SIZE]


async def held_out_batch() -> dict[str, Any]:
    from iter_codex.settings import get_sn_name_reading_threshold
    from iter_codex.standard_names.name_reading import reading_rules_text

    s14 = _load("s14")
    names = _held_out_names()
    question = s14.question_for(reading_rules_text())
    probabilities, reader_cost = await s14.read_probabilities(
        names, question, (NAME_READER,)
    )
    chat_rows = chat_profile_scores("names", "heldout")
    chat_cost = float(chat_rows.pop("_cost"))
    chat = {name: float(row["score"]) for name, row in chat_rows.items()}
    gate = get_sn_name_reading_threshold()
    reader_p = dict(zip(names, probabilities[NAME_READER], strict=True))
    reader_accepts = [
        name for name in names if reader_p[name] is not None and reader_p[name] < gate
    ]
    chat_accepts = [
        name for name in names if name in chat and chat[name] >= ACCEPT_MINIMUM_SCORE
    ]
    pooled = sha_order(
        sorted(set(reader_accepts) | set(chat_accepts)), "s16-held-out-reading"
    )
    independent, independent_cost = await s14.read_probabilities(
        pooled, question, (INDEPENDENT_READER,)
    )
    break_flag = {
        name: int(value >= READER_FLAG_THRESHOLD)
        for name, value in zip(pooled, independent[INDEPENDENT_READER], strict=True)
        if value is not None
    }

    def break_rate(accepted):
        tested = [break_flag[name] for name in accepted if name in break_flag]
        return rate(sum(tested), len(tested))

    reader_rate = break_rate(reader_accepts)
    chat_rate = break_rate(chat_accepts)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [names[index] for index in rng.integers(0, len(names), len(names))]
        first = [
            break_flag[name]
            for name in sample
            if name in reader_accepts and name in break_flag
        ]
        second = [
            break_flag[name]
            for name in sample
            if name in chat_accepts and name in break_flag
        ]
        if not first or not second:
            continue
        draws.append(float(np.mean(first) - np.mean(second)))
    lower, upper = np.percentile(draws, [2.5, 97.5])
    interval = {
        "point": reader_rate["rate"] - chat_rate["rate"],
        "lower": float(lower),
        "upper": float(upper),
        "level": 0.95,
        "n_resamples": len(draws),
        "seed": BOOTSTRAP_SEED,
    }
    return {
        "population": len(names),
        "reader": NAME_READER,
        "chat_arm": {
            "profile": NAME_PROFILE,
            "models": list(NAME_MODELS[:2]),
            "escalator": {"model": NAME_MODELS[2], "seen": "blind"},
        },
        "independent_reader": INDEPENDENT_READER,
        "reader_operating_point": gate,
        "chat_acceptance_minimum": ACCEPT_MINIMUM_SCORE,
        "accepted": {
            "measured_reader": len(reader_accepts),
            "chat_review": len(chat_accepts),
        },
        "pooled_read_once": len(pooled),
        "break_rate": {"measured_reader": reader_rate, "chat_review": chat_rate},
        "difference_switched_minus_incumbent": interval,
        "reverted": bool(interval["lower"] > 0),
        "cost": reader_cost + chat_cost + independent_cost,
        "reader_cost": reader_cost,
        "chat_cost": chat_cost,
        "independent_reader_cost": independent_cost,
    }


# ─── record ────────────────────────────────────────────────────────────────


def _spend(extra_usd: float = 0.0) -> dict[str, Any]:
    spent = float(_chat_reviews("holdout")[1]) + float(_chat_reviews("heldout")[1])
    files = {}
    for path in sorted(RUN.glob("*.json")):
        data = read_json(path)
        if path.name.startswith("names-chat-"):
            continue
        if isinstance(data, dict) and isinstance(data.get("cost"), (int, float)):
            files[path.name] = float(data["cost"])
            spent += float(data["cost"])
    total = spent + extra_usd + PROBE_SPEND_USD
    return {
        "measured_files_usd": round(spent + extra_usd, 6),
        "held_out_batch_usd": round(extra_usd, 6),
        "probe_usd": PROBE_SPEND_USD,
        "total_usd": round(total, 6),
        "files": files,
        "cap_usd": 15.0,
        "within_cap": total <= 15.0,
    }


def _committed_docs_readings() -> dict[str, Any] | None:
    """The two blind readings, by doc id, as committed evidence."""
    seal_path = RUN / "docs-seal.json"
    if not seal_path.exists():
        return None
    seal = read_json(seal_path)
    readings = docs_readings()
    return {
        "planted": seal["planted"],
        "packets": seal["packets"],
        "readers": {
            reader: {
                "rules_version": rules_version(),
                "rows": [
                    {
                        "doc_id": row["doc_id"],
                        "probability": row["probability"],
                        "flagged": row["flagged"],
                    }
                    for row in data["rows"]
                ],
            }
            for reader, data in readings.items()
        },
    }


def measure() -> dict[str, Any]:
    names = names_arm()
    docs = (
        read_json(RUN / "docs-measure.json")
        if (RUN / "docs-measure.json").exists()
        else None
    )
    controls: dict[str, Any] = {"names": names.pop("negative_control")}
    docs_arm: dict[str, Any] | None = None
    if docs is not None:
        readings = docs_readings()
        controls["docs"] = _docs_controls(readings)
        controls["docs"]["shuffled_labels_control"] = (
            "not applicable: no docs arm was scored, so no score exists to "
            "compare against shuffled labels"
            if not docs["reliability"]["reliable"]
            else "scored on the adjudicated docs reference"
        )
        if docs["reliability"]["reliable"]:
            adjudication = _write_adjudication(readings)
            docs_arm = {
                "population": str(S13_LABELS.relative_to(FRAGMENTS)),
                "adoption": {
                    "switch": None,
                    "reason": (
                        "the readings are reliable; the coordinating session adjudicates "
                        "every disagreement before either arm is scored"
                    ),
                },
                "adjudication": {
                    "disagreements": len(adjudication["disagreements"]),
                    "written_to": "docs-adjudication.json",
                },
            }
        else:
            docs_arm = {
                "population": str(S13_LABELS.relative_to(FRAGMENTS)),
                "adoption": {"switch": False, "reason": docs["reported"]},
                "scored": False,
            }
    batch = None
    if names["adoption"]["switch"]:
        batch = asyncio.run(held_out_batch())
        if batch["reverted"]:
            names["adoption"] = {
                "switch": False,
                "reason": "the held-out batch's break-rate interval lies wholly above zero; reverted",
            }
    record = {
        "node": NODE,
        "plan": PLAN,
        "rules_version": rules_version(),
        "house_style_version": _load("s13").house_style_version(),
        "design": {
            "name_population": names["population"],
            "name_labels": "the final name holdout's adjudicated labels",
            "docs_population": "section 13's 300 documents, read blind",
            "docs_readers": list(DOC_READERS),
            "docs_planted_copies": PLANTED_COPIES,
            "established": "the rules version in force when the node ran",
            "configuration": {
                "name_profile": NAME_PROFILE,
                "name_models": list(NAME_MODELS),
                "name_disagreement_threshold": NAME_THRESHOLD,
                "docs_models": list(DOCS_MODELS),
                "docs_disagreement_threshold": DOCS_THRESHOLD,
                "name_semantic_reader": "whole-rule",
            },
        },
        "names": names,
        "docs": docs_arm,
        "docs_measurement": docs,
        "negative_controls": controls,
        "held_out_batch": batch,
        "docs_readings": _committed_docs_readings(),
        "spend": _spend(
            0.0
            if batch is None
            else float(batch["reader_cost"]) + float(batch["independent_reader_cost"])
        ),
        "decisions": {
            "name_score_source": "measured_reader"
            if names["adoption"]["switch"]
            else "chat_review",
            "docs_score_source": "unchanged",
        },
    }
    write_json(RECORD, record)
    return {
        "names_switch": names["adoption"]["switch"],
        "docs": None if docs is None else docs["reported"],
        "held_out": None if batch is None else batch["reverted"],
        "record": str(RECORD),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "names-read",
            "names-chat",
            "names-escalate",
            "heldout-chat",
            "heldout-escalate",
            "docs-packet",
            "docs-read",
            "docs-measure",
            "measure",
        ),
    )
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--model")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--reader", choices=DOC_READERS)
    args = parser.parse_args(argv)
    if args.stage == "names-read":
        result = names_read()
    elif args.stage == "names-chat":
        if args.model is None:
            parser.error("--model is required for names-chat")
        result = asyncio.run(names_chat(args.model, args.shard, args.shards))
    elif args.stage == "names-escalate":
        result = asyncio.run(names_escalate(args.slot, args.slots))
    elif args.stage == "heldout-chat":
        if args.model is None:
            parser.error("--model is required for heldout-chat")
        result = asyncio.run(
            names_chat(args.model, args.shard, args.shards, population="heldout")
        )
    elif args.stage == "heldout-escalate":
        result = asyncio.run(
            names_escalate(args.slot, args.slots, population="heldout")
        )
    elif args.stage == "docs-packet":
        result = docs_packet()
    elif args.stage == "docs-read":
        if args.reader is None:
            parser.error("--reader is required for docs-read")
        result = asyncio.run(docs_read(args.reader))
    elif args.stage == "docs-measure":
        result = docs_measure()
    else:
        result = measure()
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
