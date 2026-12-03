"""Measure whether a combined reader lifts name detection past a spent holdout.

Three rule gaps the final holdout exposed are stated at rules version 3.7: an
extent measured as one semi-axis, an allowable bound named as a quantity's
minimum, and a distance accumulated along a path. A combined reader joins the
two decision models the earlier rounds measured by averaging their per-name
break probabilities. It is measured on the development labels in seed
rotations and adopted for the fresh holdout only if its out-of-sample
detection-curve area beats the single adopted reader's on the same rotations
with a paired interval excluding zero.

A fresh holdout of 300 live names that no committed label or reading names is
drawn at a new seed, sealed before any reader sees it, and read blind by two
independent readers. Their disagreements are adjudicated by the coordinating
session. The forward reader is scored once on the fresh labels, and its recall
is compared with the single adopted reader at rules 3.6 on the same names at
matched specificity.

The packet is written to the run directory rather than the repository, because
it exceeds the repository's single-file size bound. A sealed record in the
repository carries its digest, its names, every row's digest and the rules text
the readers used. The sealed packet is reproducible from the pinned live
snapshot.

Use::

    python decision-reading-lifts-sn-quality-s14.py draw
    python decision-reading-lifts-sn-quality-s14.py read --stage development
    python decision-reading-lifts-sn-quality-s14.py read --stage fresh
    python decision-reading-lifts-sn-quality-s14.py measure
    python decision-reading-lifts-sn-quality-s14.py disagreements
    python decision-reading-lifts-sn-quality-s14.py adjudicate
    python decision-reading-lifts-sn-quality-s14.py score
    python decision-reading-lifts-sn-quality-s14.py check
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
from html import escape
from pathlib import Path
from runpy import run_path
from typing import Any

FRAGMENT_DIR = Path(__file__).resolve().parent
ROOT = FRAGMENT_DIR.parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

NODE = "decision-reading-lifts-sn-quality-s14"
PLAN = "decision-reading-lifts-sn-quality"
FRAGMENTS = FRAGMENT_DIR
EVIDENCE = ROOT / "docs/evidence/fragments/names-follow-the-rules"
FRESH = FRAGMENTS / "fresh-holdout"

RUN = Path(
    os.environ.get(
        "RECKON_RUN_DIR",
        "/home/ITER/mcintos/.config/reckon/crew/runs/"
        f"r-20261203T221845262431-{NODE}",
    )
)
STATE = RUN / "state/fresh-holdout"

SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"

ORIGINAL_MODEL = "perplexity/pplx-decider-v1.2"
SECOND_MODEL = "perplexity/pplx-decider-v1.3:free"
SPENT_RULES_VERSION = "3.6"
FORWARD_RULES_VERSION = "3.7"

FRESH_SEED = 20261214
FRESH_SIZE = 300
DECOYS = 25
DECOY_SEED = FRESH_SEED + 1
TARGET_RECALL = 0.90
TARGET_SPECIFICITY = 0.95
CONTROL_LOW = 0.40
CONTROL_HIGH = 0.60
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_RESAMPLES = 2000
CONTROL_SHUFFLES = 1000

FRESH_PACKET = STATE / "packet.json"
SEAL = FRESH / "packet-seal.json"
DRAW_RECORD = FRESH / "draw.json"
READING_PACKET = STATE / "reading-packet.json"
PROBABILITY_CACHE = STATE / "probabilities.json"
READER_A = FRESH / "reading-a.json"
READER_B = FRESH / "reading-b.json"
DISAGREEMENTS = FRESH / "disagreements.json"
ADJUDICATIONS = FRESH / "adjudications.json"
REFERENCE = FRESH / "reference-labels.json"
DECISION = FRESH / "decision.json"
REPORT = FRESH / "score.json"
HTML = FRAGMENTS / f"{NODE}.html"
FIGURE = ROOT / "docs/figures" / PLAN / NODE / "detection.svg"

RECALL_COLOUR = "#2878a5"
SPECIFICITY_COLOUR = "#9d4edd"
AUC_COLOUR = "#2878a5"
CONTROL_COLOUR = "#929292"
REFERENCE_COLOUR = "#929292"

SHARED = run_path(str(EVIDENCE / "name-reading-question-shape.py"))
wilson = SHARED["rates"]
fix_threshold = SHARED["_threshold"]

#: Every committed record that names a name a person or model has read. A name
#: in any of these has been read before and is not fresh-holdout material.
EXCLUSION_SOURCES = (
    (EVIDENCE / "catalog-model-reading-hand-read.json", "rows"),
    (EVIDENCE / "catalog-model-reading-hand-read-confirmation.json", "rows"),
    (EVIDENCE / "catalog-model-reading-hand-read-third.json", "rows"),
    (EVIDENCE / "catalog-reading-coordinator-hand-read.json", "rows"),
    (EVIDENCE / "catalog-rereading-hand-read.json", "rows"),
    (EVIDENCE / "round-three/packet.json", "list"),
    (EVIDENCE / "round-three/coordinator-reading.json", "rows"),
    (EVIDENCE / "round-three/label-corrections.json", "corrections"),
    (EVIDENCE / "decision-model-bakeoff.json", "samples"),
    (EVIDENCE / "name-reading-round-two.json", "samples"),
    (EVIDENCE / "name-reading-round-three.json", "samples"),
    (EVIDENCE / "name-reading-round-four.json", "sample_names"),
    (FRAGMENTS / "holdout-packet.json", "list"),
    (FRAGMENTS / "coordinator-holdout-reading.json", "rows"),
    (FRAGMENTS / "final-holdout/holdout-packet.json", "list"),
    (FRAGMENTS / "final-holdout/reference-labels.json", "labels"),
    (FRAGMENTS / "final-holdout/second-reading.json", "rows"),
    (FRAGMENTS / "final-holdout/coordinator-reading.json", "rows"),
    (FRAGMENTS / "final-holdout/reading-packet-second-reader.json", "list"),
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s6-dev-packet.json", "list"),
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s6-dev-labels.json", "rows"),
    (
        FRAGMENTS / "decision-reading-lifts-sn-quality-s6-validate-packet.json",
        "list",
    ),
    (
        FRAGMENTS / "decision-reading-lifts-sn-quality-s6-validate-labels.json",
        "rows",
    ),
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s6-holdout-packet.json", "list"),
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s6-holdout-labels.json", "rows"),
    (FRAGMENTS / "style-holdout-packet.json", "list"),
    (FRAGMENTS / "style-labels-holdout.json", "rows"),
    (FRAGMENTS / "description-reading-labels.json", "rows"),
    (FRAGMENTS / "decision-reading-lifts-sn-quality-s8-labels.json", "rows"),
    (
        FRAGMENTS / "decision-reading-lifts-sn-quality-s8-description-labels.json",
        "rows",
    ),
    (FRAGMENTS / "family-verdicts-labels.json", "rows"),
    (FRAGMENTS / "description-reading-round-two-disagreements.json", "rows"),
    (
        ROOT
        / "docs/evidence/fragments/sn-name-definition-second-reading/two-reader-labels.json",
        "rows"),
    (
        ROOT
        / "docs/evidence/fragments/sn-definitions-by-construction/name-definition-labels.json",
        "rows"),
    (
        ROOT
        / "docs/evidence/fragments/sn-name-definition-graph-reading/reader-verdicts-adjudicated.json",
        "rows"),
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any, compact: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"separators": (",", ":")} if compact else {"indent": 1}
    payload = json.dumps(value, allow_nan=False, **options)
    text = payload + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot() -> dict[str, dict[str, Any]]:
    if sha256_file(SNAPSHOT) != SNAPSHOT_SHA256:
        raise ValueError("snapshot_digest")
    rows = []
    for line in SNAPSHOT.read_text().splitlines():
        rows.append(json.loads(line))
    if len(rows) != 3149:
        raise ValueError("snapshot_rows")
    if len({row["sn_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate_live_name")
    return {row["sn_id"]: row for row in rows}


def _walked_names(value: set[str], node: Any) -> None:
    if isinstance(node, dict):
        for key, item in node.items():
            if key == "name" and isinstance(item, str):
                value.add(item)
            else:
                _walked_names(value, item)
    elif isinstance(node, list):
        for item in node:
            _walked_names(value, item)


def names_in(path: Path, kind: str) -> set[str]:
    value = read_json(path)
    try:
        if kind == "rows":
            return {row["name"] for row in value["rows"]}
        if kind == "list":
            return {row["name"] for row in value}
        if kind == "samples":
            return {row["name"] for row in value["samples"]}
        if kind == "labels":
            return {row["name"] for row in value["labels"]}
        if kind == "corrections":
            return {row["name"] for row in value["corrections"]}
        if kind == "sample_names":
            return set(value["scored_population"]["names"]) | set(
                value["first_holdout"]["names"]
            )
    except (KeyError, TypeError):
        pass
    found: set[str] = set()
    _walked_names(found, value)
    return found


def rules_text(version: str) -> str:
    if version == FORWARD_RULES_VERSION:
        from iter_codex.standard_names.name_reading import reading_rules_text

        text = reading_rules_text()
        if not text.startswith(f"Rules version: {version}"):
            raise ValueError("forward_rules_version_mismatch")
        return text
    if version == SPENT_RULES_VERSION:
        text = read_json(EVIDENCE / "name-reading-round-four.json")["rules_text"]
        if not text.startswith(f"Rules version: {version}"):
            raise ValueError("spent_rules_text_mismatch")
        return text
    raise ValueError(f"unknown rules version: {version}")


def question_for(text: str) -> dict[str, Any]:
    instructions = read_json(EVIDENCE / "decision-model-bakeoff.json")["question"][
        "breaks"
    ]["instructions"]
    marker = "\n\nRules version:"
    if marker not in instructions:
        raise ValueError("reference_question_missing_rules_text")
    prefix = instructions.split(marker, maxsplit=1)[0]
    return {"breaks": {"type": "noul", "instructions": prefix + "\n\n" + text}}


def draw() -> int:
    records = snapshot()
    excluded: set[str] = set()
    sources = []
    for path, kind in EXCLUSION_SOURCES:
        names = names_in(path, kind)
        excluded |= names
        sources.append(
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
                "names": len(names),
            }
        )
    candidates = sorted(set(records) - excluded)
    if len(candidates) < FRESH_SIZE:
        raise ValueError(f"candidate_pool:{len(candidates)}")

    rng = np.random.default_rng(FRESH_SEED)
    order = rng.permutation(len(candidates))[:FRESH_SIZE]
    chosen = [candidates[int(index)] for index in order]

    def row_for(item: int, name: str, decoy: bool) -> dict[str, Any]:
        record = records[name]
        return {
            "item": item,
            "name": name,
            "unit": record.get("unit") or "",
            "definition": record.get("description") or "",
            "documentation": record.get("documentation") or "",
            "source_descriptions": list(record.get("source_descriptions") or []),
            "decoy": decoy,
        }

    items = [row_for(item, name, False) for item, name in enumerate(chosen, 1)]
    decoy_rng = random.Random(DECOY_SEED)
    decoy_names = decoy_rng.sample(chosen, DECOYS)
    decoy_positions = sorted(
        decoy_rng.sample(range(FRESH_SIZE + 1, FRESH_SIZE + DECOYS + 1), DECOYS)
    )
    items.extend(
        row_for(position, name, True)
        for position, name in zip(decoy_positions, decoy_names, strict=True)
    )
    items.sort(key=lambda row: row["item"])
    write_json(FRESH_PACKET, items)
    packet_sha = sha256_file(FRESH_PACKET)
    seal = {
        "node": NODE,
        "plan": PLAN,
        "seed": FRESH_SEED,
        "size": FRESH_SIZE,
        "decoys": DECOYS,
        "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_SHA256},
        "excluded_names": len(excluded),
        "excluded_names_in_snapshot": len(excluded & set(records)),
        "candidates_after_exclusion": len(candidates),
        "packet": {
            "path": str(FRESH_PACKET),
            "sha256": packet_sha,
            "rows": len(items),
            "repository": (
                "the packet exceeds the repository's single-file size bound, so "
                "it lives in the run directory; this seal and the pinned snapshot "
                "reproduce it byte for byte"
            ),
        },
        "unique_names_sha256": sha256_bytes("\n".join(chosen).encode("utf-8")),
        "rows": [
            {
                "item": row["item"],
                "name": row["name"],
                "decoy": row["decoy"],
                "sha256": sha256_bytes(
                    json.dumps(row, sort_keys=True, allow_nan=False).encode("utf-8")
                ),
            }
            for row in items
        ],
    }
    write_json(SEAL, seal, compact=False)
    write_json(
        DRAW_RECORD,
        {
            "node": NODE,
            "seed": FRESH_SEED,
            "size": FRESH_SIZE,
            "decoys": DECOYS,
            "decoy_seed": DECOY_SEED,
            "exclusion_sources": sources,
            "excluded_names": len(excluded),
            "excluded_names_in_snapshot": seal["excluded_names_in_snapshot"],
            "candidates_after_exclusion": len(candidates),
            "seal": {
                "path": str(SEAL.relative_to(ROOT)),
                "sha256": sha256_file(SEAL),
            },
            "packet": {"path": str(FRESH_PACKET), "sha256": packet_sha},
        },
        compact=False,
    )
    reading_rows = [
        {
            "item": row["item"],
            "name": row["name"],
            "unit": row["unit"],
            "definition": row["definition"],
            "documentation": row["documentation"],
            "source_descriptions": row["source_descriptions"],
        }
        for row in items
    ]
    write_json(
        READING_PACKET,
        {
            "packet_sha256": packet_sha,
            "rules_version": FORWARD_RULES_VERSION,
            "rules_text": rules_text(FORWARD_RULES_VERSION),
            "rows": reading_rows,
        },
        compact=False,
    )
    print(
        json.dumps(
            {
                "rows": len(items),
                "unique": FRESH_SIZE,
                "decoys": DECOYS,
                "excluded_names_in_snapshot": seal["excluded_names_in_snapshot"],
                "candidates": len(candidates),
                "packet": str(FRESH_PACKET),
                "packet_sha256": packet_sha,
                "reading_packet": str(READING_PACKET),
            },
            indent=1,
        )
    )
    return 0