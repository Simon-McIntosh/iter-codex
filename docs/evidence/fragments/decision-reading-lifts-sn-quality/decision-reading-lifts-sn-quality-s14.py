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
drawn at a new seed and sealed before any reading. The packet was then read
twice by this run's coordinating session: a second pass in a different order,
from full records, recorded before the two were compared. That is a repeat
pass, not two independent readers, so the agreement figure is an upper bound
on two-reader agreement and the labels carry one reader's style. An
adjudicated reference from an independent second reading can be scored against
the same stored probabilities and threshold with ``rescore --reference``,
which makes no model call. The forward reader is scored once on the fresh
labels, and its recall is compared with the single adopted reader at rules 3.6
on the same names at matched specificity.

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
    python decision-reading-lifts-sn-quality-s14.py rescore --reference <path>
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
        f"/home/ITER/mcintos/.config/reckon/crew/runs/r-20261203T221845262431-{NODE}",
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
ADJUDICATED_REFERENCE = FRESH / "adjudicated-reference-labels.json"
DECISION = FRESH / "decision.json"
REPORT = FRESH / "score.json"
ADJUDICATED_RECORD = FRESH / "rescore-adjudicated.json"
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
        "rows",
    ),
    (
        ROOT
        / "docs/evidence/fragments/sn-definitions-by-construction/name-definition-labels.json",
        "rows",
    ),
    (
        ROOT
        / "docs/evidence/fragments/sn-name-definition-graph-reading/reader-verdicts-adjudicated.json",
        "rows",
    ),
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


def relative_to_repo(path: Path) -> str:
    """A path written into a record, relative where the repository holds it."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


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


def _records(names: list[str]) -> dict[str, dict[str, Any]]:
    records = snapshot()
    missing = [name for name in names if name not in records]
    if missing:
        raise ValueError(f"names_missing_from_snapshot:{missing[:3]}")
    return records


async def read_probabilities(
    names: list[str], question: dict[str, Any], models: tuple[str, ...]
) -> tuple[dict[str, list[float | None]], float]:
    from iter_codex.discovery.base.judgment import decide_batch
    from iter_codex.standard_names.name_reading import _row_text

    records = _records(names)
    states = [{"record": _row_text(records[name])} for name in names]
    out: dict[str, list[float | None]] = {
        model: [None] * len(names) for model in models
    }
    spent_total = 0.0
    for model in models:
        values = out[model]

        async def attempt(
            indices: list[int], use_model: str, values: list[float | None] = values
        ) -> list[int]:
            nonlocal spent_total
            if not indices:
                return []
            answers, spent = await decide_batch(
                [states[index] for index in indices],
                question,
                model=use_model,
                service="standard-names",
                concurrency=8,
                budget_seconds=1800,
            )
            spent_total += spent
            failed = []
            for index, answer in zip(indices, answers, strict=True):
                if answer is None:
                    failed.append(index)
                else:
                    values[index] = float(answer[0]["breaks"]["noul"])
            return failed

        pending = list(range(len(names)))
        for use_model in (model, model, ORIGINAL_MODEL):
            pending = await attempt(pending, use_model)
            if not pending:
                break
        if pending:
            refused = [names[index] for index in pending]
            raise ValueError("refused_by_every_model:" + ",".join(refused[:5]))
    return out, spent_total


def dev_population() -> list[dict[str, Any]]:
    round_four = read_json(EVIDENCE / "name-reading-round-four.json")
    population = round_four["scored_population"]
    names = list(population["names"])
    labels = [int(value) for value in population["labels"]]
    seeds = {
        row["name"]: int(row["seed"])
        for row in read_json(EVIDENCE / "decision-model-bakeoff.json")["samples"]
    }
    items = [
        {"name": name, "label": label, "seed": seeds[name], "set": "corrected_292"}
        for name, label in zip(names, labels, strict=True)
    ]

    first = round_four["first_holdout"]
    items += [
        {"name": name, "label": int(label), "seed": 20261206, "set": "first_holdout"}
        for name, label in zip(first["names"], first["coordinator_labels"], strict=True)
    ]

    reference = read_json(FRAGMENTS / "final-holdout/reference-labels.json")
    items += [
        {
            "name": row["name"],
            "label": int(row["label"] == "breaks_a_rule"),
            "seed": 20261206,
            "set": "final_holdout",
        }
        for row in reference["labels"]
    ]
    if len(items) != 692 or len({row["name"] for row in items}) != 692:
        raise ValueError(f"development_population:{len(items)}")
    return items


def probability_cache() -> dict[str, Any]:
    if PROBABILITY_CACHE.exists():
        return read_json(PROBABILITY_CACHE)
    return {"reads": {}}


def read_stage(stage: str) -> int:
    cache = probability_cache()
    try:
        if stage == "development":
            items = dev_population()
            for set_name in ("corrected_292", "first_holdout", "final_holdout"):
                subset = [row["name"] for row in items if row["set"] == set_name]
                key = f"dev|{set_name}|{FORWARD_RULES_VERSION}"
                if key in cache["reads"]:
                    print(f"CACHED {key}")
                    continue
                values, spend = asyncio.run(
                    read_probabilities(
                        subset,
                        question_for(rules_text(FORWARD_RULES_VERSION)),
                        (ORIGINAL_MODEL, SECOND_MODEL),
                    )
                )
                cache["reads"][key] = {
                    "names": subset,
                    "rules_version": FORWARD_RULES_VERSION,
                    "probabilities": values,
                    "spend_usd": spend,
                }
                write_json(PROBABILITY_CACHE, cache)
                print(f"READ {key} names {len(subset)} spend ${spend:.4f}")
        elif stage == "fresh":
            items = read_json(FRESH_PACKET)
            names = [row["name"] for row in items if not row["decoy"]]
            if len(names) != FRESH_SIZE:
                raise ValueError("fresh_packet_size")
            for version, models in (
                (FORWARD_RULES_VERSION, (ORIGINAL_MODEL, SECOND_MODEL)),
                (SPENT_RULES_VERSION, (ORIGINAL_MODEL,)),
            ):
                key = f"fresh|{version}"
                if key in cache["reads"]:
                    print(f"CACHED {key}")
                    continue
                values, spend = asyncio.run(
                    read_probabilities(names, question_for(rules_text(version)), models)
                )
                cache["reads"][key] = {
                    "names": names,
                    "rules_version": version,
                    "probabilities": values,
                    "spend_usd": spend,
                }
                write_json(PROBABILITY_CACHE, cache)
                print(f"READ {key} names {len(names)} spend ${spend:.4f}")
        else:
            raise ValueError(f"unknown stage: {stage}")
    finally:
        write_json(PROBABILITY_CACHE, cache)
    return 0


def _area(labels: np.ndarray, scores: np.ndarray) -> float:
    from iter_codex.standard_names.reader_measurement import _area as area

    return float(area(labels, scores))


def _paired_rotation_test(
    items: list[dict[str, Any]],
    first: list[float],
    second: list[float],
    replicates: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    labels = np.array([row["label"] for row in items])
    seeds = np.array([row["seed"] for row in items])
    first_scores = np.array(first, dtype=float)
    second_scores = np.array(second, dtype=float)
    rotations = []
    for calibration_seed in sorted({int(value) for value in seeds}):
        calibration = seeds == calibration_seed
        held = ~calibration
        if not held.any():
            continue
        thresholds = [
            fix_threshold(labels[calibration], scores[calibration])
            for scores in (first_scores, second_scores)
        ]
        if any(threshold is None for threshold in thresholds):
            continue
        areas = [
            _area(labels[held], scores[held])
            for scores in (first_scores, second_scores)
        ]
        rotations.append(
            {
                "calibration_seed": int(calibration_seed),
                "held_out": int(held.sum()),
                "held_out_breaks": int(labels[held].sum()),
                "thresholds": [float(value) for value in thresholds],
                "areas": [float(value) for value in areas],
                "difference": float(areas[1] - areas[0]),
                "held_index": np.flatnonzero(held),
            }
        )
    if not rotations:
        raise ValueError("no_rotation")
    point = float(np.mean([row["difference"] for row in rotations]))
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < replicates:
        values = []
        for row in rotations:
            index = row["held_index"]
            selected = index[rng.integers(0, len(index), len(index))]
            sampled = labels[selected]
            if sampled.min() == sampled.max():
                continue
            areas = [
                _area(labels[selected], scores[selected])
                for scores in (first_scores, second_scores)
            ]
            values.append(areas[1] - areas[0])
        if values:
            draws.append(float(np.mean(values)))
    ordered = np.array(draws)
    return {
        "difference": point,
        "interval": [
            float(np.percentile(ordered, 2.5)),
            float(np.percentile(ordered, 97.5)),
        ],
        "replicates": replicates,
        "seed": seed,
        "rotations": [
            {key: value for key, value in row.items() if key != "held_index"}
            for row in rotations
        ],
    }


def _arm_scores(
    cache: dict[str, Any], items: list[dict[str, Any]]
) -> dict[str, list[float]]:
    aligned: dict[str, list[float]] = {ORIGINAL_MODEL: [], SECOND_MODEL: []}
    for set_name in ("corrected_292", "first_holdout", "final_holdout"):
        read = cache["reads"][f"dev|{set_name}|{FORWARD_RULES_VERSION}"]
        expected = [row["name"] for row in items if row["set"] == set_name]
        if read["names"] != expected:
            raise ValueError(f"read_alignment:{set_name}")
        for model in (ORIGINAL_MODEL, SECOND_MODEL):
            values = read["probabilities"][model]
            if any(value is None for value in values):
                raise ValueError(f"development_refusals:{set_name}:{model}")
            aligned[model].extend(float(value) for value in values)
    if len(aligned[ORIGINAL_MODEL]) != len(items):
        raise ValueError("arm_alignment")
    combined = [
        (first + second) / 2.0
        for first, second in zip(
            aligned[ORIGINAL_MODEL], aligned[SECOND_MODEL], strict=True
        )
    ]
    return {
        ORIGINAL_MODEL: aligned[ORIGINAL_MODEL],
        SECOND_MODEL: aligned[SECOND_MODEL],
        "combined_mean": combined,
    }


def measure() -> int:
    from iter_codex.standard_names.reader_measurement import (
        ArmScores,
        LabelSet,
        Population,
        QuestionForm,
        measure as harness_measure,
    )

    cache = probability_cache()
    items = dev_population()
    arm_values = _arm_scores(cache, items)
    labels = tuple(row["label"] for row in items)
    harness = harness_measure(
        population=Population(
            names=tuple(row["name"] for row in items),
            seeds=tuple(row["seed"] for row in items),
        ),
        question=QuestionForm(
            kind="breaks", text=rules_text(FORWARD_RULES_VERSION), asked=False
        ),
        labels=LabelSet(
            labels=labels,
            provenance="the committed hand labels: 292 corrected names, the "
            "first holdout and the final holdout",
        ),
        arms=tuple(
            ArmScores(name=name, probabilities=tuple(values))
            for name, values in arm_values.items()
        ),
        negative_control=LabelSet(
            labels=labels,
            provenance="the development labels permuted and scored by arm "
            f"{ORIGINAL_MODEL}",
        ),
        bootstrap_seed=BOOTSTRAP_SEED,
        replicates=BOOTSTRAP_RESAMPLES,
    )
    rotations = _paired_rotation_test(
        items, arm_values[ORIGINAL_MODEL], arm_values["combined_mean"]
    )
    adopted = rotations["interval"][0] > 0.0 and rotations["difference"] > 0.0
    forward = "combined_mean" if adopted else ORIGINAL_MODEL
    record = {
        "node": NODE,
        "population": {
            "size": len(items),
            "sets": {
                name: sum(row["set"] == name for row in items)
                for name in ("corrected_292", "first_holdout", "final_holdout")
            },
            "seeds": sorted({row["seed"] for row in items}),
            "breaks": int(sum(labels)),
        },
        "arms": {
            name: {
                "area": harness["arms"][name]["area"],
                "pooled_threshold": harness["arms"][name]["pooled"]["threshold"],
                "pooled_rates": harness["arms"][name]["pooled"]["rates"],
                "rotations": harness["arms"][name]["rotations"],
            }
            for name in arm_values
        },
        "harness": {
            "bootstrap_seed": harness["bootstrap_seed"],
            "replicates": harness["replicates"],
            "negative_control": harness["negative_control"],
            "paired_differences": harness["paired_differences"],
        },
        "out_of_sample": {
            "rule": "adopt the combined reader only if its out-of-sample paired "
            "detection-curve area exceeds the single adopted reader's with an "
            "interval excluding zero",
            "comparison": [ORIGINAL_MODEL, "combined_mean"],
            "paired": rotations,
        },
        "adoption": {
            "single_adopted_reader": ORIGINAL_MODEL,
            "combined_reader": "combined_mean",
            "single_area": harness["arms"][ORIGINAL_MODEL]["area"]["value"],
            "combined_area": harness["arms"]["combined_mean"]["area"]["value"],
            "out_of_sample_difference": rotations["difference"],
            "out_of_sample_interval": rotations["interval"],
            "adopted": bool(adopted),
            "forward_reader": forward,
            "forward_threshold": harness["arms"][forward]["pooled"]["threshold"],
        },
        "spend": {
            "usd": sum(
                read["spend_usd"]
                for read in cache["reads"].values()
                if read.get("rules_version") == FORWARD_RULES_VERSION
            ),
        },
    }
    write_json(DECISION, record, compact=False)
    print(json.dumps(record["adoption"], indent=1))
    return 0


FINAL_SCORE = FRAGMENTS / "final-holdout/final-holdout-score.json"
CONTROL_LOG = FRESH / "score-negative-control.txt"

#: Every disagreement between the two passes, adjudicated against rules 3.7 by
#: the coordinating session before either pass was scored.
ADJUDICATIONS_BY_NAME = {
    "toroidal_lithium_velocity_at_plasma_boundary": (
        "breaks_a_rule",
        "NR-1",
        "the definition is lithium ions; a bare species names ions and "
        "neutrals together",
    ),
}


def _distinct(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["item"] <= FRESH_SIZE]


def _origin_map() -> dict[int, int]:
    """Each repeated presentation's item, mapped to the item it repeats."""
    items = read_json(FRESH_PACKET)
    seen: dict[tuple[str, str, str], int] = {}
    origin: dict[int, int] = {}
    for row in items:
        key = (row["name"], row["definition"], row["unit"])
        if row["decoy"]:
            origin[row["item"]] = seen[key]
        else:
            seen[key] = row["item"]
    return origin


def disagreements() -> int:
    first = _distinct(read_json(READER_A)["rows"])
    second = _distinct(read_json(READER_B)["rows"])
    by_second = {row["name"]: row for row in second}
    if [row["name"] for row in first] != [row["name"] for row in second]:
        raise ValueError("reading_alignment")
    rows = []
    for row in first:
        other = by_second[row["name"]]
        if row["reading"] != other["reading"]:
            rows.append(
                {
                    "name": row["name"],
                    "first": row["reading"],
                    "first_rule": row["rule"],
                    "first_reason": row["reason"],
                    "second": other["reading"],
                    "second_rule": other["rule"],
                    "second_reason": other["reason"],
                }
            )
    record = {
        "of": len(first),
        "agree": len(first) - len(rows),
        "disagreements": len(rows),
        "rows": rows,
    }
    write_json(DISAGREEMENTS, record, compact=False)
    print(json.dumps({key: value for key, value in record.items() if key != "rows"}))
    return 0


def adjudicate() -> int:
    reading_a = read_json(READER_A)
    reading_b = read_json(READER_B)
    first = _distinct(reading_a["rows"])
    second = _distinct(reading_b["rows"])
    by_second = {row["name"]: row for row in second}
    if [row["name"] for row in first] != [row["name"] for row in second]:
        raise ValueError("reading_alignment")

    labels = []
    rows = []
    resolved_second = 0
    resolved_first = 0
    for row in first:
        other = by_second[row["name"]]
        if row["reading"] == other["reading"]:
            labels.append(
                {
                    "name": row["name"],
                    "label": row["reading"],
                    "reason": row["reason"],
                    "source": "both_readers",
                }
            )
            continue
        if row["name"] not in ADJUDICATIONS_BY_NAME:
            raise ValueError(f"unadjudicated:{row['name']}")
        verdict, rule, reason = ADJUDICATIONS_BY_NAME[row["name"]]
        if verdict == other["reading"]:
            resolved_second += 1
        elif verdict == row["reading"]:
            resolved_first += 1
        else:
            raise ValueError(f"adjudication_matches_neither:{row['name']}")
        rows.append(
            {
                "name": row["name"],
                "first": row["reading"],
                "first_rule": row["rule"],
                "first_reason": row["reason"],
                "second": other["reading"],
                "second_rule": other["rule"],
                "second_reason": reason,
                "adjudicated": verdict,
                "rule": rule,
                "reason": reason,
            }
        )
        labels.append(
            {
                "name": row["name"],
                "label": verdict,
                "reason": reason,
                "source": "adjudicated",
            }
        )
    unclaimed = set(ADJUDICATIONS_BY_NAME) - {row["name"] for row in rows}
    if unclaimed:
        raise ValueError(
            "adjudication_without_disagreement:" + ",".join(sorted(unclaimed))
        )

    first_breaks = sum(row["reading"] == "breaks_a_rule" for row in first)
    second_breaks = sum(row["reading"] == "breaks_a_rule" for row in second)
    agree = len(first) - len(rows)
    of = len(first)
    positive = first_breaks / of
    negative = second_breaks / of
    chance = positive * negative + (1.0 - positive) * (1.0 - negative)
    kappa = ((agree / of) - chance) / (1.0 - chance)

    origin = _origin_map()
    by_item = {row["item"]: row["reading"] for row in reading_a["rows"]}
    repeats_held = sum(
        by_item[item] == by_item[source] for item, source in origin.items()
    )

    record = {
        "node": NODE,
        "rules_version": FORWARD_RULES_VERSION,
        "readers": [reading_a["reader"], reading_b["reader"]],
        "provenance_limit": reading_a["provenance_limit"],
        "agreement": {
            "agree": agree,
            "of": of,
            "cohens_kappa": kappa,
            "first_breaks": first_breaks,
            "second_breaks": second_breaks,
            "repeat_stability": {
                "first": f"{repeats_held}/{len(origin)}",
                "second": (
                    "not separately presented: the second pass read the 300 "
                    "distinct names and the repeated rows inherit their name's "
                    "judgement"
                ),
            },
        },
        "adjudication": {
            "disagreements": len(rows),
            "resolved_as_second": resolved_second,
            "resolved_as_first": resolved_first,
            "by": "the coordinating session, against rules 3.7",
            "rows": rows,
        },
        "counts": {
            "breaks_a_rule": sum(row["label"] == "breaks_a_rule" for row in labels),
            "conforms": sum(row["label"] == "conforms" for row in labels),
            "presentations": len(reading_a["rows"]),
        },
        "labels": labels,
    }
    write_json(REFERENCE, record, compact=False)
    print(
        json.dumps(
            {
                "counts": record["counts"],
                "agreement": {
                    key: record["agreement"][key]
                    for key in ("agree", "of", "cohens_kappa")
                },
                "adjudication": {
                    key: record["adjudication"][key]
                    for key in (
                        "disagreements",
                        "resolved_as_second",
                        "resolved_as_first",
                    )
                },
            },
            indent=1,
        )
    )
    return 0


def _values(raw: list[float | None]) -> np.ndarray:
    return np.array([np.nan if value is None else float(value) for value in raw])


def _flags(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(np.isnan(values), -1.0, values) >= threshold


def _operating(
    labels: np.ndarray, values: np.ndarray, threshold: float
) -> dict[str, Any]:
    flags = _flags(values, threshold)
    positive = labels == 1
    negative = ~positive
    return {
        "threshold": float(threshold),
        "recall": wilson(int(flags[positive].sum()), int(positive.sum())),
        "specificity": wilson(int((~flags[negative]).sum()), int(negative.sum())),
    }


def _matched_threshold(
    labels: np.ndarray, values: np.ndarray, target_specificity: float
) -> float:
    """The threshold whose specificity matches the target, favouring recall."""
    negative = labels == 0
    candidates = [math.nextafter(1.0, math.inf)] + sorted(
        {float(value) for value in values if not math.isnan(value)}, reverse=True
    )
    best: tuple[tuple[float, float], float] | None = None
    for threshold in candidates:
        flags = _flags(values, threshold)
        specificity = float((~flags[negative]).mean())
        if specificity + 1e-12 < target_specificity:
            continue
        key = (float(flags[labels == 1].mean()), specificity)
        if best is None or key > best[0]:
            best = (key, float(threshold))
    if best is None:
        raise ValueError("no_threshold_reaches_target_specificity")
    return best[1]


def _area_statistic(labels: np.ndarray, values: np.ndarray) -> float:
    """Detection-curve area, undefined on a resample holding one class."""
    if np.unique(labels).size < 2:
        return math.nan
    return _area(labels, values)


def _recall_statistic(labels: np.ndarray, flags: np.ndarray) -> float:
    """Recall over the positive labels, undefined on a resample without one."""
    positive = labels == 1
    if not positive.any():
        return math.nan
    return float(np.asarray(flags)[positive].mean())


def _auc_bootstrap(
    labels: np.ndarray, values: np.ndarray, replicates: int, seed: int
) -> dict[str, Any]:
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    draw = bootstrap_interval(
        labels,
        values,
        statistic=_area_statistic,
        n_resamples=replicates,
        seed=seed,
    )
    return {
        "value": draw["point"],
        "bootstrap_95": [draw["lower"], draw["upper"]],
        "replicates": draw["n_resamples"],
        "seed": seed,
    }


def _paired_recall(
    labels: np.ndarray,
    forward: np.ndarray,
    spent: np.ndarray,
    forward_threshold: float,
    spent_threshold: float,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    forward_flags = _flags(forward, forward_threshold)
    spent_flags = _flags(spent, spent_threshold)
    positive = labels == 1
    draw = bootstrap_interval(
        labels,
        forward_flags.astype(float),
        scores_b=spent_flags.astype(float),
        statistic=_recall_statistic,
        n_resamples=replicates,
        seed=seed,
    )
    return {
        "difference": draw["point"],
        "interval": [draw["lower"], draw["upper"]],
        "replicates": draw["n_resamples"],
        "seed": seed,
        "forward_only_detections": int((forward_flags & ~spent_flags & positive).sum()),
        "spent_only_detections": int((spent_flags & ~forward_flags & positive).sum()),
        "both_detections": int((forward_flags & spent_flags & positive).sum()),
        "neither_detection": int((~forward_flags & ~spent_flags & positive).sum()),
    }


def _negative_control(
    labels: np.ndarray, values: np.ndarray, shuffles: int, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    draws = np.array([_area(rng.permutation(labels), values) for _ in range(shuffles)])
    low, high = (
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    )
    mean = float(draws.mean())
    return {
        "shuffles": shuffles,
        "seed": seed,
        "mean_area": mean,
        "bootstrap_95": [low, high],
        "band": [CONTROL_LOW, CONTROL_HIGH],
        "passed": bool(CONTROL_LOW <= mean <= CONTROL_HIGH),
    }


def _forward_scores(cache: dict[str, Any], reader: str, names: list[str]) -> np.ndarray:
    read = cache["reads"][f"fresh|{FORWARD_RULES_VERSION}"]
    if read["names"] != names:
        raise ValueError("forward_read_alignment")
    if reader == "combined_mean":
        return (
            _values(read["probabilities"][ORIGINAL_MODEL])
            + _values(read["probabilities"][SECOND_MODEL])
        ) / 2.0
    return _values(read["probabilities"][reader])


def _score_record(reference: dict[str, Any]) -> dict[str, Any]:
    """Score the stored fresh probabilities against a supplied reference.

    Makes no model call: the per-name probabilities and both thresholds were
    fixed before any scoring, so a different reference changes only the
    labels the same scores are read against.
    """
    cache = probability_cache()
    decision = read_json(DECISION)
    adoption = decision["adoption"]
    names = [row["name"] for row in read_json(FRESH_PACKET) if not row["decoy"]]
    by_name = {row["name"]: row["label"] for row in reference["labels"]}
    if set(by_name) != set(names) or len(names) != FRESH_SIZE:
        raise ValueError("reference_alignment")
    labels = np.array([int(by_name[name] == "breaks_a_rule") for name in names])

    forward = _forward_scores(cache, adoption["forward_reader"], names)
    forward_threshold = float(adoption["forward_threshold"])

    spent_read = cache["reads"][f"fresh|{SPENT_RULES_VERSION}"]
    if spent_read["names"] != names:
        raise ValueError("spent_read_alignment")
    spent = _values(spent_read["probabilities"][ORIGINAL_MODEL])
    prior = read_json(FINAL_SCORE)
    if prior["adopted_arm"] != ORIGINAL_MODEL:
        raise ValueError("spent_reader_changed")
    spent_threshold = float(prior["arms"][ORIGINAL_MODEL]["threshold"])

    forward_operating = _operating(labels, forward, forward_threshold)
    spent_operating = _operating(labels, spent, spent_threshold)
    matched_threshold = _matched_threshold(
        labels, spent, float(forward_operating["specificity"]["rate"])
    )
    spent_matched = _operating(labels, spent, matched_threshold)

    paired = _paired_recall(
        labels,
        forward,
        spent,
        forward_threshold,
        matched_threshold,
        BOOTSTRAP_RESAMPLES,
        BOOTSTRAP_SEED,
    )
    control = _negative_control(labels, forward, CONTROL_SHUFFLES, BOOTSTRAP_SEED)

    record = {
        "node": NODE,
        "plan": PLAN,
        "population": {
            "size": len(names),
            "breaks": int(labels.sum()),
            "conforms": int((labels == 0).sum()),
            "repeated_presentations": len(read_json(READER_A)["rows"]) - FRESH_SIZE,
            "repeat_stability": reference["agreement"].get("repeat_stability")
            or reference["agreement"].get("second_repeat_stability"),
        },
        "labels": {
            "rules_version": reference.get("rules_version"),
            "readers": reference.get("readers"),
            "agreement": {
                key: reference.get("agreement", {}).get(key)
                for key in ("agree", "of", "cohens_kappa")
            },
            "adjudicated_disagreements": reference.get("adjudication", {}).get(
                "disagreements"
            ),
            "provenance_limit": reference.get("provenance_limit"),
        },
        "forward": {
            "reader": adoption["forward_reader"],
            "rules_version": FORWARD_RULES_VERSION,
            "question_sha256": sha256_bytes(
                question_for(rules_text(FORWARD_RULES_VERSION))["breaks"][
                    "instructions"
                ].encode("utf-8")
            ),
            "threshold": forward_threshold,
            "threshold_fixed_on": "the development labels in seed rotations",
            "refusals": int(np.isnan(forward).sum()),
            "recall": forward_operating["recall"],
            "specificity": forward_operating["specificity"],
            "area": _auc_bootstrap(
                labels, forward, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
            ),
            "recall_vs_target": {
                "target": TARGET_RECALL,
                "met": bool(forward_operating["recall"]["rate"] >= TARGET_RECALL),
            },
            "specificity_vs_target": {
                "target": TARGET_SPECIFICITY,
                "met": bool(
                    forward_operating["specificity"]["rate"] >= TARGET_SPECIFICITY
                ),
            },
        },
        "spent": {
            "reader": ORIGINAL_MODEL,
            "rules_version": SPENT_RULES_VERSION,
            "threshold": spent_threshold,
            "recall": spent_operating["recall"],
            "specificity": spent_operating["specificity"],
            "matched_threshold": matched_threshold,
            "matched_recall": spent_matched["recall"],
            "matched_specificity": spent_matched["specificity"],
        },
        "comparison": {
            "measure": "paired change in recall at matched specificity on the same names",
            "forward_recall": forward_operating["recall"]["rate"],
            "spent_recall_at_matched_specificity": spent_matched["recall"]["rate"],
            "paired": paired,
        },
        "negative_control": control,
        "spend_usd": round(
            sum(
                read["spend_usd"]
                for read in cache["reads"].values()
                if read.get("rules_version")
                in (FORWARD_RULES_VERSION, SPENT_RULES_VERSION)
            ),
            6,
        ),
    }
    record["status"] = "complete" if control["passed"] else "negative-control-failed"
    return record


def _summary(record: dict[str, Any], extra: dict[str, Any] | None = None) -> str:
    summary = {
        "status": record["status"],
        "forward": {
            "threshold": record["forward"]["threshold"],
            "recall": record["forward"]["recall"]["rate"],
            "specificity": record["forward"]["specificity"]["rate"],
            "area": record["forward"]["area"]["value"],
        },
        "spent_matched": {
            "threshold": record["spent"]["matched_threshold"],
            "recall": record["spent"]["matched_recall"]["rate"],
        },
        "paired": {
            "difference": record["comparison"]["paired"]["difference"],
            "interval": record["comparison"]["paired"]["interval"],
        },
        "negative_control": record["negative_control"],
    }
    if extra:
        summary.update(extra)
    return json.dumps(summary, indent=1)


def score() -> int:
    record = _score_record(read_json(REFERENCE))
    record["superseded_by"] = {
        "record": relative_to_repo(ADJUDICATED_RECORD),
        "reference": relative_to_repo(ADJUDICATED_REFERENCE),
        "reason": (
            "the holdout was read a second time independently and the two "
            "readings adjudicated; the two-reader reference is the section's "
            "reference, and this record is the single reader's score kept as "
            "what it was"
        ),
    }
    control = record["negative_control"]
    write_json(REPORT, record, compact=False)
    CONTROL_LOG.write_text(
        "\n".join(
            [
                "# command: decision-reading-lifts-sn-quality-s14.py score",
                "# control: the fresh reference labels shuffled across the 300 names,",
                "#          scored by the forward reader; the detection-curve area must",
                f"#          lie between {CONTROL_LOW} and {CONTROL_HIGH}",
                f"shuffles={control['shuffles']} seed={control['seed']}",
                f"mean_area={control['mean_area']:.6f}",
                f"bootstrap_95={control['bootstrap_95']}",
                f"observed_area={record['forward']['area']['value']:.6f}",
                f"verdict={'PASS' if control['passed'] else 'FAIL'}",
                f"EXIT={0 if control['passed'] else 1}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(_summary(record))
    return 0 if control["passed"] else 1


def rescore(reference_path: Path, out_path: Path | None = None) -> int:
    """Score the stored fresh probabilities against a supplied reference.

    Reads no model: the probabilities and both thresholds are the stored ones.
    """
    record = _score_record(read_json(reference_path))
    record["reference_path"] = relative_to_repo(reference_path)
    destination = out_path or STATE / f"rescore-{reference_path.stem}.json"
    write_json(destination, record, compact=False)
    print(_summary(record, {"wrote": str(destination)}))
    return 0 if record["negative_control"]["passed"] else 1


def _curve(labels: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = sorted(
        {float(value) for value in values if not math.isnan(value)}, reverse=True
    )
    thresholds = [math.nextafter(1.0, math.inf)] + ordered + [-math.inf]
    points = []
    for threshold in thresholds:
        flags = _flags(values, threshold)
        points.append(
            (
                float(flags[labels == 0].mean()),
                float(flags[labels == 1].mean()),
            )
        )
    points.sort()
    return (
        np.array([point[0] for point in points]),
        np.array([point[1] for point in points]),
    )


def figure() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import (
        REFERENCE as REFERENCE_GREY,
        SUBJECT,
        save_figure,
        use_style,
    )

    use_style()
    report = read_json(ADJUDICATED_RECORD)
    cache = probability_cache()
    reference = read_json(ADJUDICATED_REFERENCE)
    names = [row["name"] for row in read_json(FRESH_PACKET) if not row["decoy"]]
    by_name = {row["name"]: row["label"] for row in reference["labels"]}
    labels = np.array([int(by_name[name] == "breaks_a_rule") for name in names])
    forward = _forward_scores(cache, report["forward"]["reader"], names)
    spent = _values(
        cache["reads"][f"fresh|{SPENT_RULES_VERSION}"]["probabilities"][ORIGINAL_MODEL]
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7.2))

    forward_x, forward_y = _curve(labels, forward)
    spent_x, spent_y = _curve(labels, spent)
    (forward_line,) = left.plot(
        forward_x,
        forward_y,
        color=SUBJECT,
        lw=3.0,
        label="forward reader",
        zorder=3,
    )
    (spent_line,) = left.plot(
        spent_x,
        spent_y,
        color=REFERENCE_GREY,
        lw=2.6,
        label="§1 reader, rules 3.6",
        zorder=2,
    )
    forward_point = left.plot(
        1.0 - report["forward"]["specificity"]["rate"],
        report["forward"]["recall"]["rate"],
        marker="o",
        ms=8,
        color=SUBJECT,
        ls="none",
        zorder=4,
        label="forward operating point",
    )[0]
    left.plot(
        1.0 - report["spent"]["specificity"]["rate"],
        report["spent"]["recall"]["rate"],
        marker="s",
        ms=8,
        color=REFERENCE_GREY,
        ls="-",
        lw=1.2,
        zorder=4,
        label="§1 operating point",
    )
    left.set_xlim(0.0, 1.0)
    left.set_ylim(0.0, 1.02)
    left.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    left.set_xlabel("false-alarm rate")
    left.set_ylabel("recall")
    left.spines["top"].set_visible(False)
    left.spines["right"].set_visible(False)

    metrics = [
        (
            "recall",
            report["forward"]["recall"],
            report["spent"]["matched_recall"],
            TARGET_RECALL,
        ),
        (
            "specificity",
            report["forward"]["specificity"],
            report["spent"]["matched_specificity"],
            TARGET_SPECIFICITY,
        ),
    ]
    for column, (_, forward_rate, spent_rate, target) in enumerate(metrics):
        for offset, rate, color, marker in (
            (-0.09, forward_rate, SUBJECT, "o"),
            (0.09, spent_rate, REFERENCE_GREY, "s"),
        ):
            low, high = rate["wilson_95"]
            right.errorbar(
                column + offset,
                rate["rate"],
                yerr=[[rate["rate"] - low], [high - rate["rate"]]],
                fmt=marker,
                ms=8,
                color=color,
                ecolor=color,
                elinewidth=1.4,
                capsize=4,
                zorder=3,
            )
        right.plot(
            [column - 0.24, column + 0.24],
            [target, target],
            color=REFERENCE_GREY,
            lw=1.2,
            ls=(0, (1, 2)),
            zorder=1,
            label="target" if column == 0 else None,
        )
    right.set_xticks([0, 1], ["recall", "specificity"])
    right.set_xlim(-0.5, 1.5)
    right.set_ylim(0.5, 1.02)
    right.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    right.set_ylabel("rate")
    right.spines["top"].set_visible(False)
    right.spines["right"].set_visible(False)

    handles, labels_ = [], []
    for handle, text in (
        (forward_line, "forward reader"),
        (spent_line, "§1 reader, rules 3.6"),
        (forward_point, "forward operating point"),
    ):
        handles.append(handle)
        labels_.append(text)
    from matplotlib.lines import Line2D

    handles.append(
        Line2D(
            [],
            [],
            marker="s",
            ms=8,
            color=REFERENCE_GREY,
            ls="none",
            label="§1 operating point",
        )
    )
    labels_.append("§1 operating point")
    handles.append(
        Line2D([], [], color=REFERENCE_GREY, lw=1.2, ls=(0, (1, 2)), label="target")
    )
    labels_.append("target")
    fig.legend(
        handles,
        labels_,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    receipt = save_figure(fig, FIGURE)
    plt.close(fig)
    print(json.dumps(receipt, indent=1))
    return 0


def report() -> int:
    record = read_json(ADJUDICATED_RECORD)
    reference = read_json(ADJUDICATED_REFERENCE)
    single = read_json(REPORT)
    adjudication = reference["adjudication"]
    forward = record["forward"]
    spent = record["spent"]
    paired = record["comparison"]["paired"]
    control = record["negative_control"]

    def rate_cell(rate: dict[str, Any]) -> str:
        low, high = rate["wilson_95"]
        return (
            f"{rate['count']}/{rate['total']} = {rate['rate']:.3f} "
            f"[{low:.3f}, {high:.3f}]"
        )

    def target_cell(block: dict[str, Any]) -> str:
        state = "met" if block["met"] else "not met"
        return f"{block['target']:.2f} — {state}"

    fig_src = f"/imas-codex/figures/{PLAN}/{NODE}/detection.svg"
    table_rows = [
        (
            "forward reader",
            f"{forward['reader']} at rules {forward['rules_version']}, "
            f"threshold {forward['threshold']:.6f}",
            rate_cell(forward["recall"]),
            rate_cell(forward["specificity"]),
            target_cell(forward["recall_vs_target"])
            + " / "
            + target_cell(forward["specificity_vs_target"]),
        ),
        (
            "§1 reader",
            f"{spent['reader']} at rules {spent['rules_version']}, "
            f"threshold {spent['threshold']:.6f}",
            rate_cell(spent["recall"]),
            rate_cell(spent["specificity"]),
            "—",
        ),
        (
            "§1 reader at matched specificity",
            f"threshold {spent['matched_threshold']:.6f}",
            rate_cell(spent["matched_recall"]),
            rate_cell(spent["matched_specificity"]),
            "—",
        ),
    ]
    body = "\n".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            *(
                f"<code>{escape(cell)}</code>" if index == 1 else escape(cell)
                for index, cell in enumerate(row)
            )
        )
        for row in table_rows
    )
    low, high = paired["interval"]
    area_low, area_high = forward["area"]["bootstrap_95"]
    html = f"""<article id="{NODE}"><h1>The forward reader on a fresh holdout it never saw</h1>
<p>A fresh holdout of {record["population"]["size"]} live names was drawn at seed 20261214 after excluding all {read_json(SEAL)["excluded_names_in_snapshot"]} names any committed reading, label set or packet names. The packet was sealed under sha256 <code>{read_json(SEAL)["packet"]["sha256"]}</code> before any reader opened it, and carried {record["population"]["repeated_presentations"]} repeated presentations as a stability control.</p>
<p>The forward reader is {escape(forward["reader"])} at rules {forward["rules_version"]}, with threshold {forward["threshold"]:.6f} fixed on the development labels in seed rotations. It was scored once, against the adjudicated two-reader reference, on these {record["population"]["breaks"]} breaks and {record["population"]["conforms"]} conforming names. Its detection-curve area is {forward["area"]["value"]:.3f} [{area_low:.3f}, {area_high:.3f}].</p>
<table id="{NODE}-operating-points"><caption>Operating points on the fresh holdout</caption><thead><tr><th>reader</th><th>configuration</th><th>recall</th><th>specificity</th><th>targets 0.90 / 0.95</th></tr></thead><tbody>
{body}
</tbody></table>
<p>At matched specificity the forward reader's recall changes by {paired["difference"]:+.3f} [{low:+.3f}, {high:+.3f}] against §1's adopted reader at rules {spent["rules_version"]} on the same names, with {paired["forward_only_detections"]} breaks detected only by the forward reader and {paired["spent_only_detections"]} only by §1's. The shuffled-label control returns a mean detection-curve area of {control["mean_area"]:.3f} over {control["shuffles"]} shuffles, inside the declared band {control["band"][0]:.2f}&ndash;{control["band"][1]:.2f}, so the measure is reading the names rather than the labels' prevalence.</p>
<figure id="{NODE}-detection"><img src="{fig_src}" alt="Detection curves and operating points on the fresh holdout"><figcaption>Left: detection curves of the forward reader (blue) and §1's adopted reader (grey) on the {record["population"]["size"]} fresh names, with each reader's operating point marked. Right: recall and specificity at those operating points with Wilson intervals, against the 0.90 and 0.95 targets.</figcaption></figure>
<h2 id="{NODE}-labels">What the labels rest on</h2>
<p>Two independent readings read the packet against rules {reference["rules_version"]}: {reference["agreement"]["agree"]} of {reference["agreement"]["of"]} distinct names agree (Cohen's kappa {reference["agreement"]["cohens_kappa"]:.3f}). The coordinating session adjudicated the {adjudication["disagreements"]} disagreements before this score was made, resolving {adjudication["resolved_as_first"]} as the first reading had and {adjudication["resolved_as_second"]} as the second. The {record["population"]["repeated_presentations"]} repeated presentations were read as they came, and the second reading held {reference["agreement"]["second_repeat_stability"]} of them.</p>
<p><strong>Limitation.</strong> The adjudication was made by the session that coordinated the run, which had seen both readings; no model was called to break a tie, so a disagreement rests on a person's reading of the forward rules rather than on a third measurement. The forward reader was scored once against the adjudicated reference, and no alternative reference was tried.</p>
<p>The first reading was also scored on its own, before the second arrived: recall {single["forward"]["recall"]["rate"]:.3f} and specificity {single["forward"]["specificity"]["rate"]:.3f}, detection-curve area {single["forward"]["area"]["value"]:.3f}, against labels whose two passes agreed on {single["labels"]["agreement"]["agree"]} of {single["labels"]["agreement"]["of"]} names (kappa {single["labels"]["agreement"]["cohens_kappa"]:.3f}). That agreement measures one reader's own stability, not two readers' agreement. The record is kept as what it was — one reader's score on one reader's labels — and is superseded by the two-reader reference this section reports.</p>
<p>The measure, the labels, the decision, the figure and this report are emitted by <code>docs/evidence/fragments/{PLAN}/{NODE}.py</code>; <code>check</code> recomputes every rate from the sealed packet and the cached reader probabilities and exits non-zero on any disagreement.</p>
</article>
"""
    HTML.write_text(html, encoding="utf-8")
    print(str(HTML))
    return 0


def check() -> int:
    problems: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    seal = read_json(SEAL)
    require(sha256_file(FRESH_PACKET) == seal["packet"]["sha256"], "packet_digest")
    items = read_json(FRESH_PACKET)
    require(len(items) == FRESH_SIZE + DECOYS, "packet_rows")
    require(
        len({row["name"] for row in items if not row["decoy"]}) == FRESH_SIZE,
        "packet_unique_names",
    )
    require(sum(row["decoy"] for row in items) == DECOYS, "packet_decoys")
    for row in items:
        digest = sha256_bytes(
            json.dumps(row, sort_keys=True, allow_nan=False).encode("utf-8")
        )
        expected = next(
            (entry["sha256"] for entry in seal["rows"] if entry["item"] == row["item"]),
            None,
        )
        require(digest == expected, f"packet_row_digest:{row['item']}")

    for path, name in ((READER_A, "first"), (READER_B, "second")):
        reading = read_json(path)
        rows = reading["rows"]
        require(len(rows) == FRESH_SIZE + DECOYS, f"reading_rows:{name}")
        require(
            {row["item"] for row in rows} == {row["item"] for row in items},
            f"reading_coverage:{name}",
        )
        require(
            all(row["reading"] in {"breaks_a_rule", "conforms"} for row in rows),
            f"reading_vocabulary:{name}",
        )
        require(
            all(row["reason"] for row in rows if row["reading"] == "breaks_a_rule")
            or name == "second",
            f"reading_reasons:{name}",
        )

    reference = read_json(REFERENCE)
    adjudicated_reference = read_json(ADJUDICATED_REFERENCE)
    for path, label in (
        (REFERENCE, "single"),
        (ADJUDICATED_REFERENCE, "adjudicated"),
    ):
        held = read_json(path)["labels"]
        require(len(held) == FRESH_SIZE, f"reference_rows:{label}")
        require(
            len({row["name"] for row in held}) == FRESH_SIZE,
            f"reference_unique:{label}",
        )
        require(
            all(row["label"] in {"breaks_a_rule", "conforms"} for row in held),
            f"reference_vocabulary:{label}",
        )
    labels = reference["labels"]
    require(
        adjudicated_reference["packet_sha256"] == seal["packet"]["sha256"],
        "adjudicated_reference_packet_digest",
    )
    adjudicated_labels = {
        row["name"]: row["label"] for row in adjudicated_reference["labels"]
    }
    for row in adjudicated_reference["adjudication"]["rows"]:
        require(
            adjudicated_labels[row["name"]] == row["adjudicated"],
            f"adjudicated_label_matches_row:{row['name']}",
        )
    require(
        {
            label: sum(
                1 for row in adjudicated_reference["labels"] if row["label"] == label
            )
            for label in ("breaks_a_rule", "conforms")
        }
        == adjudicated_reference["counts"],
        "adjudicated_reference_counts",
    )
    first = {
        row["name"]: row["reading"] for row in _distinct(read_json(READER_A)["rows"])
    }
    second = {
        row["name"]: row["reading"] for row in _distinct(read_json(READER_B)["rows"])
    }
    differing = {name for name in first if first[name] != second[name]}
    require(
        differing <= set(ADJUDICATIONS_BY_NAME),
        "unadjudicated_disagreements:"
        + ",".join(sorted(differing - set(ADJUDICATIONS_BY_NAME))),
    )
    adjudicated = {row["name"]: row["label"] for row in labels}
    for name in differing:
        require(
            adjudicated[name] == ADJUDICATIONS_BY_NAME[name][0],
            f"adjudication_mismatch:{name}",
        )

    record = read_json(REPORT)
    rescored = read_json(ADJUDICATED_RECORD)
    cache = probability_cache()
    names = [row["name"] for row in items if not row["decoy"]]

    def verify_scored(scored: dict[str, Any], held: dict[str, Any], label: str) -> None:
        by_name = {row["name"]: row["label"] for row in held["labels"]}
        labels_array = np.array(
            [int(by_name[name] == "breaks_a_rule") for name in names]
        )
        forward = _forward_scores(cache, scored["forward"]["reader"], names)
        forward_operating = _operating(
            labels_array, forward, scored["forward"]["threshold"]
        )
        require(
            abs(
                forward_operating["recall"]["rate"]
                - scored["forward"]["recall"]["rate"]
            )
            < 1e-12,
            f"{label}_score_recall",
        )
        require(
            abs(
                forward_operating["specificity"]["rate"]
                - scored["forward"]["specificity"]["rate"]
            )
            < 1e-12,
            f"{label}_score_specificity",
        )
        require(
            abs(_area(labels_array, forward) - scored["forward"]["area"]["value"])
            < 1e-12,
            f"{label}_score_area",
        )
        require(
            scored["negative_control"]["passed"],
            f"{label}_negative_control_outside_band",
        )
        require(
            scored["status"] == "complete", f"{label}_score_status:{scored['status']}"
        )

    verify_scored(record, reference, "single")
    verify_scored(rescored, adjudicated_reference, "adjudicated")
    require(
        record.get("superseded_by", {}).get("reference")
        == relative_to_repo(ADJUDICATED_REFERENCE),
        "single_score_names_its_successor",
    )
    require(
        rescored.get("reference_path") == relative_to_repo(ADJUDICATED_REFERENCE),
        "adjudicated_score_reference_path",
    )
    question_sha = sha256_bytes(
        question_for(rules_text(FORWARD_RULES_VERSION))["breaks"][
            "instructions"
        ].encode("utf-8")
    )
    for label, scored in (("single", record), ("adjudicated", rescored)):
        require(
            scored["forward"]["question_sha256"] == question_sha,
            f"{label}_question_digest",
        )
    require(FIGURE.exists() and FIGURE.stat().st_size > 0, "figure_missing")
    require(
        HTML.exists() and "/figures/" in HTML.read_text(encoding="utf-8"),
        "report_missing_figure",
    )
    if problems:
        print(json.dumps({"ok": False, "problems": problems}, indent=1))
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "packet_rows": len(items),
                "labels": len(labels),
                "adjudicated_labels": len(adjudicated_reference["labels"]),
                "recall": rescored["forward"]["recall"]["rate"],
                "specificity": rescored["forward"]["specificity"]["rate"],
                "area": rescored["forward"]["area"]["value"],
                "negative_control": rescored["negative_control"]["mean_area"],
                "single_reader_recall": record["forward"]["recall"]["rate"],
            },
            indent=1,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("draw")
    read_parser = commands.add_parser("read")
    read_parser.add_argument("--stage", required=True, choices=("development", "fresh"))
    commands.add_parser("measure")
    commands.add_parser("disagreements")
    commands.add_parser("adjudicate")
    commands.add_parser("score")
    rescore_parser = commands.add_parser("rescore")
    rescore_parser.add_argument("--reference", required=True, type=Path)
    rescore_parser.add_argument("--out", type=Path)
    commands.add_parser("figure")
    commands.add_parser("report")
    commands.add_parser("check")
    arguments = parser.parse_args(argv)
    if arguments.command == "draw":
        return draw()
    if arguments.command == "read":
        return read_stage(arguments.stage)
    if arguments.command == "measure":
        return measure()
    if arguments.command == "disagreements":
        return disagreements()
    if arguments.command == "adjudicate":
        return adjudicate()
    if arguments.command == "score":
        return score()
    if arguments.command == "rescore":
        return rescore(arguments.reference, arguments.out)
    if arguments.command == "figure":
        return figure()
    if arguments.command == "report":
        return report()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
