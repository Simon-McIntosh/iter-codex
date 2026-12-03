"""Measure alternate decision questions for reading broken standard names."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import socket
import sys
from collections import defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

from iter_codex.discovery.base import llm as decision_transport  # noqa: E402
from iter_codex.discovery.base.judgment import decide_batch  # noqa: E402
from iter_codex.standard_names.name_reading import (  # noqa: E402
    _row_text,
    reading_rules_text,
    rules_version,
)

FRAGMENTS = Path(__file__).parent
REPORT_PATH = FRAGMENTS / "name-reading-question-shape.json"
HTML_PATH = FRAGMENTS / "name-reading-question-shape.html"
RULES_PATH = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
BAKEOFF_PATH = FRAGMENTS / "decision-model-bakeoff.json"
STRING_READING_PATH = FRAGMENTS / "catalog-rereading.json"
MODEL_READING_PATH = FRAGMENTS / "catalog-model-reading.json"
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_DIGEST = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
MODELS = (
    "perplexity/pplx-decider-v1.3:free",
    "nace-ai/drex-max",
    "microsoft/microsoft-decision-1.1",
)
FALLBACK = "perplexity/pplx-decider-v1.2"
MISS_NAMES = (
    "duration",
    "radius",
    "ion_skewness",
    "pressure_bessel_1",
    "perturbed_gyrocenter_pressure_bessel_0",
    "thermal_ion_power_at_inside_flux_surface",
    "neutral_particle_flux_at_wall_due_to_pumping",
    "total_particle_source_rate_due_to_neutral_beam_shinethrough",
)
CONSTRUCTED_EXAMPLES = (
    {
        "rule": "NR-4",
        "name": "constructed_charged_particle_energy",
        "names": [
            "constructed_charged_particle_energy",
            "constructed_electron_energy",
            "constructed_neutral_particle_energy",
        ],
        "definition": "The general particle-energy quantity covering both charged and neutral particles.",
        "context": "This name is used as the generic parent for electron energy and neutral-particle energy, but the parent name narrows the general quantity to charged particles.",
    },
    {
        "rule": "NR-7",
        "name": "constructed_particle_count",
        "paired_name": "constructed_number_of_particles",
        "names": [
            "constructed_particle_count",
            "constructed_number_of_particles",
        ],
        "definition": "The total count of particles in the same population and interval.",
        "paired_definition": "The total count of particles in the same population and interval.",
        "context": "These two catalog names denote the same quantity and both remain active.",
    },
)
RULE_TEXT_GAPS = (
    {
        "name": "radius",
        "rule": "NR-7",
        "gap": "The rule states that one quantity has one name, but does not state the inverse: one name must not denote distinct quantities. This record has source descriptions for both an aperture radius and an arc curvature radius.",
    },
    {
        "name": "pressure_bessel_1",
        "rule": "NR-5",
        "gap": "The settled-term rule does not explicitly require unit consistency. This pressure-moment name has unit 1 and a definition describing a normalized moment.",
    },
    {
        "name": "perturbed_gyrocenter_pressure_bessel_0",
        "rule": "NR-5",
        "gap": "The settled-term rule does not explicitly require unit consistency. This pressure-response name has unit 1, while its definition describes a pressure response.",
    },
    {
        "name": "thermal_ion_power_at_inside_flux_surface",
        "rule": "NR-1",
        "gap": "The identity examples cover species and time or rate distinctions, but do not say whether a power source such as wave absorption changes the quantity enough to belong in the name; the definition specifies wave power.",
    },
    {
        "name": "neutral_particle_flux_at_wall_due_to_pumping",
        "rule": "NR-5",
        "gap": "The settled-term examples do not state whether flux must be distinguished from a global particle rate. This record uses flux in the name and defines a global rate with unit s^-1.",
    },
    {
        "name": "total_particle_source_rate_due_to_neutral_beam_shinethrough",
        "rule": "NR-5",
        "gap": "The settled-term rule does not explicitly distinguish source from loss direction. The name says source rate, while the definition describes particles escaping the plasma as a loss.",
    },
)
TREATMENT_ARMS = ("B", "C", "D", "E")
ALL_ARMS = ("A", "B", "C", "D", "E")
BOOTSTRAPS = 2000
CEILING_USD = 10.0
RATE_Z = 1.959963984540054


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def _read_hand_names(
    samples: list[dict[str, Any]], excluded: list[dict[str, Any]]
) -> set[str]:
    names = {row["name"] for row in samples + excluded}
    for path in FRAGMENTS.glob("*hand-read*.json"):
        document = json.loads(path.read_text())
        names.update(row["name"] for row in document.get("rows", []))
    return names


def load_inputs() -> dict[str, Any]:
    if sha256(SNAPSHOT) != SNAPSHOT_DIGEST:
        raise ValueError("snapshot_digest")
    snapshot_rows = [json.loads(line) for line in SNAPSHOT.read_text().splitlines()]
    records = {row["sn_id"]: row for row in snapshot_rows}

    bakeoff = json.loads(BAKEOFF_PATH.read_text())
    samples = bakeoff["samples"]
    excluded = bakeoff["excluded_edge_cases"]
    if len(samples) != 292 or bakeoff["scored_names"] != 292:
        raise ValueError("scored_population")
    if sorted({row["seed"] for row in samples}) != [20261202, 20261203, 20261204]:
        raise ValueError("seed_rotations")
    if any(row["name"] not in records for row in samples):
        raise ValueError("scored_name_missing_from_snapshot")
    if set(MISS_NAMES) - {row["name"] for row in samples}:
        raise ValueError("named_miss_missing_from_scored_population")

    rules_config = yaml.safe_load(RULES_PATH.read_text())
    if str(rules_config.get("version")) != bakeoff["rules_version"]:
        raise ValueError("rules_version_mismatch")
    rules = [
        {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "text": str(row["rule"]).strip(),
        }
        for row in rules_config.get("composition_rules", [])
        if str(row.get("id", "")).startswith("NR-")
    ]
    if len(rules) != 7:
        raise ValueError("naming_rules")

    model_reading = json.loads(MODEL_READING_PATH.read_text())
    string_reading = json.loads(STRING_READING_PATH.read_text())
    if model_reading["rules_version"] != rules_config["version"]:
        raise ValueError("model_reading_rules_version")
    reference_question = bakeoff["question"]
    if reference_question != reference_question_text():
        raise ValueError("reference_question_changed")
    baseline = {model: bakeoff["models"][model]["probabilities"] for model in MODELS}
    if any(len(values) != len(samples) for values in baseline.values()):
        raise ValueError("reference_probabilities")
    return {
        "records": records,
        "samples": samples,
        "excluded": excluded,
        "rules": rules,
        "rules_config": rules_config,
        "model_reading": model_reading,
        "string_reading": string_reading,
        "hand_names": _read_hand_names(samples, excluded),
        "baseline": baseline,
        "bakeoff": bakeoff,
        "inputs": {
            "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_DIGEST},
            "reference_report": {
                "path": str(BAKEOFF_PATH.relative_to(ROOT)),
                "sha256": sha256(BAKEOFF_PATH),
            },
            "string_reading": {
                "path": str(STRING_READING_PATH.relative_to(ROOT)),
                "sha256": sha256(STRING_READING_PATH),
                "rules_version": string_reading["rules_version"],
            },
            "model_reading": {
                "path": str(MODEL_READING_PATH.relative_to(ROOT)),
                "sha256": sha256(MODEL_READING_PATH),
            },
            "rules_file": {
                "path": str(RULES_PATH.relative_to(ROOT)),
                "sha256": sha256(RULES_PATH),
            },
        },
    }


def reference_question_text() -> dict[str, Any]:
    return {
        "breaks": {
            "type": "noul",
            "instructions": "Does this standard name break at least one of the naming rules below, "
            "when read together with its unit, definition, documentation and source "
            "descriptions? Return the probability of yes. Read the definition and "
            "unit as evidence about the quantity. A word that changes the number "
            "belongs in the name; specifications of where or how the same quantity "
            "is evaluated belong in the definition. A generic parent conforms when "
            "its definition describes the general quantity its children specialise. "
            "A case explicitly left open by the rules is not an established break.\n\n"
            + reading_rules_text(),
        }
    }


def build_example_sets(data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    scored = {row["name"] for row in data["samples"]}
    records = data["records"]
    model_reading = data["model_reading"]
    string_reading = data["string_reading"]
    examples: dict[str, list[dict[str, Any]]] = {}

    def add(
        pool: dict[str, list[dict[str, Any]]],
        row: dict[str, Any],
        rule: str,
        source: str,
        verdict: str,
    ) -> None:
        name = str(row.get("name") or "")
        if not name or name in scored:
            return
        record = records.get(name, {})
        entry = {
            "name": name,
            "verdict": verdict,
            "source": source,
            "definition": str(record.get("description") or ""),
            "source_rules_version": str(
                row.get("rules_version")
                or (
                    model_reading["rules_version"]
                    if source in {"ruled_verdicts", "reader_controls"}
                    else string_reading["rules_version"]
                )
            ),
        }
        pool.setdefault(rule, []).append(entry)

    broken: dict[str, list[dict[str, Any]]] = defaultdict(list)
    conforming: list[dict[str, str]] = []
    for row in model_reading.get("ruled_verdicts", []):
        verdict = "breaks" if row["expected"] == "breaks_a_rule" else "conforms"
        if verdict == "conforms":
            add({"all": conforming}, row, "all", "ruled_verdicts", verdict)
        else:
            for rule in row.get("reader_rules", []):
                add(broken, row, rule, "ruled_verdicts", verdict)
    for row in model_reading.get("controls", []):
        verdict = "breaks" if row["expected"] == "breaks_a_rule" else "conforms"
        if verdict == "conforms":
            add({"all": conforming}, row, "all", "reader_controls", verdict)
        else:
            for rule in row.get("reader_rules", []):
                add(broken, row, rule, "reader_controls", verdict)
    for row in string_reading.get("breaks", []):
        if row["name"] in data["hand_names"]:
            continue
        for rule in row.get("rules", []):
            add(broken, row, rule, "unlabelled_string_reader_break", "breaks")

    for constructed in CONSTRUCTED_EXAMPLES:
        names = constructed["names"]
        live_overlap = sorted(set(names) & records.keys())
        scored_overlap = sorted(set(names) & scored)
        if live_overlap:
            raise ValueError("constructed_example_is_live:" + ",".join(live_overlap))
        if scored_overlap:
            raise ValueError(
                "constructed_example_is_scored:" + ",".join(scored_overlap)
            )
        broken[constructed["rule"]].append(
            {
                **constructed,
                "verdict": "breaks",
                "source": "constructed_example",
                "source_rules_version": str(data["rules_config"]["version"]),
                "constructed": True,
            }
        )

    common_conforming = []
    seen = set()
    for row in conforming:
        if row["name"] not in seen:
            seen.add(row["name"])
            common_conforming.append(row)
    for rule in data["rules"]:
        rule_id = rule["id"]
        local_broken = []
        seen_broken = set()
        for row in broken.get(rule_id, []):
            if row["name"] not in seen_broken:
                seen_broken.add(row["name"])
                local_broken.append(row)
        entries = []
        entries.extend(common_conforming[:1])
        entries.extend(local_broken[:2])
        examples[rule_id] = entries
    return examples


def constructed_example_audit(data: dict[str, Any]) -> dict[str, Any]:
    live_names = set(data["records"])
    scored_names = {row["name"] for row in data["samples"]}
    checked = sorted(
        {name for example in CONSTRUCTED_EXAMPLES for name in example["names"]}
    )
    live_overlap = sorted(set(checked) & live_names)
    scored_overlap = sorted(set(checked) & scored_names)
    if live_overlap or scored_overlap:
        raise ValueError("constructed_example_overlap")
    return {
        "snapshot_sha256": SNAPSHOT_DIGEST,
        "names_checked": checked,
        "live_name_overlap": live_overlap,
        "scored_name_overlap": scored_overlap,
        "count_by_rule": {
            rule: sum(
                len(example["names"])
                for example in CONSTRUCTED_EXAMPLES
                if example["rule"] == rule
            )
            for rule in ("NR-4", "NR-7")
        },
    }


def sibling_contexts(
    records: dict[str, dict[str, Any]], samples: list[dict[str, Any]]
) -> tuple[
    dict[str, list[dict[str, str]]], dict[str, list[dict[str, str]]], dict[str, Any]
]:
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for parent, row in records.items():
        for child in row.get("child_ids", []):
            if child in records:
                children_by_parent[parent].append(child)
    usable = {
        parent: sorted(set(children))
        for parent, children in children_by_parent.items()
        if len(set(children)) > 1
    }
    parents_by_child: dict[str, list[str]] = defaultdict(list)
    for parent, children in usable.items():
        for child in children:
            parents_by_child[child].append(parent)
    family_for_name: dict[str, str] = {}
    siblings: dict[str, list[dict[str, str]]] = {}
    sample_names = [row["name"] for row in samples]
    for name in sample_names:
        parent_options = sorted(parents_by_child.get(name, []))
        if not parent_options:
            family_for_name[name] = ""
            siblings[name] = []
            continue
        parent = parent_options[0]
        family_for_name[name] = parent
        siblings[name] = [
            {
                "name": sibling,
                "definition": str(records[sibling].get("description") or ""),
            }
            for sibling in usable[parent]
            if sibling != name
        ]

    family_keys = sorted(usable)
    shuffled: dict[str, list[dict[str, str]]] = {}
    for name in sample_names:
        source_parent = family_for_name[name]
        if not source_parent or len(family_keys) < 2:
            shuffled[name] = []
            continue
        source_index = family_keys.index(source_parent)
        replacement_parent = next(
            family_keys[(source_index + step) % len(family_keys)]
            for step in range(1, len(family_keys) + 1)
            if family_keys[(source_index + step) % len(family_keys)] != source_parent
        )
        shuffled[name] = [
            {
                "name": sibling,
                "definition": str(records[sibling].get("description") or ""),
            }
            for sibling in usable[replacement_parent]
            if sibling != name
        ]
    coverage = {
        "scored_names": len(sample_names),
        "with_siblings": sum(bool(siblings[name]) for name in sample_names),
        "without_siblings": sum(not siblings[name] for name in sample_names),
        "usable_families": len(usable),
    }
    return siblings, shuffled, coverage


def _trimmed_record(row: dict[str, Any]) -> str:
    lines = [f"Name: {row.get('sn_id', '')}"]
    if row.get("unit"):
        lines.append(f"Unit: {row['unit']}")
    lines.append(f"Definition: {row.get('description') or ''}")
    sources = row.get("source_descriptions") or []
    if sources:
        lines.append("Source descriptions:")
        lines.extend(f"[{index}] {value}" for index, value in enumerate(sources, 1))
    return "\n".join(lines)


def _rule_questions(
    rules: list[dict[str, str]], examples: dict[str, list[dict[str, str]]] | None = None
) -> dict[str, Any]:
    questions = {}
    for rule in rules:
        rule_id = rule["id"]
        text = (
            f"Does the name and its supplied context break {rule_id}, {rule['title']}? "
            "Return the probability of yes. Apply only this rule; do not mark a break "
            "because another rule is broken. If this rule explicitly leaves a case "
            "open, do not treat it as an established break.\n\n" + rule["text"]
        )
        if examples is not None:
            entries = examples.get(rule_id, [])
            positive = [item for item in entries if item["verdict"] == "conforms"]
            negative = [item for item in entries if item["verdict"] == "breaks"]
            text += "\n\nExamples:\n"
            for item in positive:
                detail = (
                    f" Definition: {item['definition'][:360]}"
                    if item["definition"]
                    else ""
                )
                text += (
                    f"Conforming (recorded under rules {item['source_rules_version']}): "
                    f"`{item['name']}`.{detail}\n"
                )
            for item in negative:
                if item.get("constructed"):
                    text += (
                        f"Constructed breaking example ({rule_id}): "
                        f"{item['context']} Name: `{item['name']}`. "
                    )
                    if item.get("paired_name"):
                        text += (
                            f"Duplicate pair: `{item['name']}` and "
                            f"`{item['paired_name']}`. Definition: "
                            f"{item['definition']}"
                        )
                    else:
                        text += f"Definition: {item['definition']}"
                    text += "\n"
                else:
                    detail = (
                        f" Definition: {item['definition'][:360]}"
                        if item["definition"]
                        else ""
                    )
                    text += (
                        f"Breaking (recorded under rules {item['source_rules_version']}): "
                        f"`{item['name']}`.{detail}\n"
                    )
            if not negative:
                text += "No out-of-sample breaking example is recorded for this rule.\n"
        questions[f"rule_{rule_id.lower().replace('-', '_')}"] = {
            "type": "noul",
            "instructions": text,
        }
    return questions


def _answers_to_probability(
    answers: dict[str, Any] | None, question: dict[str, Any]
) -> float | None:
    if answers is None:
        return None
    values = [
        answers[key].get("noul")
        for key in question
        if isinstance(answers.get(key), dict)
        and isinstance(answers[key].get("noul"), int | float)
    ]
    if len(values) != len(question):
        return None
    # Noisy-or combines the rule-level estimates under conditional
    # independence; the report records this assumption for interpretation.
    return float(1 - math.prod(1 - value for value in values))


def build_states(
    data: dict[str, Any],
    siblings: dict[str, list[dict[str, str]]],
    shuffled: dict[str, list[dict[str, str]]],
) -> dict[str, list[dict[str, Any]]]:
    rows = data["samples"]
    records = data["records"]
    common = [{"record": _row_text(records[row["name"]])} for row in rows]
    family = [
        {"record": _row_text(records[row["name"]]), "siblings": siblings[row["name"]]}
        for row in rows
    ]
    wrong_family = [
        {"record": _row_text(records[row["name"]]), "siblings": shuffled[row["name"]]}
        for row in rows
    ]
    trimmed = [{"record": _trimmed_record(records[row["name"]])} for row in rows]
    return {
        "A": common,
        "B": common,
        "C": common,
        "D": family,
        "D_shuffled": wrong_family,
        "E": trimmed,
    }


def rates(success: int, count: int) -> dict[str, Any]:
    if not count:
        return {"count": int(success), "total": 0, "rate": None, "wilson_95": [0, 1]}
    p = success / count
    scale = 1 + RATE_Z * RATE_Z / count
    centre = (p + RATE_Z * RATE_Z / (2 * count)) / scale
    half = (
        RATE_Z
        * math.sqrt(p * (1 - p) / count + RATE_Z * RATE_Z / (4 * count * count))
        / scale
    )
    return {
        "count": int(success),
        "total": int(count),
        "rate": p,
        "wilson_95": [max(0.0, centre - half), min(1.0, centre + half)],
    }


def _curve(
    labels: np.ndarray, probability: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    available = probability >= 0
    positive = int((labels[available] == 1).sum())
    negative = int((labels[available] == 0).sum())
    if positive == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])
    if negative == 0:
        maximum = positive / int((labels == 1).sum())
        return np.array([0.0, 0.0, 1.0]), np.array([0.0, maximum, maximum])
    false_alarm, detection, _ = roc_curve(labels[available], probability[available])
    false_alarm *= negative / int((labels == 0).sum())
    detection *= positive / int((labels == 1).sum())
    if false_alarm[-1] < 1:
        false_alarm, detection = (
            np.append(false_alarm, 1),
            np.append(detection, detection[-1]),
        )
    return false_alarm, detection


def _strata(samples: list[dict[str, Any]]) -> list[np.ndarray]:
    return [
        np.array(
            [
                i
                for i, row in enumerate(samples)
                if row["seed"] == seed and row["broken"] == label
            ],
            dtype=int,
        )
        for seed in sorted({row["seed"] for row in samples})
        for label in (0, 1)
    ]


def _sampled_indices(rng: np.random.Generator, groups: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [rng.choice(group, len(group), replace=True) for group in groups]
    )


def auc_summary(
    labels: np.ndarray,
    probability: np.ndarray,
    samples: list[dict[str, Any]],
    seed: int,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    false_alarm, detection = _curve(labels, probability)
    values = []
    rng = np.random.default_rng(seed)
    groups = _strata(samples)
    for _ in range(BOOTSTRAPS):
        indices = _sampled_indices(rng, groups)
        x, y = _curve(labels[indices], probability[indices])
        values.append(float(auc(x, y)))
    return (
        {
            "value": float(auc(false_alarm, detection)),
            "bootstrap_95": np.quantile(values, [0.025, 0.975]).tolist(),
            "replicates": BOOTSTRAPS,
            "resampling": "resampling within seed and hand class",
        },
        (false_alarm, detection),
    )


def _threshold(labels: np.ndarray, probability: np.ndarray) -> float | None:
    candidates = [math.nextafter(1.0, math.inf)] + sorted(
        {float(value) for value in probability if value >= 0}, reverse=True
    )
    choices = []
    conforming = labels == 0
    broken = labels == 1
    for threshold in candidates:
        flags = probability >= threshold
        false_alarms = int(flags[conforming].sum())
        if false_alarms <= math.floor(0.1 * int(conforming.sum())):
            choices.append((int(flags[broken].sum()), -false_alarms, threshold))
    return float(max(choices)[2]) if choices else None


def _rate_pair(labels: np.ndarray, flags: np.ndarray) -> dict[str, Any]:
    broken = labels == 1
    return {
        "detection": rates(int(flags[broken].sum()), int(broken.sum())),
        "false_alarm": rates(int(flags[~broken].sum()), int((~broken).sum())),
    }


def score(
    samples: list[dict[str, Any]], values: list[float | None], bootstrap_seed: int
) -> dict[str, Any]:
    labels = np.array([row["broken"] for row in samples], dtype=int)
    probability = np.array(
        [float(value) if value is not None else -1.0 for value in values]
    )
    area, (false_alarm, detection) = auc_summary(
        labels, probability, samples, bootstrap_seed
    )
    rotations = []
    for seed in sorted({row["seed"] for row in samples}):
        calibration = np.array([row["seed"] == seed for row in samples])
        threshold = _threshold(labels[calibration], probability[calibration])
        if threshold is None:
            calibration_rates = held_rates = None
            miss_flags = None
        else:
            flags = probability >= threshold
            calibration_rates = _rate_pair(labels[calibration], flags[calibration])
            held_rates = _rate_pair(labels[~calibration], flags[~calibration])
            miss_flags = {
                name: bool(flags[index])
                for index, row in enumerate(samples)
                if row["name"] in MISS_NAMES
                for name in [row["name"]]
            }
        rotations.append(
            {
                "calibration_seed": seed,
                "test_seeds": sorted(
                    {row["seed"] for row in samples if row["seed"] != seed}
                ),
                "threshold": threshold,
                "calibration": calibration_rates,
                "held_out": held_rates,
                "misses_flagged": miss_flags,
            }
        )
    pooled_threshold = _threshold(labels, probability)
    if pooled_threshold is None:
        pooled = None
        pooled_misses = dict.fromkeys(MISS_NAMES)
    else:
        flags = probability >= pooled_threshold
        pooled = _rate_pair(labels, flags)
        lookup = {row["name"]: index for index, row in enumerate(samples)}
        pooled_misses = {name: bool(flags[lookup[name]]) for name in MISS_NAMES}
    return {
        "scored_names": len(samples),
        "auc": area,
        "refusals": [
            row["name"]
            for row, value in zip(samples, values, strict=True)
            if value is None
        ],
        "rotations": rotations,
        "pooled_at_most_10pct": {
            "threshold": pooled_threshold,
            "rates": pooled,
            "misses_flagged": pooled_misses,
        },
        "curve": {"false_alarm": false_alarm.tolist(), "detection": detection.tolist()},
        "probabilities": values,
    }


def paired_gain(
    samples: list[dict[str, Any]],
    baseline: list[float | None],
    candidate: list[float | None],
    seed: int,
) -> dict[str, Any]:
    labels = np.array([row["broken"] for row in samples], dtype=int)
    base = np.array([float(value) if value is not None else -1.0 for value in baseline])
    treatment = np.array(
        [float(value) if value is not None else -1.0 for value in candidate]
    )
    groups = _strata(samples)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(BOOTSTRAPS):
        indices = _sampled_indices(rng, groups)
        base_x, base_y = _curve(labels[indices], base[indices])
        arm_x, arm_y = _curve(labels[indices], treatment[indices])
        gains.append(float(auc(arm_x, arm_y) - auc(base_x, base_y)))
    x, y = _curve(labels, base)
    arm_x, arm_y = _curve(labels, treatment)
    return {
        "value": float(auc(arm_x, arm_y) - auc(x, y)),
        "paired_bootstrap_95": np.quantile(gains, [0.025, 0.975]).tolist(),
        "replicates": BOOTSTRAPS,
        "resampling": "same rows within seed and hand class for arm and reference",
    }


def negative_control_summary(
    results: dict[str, Any], samples: list[dict[str, Any]]
) -> dict[str, Any]:
    per_model = {}
    gain_values = []
    loss_values = []
    for model in MODELS:
        c = results[model]["C"]["auc"]["value"]
        d = results[model]["D"]["auc"]["value"]
        shuffled = results[model]["D_shuffled"]["auc"]["value"]
        gain = d - c
        lost = d - shuffled
        per_model[model] = {
            "arm_c_auc": c,
            "arm_d_auc": d,
            "shuffled_sibling_auc": shuffled,
            "d_gain_over_c": gain,
            "gain_lost_after_shuffle": lost,
            "fraction_of_gain_lost": lost / gain if gain > 0 else None,
        }
        gain_values.append(gain)
        loss_values.append(lost)
    macro_gain = float(np.mean(gain_values))
    macro_lost = float(np.mean(loss_values))
    rng = np.random.default_rng(20261211)
    groups = _strata(samples)
    fractions = []
    for _ in range(BOOTSTRAPS):
        indices = _sampled_indices(rng, groups)
        gains, losses = [], []
        for model in MODELS:
            labels = np.array([row["broken"] for row in samples], dtype=int)[indices]
            arrays = {
                arm: np.array(
                    [
                        float(value) if value is not None else -1.0
                        for value in results[model][arm]["probabilities"]
                    ]
                )[indices]
                for arm in ("C", "D", "D_shuffled")
            }
            areas = {}
            for arm, probability in arrays.items():
                x, y = _curve(labels, probability)
                areas[arm] = float(auc(x, y))
            gains.append(areas["D"] - areas["C"])
            losses.append(areas["D"] - areas["D_shuffled"])
        gain = float(np.mean(gains))
        loss = float(np.mean(losses))
        if gain > 0:
            fractions.append(loss / gain)
    ratio = macro_lost / macro_gain if macro_gain > 0 else None
    return {
        "per_model": per_model,
        "macro_d_gain_over_c": macro_gain,
        "macro_gain_lost_after_shuffle": macro_lost,
        "fraction_of_gain_lost": ratio,
        "fraction_lost_bootstrap_95": np.quantile(fractions, [0.025, 0.975]).tolist()
        if fractions
        else None,
        "replicates": len(fractions),
        "criterion": "most of the positive D-over-C gain is lost when each sibling set is replaced by another family",
        "most_gain_lost": ratio is not None and ratio >= 0.5,
    }


async def collect(
    run: Path, arms: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, dict[str, list[float | None]]]], float, dict[str, Any]]:
    original_post = decision_transport._apost_decisions
    observed: dict[tuple[str, str], dict[str, Any]] = {}

    async def observed_post(headers: Any, body: dict[str, Any], timeout: Any) -> Any:
        response = await original_post(headers, body, timeout)
        try:
            payload = response.json()
        except ValueError:
            payload = {"unreadable_body": response.text[:1000]}
        request_hash = hashlib.sha256(
            json.dumps(
                {"state": body["state"], "questions": body["questions"]}
            ).encode()
        ).hexdigest()
        observed[body["model"], request_hash] = {
            "status": response.status_code,
            "payload": payload,
        }
        with (run / "endpoint-responses.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "model": body["model"],
                        "request_sha256": request_hash,
                        "http_status": response.status_code,
                        "payload": payload,
                    }
                )
                + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        return response

    decision_transport._apost_decisions = observed_post
    catalog_response = httpx.get(
        "https://openrouter.ai/api/v1/models",
        params={"output_modalities": "decisions"},
        timeout=30,
    )
    catalog_response.raise_for_status()
    catalog = {row["id"]: row for row in catalog_response.json()["data"]}
    write_json(
        run / "model-catalog.json",
        {model: catalog.get(model) for model in (*MODELS, FALLBACK)},
    )

    receipts_path = run / "decisions-receipts.jsonl"
    receipts = (
        [json.loads(line) for line in receipts_path.read_text().splitlines()]
        if receipts_path.exists()
        else []
    )
    completed = {
        (
            row["requested_model"],
            row["route"],
            row["arm"],
            row["index"],
            row.get("question_sha256", ""),
        ): row
        for row in receipts
    }
    total_spend = sum(float(row["usd"]) for row in receipts)
    failures: list[str] = []

    def save(row: dict[str, Any]) -> None:
        with receipts_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        receipts.append(row)
        completed[
            row["requested_model"],
            row["route"],
            row["arm"],
            row["index"],
            row.get("question_sha256", ""),
        ] = row

    outputs: dict[str, dict[str, dict[str, list[float | None]]]] = {}
    for requested in MODELS:
        if requested not in catalog:
            raise ValueError(f"model_not_in_catalog:{requested}")
        route = (
            FALLBACK
            if any(
                row["requested_model"] == requested and row["route"] == FALLBACK
                for row in receipts
            )
            else requested
        )
        if not catalog.get(route, {}).get("pricing"):
            raise ValueError(f"model_pricing_missing:{route}")
        outputs[requested] = {}
        for arm_name, arm in arms.items():
            outputs[requested][arm_name] = [None] * len(arm["states"])

        arm_start = 0
        while arm_start < len(arms):
            arm_name = list(arms)[arm_start]
            arm = arms[arm_name]
            question = arm["questions"]
            question_hash = hashlib.sha256(json.dumps(question).encode()).hexdigest()
            states = arm["states"]
            start = 0
            route_changed = False
            while start < len(states):
                indices = [
                    index
                    for index in range(start, min(start + 8, len(states)))
                    if (
                        requested,
                        route,
                        arm_name,
                        index,
                        question_hash,
                    )
                    not in completed
                ]
                if not indices:
                    start += 8
                    continue
                pricing = catalog[route]["pricing"]
                reserve = sum(
                    (
                        len(
                            json.dumps(
                                {"state": states[index], "questions": question}
                            ).encode()
                        )
                        + 1024
                    )
                    * float(pricing.get("prompt", 0))
                    + 1024 * float(pricing.get("completion", 0))
                    + float(pricing.get("request", 0))
                    for index in indices
                )
                if total_spend + reserve > CEILING_USD:
                    raise ValueError(
                        f"spend_reservation:{total_spend}+{reserve}>{CEILING_USD}"
                    )
                releases: list[str] = []
                answers, spent = await decide_batch(
                    [states[index] for index in indices],
                    question,
                    model=route,
                    service="standard-names",
                    concurrency=8,
                    budget_seconds=180,
                    reported=releases,
                )
                total_spend += spent
                rate_limited = False
                for index, answer in zip(indices, answers, strict=True):
                    request_hash = hashlib.sha256(
                        json.dumps(
                            {"state": states[index], "questions": question}
                        ).encode()
                    ).hexdigest()
                    state_hash = hashlib.sha256(
                        json.dumps(states[index]).encode()
                    ).hexdigest()
                    event = observed.get((route, request_hash), {})
                    payload = event.get("payload", {})
                    response_answers = payload.get("answers", {})
                    refusal = any(
                        isinstance(value, dict) and value.get("type") == "refusal"
                        for value in response_answers.values()
                    )
                    if answer is None:
                        if (
                            event.get("status") == 429
                            and requested == MODELS[0]
                            and route == requested
                        ):
                            rate_limited = True
                            continue
                        if refusal:
                            value = None
                            charge = float(payload.get("usage", {}).get("cost", 0.0))
                            total_spend += charge
                        else:
                            failures.append(
                                f"unobserved_answer:{requested}:{arm_name}:{index}"
                            )
                            continue
                    else:
                        value = _answers_to_probability(answer[0], question)
                        charge = float(answer[1])
                    receipt = {
                        "requested_model": requested,
                        "route": route,
                        "served_model": payload.get("model", route),
                        "arm": arm_name,
                        "index": index,
                        "name": arms[arm_name]["names"][index],
                        "state_sha256": state_hash,
                        "request_sha256": request_hash,
                        "question_sha256": question_hash,
                        "answers": response_answers
                        if refusal
                        else (answer[0] if answer else None),
                        "probability": value,
                        "refusal": refusal,
                        "usd": charge,
                        "response_id": payload.get("id"),
                        "released_models": releases,
                        "utc": datetime.now(UTC).isoformat(),
                    }
                    save(receipt)
                    outputs[requested][arm_name][index] = value
                print(
                    f"batch {requested} {arm_name} {start}: {sum(value is not None for value in answers)}/{len(indices)} spend={total_spend:.6f}",
                    flush=True,
                )
                if rate_limited:
                    route = FALLBACK
                    if not catalog.get(route, {}).get("pricing"):
                        raise ValueError(f"fallback_model_not_priced:{route}")
                    route_changed = True
                    break
                if failures:
                    raise ValueError(";".join(failures))
                start += 8
            if route_changed:
                arm_start = 0
                continue
            arm_start += 1
    decision_transport._apost_decisions = original_post

    # Read the active route for each model after a possible provider fallback.
    for requested in MODELS:
        active_route = (
            FALLBACK
            if any(
                row["requested_model"] == requested and row["route"] == FALLBACK
                for row in receipts
            )
            else requested
        )
        for arm_name, arm in arms.items():
            for index in range(len(arm["states"])):
                question_hash = hashlib.sha256(
                    json.dumps(arm["questions"]).encode()
                ).hexdigest()
                row = completed.get(
                    (requested, active_route, arm_name, index, question_hash)
                )
                if row is not None:
                    outputs[requested][arm_name][index] = row["probability"]
    return (
        outputs,
        total_spend,
        {
            "routes": {
                requested: FALLBACK
                if any(
                    row["requested_model"] == requested and row["route"] == FALLBACK
                    for row in receipts
                )
                else requested
                for requested in MODELS
            }
        },
    )


def _select_trimmed_arm(results: dict[str, Any]) -> dict[str, Any]:
    def area(model: str, arm: str) -> float:
        value = results[model][arm]
        return float(value["auc"]["value"] if isinstance(value, dict) else value)

    mean_area = {
        arm: float(np.mean([area(model, arm) for model in MODELS]))
        for arm in ("B", "C", "D")
    }
    selected = max(
        ("B", "C", "D"), key=lambda arm: (mean_area[arm], -("B", "C", "D").index(arm))
    )
    return {
        "selected_arm": selected,
        "selection_metric": "macro mean detection-curve area across the three models",
        "macro_auc": mean_area,
    }


def analyze(
    data: dict[str, Any],
    probabilities: dict[str, dict[str, list[float | None]]],
    placement: dict[str, Any],
    spend: float,
    routes: dict[str, Any],
    examples: dict[str, list[dict[str, str]]],
    sibling_coverage: dict[str, Any],
    constructed_audit: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for model_index, model in enumerate(MODELS):
        result[model] = {}
        for arm_index, arm in enumerate(ALL_ARMS):
            values = (
                data["baseline"][model] if arm == "A" else probabilities[model][arm]
            )
            bootstrap_seed = (
                20261205 if arm == "A" else 20261210 + model_index * 10 + arm_index
            )
            result[model][arm] = score(data["samples"], values, bootstrap_seed)
        for arm_index, arm in enumerate(ALL_ARMS):
            result[model][arm]["gain_over_a"] = paired_gain(
                data["samples"],
                data["baseline"][model],
                data["baseline"][model] if arm == "A" else probabilities[model][arm],
                20261300 + model_index * 10 + arm_index,
            )
        result[model]["D_shuffled"] = score(
            data["samples"], probabilities[model]["D_shuffled"], 20261400 + model_index
        )
    selection = _select_trimmed_arm(result)
    for model in MODELS:
        result[model]["E"]["selected_question_arm"] = selection["selected_arm"]
    control = negative_control_summary(result, data["samples"])
    return {
        "status": "complete",
        "rules_version": rules_version(),
        "scored_names": len(data["samples"]),
        "samples": data["samples"],
        "excluded_edge_cases": data["excluded"],
        "models": result,
        "models_order": list(MODELS),
        "arms_order": list(ALL_ARMS),
        "arm_a_reference": {
            "source": "saved probabilities from the decision-model bake-off",
            "question_unchanged": True,
            "reference_spend_usd": data["bakeoff"]["spend"]["usd"],
        },
        "trimmed_arm_selection": selection,
        "negative_control": control,
        "sibling_context_coverage": sibling_coverage,
        "examples": examples,
        "constructed_example_validation": constructed_audit,
        "example_overlap_scored_names": [],
        "example_policy": "recorded examples come from ruled verdicts, reader controls, and string-reader breaks without hand labels; constructed examples are explicitly marked and checked against the live snapshot and scored set",
        "probability_combination": "noisy-or: 1 - product(1 - p_rule), interpreting separate rule probabilities as conditionally independent",
        "threshold_selection": "maximize calibration detection with false alarms at most 10 percent; ties prefer fewer false alarms then a higher threshold; transfer unchanged to the other two seeds",
        "bootstrap": "AUC: 2,000 resamples within seed and hand class; gain: 2,000 paired resamples of the same rows; rates: Wilson 95 percent intervals",
        "inputs": data["inputs"],
        "placement": placement,
        "spend": {
            "usd": spend,
            "ceiling_usd": CEILING_USD,
            "source": "durable decision receipts plus endpoint usage cost for refusals",
        },
        "routes": routes["routes"],
        "miss_names": list(MISS_NAMES),
    }


def check(report: dict[str, Any]) -> list[str]:
    failures = []
    if report.get("status") != "complete":
        failures.append("complete_measurement")
    if report.get("scored_names") != 292 or len(report.get("samples", [])) != 292:
        failures.append("scored_population")
    if report.get("spend", {}).get("usd", math.inf) > CEILING_USD:
        failures.append("spend_ceiling")
    if set(report.get("models", {})) != set(MODELS):
        failures.append("three_models")
    if report.get("placement", {}).get("partition") != "all_debug":
        failures.append("all_debug_placement")
    names = {row["name"] for row in report.get("samples", [])}
    examples = report.get("examples", {})
    example_names = {
        name
        for entries in examples.values()
        for entry in entries
        for name in {
            entry["name"],
            *entry.get("names", []),
            *([entry["paired_name"]] if entry.get("paired_name") else []),
        }
    }
    overlap = sorted(example_names & names)
    if overlap:
        failures.append("example_overlap_scored_names")
    if report.get("example_overlap_scored_names"):
        failures.append("example_overlap_scored_names")
    allowed_sources = {
        "ruled_verdicts",
        "reader_controls",
        "unlabelled_string_reader_break",
        "constructed_example",
    }
    if any(
        entry.get("source") not in allowed_sources
        for entries in examples.values()
        for entry in entries
    ):
        failures.append("example_source")
    constructed = [
        entry
        for entries in examples.values()
        for entry in entries
        if entry.get("constructed")
    ]
    constructed_names = {
        name
        for entry in constructed
        for name in {
            entry["name"],
            *entry.get("names", []),
            *([entry["paired_name"]] if entry.get("paired_name") else []),
        }
    }
    audit = report.get("constructed_example_validation", {})
    if (
        audit.get("snapshot_sha256")
        != report.get("inputs", {}).get("snapshot", {}).get("sha256")
        or audit.get("live_name_overlap")
        or audit.get("scored_name_overlap")
        or sorted(constructed_names) != audit.get("names_checked")
        or any(count > 3 for count in audit.get("count_by_rule", {}).values())
    ):
        failures.append("constructed_example_overlap_check")
    for rule in (f"NR-{number}" for number in range(1, 8)):
        entries = examples.get(rule, [])
        if not any(entry.get("verdict") == "conforms" for entry in entries):
            failures.append(f"conforming_example:{rule}")
        if not any(entry.get("verdict") == "breaks" for entry in entries):
            failures.append(f"breaking_example:{rule}")
    for model in MODELS:
        model_results = report.get("models", {}).get(model, {})
        for arm in ALL_ARMS:
            arm_result = model_results.get(arm, {})
            if len(arm_result.get("probabilities", [])) != 292:
                failures.append(f"complete_probabilities:{model}:{arm}")
            missing = [
                row["name"]
                for row, value in zip(
                    report.get("samples", []),
                    arm_result.get("probabilities", []),
                    strict=False,
                )
                if value is None
            ]
            if missing != arm_result.get("refusals"):
                failures.append(f"refusal_receipt:{model}:{arm}")
            if len(arm_result.get("rotations", [])) != 3:
                failures.append(f"three_rotations:{model}:{arm}")
            for rotation in arm_result.get("rotations", []):
                if not rotation.get("held_out"):
                    failures.append(f"held_out_rates:{model}:{arm}")
            if (
                arm != "A"
                and len(
                    arm_result.get("gain_over_a", {}).get("paired_bootstrap_95", [])
                )
                != 2
            ):
                failures.append(f"paired_gain:{model}:{arm}")
        shuffled = model_results.get("D_shuffled", {})
        if len(shuffled.get("probabilities", [])) != 292:
            failures.append(f"shuffled_control:{model}")
    control = report.get("negative_control", {})
    if control.get("most_gain_lost") is not True:
        failures.append("shuffled_siblings_did_not_remove_most_gain")
    if report.get("spend", {}).get("usd", math.inf) < 0:
        failures.append("spend_receipt")
    return sorted(set(failures))


def _fmt_area(value: dict[str, Any]) -> str:
    return f"{value['value']:.3f} [{value['bootstrap_95'][0]:.3f}, {value['bootstrap_95'][1]:.3f}]"


def _fmt_rate(value: dict[str, Any] | None) -> str:
    if value is None or value["rate"] is None:
        return "unavailable"
    low, high = value["wilson_95"]
    return (
        f"{value['count']}/{value['total']} ({value['rate']:.1%}; {low:.1%}–{high:.1%})"
    )


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(report: dict[str, Any]) -> str:
    names = {row["name"] for row in report["samples"]}
    rows = []
    held_rows = []
    miss_rows = []
    for model in MODELS:
        for arm in ALL_ARMS:
            value = report["models"][model][arm]
            gain = value.get("gain_over_a")
            gain_text = (
                "reference"
                if gain is None
                else f"{gain['value']:+.3f} [{gain['paired_bootstrap_95'][0]:+.3f}, {gain['paired_bootstrap_95'][1]:+.3f}]"
            )
            rows.append(
                [
                    escape(model),
                    arm,
                    _fmt_area(value["auc"]),
                    gain_text,
                    str(len(value["refusals"])),
                ]
            )
            for rotation in value["rotations"]:
                held = rotation["held_out"]
                held_rows.append(
                    [
                        escape(model),
                        arm,
                        str(rotation["calibration_seed"]),
                        _fmt_rate(held["detection"] if held else None),
                        _fmt_rate(held["false_alarm"] if held else None),
                    ]
                )
            miss_flags = value["pooled_at_most_10pct"]["misses_flagged"]
            miss_rows.extend(
                [
                    escape(model),
                    arm,
                    escape(name),
                    "caught" if miss_flags.get(name) else "missed",
                ]
                for name in MISS_NAMES
            )
    gap_rows = [
        [escape(gap["name"]), escape(gap["rule"]), escape(gap["gap"])]
        for gap in report.get("rule_text_gaps", [])
    ]
    control = report["negative_control"]
    examples_rows = []
    for rule, entries in report["examples"].items():
        for entry in entries:
            examples_rows.append(
                [
                    escape(rule),
                    escape(entry["verdict"]),
                    escape(
                        entry["name"]
                        + (
                            " / " + entry["paired_name"]
                            if entry.get("paired_name")
                            else ""
                        )
                    ),
                    escape(
                        f"{entry['source']} (rules {entry['source_rules_version']})"
                    ),
                    escape(entry.get("context", entry.get("definition", ""))),
                ]
            )
    for rule in report.get("example_omissions", []):
        examples_rows.append(
            [escape(rule), "unavailable", "No eligible breaking example", "none", ""]
        )
    if not examples_rows:
        examples_rows.append(["—", "—", "No eligible examples", "—", ""])
    if control["macro_d_gain_over_c"] <= 0:
        shuffled_summary = (
            f"Arm D averaged {control['macro_d_gain_over_c']:+.3f} area versus C, "
            "so there was no positive macro gain to lose. Replacing sibling sets "
            f"changed D area by {control['macro_gain_lost_after_shuffle']:+.3f} "
            "(D minus shuffled D; a negative value means shuffled D scored higher). "
            f"The stated criterion is met: <strong>{'yes' if control['most_gain_lost'] else 'no'}</strong>."
        )
    else:
        gain_text = (
            "not defined"
            if control["fraction_of_gain_lost"] is None
            else f"{control['fraction_of_gain_lost']:.1%} [{control['fraction_lost_bootstrap_95'][0]:.1%}, {control['fraction_lost_bootstrap_95'][1]:.1%}]"
        )
        shuffled_summary = (
            f"Arm D gain over C averaged {control['macro_d_gain_over_c']:+.3f} area; "
            "replacing each available sibling set with another family’s set removed "
            f"{control['macro_gain_lost_after_shuffle']:+.3f}, or {gain_text} of the gain. "
            f"The stated criterion is met: <strong>{'yes' if control['most_gain_lost'] else 'no'}</strong>."
        )
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<meta name="docs-project" content="imas-codex">',
            '<meta name="reckon-type" content="evidence">',
            "<title>Name-reading question shape</title>",
            '<link rel="stylesheet" href="/_shared/foundation.css">',
            '<link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>',
            "<h1>Name-reading question shape</h1>",
            f"<p>{report['scored_names']} names from the bake-off hand reads at rules {escape(report['rules_version'])}; three seed rotations. New measurement spend USD {report['spend']['usd']:.6f} of USD {report['spend']['ceiling_usd']:.2f}. Arm A reuses the saved bake-off probabilities at an earlier spend of USD {report['arm_a_reference']['reference_spend_usd']:.6f}. Calls ran on {escape(str(report['placement'].get('partition')))} (job {escape(str(report['placement'].get('job')))}).</p>",
            '<figure><img src="/imas-codex/figures/names-follow-the-rules/name-reading-question-shape/area.svg" alt="Detection-curve area per question arm and model with bootstrap intervals"><figcaption>Area per question shape and decision model. Area intervals use resampling within seed and hand class; gain intervals use paired draws of the same rows. The pooled held-out threshold rotation and the eight named misses are tabulated below.</figcaption></figure>',
            "<h2>Area and paired gain over the reference</h2>",
            "<p>Area is the primary ranking measure. Each gain uses the same resampled names for arm A and the candidate; an interval spanning zero is compatible with no gain. Arm E uses the question structure with the highest macro mean area across B–D, then trims the state to the name, unit, definition and source descriptions. This selection uses these labels and is descriptive.</p>",
            _table(
                [
                    "Model",
                    "Arm",
                    "Area [95% interval]",
                    "Paired gain over A [95% interval]",
                    "Refusals",
                ],
                rows,
            ),
            "<h2>Held-out threshold rotations</h2>",
            "<p>For each seed in turn, the threshold maximizes detection on that seed while false alarms remain at or below 10%, then transfers unchanged to the other two seeds. Rate intervals are Wilson 95% intervals.</p>",
            _table(
                [
                    "Model",
                    "Arm",
                    "Calibration seed",
                    "Held-out detection [Wilson 95%]",
                    "Held-out false alarms [Wilson 95%]",
                ],
                held_rows,
            ),
            "<h2>Eight reference misses</h2>",
            "<p>These flags use each arm’s pooled threshold selected with a 10% false-alarm ceiling.</p>",
            _table(["Model", "Arm", "Named miss", "Pooled result"], miss_rows),
            "<h2>Rule wording questions from misses</h2>",
            "<p>These missed names raise wording questions for the lead; this measurement does not settle them and leaves the rules unchanged.</p>",
            _table(["Name", "Rule", "Gap to review"], gap_rows),
            "<h2>Sibling-context negative control</h2>",
            f"<p>{shuffled_summary} Sibling context was available for {report['sibling_context_coverage']['with_siblings']} of {report['sibling_context_coverage']['scored_names']} names across {report['sibling_context_coverage']['usable_families']} families.</p>",
            _table(
                [
                    "Model",
                    "C area",
                    "D area",
                    "Shuffled D area",
                    "D gain over C",
                    "Gain removed",
                    "Fraction removed",
                ],
                [
                    [
                        escape(model),
                        f"{item['arm_c_auc']:.3f}",
                        f"{item['arm_d_auc']:.3f}",
                        f"{item['shuffled_sibling_auc']:.3f}",
                        f"{item['d_gain_over_c']:+.3f}",
                        f"{item['gain_lost_after_shuffle']:+.3f}",
                        "—"
                        if item["fraction_of_gain_lost"] is None
                        else f"{item['fraction_of_gain_lost']:.1%}",
                    ]
                    for model, item in control["per_model"].items()
                ],
            ),
            "<h2>Arm C example provenance</h2>",
            f"<p>{len(names)} scored names are excluded from the example set; the check rejects any overlap. Recorded entries come from ruled verdicts, reader controls, and unlabelled string-reader breaks, and show their source rules version. Constructed entries are marked and checked against all {len(report['constructed_example_validation']['names_checked'])} names from the live snapshot and scored set; the family-parent example serves NR-4, and the duplicate pair serves NR-7.</p>",
            _table(
                ["Rule", "Verdict", "Name or pair", "Source", "Description"],
                examples_rows,
            ),
            "<h2>Measurement method</h2>",
            f"<p>Arm A uses the bake-off’s original single question and its saved per-name probabilities. Arm B asks one question per rule and combines them with noisy-or, treating rule-level probabilities as conditionally independent. Arm C adds the recorded examples shown above. Arm D adds direct family siblings from the live snapshot. Arm E uses the selected B–D question wording with a trimmed state. The negative control substitutes another family’s siblings. The snapshot digest is {escape(report['inputs']['snapshot']['sha256'])}; spend is from durable endpoint receipts.</p>",
            "</main></body></html>\n",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        failures = check(json.loads(args.check.read_text()))
        for failure in failures:
            print(f"FAILED: {failure}")
        print("CHECK " + ("FAILED" if failures else "PASSED"))
        return int(bool(failures))
    if args.run is None:
        parser.error("--run is required for measurement")
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING)
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    examples = build_example_sets(data)
    constructed_audit = constructed_example_audit(data)
    missing = [
        rule["id"]
        for rule in data["rules"]
        if not any(item["verdict"] == "breaks" for item in examples[rule["id"]])
    ]
    if missing:
        raise ValueError("no_breaking_examples:" + ",".join(missing))
    siblings, shuffled, coverage = sibling_contexts(data["records"], data["samples"])
    states = build_states(data, siblings, shuffled)
    common_questions = reference_question_text()
    example_questions = _rule_questions(data["rules"], examples)
    treatment_questions = {
        "B": _rule_questions(data["rules"]),
        "C": example_questions,
        "D": example_questions,
    }
    arms = {
        "B": {
            "questions": treatment_questions["B"],
            "states": states["B"],
            "names": [row["name"] for row in data["samples"]],
        },
        "C": {
            "questions": treatment_questions["C"],
            "states": states["C"],
            "names": [row["name"] for row in data["samples"]],
        },
        "D": {
            "questions": treatment_questions["D"],
            "states": states["D"],
            "names": [row["name"] for row in data["samples"]],
        },
        "D_shuffled": {
            "questions": treatment_questions["D"],
            "states": states["D_shuffled"],
            "names": [row["name"] for row in data["samples"]],
        },
    }
    request_path = run / "requests.json"
    request_document = {
        "questions": {"A": common_questions, **treatment_questions},
        "states": {arm: value["states"] for arm, value in arms.items()},
        "sample_names": [row["name"] for row in data["samples"]],
        "examples": examples,
        "constructed_example_validation": constructed_audit,
        "sibling_context_coverage": coverage,
    }
    if request_path.exists():
        saved = json.loads(request_path.read_text())
        for key in (
            "sample_names",
            "examples",
            "constructed_example_validation",
            "sibling_context_coverage",
        ):
            if saved.get(key) != request_document[key]:
                raise ValueError(f"saved_requests_differ:{key}")
        for arm, question in request_document["questions"].items():
            if saved.get("questions", {}).get(arm) != question:
                raise ValueError(f"saved_requests_differ:question:{arm}")
        for arm, state in request_document["states"].items():
            if saved.get("states", {}).get(arm) != state:
                raise ValueError(f"saved_requests_differ:state:{arm}")
    else:
        write_json(request_path, request_document)
    print(
        f"INPUTS {len(data['samples'])} scored; rules={rules_version()}; snapshot={SNAPSHOT_DIGEST}; host={socket.gethostname()}; job={os.environ.get('SLURM_JOB_ID')}; partition={os.environ.get('SLURM_JOB_PARTITION')}",
        flush=True,
    )
    probabilities, spend, routes = asyncio.run(collect(run, arms))

    preliminary = {
        model: {
            arm: score(
                data["samples"],
                probabilities[model][arm],
                20261500 + model_index * 10 + arm_index,
            )["auc"]["value"]
            for arm_index, arm in enumerate(("B", "C", "D"))
        }
        for model_index, model in enumerate(MODELS)
    }
    preliminary_selection = _select_trimmed_arm(preliminary)
    selected_question = treatment_questions[preliminary_selection["selected_arm"]]
    trimmed_arm = {
        "E": {
            "questions": selected_question,
            "states": states["E"],
            "names": [row["name"] for row in data["samples"]],
        }
    }
    saved_request = json.loads(request_path.read_text())
    saved_request["trimmed_question_selection"] = preliminary_selection
    saved_request["questions"]["E"] = selected_question
    saved_request["states"]["E"] = states["E"]
    write_json(request_path, saved_request)
    trimmed_probabilities, trimmed_spend, trimmed_routes = asyncio.run(
        collect(run, trimmed_arm)
    )
    spend = trimmed_spend
    for model in MODELS:
        probabilities[model]["E"] = trimmed_probabilities[model]["E"]
    routes["routes"] = {
        model: FALLBACK
        if FALLBACK in {routes["routes"][model], trimmed_routes["routes"][model]}
        else model
        for model in MODELS
    }
    for model in MODELS:
        probabilities[model]["A"] = data["baseline"][model]
    placement = {
        "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    report = analyze(
        data,
        probabilities,
        placement,
        spend,
        routes,
        examples,
        coverage,
        constructed_audit,
    )
    report["trimmed_arm_selection"] = preliminary_selection
    report["example_omissions"] = missing
    report["model_routing"] = routes["routes"]
    report["rule_text_gaps"] = list(RULE_TEXT_GAPS)
    report["sibling_replacement"] = (
        "cyclic next-family derangement over snapshot child groups; each included sibling set excludes the scored name"
    )
    write_json(REPORT_PATH, report)
    HTML_PATH.write_text(render_html(report))
    print(
        f"MEASURED {len(MODELS)} models; spend={spend:.6f}; shuffled_gain_fraction={report['negative_control']['fraction_of_gain_lost']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
