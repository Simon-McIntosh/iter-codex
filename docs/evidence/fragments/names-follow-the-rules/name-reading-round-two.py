"""Measure the unchanged single-question reader with the current naming rules."""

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
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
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
REPORT_PATH = FRAGMENTS / "name-reading-round-two.json"
HTML_PATH = FRAGMENTS / "name-reading-round-two.html"
FIGURE_DIR = ROOT / "docs/figures/names-follow-the-rules/name-reading-round-two"
FIGURE_PATH = FIGURE_DIR / "area-and-gain.svg"
BAKEOFF_PATH = FRAGMENTS / "decision-model-bakeoff.json"
SHAPE_PATH = FRAGMENTS / "name-reading-question-shape.json"
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_DIGEST = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
MODELS = (
    "perplexity/pplx-decider-v1.3:free",
    "perplexity/pplx-decider-v1.2",
    "nace-ai/drex-max",
    "microsoft/microsoft-decision-1.1",
)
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
BOOTSTRAPS = 2000
CEILING_USD = 10.0
RATE_Z = 1.959963984540054
BATCH_SIZE = 8


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )


def next_minor_version(version: str) -> str:
    major, minor = version.split(".", maxsplit=1)
    return f"{major}.{int(minor) + 1}"


def load_inputs() -> dict[str, Any]:
    if sha256_file(SNAPSHOT) != SNAPSHOT_DIGEST:
        raise ValueError("snapshot_digest")
    records = {
        row["sn_id"]: row
        for row in (json.loads(line) for line in SNAPSHOT.read_text().splitlines())
    }
    bakeoff = json.loads(BAKEOFF_PATH.read_text(encoding="utf-8"))
    shape = json.loads(SHAPE_PATH.read_text(encoding="utf-8"))
    samples = bakeoff["samples"]
    if len(samples) != 292 or shape.get("samples") != samples:
        raise ValueError("labels_changed")
    if sorted({row["seed"] for row in samples}) != [20261202, 20261203, 20261204]:
        raise ValueError("seed_rotations")
    if any(row["name"] not in records for row in samples):
        raise ValueError("scored_name_missing_from_snapshot")
    if set(MISS_NAMES) - {row["name"] for row in samples}:
        raise ValueError("named_miss_missing_from_scored_population")
    reference_version = str(bakeoff.get("rules_version") or "")
    if not reference_version or shape.get("rules_version") != reference_version:
        raise ValueError("reference_rules_version")

    instructions = bakeoff["question"]["breaks"]["instructions"]
    marker = "\n\nRules version:"
    if marker not in instructions:
        raise ValueError("reference_question_missing_rules_text")
    question_prefix, old_rules_text = instructions.split(marker, maxsplit=1)
    old_rules_text = "Rules version:" + old_rules_text
    if not old_rules_text.startswith(f"Rules version: {reference_version}\n"):
        raise ValueError("reference_rules_text_version")
    current_text = reading_rules_text()
    expected_version = next_minor_version(reference_version)
    if rules_version() != expected_version or not current_text.startswith(
        f"Rules version: {expected_version}\n"
    ):
        raise ValueError("current_rules_version")
    question = {
        "breaks": {
            "type": "noul",
            "instructions": question_prefix + "\n\n" + current_text,
        }
    }

    ranked = sorted(
        bakeoff["models"],
        key=lambda model: bakeoff["models"][model]["auc"]["value"],
        reverse=True,
    )
    top_three = ranked[:3]
    if top_three != [MODELS[0], MODELS[2], MODELS[3]]:
        raise ValueError("top_three_reference_changed")
    baseline: dict[str, list[float | None]] = {}
    for model in (MODELS[0], MODELS[2], MODELS[3]):
        values = shape["models"][model]["A"]["probabilities"]
        if len(values) != len(samples):
            raise ValueError("round_one_reference_probabilities:" + model)
        baseline[model] = values
        if values != bakeoff["models"][model]["probabilities"]:
            raise ValueError("round_one_reference_mismatch:" + model)

    return {
        "records": records,
        "samples": samples,
        "bakeoff": bakeoff,
        "shape": shape,
        "baseline": baseline,
        "top_three": top_three,
        "question_prefix": question_prefix,
        "question": question,
        "rules_text": current_text,
        "baseline_rules_version": reference_version,
        "old_rules_text": old_rules_text,
        "inputs": {
            "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_DIGEST},
            "bakeoff": {
                "path": str(BAKEOFF_PATH.relative_to(ROOT)),
                "sha256": sha256_file(BAKEOFF_PATH),
            },
            "round_one": {
                "path": str(SHAPE_PATH.relative_to(ROOT)),
                "sha256": sha256_file(SHAPE_PATH),
            },
            "rules_file": {
                "path": "iter_codex/llm/config/sn_composition_rules.yaml",
                "sha256": sha256_file(
                    ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
                ),
            },
        },
    }


def strata(samples: list[dict[str, Any]]) -> list[np.ndarray]:
    return [
        np.array(
            [
                index
                for index, row in enumerate(samples)
                if row["seed"] == seed and row["broken"] == label
            ],
            dtype=int,
        )
        for seed in sorted({row["seed"] for row in samples})
        for label in (0, 1)
    ]


def sampled_indices(rng: np.random.Generator, groups: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [rng.choice(group, len(group), replace=True) for group in groups]
    )


def curve(labels: np.ndarray, probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    available = probability >= 0
    positive = int((labels[available] == 1).sum())
    negative = int((labels[available] == 0).sum())
    total_positive = int((labels == 1).sum())
    total_negative = int((labels == 0).sum())
    if positive == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])
    if negative == 0:
        maximum = positive / total_positive
        return np.array([0.0, 0.0, 1.0]), np.array([0.0, maximum, maximum])
    false_alarm, detection, _ = roc_curve(labels[available], probability[available])
    false_alarm *= negative / total_negative
    detection *= positive / total_positive
    if false_alarm[-1] < 1:
        false_alarm = np.append(false_alarm, 1.0)
        detection = np.append(detection, detection[-1])
    return false_alarm, detection


def probability_array(values: list[float | None]) -> np.ndarray:
    return np.array([float(value) if value is not None else -1.0 for value in values])


def area_summary(
    labels: np.ndarray,
    probability: np.ndarray,
    samples: list[dict[str, Any]],
    seed: int,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    false_alarm, detection = curve(labels, probability)
    rng = np.random.default_rng(seed)
    groups = strata(samples)
    values = []
    for _ in range(BOOTSTRAPS):
        indices = sampled_indices(rng, groups)
        x, y = curve(labels[indices], probability[indices])
        values.append(float(auc(x, y)))
    return (
        {
            "value": float(auc(false_alarm, detection)),
            "bootstrap_95": np.quantile(values, [0.025, 0.975]).tolist(),
            "replicates": BOOTSTRAPS,
            "resampling": "within seed and hand-read class",
        },
        (false_alarm, detection),
    )


def wilson(success: int, count: int) -> dict[str, Any]:
    if not count:
        return {"count": int(success), "total": 0, "rate": None, "wilson_95": [0, 1]}
    rate = success / count
    scale = 1 + RATE_Z * RATE_Z / count
    centre = (rate + RATE_Z * RATE_Z / (2 * count)) / scale
    half = (
        RATE_Z
        * math.sqrt(rate * (1 - rate) / count + RATE_Z * RATE_Z / (4 * count * count))
        / scale
    )
    return {
        "count": int(success),
        "total": int(count),
        "rate": rate,
        "wilson_95": [max(0.0, centre - half), min(1.0, centre + half)],
    }


def rate_pair(labels: np.ndarray, flags: np.ndarray) -> dict[str, Any]:
    broken = labels == 1
    return {
        "detection": wilson(int(flags[broken].sum()), int(broken.sum())),
        "false_alarm": wilson(int(flags[~broken].sum()), int((~broken).sum())),
    }


def threshold(labels: np.ndarray, probability: np.ndarray) -> float | None:
    candidates = [math.nextafter(1.0, math.inf)] + sorted(
        {float(value) for value in probability if value >= 0}, reverse=True
    )
    conforming = labels == 0
    broken = labels == 1
    choices = []
    for value in candidates:
        flags = probability >= value
        false_alarms = int(flags[conforming].sum())
        if false_alarms <= math.floor(0.1 * int(conforming.sum())):
            choices.append((int(flags[broken].sum()), -false_alarms, value))
    return float(max(choices)[2]) if choices else None


def score(
    samples: list[dict[str, Any]], values: list[float | None], bootstrap_seed: int
) -> dict[str, Any]:
    labels = np.array([row["broken"] for row in samples], dtype=int)
    probability = probability_array(values)
    area, (false_alarm, detection) = area_summary(
        labels, probability, samples, bootstrap_seed
    )
    rotations = []
    for seed in sorted({row["seed"] for row in samples}):
        calibration = np.array([row["seed"] == seed for row in samples])
        value = threshold(labels[calibration], probability[calibration])
        if value is None:
            held_out = None
        else:
            flags = probability >= value
            held_out = rate_pair(labels[~calibration], flags[~calibration])
        rotations.append(
            {
                "calibration_seed": seed,
                "test_seeds": sorted(
                    {row["seed"] for row in samples if row["seed"] != seed}
                ),
                "threshold": value,
                "held_out": held_out,
            }
        )
    pooled_threshold = threshold(labels, probability)
    if pooled_threshold is None:
        pooled = None
        caught = dict.fromkeys(MISS_NAMES)
    else:
        flags = probability >= pooled_threshold
        pooled = rate_pair(labels, flags)
        lookup = {row["name"]: index for index, row in enumerate(samples)}
        caught = {name: bool(flags[lookup[name]]) for name in MISS_NAMES}
    return {
        "scored_names": len(samples),
        "area": area,
        "curve": {"false_alarm": false_alarm.tolist(), "detection": detection.tolist()},
        "probabilities": values,
        "refusals": [
            row["name"]
            for row, value in zip(samples, values, strict=True)
            if value is None
        ],
        "rotations": rotations,
        "pooled_threshold": pooled_threshold,
        "pooled_rates": pooled,
        "misses_caught": caught,
    }


def paired_gain(
    samples: list[dict[str, Any]],
    reference: list[float | None],
    candidate: list[float | None],
    seed: int,
) -> dict[str, Any]:
    labels = np.array([row["broken"] for row in samples], dtype=int)
    reference_values = probability_array(reference)
    candidate_values = probability_array(candidate)
    rng = np.random.default_rng(seed)
    groups = strata(samples)
    differences = []
    for _ in range(BOOTSTRAPS):
        indices = sampled_indices(rng, groups)
        ref_x, ref_y = curve(labels[indices], reference_values[indices])
        can_x, can_y = curve(labels[indices], candidate_values[indices])
        differences.append(float(auc(can_x, can_y) - auc(ref_x, ref_y)))
    ref_x, ref_y = curve(labels, reference_values)
    can_x, can_y = curve(labels, candidate_values)
    return {
        "value": float(auc(can_x, can_y) - auc(ref_x, ref_y)),
        "paired_bootstrap_95": np.quantile(differences, [0.025, 0.975]).tolist(),
        "replicates": BOOTSTRAPS,
        "resampling": "same rows within seed and hand-read class for both versions",
    }


def answer_probability(
    answer: dict[str, Any] | None, question: dict[str, Any]
) -> float | None:
    if answer is None:
        return None
    values = [
        answer[key].get("noul")
        for key in question
        if isinstance(answer.get(key), dict)
        and isinstance(answer[key].get("noul"), int | float)
    ]
    if len(values) != len(question):
        return None
    value = float(values[0])
    if not 0 <= value <= 1:
        return None
    return value


async def collect(
    run: Path,
    jobs: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    total_spend: float,
) -> tuple[dict[tuple[str, str], list[float | None]], float, dict[str, Any]]:
    original_post = decision_transport._apost_decisions
    observed: dict[tuple[str, str], dict[str, Any]] = {}
    response_path = run / "endpoint-responses.jsonl"

    async def observed_post(headers: Any, body: dict[str, Any], timeout: Any) -> Any:
        response = await original_post(headers, body, timeout)
        try:
            payload = response.json()
        except ValueError:
            payload = {"unreadable_body": response.text[:1000]}
        request_hash = sha256_bytes(
            json.dumps(
                {"state": body["state"], "questions": body["questions"]},
                sort_keys=True,
            ).encode()
        )
        observed[body["model"], request_hash] = {
            "status": response.status_code,
            "payload": payload,
        }
        with response_path.open("a", encoding="utf-8") as handle:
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
    receipts_path = run / "decision-receipts.jsonl"
    receipts = (
        [json.loads(line) for line in receipts_path.read_text().splitlines()]
        if receipts_path.exists()
        else []
    )
    completed = {
        (row["model"], row["rules_version"], row["index"], row["question_sha256"]): row
        for row in receipts
    }
    total_spend = sum(float(row["usd"]) for row in receipts)
    outputs: dict[tuple[str, str], list[float | None]] = {}
    catalog_response = httpx.get(
        "https://openrouter.ai/api/v1/models",
        params={"output_modalities": "decisions"},
        timeout=30,
    )
    catalog_response.raise_for_status()
    catalog = {row["id"]: row for row in catalog_response.json()["data"]}
    write_json(
        run / "model-catalog.json", {model: catalog.get(model) for model in MODELS}
    )
    failures: list[str] = []

    def save(row: dict[str, Any]) -> None:
        with receipts_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        receipts.append(row)
        completed[
            row["model"],
            row["rules_version"],
            row["index"],
            row["question_sha256"],
        ] = row

    try:
        for job in jobs:
            model = job["model"]
            version = job["rules_version"]
            question = job["question"]
            states = job["states"]
            question_hash = sha256_bytes(json.dumps(question, sort_keys=True).encode())
            outputs[model, version] = [None] * len(states)
            model_info = catalog.get(model)
            if model_info is None:
                raise ValueError("model_not_in_catalog:" + model)
            pricing = model_info.get("pricing") or {}
            if not pricing:
                raise ValueError("model_pricing_missing:" + model)

            for start in range(0, len(states), BATCH_SIZE):
                indices = [
                    index
                    for index in range(start, min(start + BATCH_SIZE, len(states)))
                    if (model, version, index, question_hash) not in completed
                ]
                if not indices:
                    continue
                reserve = 0.0
                for index in indices:
                    payload_size = len(
                        json.dumps(
                            {"state": states[index], "questions": question}
                        ).encode()
                    )
                    reserve += (payload_size * 2 + 8192) * float(
                        pricing.get("prompt", 0)
                    )
                    reserve += 2048 * float(pricing.get("completion", 0))
                    reserve += float(pricing.get("request", 0))
                if total_spend + reserve > CEILING_USD:
                    raise ValueError(
                        f"spend_reservation:{total_spend:.6f}+{reserve:.6f}>{CEILING_USD:.2f}"
                    )
                released: list[str] = []
                answers, reported_spend = await decide_batch(
                    [states[index] for index in indices],
                    question,
                    model=model,
                    service="standard-names",
                    concurrency=BATCH_SIZE,
                    budget_seconds=180,
                    reported=released,
                )
                total_spend += float(reported_spend)
                for index, answer in zip(indices, answers, strict=True):
                    request_hash = sha256_bytes(
                        json.dumps(
                            {"state": states[index], "questions": question},
                            sort_keys=True,
                        ).encode()
                    )
                    event = observed.get((model, request_hash), {})
                    payload = event.get("payload", {})
                    refusal = any(
                        isinstance(value, dict) and value.get("type") == "refusal"
                        for value in (payload.get("answers") or {}).values()
                    )
                    if answer is None and not refusal and event.get("status") != 429:
                        failures.append(f"unobserved_answer:{model}:{version}:{index}")
                        continue
                    value = answer_probability(answer[0], question) if answer else None
                    charge = (
                        float(answer[1])
                        if answer
                        else float(payload.get("usage", {}).get("cost", 0.0))
                    )
                    if answer is None:
                        total_spend += charge
                    receipt = {
                        "model": model,
                        "rules_version": version,
                        "index": index,
                        "name": samples[index]["name"],
                        "state_sha256": sha256_bytes(
                            json.dumps(states[index], sort_keys=True).encode()
                        ),
                        "question_sha256": question_hash,
                        "request_sha256": request_hash,
                        "probability": value,
                        "refusal": refusal,
                        "http_status": event.get("status"),
                        "usd": charge,
                        "response_id": payload.get("id"),
                        "released_models": released,
                        "utc": datetime.now(UTC).isoformat(),
                    }
                    save(receipt)
                    outputs[model, version][index] = value
                print(
                    f"batch {model} rules={version} offset={start} rows={len(indices)} spend={total_spend:.6f}",
                    flush=True,
                )
                if failures:
                    raise ValueError(";".join(failures))
    finally:
        decision_transport._apost_decisions = original_post

    for job in jobs:
        model = job["model"]
        version = job["rules_version"]
        question_hash = sha256_bytes(
            json.dumps(job["question"], sort_keys=True).encode()
        )
        for index in range(len(job["states"])):
            row = completed.get((model, version, index, question_hash))
            if row is not None:
                outputs[model, version][index] = row["probability"]
    return (
        outputs,
        total_spend,
        {"models": list(MODELS), "catalog_path": str(run / "model-catalog.json")},
    )


def create_report(
    inputs: dict[str, Any],
    measured: dict[tuple[str, str], list[float | None]],
    spend: float,
    placement: dict[str, Any],
) -> dict[str, Any]:
    samples = inputs["samples"]
    baseline = dict(inputs["baseline"])
    baseline_version = inputs["baseline_rules_version"]
    current_version = rules_version()
    if (MODELS[1], baseline_version) not in measured:
        raise ValueError("missing_matched_baseline:" + MODELS[1])
    baseline[MODELS[1]] = measured[MODELS[1], baseline_version]
    current = {model: measured[model, current_version] for model in MODELS}
    composite_current = [
        float(np.mean([current[model][index] for model in inputs["top_three"]]))
        if all(current[model][index] is not None for model in inputs["top_three"])
        else None
        for index in range(len(samples))
    ]
    composite_baseline = [
        float(np.mean([baseline[model][index] for model in inputs["top_three"]]))
        if all(baseline[model][index] is not None for model in inputs["top_three"])
        else None
        for index in range(len(samples))
    ]
    arms: dict[str, dict[str, Any]] = {}
    for index, model in enumerate(MODELS):
        arms[model] = {
            "models": [model],
            "rules_version": current_version,
            "baseline_rules_version": baseline_version,
            "baseline_source": (
                "matched query with the saved prior-version single question"
                if model == MODELS[1]
                else "round-one arm A probabilities"
            ),
            **score(samples, current[model], 20261220 + index),
            "paired_gain_over_baseline": paired_gain(
                samples, baseline[model], current[model], 20261320 + index
            ),
        }
    arms["top_three_average"] = {
        "models": list(inputs["top_three"]),
        "rules_version": current_version,
        "baseline_rules_version": baseline_version,
        "baseline_source": "row-wise mean of the same three round-one arm A probability arrays",
        **score(samples, composite_current, 20261230),
        "paired_gain_over_baseline": paired_gain(
            samples, composite_baseline, composite_current, 20261330
        ),
    }
    recommended_arm = max(arms, key=lambda arm: arms[arm]["area"]["value"])
    recommended = arms[recommended_arm]
    report = {
        "status": "complete",
        "rules_version": rules_version(),
        "rules_text": inputs["rules_text"],
        "question": inputs["question"],
        "scored_names": len(samples),
        "samples": samples,
        "labels_unchanged": True,
        "labels_sha256": sha256_bytes(
            json.dumps(
                [(row["name"], row["broken"], row["seed"]) for row in samples],
                separators=(",", ":"),
            ).encode()
        ),
        "separate_example_inputs": [],
        "example_policy": "No scored name was added as a separate example input; ruling examples are part of the rules text treatment.",
        "models_order": list(MODELS),
        "top_three_models": list(inputs["top_three"]),
        "arms_order": [*MODELS, "top_three_average"],
        "arms": arms,
        "recommendation": {
            "arm": recommended_arm,
            "models": recommended["models"],
            "criterion": "highest detection-curve area point estimate",
            "area": recommended["area"],
            "paired_gain_over_baseline": recommended["paired_gain_over_baseline"],
            "use": "candidate for follow-up repair reads",
        },
        "baseline_probabilities": baseline,
        "baseline_measurement": {
            MODELS[1]: {
                "rules_version": baseline_version,
                "source": "matched query using the exact single question saved in the original bake-off",
                "question_sha256": sha256_bytes(
                    json.dumps(inputs["bakeoff"]["question"], sort_keys=True).encode()
                ),
            }
        },
        "bootstrap": "2,000 resamples within seed and hand-read class; paired gains resample identical rows; rates use Wilson 95% intervals.",
        "threshold_selection": "For each held-out rotation, maximize calibration detection with false alarms at most 10%, then transfer that threshold to the other two seeds.",
        "miss_names": list(MISS_NAMES),
        "inputs": inputs["inputs"],
        "placement": placement,
        "spend": {
            "usd": spend,
            "ceiling_usd": CEILING_USD,
            "source": "durable decision receipts for calls made by this measurement",
        },
    }
    return report


def check(report: dict[str, Any]) -> list[str]:
    failures = []
    if report.get("status") != "complete":
        failures.append("complete_measurement")
    if (
        report.get("rules_version") != rules_version()
        or report.get("rules_text") != reading_rules_text()
    ):
        failures.append("rules_version")
    if report.get("scored_names") != 292 or len(report.get("samples", [])) != 292:
        failures.append("scored_population")
    if (
        report.get("labels_unchanged") is not True
        or report.get("separate_example_inputs") != []
    ):
        failures.append("labels_and_examples")
    if report.get("spend", {}).get("usd", math.inf) > CEILING_USD:
        failures.append("spend_ceiling")
    if report.get("placement", {}).get("partition") != "all_debug":
        failures.append("all_debug_placement")
    expected_arms = {*MODELS, "top_three_average"}
    if set(report.get("arms", {})) != expected_arms:
        failures.append("five_arms")
    if report.get("top_three_models") != [MODELS[0], MODELS[2], MODELS[3]]:
        failures.append("top_three_models")
    areas = report.get("arms", {})
    if areas and report.get("recommendation", {}).get("arm") != max(
        areas, key=lambda arm: areas[arm].get("area", {}).get("value", -1)
    ):
        failures.append("recommendation")
    samples = report.get("samples", [])
    names = {row.get("name") for row in samples}
    if set(MISS_NAMES) - names:
        failures.append("named_misses")
    for model, values in report.get("baseline_probabilities", {}).items():
        if len(values) != 292 or any(value is None for value in values):
            failures.append(f"baseline_probabilities:{model}")
    for arm in expected_arms:
        result = report.get("arms", {}).get(arm, {})
        if len(result.get("probabilities", [])) != 292:
            failures.append(f"probabilities:{arm}")
        if result.get("refusals"):
            failures.append(f"refusals:{arm}")
        if len(result.get("area", {}).get("bootstrap_95", [])) != 2:
            failures.append(f"area_interval:{arm}")
        if len(result.get("rotations", [])) != 3:
            failures.append(f"three_rotations:{arm}")
        if not result.get("paired_gain_over_baseline", {}).get("paired_bootstrap_95"):
            failures.append(f"paired_gain:{arm}")
        if set(result.get("misses_caught", {})) != set(MISS_NAMES):
            failures.append(f"misses_caught:{arm}")
        if any(
            not rotation.get("held_out") for rotation in result.get("rotations", [])
        ):
            failures.append(f"held_out_rates:{arm}")
    return sorted(set(failures))


def format_rate(value: dict[str, Any] | None) -> str:
    if value is None or value.get("rate") is None:
        return "unavailable"
    low, high = value["wilson_95"]
    return (
        f"{value['count']}/{value['total']} ({value['rate']:.1%}; {low:.1%}–{high:.1%})"
    )


def format_area(value: dict[str, Any]) -> str:
    low, high = value["bootstrap_95"]
    return f"{value['value']:.3f} [{low:.3f}, {high:.3f}]"


def format_gain(value: dict[str, Any]) -> str:
    low, high = value["paired_bootstrap_95"]
    return f"{value['value']:+.3f} [{low:+.3f}, {high:+.3f}]"


def display_name(arm: str) -> str:
    names = {
        MODELS[0]: "PPLX Decider 1.3",
        MODELS[1]: "PPLX Decider 1.2",
        MODELS[2]: "Drex Max",
        MODELS[3]: "Microsoft Decision 1.1",
        "top_three_average": "Top-three average",
    }
    return names[arm]


def render_svg(report: dict[str, Any]) -> str:
    width, height = 1400, 720
    left, right = 330, 1360
    plot_width = right - left
    arms = report["arms_order"]
    labels = [display_name(arm) for arm in arms]
    grey = "rgb(146,146,146)"
    blue = "rgb(49,104,142)"

    def x_auc(value: float) -> float:
        return left + ((value - 0.6) / 0.4) * plot_width

    gains = [
        report["arms"][arm]["paired_gain_over_baseline"]["paired_bootstrap_95"]
        for arm in arms
    ]
    gain_limit = max(0.02, max(abs(value) for interval in gains for value in interval))
    gain_limit = math.ceil(gain_limit * 100) / 100 * 1.1

    def x_gain(value: float) -> float:
        return left + ((value + gain_limit) / (2 * gain_limit)) * plot_width

    def text(
        x: float, y: float, value: str, *, size: int = 18, anchor: str = "middle"
    ) -> str:
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="Arial, sans-serif" font-size="{size}px" fill="rgb(34,34,34)">'
            f"{escape(value)}</text>"
        )

    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="31.1cm" height="16cm" viewBox="0 0 {width} {height}" role="img">',
        "<desc>Detection-curve area and paired gain with bootstrap intervals for four models and their top-three average.</desc>",
        text(left, 58, "Detection-curve area [AUC]", size=21, anchor="start"),
    ]
    top_rows = [122 + 42 * index for index in range(len(arms))]
    for arm, label, y in zip(arms, labels, top_rows, strict=True):
        result = report["arms"][arm]["area"]
        color = blue if arm == "top_three_average" else grey
        pieces.append(text(left - 24, y + 6, label, size=18, anchor="end"))
        low, high = result["bootstrap_95"]
        pieces.append(
            f'<line x1="{x_auc(low):.1f}" y1="{y}" x2="{x_auc(high):.1f}" y2="{y}" stroke="{color}" stroke-width="3"/>'
        )
        pieces.append(
            f'<line x1="{x_auc(low):.1f}" y1="{y - 7}" x2="{x_auc(low):.1f}" y2="{y + 7}" stroke="{color}" stroke-width="2"/>'
        )
        pieces.append(
            f'<line x1="{x_auc(high):.1f}" y1="{y - 7}" x2="{x_auc(high):.1f}" y2="{y + 7}" stroke="{color}" stroke-width="2"/>'
        )
        pieces.append(
            f'<circle cx="{x_auc(result["value"]):.1f}" cy="{y}" r="7" fill="{color}"/>'
        )
    axis_y = 340
    pieces.append(
        f'<line x1="{left}" y1="{axis_y}" x2="{right}" y2="{axis_y}" stroke="rgb(68,68,68)" stroke-width="2"/>'
    )
    for tick in (0.6, 0.7, 0.8, 0.9, 1.0):
        x = x_auc(tick)
        pieces.append(
            f'<line x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 7}" stroke="rgb(68,68,68)" stroke-width="2"/>'
        )
        pieces.append(text(x, axis_y + 29, f"{tick:.1f}", size=17))

    pieces.append(
        text(
            left,
            405,
            "Paired AUC gain [ΔAUC]",
            size=21,
            anchor="start",
        )
    )
    bottom_rows = [465 + 42 * index for index in range(len(arms))]
    zero = x_gain(0.0)
    pieces.append(
        f'<line x1="{zero:.1f}" y1="444" x2="{zero:.1f}" y2="650" stroke="rgb(136,136,136)" stroke-width="2" stroke-dasharray="3 5"/>'
    )
    for arm, label, y in zip(arms, labels, bottom_rows, strict=True):
        result = report["arms"][arm]["paired_gain_over_baseline"]
        color = blue if arm == "top_three_average" else grey
        pieces.append(text(left - 24, y + 6, label, size=18, anchor="end"))
        low, high = result["paired_bootstrap_95"]
        pieces.append(
            f'<line x1="{x_gain(low):.1f}" y1="{y}" x2="{x_gain(high):.1f}" y2="{y}" stroke="{color}" stroke-width="3"/>'
        )
        pieces.append(
            f'<line x1="{x_gain(low):.1f}" y1="{y - 7}" x2="{x_gain(low):.1f}" y2="{y + 7}" stroke="{color}" stroke-width="2"/>'
        )
        pieces.append(
            f'<line x1="{x_gain(high):.1f}" y1="{y - 7}" x2="{x_gain(high):.1f}" y2="{y + 7}" stroke="{color}" stroke-width="2"/>'
        )
        pieces.append(
            f'<circle cx="{x_gain(result["value"]):.1f}" cy="{y}" r="7" fill="{color}"/>'
        )
    axis_y = 680
    pieces.append(
        f'<line x1="{left}" y1="{axis_y}" x2="{right}" y2="{axis_y}" stroke="rgb(68,68,68)" stroke-width="2"/>'
    )
    for tick in (-gain_limit, 0.0, gain_limit):
        x = x_gain(tick)
        pieces.append(
            f'<line x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 7}" stroke="rgb(68,68,68)" stroke-width="2"/>'
        )
        pieces.append(text(x, axis_y + 28, f"{tick:+.2f}" if tick else "0", size=17))
    pieces.append("</svg>\n")
    return "\n".join(pieces)


def table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(report: dict[str, Any]) -> str:
    summary_rows = []
    rotation_rows = []
    miss_rows = []
    for arm in report["arms_order"]:
        result = report["arms"][arm]
        gain = result["paired_gain_over_baseline"]
        summary_rows.append(
            [
                escape(display_name(arm)),
                escape(", ".join(result["models"])),
                format_area(result["area"]),
                format_gain(gain),
                str(len(result["refusals"])),
            ]
        )
        for rotation in result["rotations"]:
            held = rotation["held_out"]
            rotation_rows.append(
                [
                    escape(display_name(arm)),
                    str(rotation["calibration_seed"]),
                    format_rate(held["detection"] if held else None),
                    format_rate(held["false_alarm"] if held else None),
                ]
            )
        miss_rows.extend(
            [
                escape(display_name(arm)),
                escape(name),
                "caught" if result["misses_caught"].get(name) else "missed",
            ]
            for name in MISS_NAMES
        )
    model_ids = " · ".join(escape(value) for value in report["top_three_models"])
    recommendation = report["recommendation"]
    recommended_gain = recommendation["paired_gain_over_baseline"]
    gain_low, gain_high = recommended_gain["paired_bootstrap_95"]
    recommendation_text = (
        f"Recommend {escape(', '.join(recommendation['models']))} as the candidate for follow-up repair reads. "
        f"It has the highest measured area, {format_area(recommendation['area'])}; "
        f"its paired gain is {format_gain(recommended_gain)}. "
        + (
            "The paired interval includes zero, so the measurement does not establish an improvement over the prior rules."
            if gain_low <= 0 <= gain_high
            else "The paired interval excludes zero."
        )
    )
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<meta name="docs-project" content="imas-codex">',
            '<meta name="reckon-type" content="evidence">',
            "<title>Name-reading rules measurement</title>",
            '<link rel="stylesheet" href="/_shared/foundation.css">',
            '<link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>',
            "<h1>Name-reading rules measurement</h1>",
            f"<p>{report['scored_names']} scored names with the original labels and three seed rotations, using rules {escape(report['rules_version'])}. The treatment uses the original single question with updated rules text. Spend was USD {report['spend']['usd']:.6f} of USD {report['spend']['ceiling_usd']:.2f}; calls ran on {escape(str(report['placement']['partition']))} (job {escape(str(report['placement']['job']))}).</p>",
            f'<figure><img src="/imas-codex/figures/names-follow-the-rules/name-reading-round-two/area-and-gain.svg" alt="Area and paired gain intervals for each model and the top-three average"><figcaption>Detection-curve area with stratified bootstrap 95% intervals and paired gain against each arm’s same-model rules-{escape(report["arms"][MODELS[0]]["baseline_rules_version"])} probabilities. Grey marks show the four models; blue marks show their top-three average.</figcaption></figure>',
            "<h2>Area and paired gain</h2>",
            table(
                [
                    "Arm",
                    "Model(s)",
                    "Area [bootstrap 95%]",
                    "Paired gain [bootstrap 95%]",
                    "Refusals",
                ],
                summary_rows,
            ),
            "<h2>Recommendation</h2>",
            f"<p>{recommendation_text}</p>",
            "<h2>Held-out threshold rotations</h2>",
            "<p>Each seed is used once for threshold calibration; the threshold maximizes detection with false alarms at or below 10%, then transfers unchanged to the other two seeds. Rates use Wilson 95% intervals.</p>",
            table(
                [
                    "Arm",
                    "Calibration seed",
                    "Held-out detection [Wilson 95%]",
                    "Held-out false alarms [Wilson 95%]",
                ],
                rotation_rows,
            ),
            "<h2>Eight named misses</h2>",
            "<p>Flags use the pooled threshold selected with a 10% false-alarm ceiling.</p>",
            table(["Arm", "Name", "Result"], miss_rows),
            "<h2>Labels and examples</h2>",
            f"<p>Labels are byte-for-byte the scored sample rows from the bake-off. No separate example input was added from the scored names. The mandated ruling examples remain inside the rules text, which is the treatment. The top-three average uses the bake-off's three highest-area models: {model_ids}.</p>",
            "<h2>Reference and method</h2>",
            f'<p>The original three models use the saved single-question arm A probabilities at rules {escape(report["arms"][MODELS[0]]["baseline_rules_version"])}. PPLX Decider 1.2 had no arm A array in round one, so its paired reference was measured with the exact single question saved by the bake-off. The composite reference averages the same top-three probability arrays row by row. The scored population digest is {escape(report["labels_sha256"])}; the snapshot digest is {escape(report["inputs"]["snapshot"]["sha256"])}. See the <a href="/imas-codex/evidence/fragments/names-follow-the-rules/name-reading-round-two.json">machine-readable report</a>.</p>',
            "</main></body></html>\n",
        ]
    )


def plant_negative_control(report_path: Path, target: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    old_text = json.loads(BAKEOFF_PATH.read_text(encoding="utf-8"))["question"][
        "breaks"
    ]["instructions"]
    old_text = old_text.split("\n\nRules version:", maxsplit=1)[1]
    old_rules_text = "Rules version:" + old_text
    baseline_version = str(
        json.loads(BAKEOFF_PATH.read_text(encoding="utf-8"))["rules_version"]
    )
    if not old_rules_text.startswith(f"Rules version: {baseline_version}\n"):
        raise ValueError("stale_rules_text_not_available")
    report["rules_version"] = baseline_version
    report["rules_text"] = old_rules_text
    report["question"]["breaks"]["instructions"] = (
        report["question"]["breaks"]["instructions"].split(
            "\n\nRules version:", maxsplit=1
        )[0]
        + "\n\n"
        + old_rules_text
    )
    write_json(target, report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--plant-negative-control", type=Path)
    args = parser.parse_args()
    if args.check:
        failures = check(json.loads(args.check.read_text(encoding="utf-8")))
        for failure in failures:
            print(f"FAILED: {failure}")
        print("CHECK " + ("FAILED" if failures else "PASSED"))
        return int(bool(failures))
    if args.plant_negative_control:
        plant_negative_control(REPORT_PATH, args.plant_negative_control)
        print(f"PLANTED {args.plant_negative_control}")
        return 0
    if args.run is None:
        parser.error("--run is required for measurement")

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING)
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    states = [
        {"record": _row_text(inputs["records"][row["name"]])}
        for row in inputs["samples"]
    ]
    jobs = [
        {
            "model": model,
            "rules_version": rules_version(),
            "question": inputs["question"],
            "states": states,
        }
        for model in MODELS
    ]
    jobs.insert(
        0,
        {
            "model": MODELS[1],
            "rules_version": inputs["baseline_rules_version"],
            "question": inputs["bakeoff"]["question"],
            "states": states,
        },
    )
    request_path = run / "requests.json"
    write_json(
        request_path,
        {
            "sample_names": [row["name"] for row in inputs["samples"]],
            "samples_sha256": sha256_bytes(
                json.dumps(inputs["samples"], sort_keys=True).encode()
            ),
            "jobs": [
                {
                    "model": job["model"],
                    "rules_version": job["rules_version"],
                    "question_sha256": sha256_bytes(
                        json.dumps(job["question"], sort_keys=True).encode()
                    ),
                    "rules_text": job["question"]["breaks"]["instructions"].split(
                        "\n\nRules version:", maxsplit=1
                    )[1],
                }
                for job in jobs
            ],
        },
    )
    print(
        f"INPUTS names={len(states)} rules={rules_version()} models={len(MODELS)} host={socket.gethostname()} job={os.environ.get('SLURM_JOB_ID')} partition={os.environ.get('SLURM_JOB_PARTITION')}",
        flush=True,
    )
    measured, spend, routes = asyncio.run(collect(run, jobs, inputs["samples"], 0.0))
    placement = {
        "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    if REPORT_PATH.exists():
        prior_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        if (
            prior_report.get("status") == "complete"
            and prior_report.get("inputs") == inputs["inputs"]
            and prior_report.get("placement")
        ):
            placement = prior_report["placement"]
    report = create_report(inputs, measured, spend, placement)
    report["routes"] = routes["models"]
    failures = check(report)
    if failures:
        raise ValueError("report_check:" + ",".join(failures))
    write_json(REPORT_PATH, report)
    HTML_PATH.write_text(render_html(report), encoding="utf-8")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.write_text(render_svg(report), encoding="utf-8")
    print(
        f"MEASURED arms={len(report['arms'])} names={report['scored_names']} rotations=3 spend={spend:.6f} usd",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
