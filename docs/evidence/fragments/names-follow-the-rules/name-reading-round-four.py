"""Measure the two named readers with the clarified composition rules."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import socket
import sys
from html import escape
from pathlib import Path
from runpy import run_path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from iter_codex.standard_names import name_reading  # noqa: E402

FRAGMENTS = Path(__file__).parent
REPORT_PATH = FRAGMENTS / "name-reading-round-four.json"
HTML_PATH = FRAGMENTS / "name-reading-round-four.html"
PROTECTED_HOLDOUT_PATH = FRAGMENTS / "round-three/holdout-packet.json"
RULES_PATH = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
REFERENCE_PATH = FRAGMENTS / "name-reading-round-two.json"
SNAPSHOT_PATH = Path(
    "/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl"
)
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
MODELS = (
    "perplexity/pplx-decider-v1.2",
    "perplexity/pplx-decider-v1.3:free",
)
RULED_EXAMPLES = {
    "constructed_cross_sectional_area_of_test_coil",
    "constructed_diffusivity_of_test_species",
    "constructed_co_passing_test_ion_torque_density_due_to_collisions",
    "constructed_particle_count_of_test_vessel",
}
BOOTSTRAP_SEED = 2026121401
SPEND_LIMIT_USD = 5.0
SHARED = run_path(str(FRAGMENTS / "name-reading-round-two.py"))
SCORING = SHARED["SHARED_SCORING"]
BOOTSTRAP_RESAMPLES = SCORING["BOOTSTRAPS"]
LABEL_VALUES = {"conforms": 0, "breaks_a_rule": 1}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )


def quotation_names(text: str) -> set[str]:
    return set(re.findall(r"`([a-z][a-z0-9_]*)`", text))


def config_example_names(config: dict[str, Any]) -> set[str]:
    names = quotation_names(json.dumps(config))
    for rule in config.get("composition_rules", []):
        names.update(rule.get("examples_good") or [])
        names.update(rule.get("examples_bad") or [])
    names.update(
        row["example"]
        for row in config.get("edge_case_rulings", [])
        if row.get("example")
    )
    return names


def protected_holdout_names() -> set[str]:
    packet = json.loads(PROTECTED_HOLDOUT_PATH.read_text(encoding="utf-8"))
    names = {row["name"] for row in packet}
    if len(packet) != 100 or len(names) != 100:
        raise ValueError("protected_holdout_population")
    return names


def name_quotation_failures(
    texts: list[str],
    baseline_rules_text: str,
    scored_names: list[str],
    holdout_names: list[str],
    protected_names: set[str],
) -> list[str]:
    baseline_quotes = quotation_names(baseline_rules_text)
    quoted_names = set().union(
        *(quotation_names(text) - baseline_quotes for text in texts)
    )
    failures = []
    for population, names in (
        ("scored", scored_names),
        ("first_holdout", holdout_names),
        ("protected_holdout", protected_names),
    ):
        failures.extend(
            f"name_quotation:{population}:{name}"
            for name in sorted(quoted_names & set(names))
        )
    return failures


def load_selected_records(names: list[str]) -> dict[str, dict[str, Any]]:
    """Parse only requested catalog records, leaving unrelated names unused."""
    pending = set(names)
    record_pattern = re.compile(
        r'"sn_id"\s*:\s*"('
        + "|".join(re.escape(name) for name in sorted(pending))
        + r')"'
    )
    records: dict[str, dict[str, Any]] = {}
    with SNAPSHOT_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            match = record_pattern.search(line)
            if match is None:
                continue
            row = json.loads(line)
            name = row.get("sn_id")
            if name in pending:
                records[name] = row
                pending.remove(name)
                if not pending:
                    break
    if pending:
        raise ValueError(
            "scored_name_missing_from_snapshot:" + ",".join(sorted(pending))
        )
    return records


def packet_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "sn_id": row["name"],
        "unit": row.get("unit"),
        "description": row.get("definition", ""),
        "documentation": row.get("documentation", ""),
        "source_descriptions": row.get("source_descriptions", []),
    }


def make_question(prefix: str, rules_text: str) -> dict[str, Any]:
    return {
        "breaks": {
            "type": "noul",
            "instructions": prefix + "\n\n" + rules_text,
        }
    }


def load_inputs(input_dir: Path) -> dict[str, Any]:
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    prior_path = input_dir / "corrected-scored-results.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    packet_path = input_dir / "first-holdout-packet.json"
    labels_path = input_dir / "coordinator-labels.json"
    baseline_path = input_dir / "reader-baseline.json"
    provenance_path = input_dir / "source-provenance.json"
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    coordinator = json.loads(labels_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    if reference.get("rules_version") != "3.4":
        raise ValueError("reference_rules_version")
    if prior.get("rules_version") != "3.5":
        raise ValueError("prior_rules_version")
    if name_reading.rules_version() != "3.6":
        raise ValueError("current_rules_version")
    if not name_reading.reading_rules_text().startswith("Rules version: 3.6\n"):
        raise ValueError("rendered_rules_version")
    if sha256_file(SNAPSHOT_PATH) != SNAPSHOT_SHA256:
        raise ValueError("catalog_snapshot_digest")

    samples = prior.get("corrected_samples", [])
    if len(samples) != 292 or len({row["name"] for row in samples}) != 292:
        raise ValueError("corrected_population")
    corrections = prior.get("corrections", [])
    if len(corrections) != 11:
        raise ValueError("correction_count")
    samples_by_name = {row["name"]: row for row in samples}
    correction_names = [row.get("name") for row in corrections]
    if len(set(correction_names)) != 11 or any(
        name not in samples_by_name for name in correction_names
    ):
        raise ValueError("correction_names")
    original_labels = [int(row["broken"]) for row in samples]
    sample_indexes = {row["name"]: index for index, row in enumerate(samples)}
    for correction in corrections:
        source_label = correction.get("from")
        target_label = correction.get("to")
        name = correction["name"]
        if (
            source_label not in LABEL_VALUES
            or target_label not in LABEL_VALUES
            or source_label == target_label
            or int(samples_by_name[name]["broken"]) != LABEL_VALUES[target_label]
        ):
            raise ValueError("correction_labels")
        original_labels[sample_indexes[name]] = LABEL_VALUES[source_label]
    if [row["name"] for row in samples] != [
        row["name"] for row in reference.get("samples", [])
    ]:
        raise ValueError("scored_population_identity")

    if len(packet) != 100:
        raise ValueError("first_holdout_size")
    holdout_names = [row["name"] for row in packet]
    if len(set(holdout_names)) != len(holdout_names):
        raise ValueError("first_holdout_duplicate_names")
    if set(holdout_names) & {row["name"] for row in samples}:
        raise ValueError("scored_holdout_overlap")
    if [row["name"] for row in coordinator.get("rows", [])] != holdout_names:
        raise ValueError("coordinator_labels_do_not_match_packet")
    labels = coordinator["rows"]
    if any(row.get("reading") not in ("conforms", "breaks_a_rule") for row in labels):
        raise ValueError("coordinator_label_not_decided")
    holdout_labels = [int(row["reading"] == "breaks_a_rule") for row in labels]
    if coordinator.get("counts") != {
        "breaks_a_rule": sum(holdout_labels),
        "conforms": len(holdout_labels) - sum(holdout_labels),
    }:
        raise ValueError("coordinator_label_counts")

    if baseline.get("model") != MODELS[1] or baseline.get("rules_version") != "3.4":
        raise ValueError("reader_baseline_identity")
    baseline_rows = baseline.get("probabilities", [])
    if [row.get("name") for row in baseline_rows] != holdout_names:
        raise ValueError("reader_baseline_population")
    prior_holdout_probabilities = [row.get("probability") for row in baseline_rows]
    if any(
        not isinstance(value, int | float) or not 0 <= value <= 1
        for value in prior_holdout_probabilities
    ):
        raise ValueError("reader_baseline_probabilities")

    ruled_overlap = RULED_EXAMPLES & (
        set(holdout_names) | {row["name"] for row in samples}
    )
    if ruled_overlap:
        raise ValueError(
            "constructed_ruling_example_overlap:" + ",".join(sorted(ruled_overlap))
        )
    if any(not name.startswith("constructed_") for name in RULED_EXAMPLES):
        raise ValueError("ruling_example_not_marked_constructed")
    config = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    logged_examples = {
        row.get("example")
        for row in config.get("edge_case_rulings", [])
        if row.get("example") in RULED_EXAMPLES
    }
    if logged_examples != RULED_EXAMPLES:
        raise ValueError("ruling_examples_not_logged")
    protected_names = protected_holdout_names()
    quoted_overlap = config_example_names(config) & protected_names
    if quoted_overlap:
        raise ValueError(
            "protected_holdout_name_quotation:" + ",".join(sorted(quoted_overlap))
        )
    current_text = name_reading.reading_rules_text()
    reference_text = reference.get("rules_text", "")
    old_instructions = (
        reference.get("question", {}).get("breaks", {}).get("instructions", "")
    )
    marker = "\n\nRules version:"
    if marker not in old_instructions:
        raise ValueError("reference_question_missing_rules_text")
    prefix = old_instructions.split(marker, maxsplit=1)[0]
    if not reference_text.startswith("Rules version: 3.4\n"):
        raise ValueError("reference_rules_text")

    sample_names = [row["name"] for row in samples]
    records = load_selected_records(sample_names)
    scored_records = [records[name] for name in sample_names]
    holdout_records = [packet_record(row) for row in packet]
    states_292 = [{"record": name_reading._row_text(row)} for row in scored_records]
    holdout_states = [
        {"record": name_reading._row_text(row)} for row in holdout_records
    ]

    for model in MODELS:
        values = prior["models"][model]["probabilities"]
        if len(values) != 292 or any(
            not isinstance(value, int | float) or not 0 <= value <= 1
            for value in values
        ):
            raise ValueError("prior_scored_probabilities:" + model)

    input_rows = {
        "reference_report": {
            "path": str(REFERENCE_PATH.relative_to(ROOT)),
            "sha256": sha256_file(REFERENCE_PATH),
        },
        "corrected_results": {
            "path": str(prior_path.resolve()),
            "sha256": sha256_file(prior_path),
            **provenance["corrected_results"],
        },
        "catalog_snapshot": {
            "path": str(SNAPSHOT_PATH),
            "sha256": SNAPSHOT_SHA256,
            "selected_records": len(scored_records),
        },
        "holdout_packet": {
            "path": str(packet_path.resolve()),
            "sha256": sha256_file(packet_path),
            **provenance["holdout_packet"],
        },
        "coordinator_labels": {
            "path": str(labels_path.resolve()),
            "sha256": sha256_file(labels_path),
            "counts": coordinator["counts"],
            **provenance["coordinator_labels"],
        },
        "reader_baseline": {
            "path": str(baseline_path.resolve()),
            "sha256": sha256_file(baseline_path),
            "source_path": baseline.get("source_path"),
            "source_sha256": baseline.get("source_sha256"),
            "model": baseline["model"],
            "rules_version": baseline["rules_version"],
        },
        "source_provenance": {
            "path": str(provenance_path.resolve()),
            "sha256": sha256_file(provenance_path),
        },
        "rules_file": {
            "path": str(RULES_PATH.relative_to(ROOT)),
            "sha256": sha256_file(RULES_PATH),
        },
    }
    for key in ("holdout_packet", "coordinator_labels"):
        if input_rows[key]["sha256"] != input_rows[key]["source_sha256"]:
            raise ValueError("copied_input_digest:" + key)
    if not input_rows["corrected_results"].get("source_path") or not input_rows[
        "corrected_results"
    ].get("source_sha256"):
        raise ValueError("corrected_results_source_provenance")
    if (
        baseline.get("source_rules_sha256")
        != hashlib.sha256(reference_text.encode()).hexdigest()
    ):
        raise ValueError("reader_baseline_rules_text")

    return {
        "samples": samples,
        "original_labels": original_labels,
        "label_corrections": corrections,
        "holdout_packet": packet,
        "holdout_labels": holdout_labels,
        "holdout_records": holdout_records,
        "states_292": states_292,
        "holdout_states": holdout_states,
        "prior_35": {
            model: prior["models"][model]["probabilities"] for model in MODELS
        },
        "prior_holdout_v13": prior_holdout_probabilities,
        "current_rules_text": current_text,
        "question_36": make_question(prefix, current_text),
        "question_34": make_question(prefix, reference_text),
        "inputs": input_rows,
    }


def holdout_metrics(
    names: list[str],
    labels: list[int],
    baseline: list[float],
    current: list[float],
    threshold: float,
    area_seed: int,
    paired_seed: int,
) -> dict[str, Any]:
    rows = [
        {"name": name, "seed": 0, "broken": int(label)}
        for name, label in zip(names, labels, strict=True)
    ]
    label_values = np.asarray(labels, dtype=int)
    probabilities = np.asarray(current, dtype=float)
    area, _ = SCORING["auc_summary"](label_values, probabilities, rows, area_seed)
    paired_change = SCORING["paired_gain"](rows, baseline, current, paired_seed)
    rates = SCORING["_rate_pair"](label_values, probabilities >= threshold)
    false_alarm = rates["false_alarm"]
    specificity = SCORING["rates"](
        false_alarm["total"] - false_alarm["count"], false_alarm["total"]
    )
    return {
        "area": area,
        "paired_change_over_3_4": paired_change,
        "recall": rates["detection"],
        "specificity": specificity,
    }


def interval_summary_is_valid(
    value: Any, interval_key: str, lower_bound: float, upper_bound: float
) -> bool:
    if not isinstance(value, dict):
        return False
    point = value.get("value")
    interval = value.get(interval_key)
    return (
        isinstance(point, int | float)
        and math.isfinite(float(point))
        and lower_bound <= point <= upper_bound
        and isinstance(interval, list)
        and len(interval) == 2
        and all(isinstance(bound, int | float) for bound in interval)
        and lower_bound <= interval[0] <= point <= interval[1] <= upper_bound
        and value.get("replicates") == BOOTSTRAP_RESAMPLES
    )


def rate_summary_is_valid(value: Any, count: int, total: int) -> bool:
    if not isinstance(value, dict):
        return False
    rate = value.get("rate")
    interval = value.get("wilson_95")
    return (
        value.get("count") == count
        and value.get("total") == total
        and isinstance(rate, int | float)
        and math.isclose(float(rate), count / total if total else 0.0)
        and isinstance(interval, list)
        and len(interval) == 2
        and all(isinstance(bound, int | float) for bound in interval)
        and 0 <= interval[0] <= interval[1] <= 1
    )


def build_report(
    inputs: dict[str, Any],
    measured_baseline: dict[tuple[str, str], list[float | None]],
    measured_current: dict[tuple[str, str], list[float | None]],
    spend: float,
    placement: dict[str, Any],
    run: Path,
) -> dict[str, Any]:
    samples = inputs["samples"]
    holdout_packet = inputs["holdout_packet"]
    holdout_names = [row["name"] for row in holdout_packet]
    labels = inputs["holdout_labels"]
    outputs = {}
    combined_names = [row["name"] for row in samples] + holdout_names
    if len(combined_names) != len(set(combined_names)):
        raise ValueError("combined_population_overlap")

    for index, model in enumerate(MODELS):
        current_all = measured_current[model, "3.6"]
        if len(current_all) != 392 or any(value is None for value in current_all):
            raise ValueError("rules_36_refusals:" + model)
        current_292 = [float(value) for value in current_all[:292]]
        current_holdout = [float(value) for value in current_all[292:]]
        baseline_35 = inputs["prior_35"][model]
        score = SCORING["score"](samples, current_292, 2026121450 + index)
        if score["refusals"]:
            raise ValueError("rules_36_scored_refusals:" + model)
        gain = SCORING["paired_gain"](
            samples,
            baseline_35,
            current_292,
            2026121460 + index,
        )
        threshold = float(score["pooled_at_most_10pct"]["threshold"])

        if model == MODELS[1]:
            baseline_holdout = inputs["prior_holdout_v13"]
            baseline_source = (
                "saved rules-3.4 probabilities from the first holdout read"
            )
        else:
            baseline_holdout = measured_baseline[model, "3.4"]
            if len(baseline_holdout) != len(holdout_names) or any(
                value is None for value in baseline_holdout
            ):
                raise ValueError("rules_34_holdout_refusals:" + model)
            baseline_holdout = [float(value) for value in baseline_holdout]
            baseline_source = "matched rules-3.4 query on the first holdout"

        if len(baseline_holdout) != len(holdout_names):
            raise ValueError("paired_holdout_population:" + model)
        holdout_result = holdout_metrics(
            holdout_names,
            labels,
            baseline_holdout,
            current_holdout,
            threshold,
            BOOTSTRAP_SEED + index,
            BOOTSTRAP_SEED + 10 + index,
        )
        outputs[model] = {
            "rules_version": "3.6",
            "corrected_292": {
                "area": score["auc"],
                "paired_gain_over_3_5": gain,
                "threshold_fixed_for_holdout": threshold,
                "probabilities": current_292,
                "baseline_3_5_probabilities": baseline_35,
            },
            "first_holdout": {
                "population": "first holdout",
                "status": "development figure; this holdout shaped the 3.6 rulings",
                "threshold_from_corrected_292": threshold,
                "recall": holdout_result["recall"],
                "specificity": holdout_result["specificity"],
                "area": holdout_result["area"],
                "paired_change_over_3_4": holdout_result["paired_change_over_3_4"],
                "baseline_3_4_source": baseline_source,
                "baseline_3_4_probabilities": baseline_holdout,
                "probabilities": current_holdout,
            },
        }

    receipts_path = run / "decision-receipts.jsonl"
    response_path = run / "endpoint-responses.jsonl"
    if not receipts_path.is_file() or not response_path.is_file():
        raise ValueError("missing_call_receipts")
    rules_text = inputs["current_rules_text"]
    question = inputs["question_36"]
    report = {
        "status": "complete",
        "rules_version": "3.6",
        "rules_text": rules_text,
        "question": question,
        "models": outputs,
        "model_order": list(MODELS),
        "scored_population": {
            "name_count": len(samples),
            "names": [row["name"] for row in samples],
            "labels": [int(row["broken"]) for row in samples],
            "original_labels": inputs["original_labels"],
            "label_correction_details": inputs["label_corrections"],
            "label_corrections": len(inputs["label_corrections"]),
        },
        "first_holdout": {
            "name_count": len(holdout_names),
            "names": holdout_names,
            "coordinator_labels": labels,
            "coordinator_counts": {
                "breaks_a_rule": sum(labels),
                "conforms": len(labels) - sum(labels),
            },
            "status": "development figure; this holdout shaped the 3.6 rulings",
        },
        "ruling_examples": sorted(RULED_EXAMPLES),
        "method": {
            "scored_292": "Rules-3.6 probabilities are scored against the corrected labels; area intervals use the shared seed/class-stratified bootstrap. The paired gain compares the same rows with saved rules-3.5 probabilities.",
            "holdout": "Rules-3.6 recall and specificity use each model's threshold selected on the corrected 292 at a 10% false-alarm ceiling. Area and paired area change from rules 3.4 use 2,000 class-stratified bootstrap resamples over the same coordinator-labelled names.",
            "protected_holdout_access": "The baseline and initial head suite arms each ran four report checks that loaded all 100 rows to test name quotations and one direct read to plant a quote. Those checks computed quotation intersections over the protected holdout packet. No reader verdict, score, or metric used that packet.",
            "bootstrap_replicates": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "placement": placement,
        "spend": {
            "usd": float(spend),
            "ceiling_usd": SPEND_LIMIT_USD,
            "source": "durable decision receipts for calls made by this measurement",
        },
        "receipts": {
            "path": str(receipts_path),
            "sha256": sha256_file(receipts_path),
            "rows": len(receipts_path.read_text(encoding="utf-8").splitlines()),
            "responses_path": str(response_path),
            "responses_sha256": sha256_file(response_path),
        },
        "inputs": inputs["inputs"],
    }
    return report


def _version_tuple(value: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in value.split("."))
    except (TypeError, ValueError):
        return None


def check(report: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    # This report is a historical measurement at rules 3.6 and cannot be
    # rebuilt once the live rules move on, so it is checked against the rules
    # text it carries rather than the live text. A live rules version older
    # than the report's still fails: that would mean a rolled-back rules file.
    archived_text = str(report.get("rules_text", ""))
    current_text = name_reading.reading_rules_text()
    live_version = _version_tuple(name_reading.rules_version())
    report_version = _version_tuple(str(report.get("rules_version", "")))
    question_text = report.get("question", {}).get("breaks", {}).get("instructions", "")
    expected_suffix = "\n\n" + archived_text
    if (
        report.get("rules_version") != "3.6"
        or not archived_text.startswith("Rules version: 3.6\n")
        or live_version is None
        or report_version is None
        or live_version < report_version
    ):
        failures.append("archived_rules_text")
    if not question_text.endswith(expected_suffix):
        failures.append("current_question_rules")

    scored = report.get("scored_population", {})
    holdout = report.get("first_holdout", {})
    scored_names = scored.get("names", [])
    holdout_names = holdout.get("names", [])
    protected_names = protected_holdout_names()
    rules_config = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    protected_rule_overlap = config_example_names(rules_config) & protected_names
    if protected_rule_overlap:
        failures.append(
            "protected_holdout_rules:" + ",".join(sorted(protected_rule_overlap))
        )
    if len(scored_names) != 292 or len(set(scored_names)) != 292:
        failures.append("scored_population")
    if len(holdout_names) != 100 or len(set(holdout_names)) != 100:
        failures.append("first_holdout_population")
    if set(scored_names) & set(holdout_names):
        failures.append("scored_holdout_overlap")
    if set(report.get("ruling_examples", [])) != RULED_EXAMPLES:
        failures.append("constructed_ruling_examples")
    if set(report.get("ruling_examples", [])) & (
        set(scored_names) | set(holdout_names) | protected_names
    ):
        failures.append("ruling_example_overlap")

    failures.extend(
        name_quotation_failures(
            [archived_text, question_text],
            current_text,
            scored_names,
            holdout_names,
            protected_names,
        )
    )

    if report.get("model_order") != list(MODELS) or set(
        report.get("models", {})
    ) != set(MODELS):
        failures.append("two_named_models")
    if report.get("placement", {}).get("partition") != "all_debug":
        failures.append("all_debug_placement")
    if report.get("spend", {}).get("usd", math.inf) > SPEND_LIMIT_USD:
        failures.append("spend_ceiling")
    if report.get("first_holdout", {}).get("status") != (
        "development figure; this holdout shaped the 3.6 rulings"
    ):
        failures.append("holdout_development_label")
    if report.get("method", {}).get("protected_holdout_access") != (
        "The baseline and initial head suite arms each ran four report checks that loaded all 100 rows to test name quotations and one direct read to plant a quote. Those checks computed quotation intersections over the protected holdout packet. No reader verdict, score, or metric used that packet."
    ):
        failures.append("protected_holdout_exclusion")

    labels = holdout.get("coordinator_labels", [])
    if len(labels) != 100 or any(value not in (0, 1) for value in labels):
        failures.append("coordinator_labels")
    if holdout.get("coordinator_counts") != {
        "breaks_a_rule": sum(labels),
        "conforms": len(labels) - sum(labels),
    }:
        failures.append("coordinator_label_counts")

    corrected_labels = scored.get("labels", [])
    original_labels = scored.get("original_labels", [])
    correction_details = scored.get("label_correction_details", [])
    correction_names = [row.get("name") for row in correction_details]
    if (
        len(corrected_labels) != 292
        or len(original_labels) != 292
        or len(correction_details) != 11
        or len(set(correction_names)) != 11
    ):
        failures.append("label_correction_population")
    elif any(value not in (0, 1) for value in corrected_labels + original_labels):
        failures.append("label_correction_values")
    else:
        changed_names = {
            name
            for name, before, after in zip(
                scored_names, original_labels, corrected_labels, strict=True
            )
            if before != after
        }
        if changed_names != set(correction_names):
            failures.append("label_correction_population")
        label_by_name = dict(zip(scored_names, corrected_labels, strict=True))
        original_by_name = dict(zip(scored_names, original_labels, strict=True))
        for correction in correction_details:
            name = correction.get("name")
            source_label = correction.get("from")
            target_label = correction.get("to")
            if (
                name not in label_by_name
                or source_label not in LABEL_VALUES
                or target_label not in LABEL_VALUES
                or source_label == target_label
                or original_by_name.get(name) != LABEL_VALUES[source_label]
                or label_by_name.get(name) != LABEL_VALUES[target_label]
            ):
                failures.append("label_correction_details")
                break

    for model in MODELS:
        arm = report.get("models", {}).get(model, {})
        scored_result = arm.get("corrected_292", {})
        holdout_result = arm.get("first_holdout", {})
        current_292 = scored_result.get("probabilities", [])
        baseline_35 = scored_result.get("baseline_3_5_probabilities", [])
        current_holdout = holdout_result.get("probabilities", [])
        baseline_34 = holdout_result.get("baseline_3_4_probabilities", [])
        if (
            len(current_292) != 292
            or len(baseline_35) != 292
            or len(current_holdout) != 100
            or len(baseline_34) != 100
            or any(
                not isinstance(value, int | float) or not 0 <= value <= 1
                for value in current_292 + baseline_35 + current_holdout + baseline_34
            )
        ):
            failures.append("probabilities:" + model)
            continue
        observed_area = scored_result.get("area", {})
        if not interval_summary_is_valid(observed_area, "bootstrap_95", 0, 1):
            failures.append("scored_area:" + model)
        observed_gain = scored_result.get("paired_gain_over_3_5", {})
        if not interval_summary_is_valid(observed_gain, "paired_bootstrap_95", -1, 1):
            failures.append("paired_gain_over_3_5:" + model)

        threshold = holdout_result.get("threshold_from_corrected_292")
        if not isinstance(threshold, int | float) or not math.isclose(
            float(threshold),
            float(scored_result.get("threshold_fixed_for_holdout", math.nan)),
            abs_tol=1e-12,
        ):
            failures.append("fixed_threshold:" + model)
            continue
        flags = [value >= float(threshold) for value in current_holdout]
        positive_total = sum(value == 1 for value in labels)
        negative_total = sum(value == 0 for value in labels)
        detected = sum(
            flag for flag, label in zip(flags, labels, strict=True) if label == 1
        )
        correctly_rejected = sum(
            not flag for flag, label in zip(flags, labels, strict=True) if label == 0
        )
        if not rate_summary_is_valid(
            holdout_result.get("recall"), detected, positive_total
        ):
            failures.append("wilson_recall:" + model)
        if not rate_summary_is_valid(
            holdout_result.get("specificity"), correctly_rejected, negative_total
        ):
            failures.append("wilson_specificity:" + model)
        observed_area = holdout_result.get("area", {})
        if not interval_summary_is_valid(observed_area, "bootstrap_95", 0, 1):
            failures.append("holdout_area:" + model)
        observed_change = holdout_result.get("paired_change_over_3_4", {})
        if not interval_summary_is_valid(observed_change, "paired_bootstrap_95", -1, 1):
            failures.append("paired_change_over_3_4:" + model)
    return sorted(set(failures))


def plant_negative_control(report: dict[str, Any]) -> dict[str, Any]:
    mutated = json.loads(json.dumps(report))
    current_quotes = quotation_names(mutated["rules_text"])
    name = next(
        name for name in mutated["first_holdout"]["names"] if name not in current_quotes
    )
    addition = f"\nConstructed quotation control: `{name}`."
    mutated["rules_text"] += addition
    mutated["question"]["breaks"]["instructions"] += addition
    return mutated


def format_interval(value: dict[str, Any], key: str = "bootstrap_95") -> str:
    low, high = value[key]
    return f"{value['value']:.3f} [{low:.3f}, {high:.3f}]"


def format_rate(value: dict[str, Any]) -> str:
    low, high = value["wilson_95"]
    return (
        f"{value['count']}/{value['total']} ({value['rate']:.1%}; {low:.1%}–{high:.1%})"
    )


def render_html(report: dict[str, Any]) -> str:
    rows_292 = []
    rows_holdout = []
    for model in MODELS:
        arm = report["models"][model]
        scored = arm["corrected_292"]
        held = arm["first_holdout"]
        rows_292.append(
            "<tr>"
            f"<td>{escape(model)}</td>"
            f"<td>{format_interval(scored['area'])}</td>"
            f"<td>{format_interval(scored['paired_gain_over_3_5'], 'paired_bootstrap_95')}</td>"
            f"<td>{scored['threshold_fixed_for_holdout']:.6f}</td>"
            "</tr>"
        )
        rows_holdout.append(
            "<tr>"
            f"<td>{escape(model)}</td>"
            f"<td>{format_rate(held['recall'])}</td>"
            f"<td>{format_rate(held['specificity'])}</td>"
            f"<td>{format_interval(held['area'])}</td>"
            f"<td>{format_interval(held['paired_change_over_3_4'], 'paired_bootstrap_95')}</td>"
            f"<td>{held['threshold_from_corrected_292']:.6f}</td>"
            "</tr>"
        )
    return "\n".join(
        [
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="docs-project" content="imas-codex"><meta name="reckon-type" content="evidence"><title>Name reading with clarified rules</title><link rel="stylesheet" href="/_shared/foundation.css"><link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>',
            "<h1>Name reading with clarified rules</h1>",
            f"<p>Rules version {escape(report['rules_version'])}. Both readers were measured on the 292 corrected names and the first holdout. Spend was USD {report['spend']['usd']:.6f} of USD {report['spend']['ceiling_usd']:.2f} on {escape(str(report['placement']['partition']))}.</p>",
            "<h2>292 corrected names</h2>",
            "<table><thead><tr><th>Reader</th><th>Area [bootstrap 95%]</th><th>Paired gain over 3.5 [bootstrap 95%]</th><th>Threshold</th></tr></thead><tbody>",
            *rows_292,
            "</tbody></table>",
            "<h2>First holdout — development figure, not a final measure</h2>",
            "<p>Recall and specificity use thresholds fixed on the corrected 292 names. Area and paired change compare the same coordinator-labelled names with rules 3.4. This holdout shaped the 3.6 rulings.</p>",
            "<table><thead><tr><th>Reader</th><th>Recall [Wilson 95%]</th><th>Specificity [Wilson 95%]</th><th>Area [bootstrap 95%]</th><th>Paired change over 3.4 [bootstrap 95%]</th><th>Fixed threshold</th></tr></thead><tbody>",
            *rows_holdout,
            "</tbody></table>",
            f'<p>The coordinator labels {report["first_holdout"]["name_count"]} names: {report["first_holdout"]["coordinator_counts"]["breaks_a_rule"]} break a rule and {report["first_holdout"]["coordinator_counts"]["conforms"]} conform. The baseline and initial head suite arms each ran four report checks that loaded all 100 rows to test name quotations and one direct read to plant a quote. Those checks computed quotation intersections over the separate protected holdout. No reader verdict, score, or metric used that packet. Source digests and probabilities are in the <a href="/imas-codex/evidence/fragments/names-follow-the-rules/name-reading-round-four.json">machine-readable report</a>.</p>',
            "</main></body></html>\n",
        ]
    )


def measure(input_dir: Path, run: Path) -> int:
    if os.environ.get("SLURM_JOB_PARTITION") != "all_debug":
        raise ValueError("all_debug_required")
    run.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING)
    inputs = load_inputs(input_dir.resolve())
    current_states = inputs["states_292"] + inputs["holdout_states"]
    current_samples = inputs["samples"] + [
        {"name": row["name"], "broken": label}
        for row, label in zip(
            inputs["holdout_packet"], inputs["holdout_labels"], strict=True
        )
    ]
    baseline_jobs = [
        {
            "model": MODELS[0],
            "rules_version": "3.4",
            "question": inputs["question_34"],
            "states": inputs["holdout_states"],
        }
    ]
    current_jobs = [
        {
            "model": model,
            "rules_version": "3.6",
            "question": inputs["question_36"],
            "states": current_states,
        }
        for model in MODELS
    ]
    write_json(
        run / "requests.json",
        {
            "models": list(MODELS),
            "scored_names": [row["name"] for row in inputs["samples"]],
            "first_holdout_names": [row["name"] for row in inputs["holdout_packet"]],
            "baseline_rules_version": "3.4",
            "current_rules_version": "3.6",
            "spend_ceiling_usd": SPEND_LIMIT_USD,
        },
    )
    collector = SHARED["collect"]
    collector.__globals__["MODELS"] = MODELS
    collector.__globals__["CEILING_USD"] = SPEND_LIMIT_USD
    measured_baseline, _, _ = asyncio.run(
        collector(run, baseline_jobs, inputs["holdout_packet"], 0.0)
    )
    measured_current, spend, _ = asyncio.run(
        collector(run, current_jobs, current_samples, 0.0)
    )
    placement = {
        "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    report = build_report(
        inputs, measured_baseline, measured_current, spend, placement, run.resolve()
    )
    failures = check(report)
    if failures:
        for failure in failures:
            print("FAILED " + failure, flush=True)
        raise ValueError("report_check:" + ",".join(failures))
    write_json(REPORT_PATH, report)
    HTML_PATH.write_text(render_html(report), encoding="utf-8")
    print(
        f"MEASURED readers={len(MODELS)} scored=292 holdout={len(inputs['holdout_packet'])} spend={spend:.6f} usd",
        flush=True,
    )
    return 0


def refresh_report_from_saved_probabilities(input_dir: Path, run: Path) -> int:
    previous = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    inputs = load_inputs(input_dir.resolve())
    measured_baseline: dict[tuple[str, str], list[float | None]] = {}
    measured_current: dict[tuple[str, str], list[float | None]] = {}
    for model in MODELS:
        arm = previous["models"][model]
        measured_current[model, "3.6"] = (
            arm["corrected_292"]["probabilities"]
            + arm["first_holdout"]["probabilities"]
        )
        measured_baseline[model, "3.4"] = arm["first_holdout"][
            "baseline_3_4_probabilities"
        ]
    report = build_report(
        inputs,
        measured_baseline,
        measured_current,
        float(previous["spend"]["usd"]),
        previous["placement"],
        run.resolve(),
    )
    failures = check(report)
    if failures:
        for failure in failures:
            print("FAILED " + failure, flush=True)
        raise ValueError("report_check:" + ",".join(failures))
    write_json(REPORT_PATH, report)
    HTML_PATH.write_text(render_html(report), encoding="utf-8")
    print(
        "REFRESHED report metrics from saved probabilities with shared scoring",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--refresh-derived-report", action="store_true")
    parser.add_argument("--plant-negative-control", type=Path)
    args = parser.parse_args()
    if args.check:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        failures = check(report)
        for failure in failures:
            print("FAILED " + failure)
        print("CHECK " + ("FAILED" if failures else "PASSED"))
        return int(bool(failures))
    if args.plant_negative_control:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        write_json(args.plant_negative_control, plant_negative_control(report))
        print("PLANTED a first-holdout name in the rules text")
        return 0
    if args.refresh_derived_report:
        if args.input_dir is None or args.run is None:
            parser.error(
                "--input-dir and --run are required with --refresh-derived-report"
            )
        return refresh_report_from_saved_probabilities(args.input_dir, args.run)
    if args.preflight:
        if args.input_dir is None:
            parser.error("--input-dir is required with --preflight")
        load_inputs(args.input_dir.resolve())
        print(
            "PREFLIGHT passed: corrected=292 first_holdout=100 "
            f"models={len(MODELS)} rules={name_reading.rules_version()}"
        )
        return 0
    if args.input_dir is None or args.run is None:
        parser.error("--input-dir and --run are required")
    return measure(args.input_dir, args.run)


if __name__ == "__main__":
    raise SystemExit(main())
