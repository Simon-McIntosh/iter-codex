"""Score the adopted name reader once on the final holdout.

The holdout is 300 live names no earlier hand read labelled; the packet and the
two blind readings are committed before this node runs. The reader is the
adopted ``perplexity/pplx-decider-v1.2``, with ``perplexity/pplx-decider-v1.3:free``
scored in the same pass as a secondary arm. Both are asked the single whole-rule
question the earlier measure and the names-follow-the-rules rounds use, carrying
the rules 3.6 text rendered from ``sn_composition_rules.yaml``.

Machinery is not reimplemented: the question, the threshold rule, the Wilson
rate function, the AUC and the percentile bootstrap all come from the earlier
measurement script, loaded here by path.

The threshold is fixed on the 292 corrected earlier-labelled names, from each
reader's own probabilities at the same rules text, and written to the run's
state directory before the holdout probabilities are read. Those 292
probabilities are the committed ones from the round-four measurement at the
same, byte-identical question; the threshold rule is re-run on them and its
result is asserted equal to the value that measurement recorded, so no API call
is spent re-deriving a known figure. The holdout itself is read exactly once,
its probabilities cached in the run directory so a report repair never spends a
second read.

Use::

    python final-holdout-score.py score --state-dir DIR
    python final-holdout-score.py check --report FILE
    python final-holdout-score.py negative-control --report FILE --log FILE
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from runpy import run_path
from typing import Any

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

FRAGMENTS = Path(__file__).resolve().parent
PLAN = "decision-reading-lifts-sn-quality"
NODE = "final-holdout-score"
PACKET = FRAGMENTS / "holdout-packet.json"
REFERENCE = FRAGMENTS / "reference-labels.json"
COORDINATOR = FRAGMENTS / "coordinator-reading.json"
SECOND = FRAGMENTS / "second-reading.json"
ROUND_FOUR = (
    ROOT / "docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.json"
)
RULES_FILE = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
RULES_SHA256 = "d0d3d394a25ec79332afcc544a547c971cd735747a136844a816a97b948cf961"
RULES_VERSION = "3.6"

REPORT = FRAGMENTS / f"{NODE}.json"
HTML = FRAGMENTS / f"{NODE}.html"

HOLDOUT_SIZE = 300
EARLIER_SIZE = 292
TARGET_RECALL = 0.90
TARGET_SPECIFICITY = 0.95
SPEND_CEILING = 5.0
PRIMARY = "perplexity/pplx-decider-v1.2"
SECONDARY = "perplexity/pplx-decider-v1.3:free"
ARMS = (PRIMARY, SECONDARY)
LABEL_SETS = ("reference", "coordinator", "second")

SHUFFLES = 1000
SHUFFLE_SEED = 20261204
SHUFFLE_BOUNDS = [0.40, 0.60]
PLANTED_SHUFFLE_AUC = 0.75

CLASSES = ("label_error", "rule_gap", "reader_error")

#: Every disagreement of the adopted reader against the reference label, with
#: its one-line classification. Filled from the first scoring pass and then
#: re-scored from the cached holdout probabilities, which are never re-read.
CLASSIFICATIONS: dict[str, dict[str, str]] = {
    "first_local_tangential_width_of_hard_xray_detector": {
        "class": "reader_error",
        "why": "NR-1 names an aperture as a part; the width is the detector aperture's, not the detector's.",
    },
    "volume_integrated_toroidal_fast_electron_torque_density_due_to_collisions": {
        "class": "reader_error",
        "why": "The volume_integrated prefix states the integration and N.m is the integral of a torque density, so NR-5 is not contradicted.",
    },
    "radial_current_density": {
        "class": "reader_error",
        "why": "NR-1: the generating mechanism changes the number and belongs in the name; the bare component omits due_to_parallel_viscosity.",
    },
    "second_local_tangential_coordinate_of_hard_xray_detector": {
        "class": "reader_error",
        "why": "NR-1 names an outline-vertex coordinate a reference point of a part, not the detector's.",
    },
    "derivative_of_pedestal_electron_pressure_with_respect_to_normalized_poloidal_flux_coordinate": {
        "class": "reader_error",
        "why": "NR-2 leaves the pedestal evaluation context to the definition, and nothing in the name contradicts it.",
    },
    "minimum_force_of_poloidal_field_coil": {
        "class": "rule_gap",
        "why": "NR-3 bounds only throughput ratings; no rule states that a force bound must name the word limit.",
    },
    "toroidal_magnetization_of_ferritic_element": {
        "class": "reader_error",
        "why": "NR-5: magnetization is A.m^-1 and the given unit A.m^-2 contradicts the head quantity.",
    },
    "krypton_prefill_equivalent_electron_count": {
        "class": "reader_error",
        "why": "The name carries equivalent_electron, the form the incumbent accumulated_tritium_prefill_count ruling requires.",
    },
    "first_local_tangential_coordinate_of_bragg_crystal": {
        "class": "reader_error",
        "why": "NR-1 names an outline-vertex coordinate a reference point of a part, not the crystal's.",
    },
    "binormal_coordinate_of_correction_coil": {
        "class": "reader_error",
        "why": "NR-1: the coordinate belongs to a conductor cross-section vertex, which the part rule names as a conductor element.",
    },
    "area_of_flux_loop": {
        "class": "reader_error",
        "why": "NR-1: effective area (flux over mean field) is a different number from the geometric area, and effective is omitted.",
    },
    "resistance_of_toroidal_field_coil": {
        "class": "reader_error",
        "why": "The definition's conductor is the coil's own winding, so the part rule's one-conductor-element case does not apply.",
    },
    "toroidal_counter_passing_current_density": {
        "class": "reader_error",
        "why": "NR-1: counter_passing must qualify a named population noun, not the bare current density.",
    },
    "width_of_wave_beam": {
        "class": "rule_gap",
        "why": "No rule fixes width as the full extent rather than one semi-axis of the cross-section.",
    },
    "second_local_tangential_coordinate_of_diagnostic_aperture": {
        "class": "reader_error",
        "why": "NR-1 names an outline-vertex coordinate a reference point of a part, not the aperture's.",
    },
    "flux_due_to_radiation": {
        "class": "reader_error",
        "why": "The rule that a flux states what it carries is not met; the carried energy is omitted.",
    },
    "derivative_of_electron_temperature_at_pedestal_top_with_respect_to_normalized_poloidal_flux_coordinate": {
        "class": "reader_error",
        "why": "NR-2 leaves the pedestal evaluation context to the definition, and nothing in the name contradicts it.",
    },
    "neutral_beam_charge_number": {
        "class": "reader_error",
        "why": "NR-1: the quantity is the parent ion's pre-neutralization charge number, which the name attributes to the neutral beam.",
    },
    "forward_wave_phase_of_ion_cyclotron_heating_antenna": {
        "class": "reader_error",
        "why": "NR-1 part rule: the phase is one module's, an element part, not the antenna's.",
    },
    "beam_power_normalized_of_beamlet_group": {
        "class": "reader_error",
        "why": "NR-1 part rule: the fraction belongs to one beamlet, an element of the group.",
    },
    "launched_power_per_toroidal_and_poloidal_mode_number_of_lower_hybrid_antenna": {
        "class": "reader_error",
        "why": "NR-5: the definition resolves power per refractive-index interval, not per mode number.",
    },
    "line_integrated_neutral_beam_radiance_at_spectral_line": {
        "class": "reader_error",
        "why": "NR-2 leaves the Stark-component specification to the definition, and the name does not contradict it.",
    },
    "electron_decay_length_over_scrape_off_layer": {
        "class": "reader_error",
        "why": "The decay-length ruling requires naming the quantity that decays, and density is omitted.",
    },
    "vertical_coordinate_of_flux_loop": {
        "class": "reader_error",
        "why": "NR-1: the coordinate is of one associated position point, a reference-point part, not of the loop.",
    },
    "vertical_non_axisymmetric_magnetic_field": {
        "class": "reader_error",
        "why": "NR-1: the definition's external-coil vacuum error field is a different number from the total field the name can denote.",
    },
    "electron_power_at_outer_divertor_target": {
        "class": "reader_error",
        "why": "NR-2 leaves the wetted-surface integration to the definition.",
    },
    "distance_at_pellet_path": {
        "class": "rule_gap",
        "why": "No rule settles whether distance along a path is cumulative from its first point or a plain separation.",
    },
    "first_local_tangential_width_of_optical_element": {
        "class": "reader_error",
        "why": "NR-1 part rule: the width is the opening's clear aperture, a part, not the element's.",
    },
    "radial_separatrix_distance_at_outboard_midplane": {
        "class": "reader_error",
        "why": "NR-2 leaves the flux-surface mapping and the sign convention to the definition.",
    },
    "radial_distance_of_lower_hybrid_antenna": {
        "class": "reader_error",
        "why": "NR-1: the distance is from the antenna mouth, an aperture part, and is not the antenna's own length.",
    },
    "coulomb_logarithm_at_pedestal_top": {
        "class": "reader_error",
        "why": "The Coulomb logarithm is a settled term agreeing with its definition; no rule requires the mechanisms in the name.",
    },
    "first_local_tangential_coordinate_of_hard_xray_detector": {
        "class": "reader_error",
        "why": "NR-1 names an outline-vertex coordinate a reference point of a part, not the detector's.",
    },
    "derivative_of_electron_pressure_at_pedestal_top_with_respect_to_normalized_poloidal_flux_coordinate": {
        "class": "reader_error",
        "why": "NR-2 leaves the pedestal evaluation context to the definition, and nothing in the name contradicts it.",
    },
    "temperature_of_coil_conductor": {
        "class": "reader_error",
        "why": "The conductor is the coil's own material, and the definition's characteristic coordinate does not contradict the name.",
    },
    "neutral_power_at_wall": {
        "class": "reader_error",
        "why": "The name states the carrier (neutral particles) and the locus; no rule requires a different head.",
    },
    "neutral_species_center_of_mass_velocity": {
        "class": "reader_error",
        "why": "NR-1: the definition is the whole plasma's centre-of-mass velocity, a different number from the neutral species'.",
    },
    "toroidal_deuterium_tritium_velocity_at_internal_transport_barrier": {
        "class": "reader_error",
        "why": "The fuel-mix ruling requires the ion class: deuterium_tritium_ion_velocity.",
    },
}

S1 = run_path(str(FRAGMENTS.parent / "decision-reading-lifts-sn-quality-s1.py"))
wilson = S1["wilson"]
fix_threshold = S1["fix_threshold"]
bootstrap_intervals = S1["bootstrap_intervals"]
auc_score = S1["auc_score"]
question_for = S1["question_for"]
earlier_labels = S1["earlier_labels"]
load_snapshot = S1["load_snapshot"]
write_json = S1["write_json"]
sha256_file = S1["sha256_file"]
sha256_bytes = S1["sha256_bytes"]
agreement_block = S1["agreement_block"]
BOOTSTRAP_RESAMPLES = S1["BOOTSTRAP_RESAMPLES"]
BOOTSTRAP_SEED = S1["BOOTSTRAP_SEED"]


def rules_text() -> str:
    from iter_codex.standard_names import name_reading

    text = name_reading.reading_rules_text()
    if name_reading.rules_version() != RULES_VERSION:
        raise ValueError("rules_version_changed")
    if not text.startswith(f"Rules version: {RULES_VERSION}\n"):
        raise ValueError("rendered_rules_version")
    if sha256_file(RULES_FILE) != RULES_SHA256:
        raise ValueError("rules_file_digest_changed")
    return text


def packet_rows() -> list[dict[str, Any]]:
    rows = json.loads(PACKET.read_text(encoding="utf-8"))
    if len(rows) != HOLDOUT_SIZE:
        raise ValueError(f"holdout_size:{len(rows)}")
    return rows


def reference_labels() -> list[dict[str, Any]]:
    record = json.loads(REFERENCE.read_text(encoding="utf-8"))
    rows = record["labels"]
    if len(rows) != HOLDOUT_SIZE:
        raise ValueError(f"reference_size:{len(rows)}")
    return rows


def coordinator_labels() -> dict[str, dict[str, Any]]:
    record = json.loads(COORDINATOR.read_text(encoding="utf-8"))
    return {row["name"]: row for row in record["labels"]}


def second_labels() -> dict[str, dict[str, Any]]:
    record = json.loads(SECOND.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = {}
    for item in record["items"]:
        rows.setdefault(item["name"], item)
    return rows


def earlier_thresholds() -> tuple[dict[str, Any], dict[str, float]]:
    """Fix each arm's threshold on the 292 corrected earlier labels.

    The probabilities are the round-four measurement's, taken at the same
    rules text and the same byte-identical question; the threshold rule itself
    is re-run here, and its result must agree with the value that measurement
    recorded.
    """
    samples = earlier_labels()
    if len(samples) != EARLIER_SIZE:
        raise ValueError(f"earlier_population:{len(samples)}")
    round_four = json.loads(ROUND_FOUR.read_text(encoding="utf-8"))
    recorded_population = round_four["scored_population"]
    names = [row["name"] for row in samples]
    labels = [row["broken"] for row in samples]
    if recorded_population["names"] != names:
        raise ValueError("earlier_population_order")
    if recorded_population["labels"] != labels:
        raise ValueError("earlier_population_labels")
    question_sha = sha256_bytes(
        question_for(rules_text())["breaks"]["instructions"].encode()
    )
    if (
        sha256_bytes(round_four["question"]["breaks"]["instructions"].encode())
        != question_sha
    ):
        raise ValueError("question_differs_from_threshold_source")
    thresholds: dict[str, float] = {}
    provenance: dict[str, Any] = {}
    for model in ARMS:
        block = round_four["models"][model]["corrected_292"]
        probabilities = block["probabilities"]
        if len(probabilities) != EARLIER_SIZE:
            raise ValueError(f"earlier_probabilities:{model}")
        threshold = fix_threshold(
            np.array(labels), np.array(probabilities, dtype=float)
        )
        if threshold is None:
            raise ValueError(f"no_threshold:{model}")
        if not math.isclose(
            float(threshold), float(block["threshold_fixed_for_holdout"]), abs_tol=1e-12
        ):
            raise ValueError(f"threshold_rule_disagrees:{model}")
        thresholds[model] = float(threshold)
        provenance[model] = {
            "threshold": float(threshold),
            "recorded_in_source": float(block["threshold_fixed_for_holdout"]),
            "earlier_probabilities_sha256": sha256_bytes(
                json.dumps(probabilities).encode()
            ),
        }
    block = {
        "population": "292 corrected earlier hand labels",
        "names_sha256": sha256_bytes("\n".join(names).encode()),
        "breaks": int(sum(labels)),
        "conforms": int(len(labels) - sum(labels)),
        "rule": (
            "the shared threshold rule: maximise detections subject to false "
            "alarms at or below 10% of the conforming names"
        ),
        "question_sha256": question_sha,
        "source": {
            "path": str(ROUND_FOUR.relative_to(ROOT)),
            "sha256": sha256_file(ROUND_FOUR),
            "why": (
                "the same reader's own probabilities at the same rules text and "
                "the same byte-identical question, measured before the final "
                "holdout existed; the rule is re-run here and asserted equal to "
                "the value that measurement recorded, so the threshold is fixed "
                "without spending a second call per name"
            ),
        },
        "arms": provenance,
    }
    return block, thresholds


async def _batch(
    records: dict[str, dict[str, Any]],
    names: list[str],
    question: dict[str, Any],
    model: str,
) -> tuple[list[float | None], float]:
    from iter_codex.discovery.base.judgment import decide_batch
    from iter_codex.standard_names.name_reading import _row_text

    states = [{"record": _row_text(records[name])} for name in names]
    answers, spend = await decide_batch(
        states,
        question,
        model=model,
        service="standard-names",
        concurrency=8,
        budget_seconds=None,
    )
    values: list[float | None] = [None] * len(names)
    for index, answer in enumerate(answers):
        if answer is None:
            continue
        values[index] = float(answer[0]["breaks"]["noul"])
    return values, spend


def holdout_probabilities(
    state_dir: Path, question: dict[str, Any], names: list[str], offline: bool = False
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Read the holdout once per arm, caching before anything downstream runs."""
    cache_path = state_dir / "holdout-probabilities.json"
    question_sha = sha256_bytes(question["breaks"]["instructions"].encode())
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )
    records = load_snapshot()
    missing = [name for name in names if name not in records]
    if missing:
        raise ValueError(f"holdout_names_missing_from_snapshot:{missing[:3]}")
    for model in ARMS:
        cached = cache.get(model)
        if (
            cached
            and cached.get("question_sha256") == question_sha
            and cached.get("names") == names
        ):
            values = list(cached["probabilities"])
            spent = float(cached.get("spend_usd") or 0.0)
        else:
            values = [None] * len(names)
            spent = 0.0
        pending = [index for index, value in enumerate(values) if value is None]
        if pending and offline:
            raise ValueError(
                f"offline_cache_miss:{model}:{len(pending)} names would be read"
            )
        if pending:
            fresh, batch_spend = asyncio.run(
                _batch(records, [names[index] for index in pending], question, model)
            )
            spent += batch_spend
            for index, value in zip(pending, fresh, strict=True):
                values[index] = value
        refusals = [
            name for name, value in zip(names, values, strict=True) if value is None
        ]
        cache[model] = {
            "model": model,
            "question_sha256": question_sha,
            "names": names,
            "probabilities": values,
            "refusals": refusals,
            "spend_usd": spent,
        }
        write_json(cache_path, cache, compact=False)
        if refusals:
            raise ValueError(f"holdout_refusals:{model}:{refusals[:5]}")
    spend = float(sum(cache[model]["spend_usd"] for model in ARMS))
    return cache, spend, {"path": str(cache_path), "sha256": sha256_file(cache_path)}


def labels_for(
    set_key: str,
    names: list[str],
    reference: dict[str, dict[str, Any]],
    coordinator: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
) -> tuple[list[int], list[str], list[str]]:
    rows = {"reference": reference, "coordinator": coordinator, "second": second}[
        set_key
    ]
    labels: list[int] = []
    reasons: list[str] = []
    values: list[str] = []
    for name in names:
        row = rows[name]
        reading = row["label"] if set_key == "reference" else row["reading"]
        if reading not in ("conforms", "breaks_a_rule"):
            raise ValueError(f"undecided_label:{set_key}:{name}")
        labels.append(int(reading == "breaks_a_rule"))
        reasons.append(row.get("reason") or "")
        values.append(reading)
    return labels, reasons, values


def arm_scoring(
    model: str,
    threshold: float,
    names: list[str],
    probabilities: list[float],
    label_sets: dict[str, tuple[list[int], list[str], list[str]]],
    definitions: dict[str, str],
    list_disagreements: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for set_key, (labels, reasons, readings) in label_sets.items():
        held = S1["operating_point"](labels, probabilities, threshold)
        boot = bootstrap_intervals(labels, probabilities, threshold)
        flags = [bool(value) for value in held["flags"]]
        rows = []
        for name, label, reason, reading, probability, flag in zip(
            names, labels, reasons, readings, probabilities, flags, strict=True
        ):
            if not (list_disagreements and set_key == "reference"):
                continue
            if bool(label) == flag:
                continue
            verdict = CLASSIFICATIONS.get(name, {})
            rows.append(
                {
                    "name": name,
                    "definition": definitions[name],
                    "reference_label": reading if set_key == "reference" else None,
                    "label": reading,
                    "label_reason": reason,
                    "probability": float(probability),
                    "threshold": float(threshold),
                    "kind": "missed_break" if label else "false_alarm",
                    "classification": verdict.get("class", "unclassified"),
                    "classification_reason": verdict.get("why", ""),
                }
            )
        result[set_key] = {
            "scored_names": len(names),
            "breaks": int(sum(labels)),
            "recall": held["recall"],
            "specificity": held["specificity"],
            "auc": {
                "value": held["auc"],
                "bootstrap_95": boot["auc"],
            },
            "bootstrap_95": {
                "recall": boot["recall"],
                "specificity": boot["specificity"],
            },
            "recall_vs_target": {
                "target": TARGET_RECALL,
                "met": bool(held["recall"]["rate"] >= TARGET_RECALL),
            },
            "specificity_vs_target": {
                "target": TARGET_SPECIFICITY,
                "met": bool(held["specificity"]["rate"] >= TARGET_SPECIFICITY),
            },
            "disagreements": rows,
        }
    return result


def shuffled_area(
    labels: list[int], probabilities: list[float], seed: int, shuffles: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    labels_array = np.array(labels, dtype=int)
    probability = np.array(probabilities, dtype=float)
    values = []
    for _ in range(shuffles):
        shuffled = rng.permutation(labels_array)
        values.append(auc_score(shuffled.tolist(), probability.tolist()))
    values_array = np.array(values, dtype=float)
    return {
        "value": float(values_array.mean()),
        "mean": float(values_array.mean()),
        "median": float(np.median(values_array)),
        "percentile_2_5": float(np.percentile(values_array, 2.5)),
        "percentile_97_5": float(np.percentile(values_array, 97.5)),
        "shuffles": shuffles,
        "seed": seed,
        "bounds": SHUFFLE_BOUNDS,
        "labels": "the reference labels shuffled across the 300 names",
        "probabilities": "the adopted reader's holdout probabilities",
    }


def build_report(
    packet: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    coordinator: dict[str, dict[str, Any]],
    second: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
    fixed: dict[str, float],
    cache: dict[str, Any],
    thresholds_record: dict[str, Any],
    spend: float,
) -> dict[str, Any]:
    names = [row["name"] for row in packet]
    definitions = {row["name"]: row.get("definition") or "" for row in packet}
    reference_by_name = {row["name"]: row for row in reference}
    if set(reference_by_name) != set(names):
        raise ValueError("reference_names")
    label_sets: dict[str, tuple[list[int], list[str], list[str]]] = {}
    for set_key in LABEL_SETS:
        label_sets[set_key] = labels_for(
            set_key, names, reference_by_name, coordinator, second
        )
    text = rules_text()
    question = question_for(text)
    arms = {}
    for model in ARMS:
        probabilities = [float(value) for value in cache[model]["probabilities"]]
        arms[model] = {
            "model": model,
            "role": "adopted reader" if model == PRIMARY else "secondary arm",
            "threshold": fixed[model],
            "scored": arm_scoring(
                model,
                fixed[model],
                names,
                probabilities,
                label_sets,
                definitions,
                list_disagreements=model == PRIMARY,
            ),
            "probabilities": [
                {"name": name, "probability": value}
                for name, value in zip(names, probabilities, strict=True)
            ],
        }
    adopted = arms[PRIMARY]["scored"]["reference"]
    listed = {row["name"] for row in adopted["disagreements"]}
    unused = sorted(set(CLASSIFICATIONS) - listed)
    if unused:
        raise ValueError(f"classification_not_a_disagreement:{unused}")
    adopted["classification_counts"] = {
        name: sum(row["classification"] == name for row in adopted["disagreements"])
        for name in CLASSES
    }
    control = shuffled_area(
        label_sets["reference"][0],
        [float(value) for value in cache[PRIMARY]["probabilities"]],
        SHUFFLE_SEED,
        SHUFFLES,
    )
    coordinator_rows = [
        {
            "item": index + 1,
            "name": name,
            "reading": coordinator[name]["reading"],
            "reason": coordinator[name].get("reason") or "",
        }
        for index, name in enumerate(names)
    ]
    second_rows = [
        {
            "item": index + 1,
            "name": name,
            "reading": second[name]["reading"],
            "reason": second[name].get("reason") or "",
        }
        for index, name in enumerate(names)
    ]
    recomputed = agreement_block(coordinator_rows, second_rows)
    record = json.loads(REFERENCE.read_text(encoding="utf-8"))
    recorded = {
        "agree": record["agreement"]["agree"],
        "of": record["agreement"]["of"],
        "kappa": record["agreement"]["cohens_kappa"],
        "disagreements": record["adjudication"]["disagreements"],
        "resolved_as_second_reader": record["adjudication"][
            "resolved_as_second_reader"
        ],
        "resolved_as_coordinator": record["adjudication"]["resolved_as_coordinator"],
        "breaks_a_rule": record["counts"]["breaks_a_rule"],
        "conforms": record["counts"]["conforms"],
        "decoy_repeat_stability": record["agreement"]["repeat_stability"],
        "reader_break_counts": {
            "coordinator": record["agreement"]["coordinator_breaks"],
            "second": record["agreement"]["second_breaks"],
        },
        "path": str(REFERENCE.relative_to(ROOT)),
        "sha256": sha256_file(REFERENCE),
    }
    if (
        recomputed["agree"] != recorded["agree"]
        or recomputed["decided_names"] != recorded["of"]
        or not math.isclose(recomputed["kappa"], recorded["kappa"], abs_tol=5e-4)
        or recomputed["disagree"] != recorded["disagreements"]
    ):
        raise ValueError("agreement_record_disagrees_with_readings")
    counts_reference = {
        "breaks_a_rule": int(sum(label_sets["reference"][0])),
        "conforms": int(
            len(label_sets["reference"][0]) - sum(label_sets["reference"][0])
        ),
    }
    if counts_reference != {
        "breaks_a_rule": recorded["breaks_a_rule"],
        "conforms": recorded["conforms"],
    }:
        raise ValueError("reference_counts_disagree")
    return {
        "node": NODE,
        "plan": PLAN,
        "status": "complete",
        "design": {
            "holdout_size": HOLDOUT_SIZE,
            "packet": {
                "path": str(PACKET.relative_to(ROOT)),
                "sha256": sha256_file(PACKET),
            },
            "rules": {
                "version": RULES_VERSION,
                "file": {
                    "path": str(RULES_FILE.relative_to(ROOT)),
                    "sha256": sha256_file(RULES_FILE),
                },
                "rendered_text_sha256": sha256_bytes(text.encode()),
                "question_sha256": sha256_bytes(
                    question["breaks"]["instructions"].encode()
                ),
                "question": "one whole-rule question per name, as in the earlier measure",
            },
            "targets": {
                "recall": TARGET_RECALL,
                "specificity": TARGET_SPECIFICITY,
            },
            "bootstrap": {
                "resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "unit": "names, drawn with replacement within the scored population",
                "owner": "the earlier measurement script's interval function",
            },
            "threshold": {
                **thresholds,
                "record": thresholds_record["record"],
                "holdout_probabilities": thresholds_record["cache"],
            },
            "label_sets": {
                "reference": (
                    "the adjudicated reference labels in reference-labels.json, "
                    "read and frozen before any reader verdict on these names"
                ),
                "coordinator": "the coordinating session's blind reading",
                "second": "the independent second reader's blind reading",
            },
            "read_once": (
                "the holdout probabilities were read in one pass per arm and "
                "cached before scoring; a re-score reads the cache, not the names"
            ),
        },
        "arms": arms,
        "adopted_arm": PRIMARY,
        "adopted": adopted,
        "agreement": {
            "recorded": recorded,
            "recomputed": recomputed,
            "restatement": {
                "agree": recorded["agree"],
                "of": recorded["of"],
                "kappa": recorded["kappa"],
                "disagreements": recorded["disagreements"],
                "resolved_as_second_reader": recorded["resolved_as_second_reader"],
                "resolved_as_coordinator": recorded["resolved_as_coordinator"],
                "breaks_a_rule": recorded["breaks_a_rule"],
                "conforms": recorded["conforms"],
                "decoy_repeat_stability": recorded["decoy_repeat_stability"],
            },
        },
        "negative_control": {
            "check": "negative_control_shuffled_auc",
            "observed": control,
            "planted_value": PLANTED_SHUFFLE_AUC,
        },
        "spend": {
            "usd": float(spend),
            "ceiling_usd": SPEND_CEILING,
            "source": "durable per-call cost reported by the decision layer",
        },
    }


def check(report: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if report.get("status") != "complete":
        failures.append("complete_measurement")
    design = report.get("design", {})
    rules = design.get("rules", {})
    if rules.get("version") != RULES_VERSION:
        failures.append("rules_version")
    if rules.get("file", {}).get("sha256") != RULES_SHA256:
        failures.append("rules_file_sha256")
    if not rules.get("question_sha256"):
        failures.append("question_sha256")
    if design.get("holdout_size") != HOLDOUT_SIZE:
        failures.append("holdout_size")
    if not design.get("packet", {}).get("sha256"):
        failures.append("packet_digest")
    threshold = design.get("threshold", {})
    if not threshold.get("question_sha256"):
        failures.append("threshold_question_sha256")
    if threshold.get("question_sha256") != rules.get("question_sha256"):
        failures.append("threshold_same_question")
    if not threshold.get("record", {}).get("recorded_before_holdout_read"):
        failures.append("threshold_fixed_before_holdout")
    if not threshold.get("source", {}).get("sha256"):
        failures.append("threshold_source_recorded")
    if design.get("bootstrap", {}).get("resamples") != BOOTSTRAP_RESAMPLES:
        failures.append("bootstrap_resamples")
    arms = report.get("arms", {})
    if set(arms) != set(ARMS):
        failures.append("two_arms")
    targets = design.get("targets", {})
    for model, arm in arms.items():
        scored = arm.get("scored", {})
        if set(scored) != set(LABEL_SETS):
            failures.append(f"label_sets_present:{model}")
            continue
        for set_key, block in scored.items():
            population = block.get("scored_names")
            if population != HOLDOUT_SIZE:
                failures.append(f"scored_population:{model}:{set_key}")
            if block["recall"]["total"] + block["specificity"]["total"] != population:
                failures.append(f"rate_population:{model}:{set_key}")
            for name in ("recall", "specificity"):
                rate = block[name]
                if rate.get("rate") is None:
                    failures.append(f"rate_present:{model}:{set_key}:{name}")
                    continue
                low, high = rate["wilson_95"]
                if not low <= rate["rate"] <= high:
                    failures.append(f"wilson_brackets_rate:{model}:{set_key}:{name}")
                low, high = block["bootstrap_95"][name]
                if not low <= rate["rate"] <= high:
                    failures.append(f"bootstrap_brackets_rate:{model}:{set_key}:{name}")
            area = block["auc"]["value"]
            low, high = block["auc"]["bootstrap_95"]
            if not 0.0 <= area <= 1.0:
                failures.append(f"auc_in_unit_interval:{model}:{set_key}")
            if not low <= area <= high:
                failures.append(f"bootstrap_brackets_auc:{model}:{set_key}")
            if block["recall_vs_target"]["target"] != targets.get("recall"):
                failures.append(f"recall_target:{model}:{set_key}")
            if block["specificity_vs_target"]["target"] != targets.get("specificity"):
                failures.append(f"specificity_target:{model}:{set_key}")
            for row in block.get("disagreements", []):
                if row.get("kind") not in ("missed_break", "false_alarm"):
                    failures.append(
                        f"disagreement_kind:{model}:{set_key}:{row['name']}"
                    )
                if row.get("classification") not in CLASSES:
                    failures.append(
                        f"disagreement_classified:{model}:{set_key}:{row['name']}"
                    )
                elif not row.get("classification_reason"):
                    failures.append(
                        f"disagreement_reason:{model}:{set_key}:{row['name']}"
                    )
                if row.get("probability") is None:
                    failures.append(f"disagreement_probability:{row['name']}")
    adopted = report.get("adopted", {})
    if not adopted:
        failures.append("adopted_arm_present")
    else:
        rows = adopted.get("disagreements", [])
        expected = (
            adopted["recall"]["total"]
            - adopted["recall"]["count"]
            + adopted["specificity"]["total"]
            - adopted["specificity"]["count"]
        )
        if len(rows) != expected:
            failures.append("adopted_disagreements_complete")
        for row in rows:
            if not row.get("definition"):
                failures.append(f"disagreement_definition:{row['name']}")
        counts = adopted.get("classification_counts") or {}
        if set(counts) != set(CLASSES) or sum(counts.values()) != len(rows):
            failures.append("adopted_classification_counts")
    restated = report.get("agreement", {}).get("restatement", {})
    if (restated.get("agree"), restated.get("of")) != (272, 300):
        failures.append("agreement_restated")
    if not math.isclose(restated.get("kappa", -1), 0.760, abs_tol=5e-4):
        failures.append("agreement_kappa_restated")
    if restated.get("disagreements") != 28:
        failures.append("adjudication_count_restated")
    if (
        restated.get("resolved_as_second_reader", 0)
        + restated.get("resolved_as_coordinator", 0)
        != 28
    ):
        failures.append("adjudication_resolution_restated")
    if (restated.get("breaks_a_rule"), restated.get("conforms")) != (87, 213):
        failures.append("reference_counts_restated")
    if restated.get("decoy_repeat_stability") != {
        "coordinator": "25/25",
        "second": "25/25",
    }:
        failures.append("decoy_stability_restated")
    control = report.get("negative_control", {}).get("observed", {})
    if control.get("shuffles") != SHUFFLES:
        failures.append("negative_control_shuffles")
    value = control.get("value")
    if not isinstance(value, int | float):
        failures.append("negative_control_shuffled_auc")
    elif not SHUFFLE_BOUNDS[0] <= float(value) <= SHUFFLE_BOUNDS[1]:
        failures.append("negative_control_shuffled_auc")
    if control.get("percentile_2_5") is None or control.get("percentile_97_5") is None:
        failures.append("negative_control_percentiles")
    spend = report.get("spend", {}).get("usd")
    if not isinstance(spend, int | float) or spend != spend:
        failures.append("spend_recorded")
    elif spend > SPEND_CEILING:
        failures.append("spend_within_ceiling")
    return failures


def _rate_cell(rate: dict[str, Any], bootstrap: list[float]) -> str:
    if rate["rate"] is None:
        return "n/a"
    return (
        "{}/{} = {:.3f} (Wilson [{:.3f}, {:.3f}]; bootstrap [{:.3f}, {:.3f}])".format(
            rate["count"],
            rate["total"],
            rate["rate"],
            rate["wilson_95"][0],
            rate["wilson_95"][1],
            bootstrap[0],
            bootstrap[1],
        )
    )


def render_html(report: dict[str, Any]) -> str:
    design = report["design"]
    restated = report["agreement"]["restatement"]
    rules = design["rules"]
    control = report["negative_control"]["observed"]
    lines = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta name="docs-project" content="imas-codex">',
        '<meta name="reckon-type" content="evidence">',
        "<title>The adopted reader, scored once on the final holdout</title>",
        '<link rel="stylesheet" href="/_shared/foundation.css">',
        '<link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>',
        "<h1>The adopted reader, scored once on the final holdout</h1>",
        (
            f"<p>{design['holdout_size']} live names, none read by any earlier "
            "reader or rule round, scored once against the adjudicated reference "
            f"labels. Reader: <code>{escape(report['adopted_arm'])}</code>, with "
            f"<code>{escape(SECONDARY)}</code> in the same pass as a secondary arm. "
            f"The question carries rules {escape(rules['version'])}, file sha256 "
            f"<code>{escape(rules['file']['sha256'])}</code>, rendered text sha256 "
            f"<code>{escape(rules['rendered_text_sha256'])}</code>. Thresholds were "
            "fixed on the 292 corrected earlier-labelled names, from each reader's "
            "own probabilities at that same question, and recorded before the "
            "holdout probabilities were read.</p>"
        ),
        "<h2>Recall and specificity at the pre-fixed threshold</h2>",
        "<table><thead><tr><th>arm</th><th>labels</th><th>threshold</th>"
        "<th>recall</th><th>specificity</th><th>AUC (bootstrap 95%)</th>"
        "<th>targets 0.90 / 0.95</th></tr></thead><tbody>",
    ]
    for model, arm in report["arms"].items():
        for set_key in LABEL_SETS:
            block = arm["scored"][set_key]
            lines.append(
                "<tr><td><code>{}</code></td><td>{}</td><td>{:.6f}</td>"
                "<td>{}</td><td>{}</td><td>{:.3f} [{:.3f}, {:.3f}]</td>"
                "<td>{} / {}</td></tr>".format(
                    escape(model),
                    escape(set_key),
                    arm["threshold"],
                    _rate_cell(block["recall"], block["bootstrap_95"]["recall"]),
                    _rate_cell(
                        block["specificity"], block["bootstrap_95"]["specificity"]
                    ),
                    block["auc"]["value"],
                    block["auc"]["bootstrap_95"][0],
                    block["auc"]["bootstrap_95"][1],
                    "met"
                    if block["recall_vs_target"]["met"]
                    else "<strong>MISSED</strong>",
                    "met"
                    if block["specificity_vs_target"]["met"]
                    else "<strong>MISSED</strong>",
                )
            )
    lines.append("</tbody></table>")
    lines.append(
        f"<p>Wilson intervals are on the two rates; AUC carries a percentile "
        f"bootstrap interval over names ({design['bootstrap']['resamples']} "
        f"resamples, seed {design['bootstrap']['seed']}). Every rate is at the "
        "threshold fixed beforehand; none is fitted on the holdout.</p>"
    )
    lines.append("<h2>Inter-reader agreement, restated</h2>")
    lines.append(
        "<p>On the {of} names, the two blind readings agree on {agree} and "
        "disagree on {disagreements}; Cohen's kappa {kappa:.3f}. The "
        "{disagreements} disagreements were adjudicated before any reader verdict "
        "on these names: {second_reader} resolved as the second reader, "
        "{coordinator} as the coordinating session. The reference labels carry "
        "{breaks} breaks and {conforms} conforming names. Decoy repeats were "
        "stable for both readings ({coordinator_stable} coordinator, "
        "{second_stable} second).</p>".format(
            of=restated["of"],
            agree=restated["agree"],
            disagreements=restated["disagreements"],
            kappa=restated["kappa"],
            second_reader=restated["resolved_as_second_reader"],
            coordinator=restated["resolved_as_coordinator"],
            breaks=restated["breaks_a_rule"],
            conforms=restated["conforms"],
            coordinator_stable=restated["decoy_repeat_stability"]["coordinator"],
            second_stable=restated["decoy_repeat_stability"]["second"],
        )
    )
    lines.append(
        "<p>The reader's rates against each reading's own labels appear in the "
        "table above beside the reference figures.</p>"
    )
    lines.append("<h2>Every miss and false alarm of the adopted reader</h2>")
    rows = report["adopted"]["disagreements"]
    lines.append(
        f"<p>The adopted reader against the reference labels: {len(rows)} "
        f"disagreements ({sum(row['kind'] == 'missed_break' for row in rows)} misses, "
        f"{sum(row['kind'] == 'false_alarm' for row in rows)} false alarms), each "
        f"classified as a label error, a rule gap or a reader error: "
        f"{report['adopted']['classification_counts']['label_error']} label errors, "
        f"{report['adopted']['classification_counts']['rule_gap']} rule gaps, "
        f"{report['adopted']['classification_counts']['reader_error']} reader "
        "errors.</p>"
    )
    if rows:
        lines.append(
            "<table><thead><tr><th>name</th><th>definition</th>"
            "<th>reference label and reason</th><th>kind</th>"
            "<th>probability</th><th>class</th><th>why</th></tr></thead><tbody>"
        )
        for row in rows:
            lines.append(
                "<tr><td><code>{}</code></td><td>{}</td><td><strong>{}</strong>: "
                "{}</td><td>{}</td><td>{:.4f}</td><td>{}</td><td>{}</td></tr>".format(
                    escape(row["name"]),
                    escape(row["definition"]),
                    escape(row["label"]),
                    escape(row["label_reason"]),
                    escape(row["kind"]),
                    row["probability"],
                    escape(row["classification"]),
                    escape(row["classification_reason"]),
                )
            )
        lines.append("</tbody></table>")
    else:
        lines.append("<p>None.</p>")
    lines.append("<h2>Negative control</h2>")
    lines.append(
        "<p>The adopted reader's holdout probabilities against the reference "
        "labels shuffled across names, {shuffles} shuffles at fixed seed {seed}: "
        "area {value:.3f}, median {median:.3f}, 2.5th percentile "
        "{low:.3f}, 97.5th {high:.3f}. The check accepts only an area in "
        "[{b0:.2f}, {b1:.2f}].</p>".format(
            shuffles=control["shuffles"],
            seed=control["seed"],
            value=control["value"],
            median=control["median"],
            low=control["percentile_2_5"],
            high=control["percentile_97_5"],
            b0=control["bounds"][0],
            b1=control["bounds"][1],
        )
    )
    lines.append(
        f"<p>Spend: USD {report['spend']['usd']:.9f} against a ceiling of "
        f"USD {report['spend']['ceiling_usd']:.2f}. Packet digest "
        f"<code>{escape(design['packet']['sha256'][:24])}</code>; reference "
        f"digest <code>{escape(report['agreement']['recorded']['sha256'][:24])}"
        "</code>.</p>"
    )
    lines.append("</main></body></html>")
    return "\n".join(lines) + "\n"


def record_thresholds(state_dir: Path, thresholds: dict[str, Any]) -> dict[str, Any]:
    """Write the threshold record before any holdout call is made."""
    path = state_dir / "thresholds.json"
    record = {
        "recorded_before_holdout_read": True,
        "thresholds": thresholds,
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("thresholds") != thresholds:
            raise ValueError("threshold_record_changed")
        record["recorded_at"] = existing.get("recorded_at")
        record["path"] = str(path)
        record["sha256"] = sha256_file(path)
        return record
    record["recorded_at"] = datetime.now(UTC).isoformat()
    write_json(path, record, compact=False)
    record["path"] = str(path)
    record["sha256"] = sha256_file(path)
    return record


def score(state_dir: Path, offline: bool = False) -> int:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    thresholds, fixed = earlier_thresholds()
    record = record_thresholds(state_dir, thresholds)
    packet = packet_rows()
    names = [row["name"] for row in packet]
    text = rules_text()
    question = question_for(text)
    cache, spend, cache_record = holdout_probabilities(
        state_dir, question, names, offline=offline
    )
    report = build_report(
        packet,
        reference_labels(),
        coordinator_labels(),
        second_labels(),
        thresholds,
        fixed,
        cache,
        {"record": record, "cache": cache_record},
        spend,
    )
    failures = check(report)
    write_json(REPORT, report)
    HTML.write_text(render_html(report), encoding="utf-8")
    for failure in failures:
        print(f"CHECK FAILED {failure}")
    print(
        f"SCORED holdout={HOLDOUT_SIZE} arms={len(report['arms'])} "
        f"spend={report['spend']['usd']:.9f} failures={len(failures)}"
    )
    for model, arm in report["arms"].items():
        print(f"  {model} threshold {arm['threshold']:.9f}")
        for set_key in LABEL_SETS:
            block = arm["scored"][set_key]
            print(
                "    {:<12} n={} breaks={} recall {:.4f} [{:.4f}, {:.4f}] "
                "specificity {:.4f} [{:.4f}, {:.4f}] auc {:.4f} [{:.4f}, {:.4f}] "
                "disagreements {}".format(
                    set_key,
                    block["scored_names"],
                    block["breaks"],
                    block["recall"]["rate"],
                    block["recall"]["wilson_95"][0],
                    block["recall"]["wilson_95"][1],
                    block["specificity"]["rate"],
                    block["specificity"]["wilson_95"][0],
                    block["specificity"]["wilson_95"][1],
                    block["auc"]["value"],
                    block["auc"]["bootstrap_95"][0],
                    block["auc"]["bootstrap_95"][1],
                    len(block["disagreements"]),
                )
            )
    print(
        "  shuffled-label area {:.4f} [{:.4f}, {:.4f}] over {} shuffles".format(
            report["negative_control"]["observed"]["value"],
            report["negative_control"]["observed"]["percentile_2_5"],
            report["negative_control"]["observed"]["percentile_97_5"],
            report["negative_control"]["observed"]["shuffles"],
        )
    )
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("score", "check", "negative-control"))
    parser.add_argument("--state-dir", type=Path, required=False)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.command == "score":
        if args.state_dir is None:
            parser.error("score needs --state-dir")
        return score(args.state_dir, offline=args.offline)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.command == "check":
        failures = check(report)
        for failure in failures:
            print(f"CHECK FAILED {failure}")
        print(f"CHECK {'OK' if not failures else 'FAILED'} failures={len(failures)}")
        return 1 if failures else 0
    planted = json.loads(json.dumps(report))
    observed = planted["negative_control"]["observed"]
    observed["value"] = PLANTED_SHUFFLE_AUC
    observed["mean"] = PLANTED_SHUFFLE_AUC
    planted["report_sha256"] = sha256_bytes(
        json.dumps(planted, sort_keys=True).encode()
    )
    failures = check(planted)
    lines = [
        "# command: python final-holdout-score.py negative-control "
        f"--report {args.report} --log {args.log}",
        f"# revision: {os.environ.get('FH_REVISION', 'unknown')}",
        f"# tree: {Path.cwd()}",
        f"# planted report: {args.report}",
        f"# planted negative_control.observed.value={PLANTED_SHUFFLE_AUC}",
    ]
    for failure in failures:
        print(f"CHECK FAILED {failure}")
        lines.append(f"CHECK FAILED {failure}")
    status = 1 if failures else 0
    print(f"NEGATIVE CONTROL {'REFUSED' if failures else 'PASSED'} exit={status}")
    lines.append(
        f"NEGATIVE CONTROL {'REFUSED' if failures else 'PASSED'} exit={status}"
    )
    lines.append(f"EXIT={status}")
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        print("\n".join(lines))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
