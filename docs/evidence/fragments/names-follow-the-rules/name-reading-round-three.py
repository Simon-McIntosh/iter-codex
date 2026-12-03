"""Separate label corrections, example quotation and rule additions in a reader."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import random
import re
import socket
import subprocess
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
from iter_codex.standard_names.benchmark import wilson_interval  # noqa: E402

FRAGMENTS = Path(__file__).parent
REPORT_PATH = FRAGMENTS / "name-reading-round-three.json"
HTML_PATH = REPORT_PATH.with_suffix(".html")
HOLDOUT_PATH = FRAGMENTS / "round-three/holdout-packet.json"
RULES_PATH = ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"
FIGURE_DIR = ROOT / "docs/figures/names-follow-the-rules/name-reading-round-three"
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_DIGEST = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
ORIGINAL_REVISION = "e36e9024245bdc68fb07b3887acfa6afd530298c"
MODELS = ("perplexity/pplx-decider-v1.2", "perplexity/pplx-decider-v1.3:free")
CELLS = ("original", "corrected", "dequoted", "updated")
CELL_LABELS = {
    "original": "Original labels; rules 3.4",
    "corrected": "Corrected labels; rules 3.4",
    "dequoted": "Corrected labels; rules 3.4, unquoted",
    "updated": "Corrected labels; rules 3.5",
}
EXAMPLE_REPLACEMENTS = {
    "beryllium_density": "beryllium_density_at_magnetic_axis",
    "center_of_mass_velocity": "parallel_center_of_mass_velocity",
    "deuterium_tritium_density_at_limiter": "deuterium_tritium_density_at_magnetic_axis",
    "neutral_particle_flux_at_wall_due_to_pumping": "neutral_particle_flux_of_calibration_vessel_due_to_pumping",
    "perturbed_gyrocenter_pressure_bessel_0": "perturbed_gyrocenter_parallel_pressure_bessel_2",
    "pressure_bessel_1": "parallel_pressure_bessel_2",
    "radius": "radius_of_calibration_optic",
    "thermal_ion_power_at_inside_flux_surface": "thermal_electron_power_of_calibration_plasma",
    "total_particle_source_rate_due_to_neutral_beam_shinethrough": "particle_source_rate_of_calibration_plasma_due_to_escape",
    "perturbed_electrostatic_potential_real_part": "perturbed_electrostatic_potential_imaginary_part",
    "vertical_coordinate_of_measurement_position": "vertical_coordinate_of_coordinate_system",
}
BOOTSTRAPS = 2000
CEILING_USD = 10.0
SHARED = run_path(str(FRAGMENTS / "name-reading-round-two.py"))
SCORING = SHARED["SHARED_SCORING"]


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def render_rules(config: dict[str, Any]) -> str:
    original_loader = name_reading.rules_config
    try:
        name_reading.rules_config = lambda: config
        return name_reading.reading_rules_text.__wrapped__()
    finally:
        name_reading.rules_config = original_loader


def dequote(original: str) -> str:
    """Change examples and their local descriptions, retaining the adopted rules."""
    text = original
    for old, replacement in EXAMPLE_REPLACEMENTS.items():
        text = text.replace(f"`{old}`", f"`{replacement}`")
        text = text.replace(f'"{old}"', f'"{replacement}"')
    text = text.replace(
        "`outline` is a registered geometry carrier",
        "The outline token is a registered geometry carrier",
    )
    text = text.replace(
        "The name `thermal_electron_power_of_calibration_plasma`",
        "Constructed example: the name `thermal_electron_power_of_calibration_plasma`",
    )
    text = text.replace(
        "A unit of 1 is named as normalized; `parallel_pressure_bessel_2`",
        "A unit of 1 is named as normalized; the constructed names\n      `parallel_pressure_bessel_2`",
    )
    text = text.replace(
        "flux; `neutral_particle_flux_of_calibration_vessel_due_to_pumping`",
        "flux; the constructed name\n      `neutral_particle_flux_of_calibration_vessel_due_to_pumping`",
    )
    text = text.replace(
        "not a source; `particle_source_rate_of_calibration_plasma_due_to_escape`",
        "not a source; the constructed name\n      `particle_source_rate_of_calibration_plasma_due_to_escape`",
    )
    text = text.replace(
        "The name `radius_of_calibration_optic`",
        "The constructed name `radius_of_calibration_optic`",
    )
    text = text.replace(
        "`deuterium_tritium_density_at_magnetic_axis`, both defined",
        "the constructed `deuterium_tritium_density_at_magnetic_axis`, both defined",
    )
    text = text.replace(
        "`parallel_pressure_bessel_2` and `perturbed_gyrocenter_parallel_pressure_bessel_2` are",
        "The constructed names `parallel_pressure_bessel_2` and `perturbed_gyrocenter_parallel_pressure_bessel_2` are",
    )
    text = text.replace(
        "Flux is per area. `neutral_particle_flux_of_calibration_vessel_due_to_pumping`",
        "Flux is per area. The constructed name `neutral_particle_flux_of_calibration_vessel_due_to_pumping`",
    )
    text = text.replace(
        "`particle_source_rate_of_calibration_plasma_due_to_escape` is a",
        "the constructed name `particle_source_rate_of_calibration_plasma_due_to_escape` is a",
    )
    text = text.replace(
        "which kind. `thermal_electron_power_of_calibration_plasma`",
        "which kind. The constructed name `thermal_electron_power_of_calibration_plasma`",
    )
    text = text.replace(
        "`beryllium_density_at_magnetic_axis` becomes\n      `beryllium_ion_density`",
        "`beryllium_density_at_magnetic_axis` becomes\n      `beryllium_ion_density_at_magnetic_axis`",
    )
    text = text.replace(
        "`deuterium_tritium_ion_density_at_limiter`",
        "`deuterium_tritium_ion_density_at_magnetic_axis`",
    )
    return text


def quotation_names(text: str) -> set[str]:
    names = set(re.findall(r"`([a-z][a-z0-9_]*)`", text))
    names.update(re.findall(r"\(([a-z][a-z0-9_]*)\):", text))
    return names


def config_example_names(config: dict[str, Any]) -> set[str]:
    names = quotation_names(json.dumps(config))
    for rule in config["composition_rules"]:
        names.update(rule.get("examples_good") or [])
        names.update(rule.get("examples_bad") or [])
    names.update(row["example"] for row in config.get("edge_case_rulings", []))
    return names


def rates(success: int, total: int) -> dict[str, Any]:
    return {
        "count": int(success),
        "total": int(total),
        "rate": success / total if total else None,
        "wilson_95": list(wilson_interval(int(success), int(total))),
    }


# Shared scoring retains threshold selection and seed rotations; only the
# interval calculation is bound to the repository's canonical implementation.
SCORING["score"].__globals__["rates"] = rates


def input_path(name: str) -> Path:
    local = FRAGMENTS / "round-three" / name
    if local.exists():
        return local
    return (
        Path(
            "/home/ITER/mcintos/Code/imas-codex/docs/evidence/fragments/names-follow-the-rules/round-three"
        )
        / name
    )


def load_inputs() -> dict[str, Any]:
    assert digest(SNAPSHOT.read_bytes()) == SNAPSHOT_DIGEST, "snapshot_digest"
    records = {
        row["sn_id"]: row for row in map(json.loads, SNAPSHOT.read_text().splitlines())
    }
    reference_path = FRAGMENTS / "name-reading-round-two.json"
    reference = json.loads(reference_path.read_text())
    assert reference["rules_version"] == "3.4"
    samples = reference["samples"]
    assert len(samples) == 292 and len({r["name"] for r in samples}) == 292
    assert sorted({r["seed"] for r in samples}) == [20261202, 20261203, 20261204]
    corrections_path = input_path("label-corrections.json")
    corrections = json.loads(corrections_path.read_text())["corrections"]
    assert len(corrections) == 11
    corrected = copy.deepcopy(samples)
    for correction in corrections:
        row = next(r for r in corrected if r["name"] == correction["name"])
        assert row["seed"] == correction["seed"]
        assert bool(row["broken"]) == (correction["from"] == "breaks_a_rule")
        row["broken"] = int(correction["to"] == "breaks_a_rule")
        row["hand"] = correction["to"]
        if "verdict" in row:
            row["verdict"] = correction["to"]
    holdout = json.loads(HOLDOUT_PATH.read_text())
    excluded = {r["name"] for r in samples}
    exclusion_paths = []
    for path in sorted(FRAGMENTS.glob("*hand-read*.json")):
        document = json.loads(path.read_text())
        excluded.update(row["name"] for row in document.get("rows", []))
        exclusion_paths.append(
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path.read_bytes())}
        )
    packet_path = input_path("packet.json")
    packet = json.loads(packet_path.read_text())
    excluded.update(row["name"] for row in packet)
    eligible = sorted(
        [row for row in records.values() if row["sn_id"] not in excluded],
        key=lambda row: row["sn_id"],
    )
    drawn = random.Random(20261206).sample(eligible, 100)
    expected_holdout = [
        {
            "name": r["sn_id"],
            "unit": r.get("unit"),
            "definition": r.get("description", ""),
            "documentation": r.get("documentation", ""),
            "sources": r.get("source_descriptions", []),
        }
        for r in drawn
    ]
    assert holdout == expected_holdout, "holdout_draw"
    original_yaml = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "show",
            f"{ORIGINAL_REVISION}:iter_codex/llm/config/sn_composition_rules.yaml",
        ],
        text=True,
    )
    original_rules = render_rules(yaml.safe_load(original_yaml))
    assert original_rules == reference["rules_text"], "original_rules_reproduction"
    dequoted_yaml = dequote(original_yaml)
    dequoted_rules = render_rules(yaml.safe_load(dequoted_yaml))
    updated_rules = name_reading.reading_rules_text()
    forbidden = {r["name"] for r in samples + holdout}
    assert not config_example_names(yaml.safe_load(dequoted_yaml)) & forbidden, (
        "dequoted_yaml_quotation"
    )
    assert (
        not config_example_names(yaml.safe_load(RULES_PATH.read_text())) & forbidden
    ), "current_yaml_quotation"
    assert name_reading.rules_version() == "3.5"
    texts = {
        "original": original_rules,
        "corrected": original_rules,
        "dequoted": dequoted_rules,
        "updated": updated_rules,
    }
    prefix = reference["question"]["breaks"]["instructions"].split(
        "\n\nRules version:", 1
    )[0]
    questions = {
        cell: {"breaks": {"type": "noul", "instructions": prefix + "\n\n" + text}}
        for cell, text in texts.items()
    }
    return {
        "records": records,
        "samples": samples,
        "corrected_samples": corrected,
        "corrections": corrections,
        "holdout": holdout,
        "questions": questions,
        "rules_texts": texts,
        "reference": reference,
        "inputs": {
            "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_DIGEST},
            "reference": {
                "path": str(reference_path.relative_to(ROOT)),
                "sha256": digest(reference_path.read_bytes()),
            },
            "original_rules_revision": ORIGINAL_REVISION,
            "original_rules_sha256": digest(original_yaml.encode()),
            "dequoted_rules_yaml_sha256": digest(dequoted_yaml.encode()),
            "corrections": {
                "path": str(corrections_path),
                "sha256": digest(corrections_path.read_bytes()),
            },
            "packet": {
                "path": str(packet_path),
                "sha256": digest(packet_path.read_bytes()),
                "names": [row["name"] for row in packet],
            },
            "hand_reads": exclusion_paths,
            "holdout": {
                "path": str(HOLDOUT_PATH.relative_to(ROOT)),
                "sha256": digest(HOLDOUT_PATH.read_bytes()),
                "seed": 20261206,
                "eligible": len(eligible),
                "excluded": len(excluded),
                "model_calls": 0,
            },
            "rules_file_sha256": digest(RULES_PATH.read_bytes()),
        },
    }


def paired_labels(
    before: list[dict], after: list[dict], values: list[float], seed: int
) -> dict[str, Any]:
    """Resample identical identities while evaluating each arm's own labels."""
    labels_before = np.array([r["broken"] for r in before])
    labels_after = np.array([r["broken"] for r in after])
    probability = np.array(values)
    curve = SCORING["_curve"]
    auc = SCORING["auc"]
    groups = [
        np.array(
            [
                i
                for i, row in enumerate(before)
                if (row["seed"], row["broken"], after[i]["broken"]) == key
            ],
            dtype=int,
        )
        for key in sorted(
            {(r["seed"], r["broken"], after[i]["broken"]) for i, r in enumerate(before)}
        )
    ]

    def difference(indices):
        return float(
            auc(*curve(labels_after[indices], probability[indices]))
            - auc(*curve(labels_before[indices], probability[indices]))
        )

    rng = np.random.default_rng(seed)
    gains = [
        difference(SCORING["_sampled_indices"](rng, groups)) for _ in range(BOOTSTRAPS)
    ]
    return {
        "value": difference(np.arange(len(before))),
        "paired_bootstrap_95": np.quantile(gains, [0.025, 0.975]).tolist(),
        "replicates": BOOTSTRAPS,
        "resampling": "identical rows within seed and original/corrected class pairs",
    }


def create_report(
    inputs: dict, measured: dict, spend: float, placement: dict, run: Path
) -> dict:
    arms = {}
    for model_index, model in enumerate(MODELS):
        baseline = inputs["reference"]["arms"][model]["probabilities"]
        assert len(baseline) == 292 and all(v is not None for v in baseline)
        probabilities = {
            "original": baseline,
            "corrected": baseline,
            "dequoted": measured[model, "3.4-dequoted"],
            "updated": measured[model, "3.5"],
        }
        cells = {}
        for cell_index, cell in enumerate(CELLS):
            samples = (
                inputs["samples"] if cell == "original" else inputs["corrected_samples"]
            )
            result = SCORING["score"](
                samples, probabilities[cell], 20261240 + 10 * model_index + cell_index
            )
            result["area"] = result.pop("auc")
            cells[cell] = {
                "labels": "original" if cell == "original" else "corrected",
                "rules_version": "3.5" if cell == "updated" else "3.4",
                "rules_key": "original" if cell == "corrected" else cell,
                "probability_source": "saved rules-3.4 endpoint responses"
                if cell in {"original", "corrected"}
                else "matched endpoint query",
                **result,
            }
        transitions = {}
        for index, (before, after) in enumerate(
            zip(CELLS[:-1], CELLS[1:], strict=True)
        ):
            gain = (
                paired_labels(
                    inputs["samples"],
                    inputs["corrected_samples"],
                    baseline,
                    20261300 + model_index,
                )
                if before == "original"
                else SCORING["paired_gain"](
                    inputs["corrected_samples"],
                    probabilities[before],
                    probabilities[after],
                    20261310 + 10 * model_index + index,
                )
            )
            gain["held_out_rate_deltas"] = [
                {
                    "calibration_seed": b["calibration_seed"],
                    **{
                        rate: a["held_out"][rate]["rate"] - b["held_out"][rate]["rate"]
                        for rate in ("detection", "false_alarm")
                    },
                }
                for b, a in zip(
                    cells[before]["rotations"], cells[after]["rotations"], strict=True
                )
            ]
            transitions[f"{before}_to_{after}"] = gain
        arms[model] = {"cells": cells, "paired_gains": transitions}
    receipts = run / "decision-receipts.jsonl"
    responses = run / "endpoint-responses.jsonl"
    return {
        "status": "complete",
        "rules_version": "3.5",
        "scored_names": 292,
        "samples": inputs["samples"],
        "corrected_samples": inputs["corrected_samples"],
        "corrections": inputs["corrections"],
        "cells_order": list(CELLS),
        "models": arms,
        "rule_sets": {
            cell: {
                "rules_text": inputs["rules_texts"][cell],
                "question": inputs["questions"][cell],
            }
            for cell in ("original", "dequoted", "updated")
        },
        "example_replacements": EXAMPLE_REPLACEMENTS,
        "quotation_policy": "Original and corrected cells intentionally preserve the quoted historical rules. Dequoted and updated cells and the current YAML must quote no scored or final-holdout name.",
        "method": "Identical single whole-rule-set question and record text. Three rotations calibrate on one seed at false alarms <=10% and transfer to the other two. Areas use 2000 seed/class-stratified bootstrap resamples; paired gains use identical rows, with original/corrected class-pair strata for label changes. Rates use benchmark.wilson_interval. Rate deltas are paired point estimates, not confidence intervals. The two label cells reuse identical saved probabilities, isolating scoring changes from new calls.",
        "placement": placement,
        "spend": {
            "usd": spend,
            "ceiling_usd": CEILING_USD,
            "unused_reason": "Only two new rule texts require endpoint calls; saved original-text probabilities serve both label cells.",
        },
        "inputs": inputs["inputs"],
        "receipts": {
            "path": str(receipts),
            "sha256": digest(receipts.read_bytes()),
            "rows": len(receipts.read_text().splitlines()),
            "responses_path": str(responses),
            "responses_sha256": digest(responses.read_bytes()),
        },
        "adoption": "No reader is adopted by this measurement.",
    }


def check(report: dict[str, Any]) -> list[str]:
    failures = []
    samples = report.get("samples", [])
    corrected = report.get("corrected_samples", [])
    holdout = json.loads(HOLDOUT_PATH.read_text())
    forbidden = {row["name"] for row in samples + holdout}
    if report.get("status") != "complete":
        failures.append("complete_measurement")
    if len(samples) != 292 or len(corrected) != 292:
        failures.append("scored_population")
    if len(report.get("corrections", [])) != 11:
        failures.append("eleven_label_corrections")
    if len(holdout) != 100 or any(
        set(row) != {"name", "unit", "definition", "documentation", "sources"}
        for row in holdout
    ):
        failures.append("unread_holdout")
    if forbidden.intersection(
        config_example_names(yaml.safe_load(RULES_PATH.read_text()))
    ):
        failures.append("scored_or_holdout_name_quotation:rules_file")
    if set(report.get("models", {})) != set(MODELS):
        failures.append("two_models")
    if report.get("spend", {}).get("usd", math.inf) > CEILING_USD:
        failures.append("spend_ceiling")
    if report.get("placement", {}).get("partition") != "all_debug":
        failures.append("all_debug_placement")
    for model, arm in report.get("models", {}).items():
        if set(arm.get("cells", {})) != set(CELLS):
            failures.append("four_cells:" + model)
        cells = arm.get("cells", {})
        for cell, result in cells.items():
            specification = report.get("rule_sets", {}).get(result.get("rules_key"), {})
            text = specification.get("rules_text", "")
            instructions = (
                specification.get("question", {})
                .get("breaks", {})
                .get("instructions", "")
            )
            if cell in {"dequoted", "updated"}:
                overlap = quotation_names(text + "\n" + instructions) & forbidden
                if overlap:
                    failures.append(
                        "scored_or_holdout_name_quotation:"
                        + model
                        + ":"
                        + cell
                        + ":"
                        + ",".join(sorted(overlap))
                    )
            if cell == "updated" and text != name_reading.reading_rules_text():
                failures.append("current_rules_rendering:" + model)
            if not instructions.endswith("\n\n" + text):
                failures.append("question_rules_binding:" + model + ":" + cell)
            probabilities = result.get("probabilities", [])
            if len(probabilities) != 292 or any(
                not isinstance(p, int | float) or not 0 <= p <= 1 for p in probabilities
            ):
                failures.append("probabilities:" + model + ":" + cell)
            if result.get("refusals"):
                failures.append("refusals:" + model + ":" + cell)
            if len(result.get("area", {}).get("bootstrap_95", [])) != 2:
                failures.append("area_interval:" + model + ":" + cell)
            if len(result.get("rotations", [])) != 3:
                failures.append("three_rotations:" + model + ":" + cell)
            labels = samples if cell == "original" else corrected
            for rotation in result.get("rotations", []):
                seed = rotation["calibration_seed"]
                for section, selected in (
                    ("calibration", [r for r in labels if r["seed"] == seed]),
                    ("held_out", [r for r in labels if r["seed"] != seed]),
                ):
                    for rate, broken in (("detection", 1), ("false_alarm", 0)):
                        value = rotation.get(section, {}).get(rate, {})
                        count = sum(r["broken"] == broken for r in selected)
                        if (
                            value.get("total") != count
                            or len(value.get("wilson_95", [])) != 2
                        ):
                            failures.append("held_out_rates:" + model + ":" + cell)
                        elif value != rates(value["count"], count):
                            failures.append("wilson_interval:" + model + ":" + cell)
        if cells.get("original", {}).get("probabilities") != cells.get(
            "corrected", {}
        ).get("probabilities"):
            failures.append("label_effect_confounded:" + model)
        if set(arm.get("paired_gains", {})) != {
            f"{a}_to_{b}" for a, b in zip(CELLS[:-1], CELLS[1:], strict=True)
        }:
            failures.append("adjacent_gains:" + model)
        for key, gain in arm.get("paired_gains", {}).items():
            before, after = key.split("_to_")
            expected = cells[after]["area"]["value"] - cells[before]["area"]["value"]
            if (
                not math.isclose(gain["value"], expected, abs_tol=1e-12)
                or len(gain.get("paired_bootstrap_95", [])) != 2
            ):
                failures.append("paired_gain:" + model + ":" + key)
    return sorted(set(failures))


def plant(report: dict[str, Any]) -> dict[str, Any]:
    mutated = copy.deepcopy(report)
    result = mutated["rule_sets"]["dequoted"]
    extra = f"\nConstructed counterexample: `{report['samples'][0]['name']}`."
    result["rules_text"] += extra
    result["question"]["breaks"]["instructions"] += extra
    return mutated


def render_html(report: dict) -> str:
    summary_rows = []
    rotation_rows = []
    gain_rows = []
    for model, arm in report["models"].items():
        for cell in CELLS:
            result = arm["cells"][cell]
            summary_rows.append(
                [
                    escape(model),
                    CELL_LABELS[cell],
                    SHARED["format_area"](result["area"]),
                ]
            )
            for rotation in result["rotations"]:
                rotation_rows.append(
                    [
                        escape(model),
                        CELL_LABELS[cell],
                        str(rotation["calibration_seed"]),
                        SHARED["format_rate"](rotation["held_out"]["detection"]),
                        SHARED["format_rate"](rotation["held_out"]["false_alarm"]),
                    ]
                )
        for key, gain in arm["paired_gains"].items():
            gain_rows.append(
                [
                    escape(model),
                    escape(key.replace("_to_", " → ")),
                    SHARED["format_gain"](gain),
                ]
            )
    table = SHARED["table"]
    corrections = [
        [escape(r["name"]), escape(r["from"] + " → " + r["to"]), escape(r["reason"])]
        for r in report["corrections"]
    ]
    intervals = [
        gain["paired_bootstrap_95"]
        for arm in report["models"].values()
        for gain in arm["paired_gains"].values()
    ]
    interpretation = (
        "Every adjacent paired interval includes zero: this experiment does "
        "not establish a detection-area gain from corrected labels, replacing "
        "quoted examples, or the added rules. The added rules record the "
        "adopted semantic distinctions independently of this uncertainty."
        if all(low <= 0 <= high for low, high in intervals)
        else "Paired intervals below describe which changes the measurement resolves."
    )
    return "\n".join(
        [
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="docs-project" content="imas-codex"><meta name="reckon-type" content="evidence"><title>Labels, quotations and naming rules</title><link rel="stylesheet" href="/_shared/foundation.css"><link rel="stylesheet" href="/_shared/evidence.css"></head><body><main>',
            "<h1>Labels, quotations and naming rules</h1>",
            "<p>" + escape(interpretation) + "</p>",
            f"<p>Two readers, 292 names, three threshold rotations and four cells separate label corrections, removing scored examples and adding rules. Spend USD {report['spend']['usd']:.6f} of USD 10. Calls ran on all_debug, job {report['placement']['job']}. No reader is adopted.</p>",
            '<figure><img src="/imas-codex/figures/names-follow-the-rules/name-reading-round-three/area-and-gain.svg" alt="Area intervals and adjacent paired changes for two readers"><figcaption>Area and paired bootstrap 95% intervals. Each panel names its reader. Grey shows the historical and intermediate cells; blue highlights the updated rules. Paired changes separate labels, examples and rules.</figcaption></figure>',
            table(["Reader", "Cell", "Area [bootstrap 95%]"], summary_rows),
            "<h2>Paired changes</h2>",
            table(
                ["Reader", "Adjacent cells", "Area change [paired bootstrap 95%]"],
                gain_rows,
            ),
            "<h2>Held-out threshold rotations</h2><p>One seed calibrates detection at at most 10% false alarms, and the threshold transfers to the other two seeds. The three held-out sets overlap and must not be pooled as independent observations.</p>",
            table(
                [
                    "Reader",
                    "Cell",
                    "Calibration seed",
                    "Detection [Wilson 95%]",
                    "False alarms [Wilson 95%]",
                ],
                rotation_rows,
            ),
            "<h2>Eleven adjudicated corrections</h2>",
            table(["Name", "Label", "Reason"], corrections),
            "<h2>Quotation and holdout controls</h2><p>The first two cells intentionally preserve the historical quoted rules. Both new texts exclude scored and holdout names. Constructed examples are marked in the rules. A planted scored-name quotation must fail the report check. The final holdout contains 100 live records drawn at seed 20261206, excluding the previous hand reads and correction packet, and has zero model calls.</p>",
            "<p>" + escape(report["method"]) + "</p>",
            '<p><a href="/imas-codex/evidence/fragments/names-follow-the-rules/name-reading-round-three.json">Machine-readable report</a> · <a href="/imas-codex/evidence/fragments/names-follow-the-rules/name-reading-round-three-negative-control.log">Planted-quotation refusal</a></p>',
            "</main></body></html>\n",
        ]
    )


def draw_figure(report: dict, run: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import (
        CANVAS,
        REFERENCE,
        SUBJECT,
        save_figure,
        use_style,
    )

    use_style()
    fig, axes = plt.subplots(2, 2, figsize=CANVAS, dpi=100)
    grey, blue = REFERENCE, SUBJECT
    for index, model in enumerate(MODELS):
        area_ax, gain_ax = axes[index]
        arm = report["models"][model]
        for row, cell in enumerate(CELLS):
            result = arm["cells"][cell]["area"]
            low, high = result["bootstrap_95"]
            color = blue if cell == "updated" else grey
            area_ax.errorbar(
                result["value"],
                3 - row,
                xerr=[[result["value"] - low], [high - result["value"]]],
                fmt="o",
                color=color,
                capsize=3,
                linewidth=2.6,
                zorder=3 if cell == "updated" else 2,
            )
        area_ax.set_yticks(
            range(4),
            [
                "Updated rules",
                "Unquoted examples",
                "Corrected labels",
                "Original labels",
            ],
        )
        area_ax.set_xlabel("Detection-curve area [AUC]")
        area_ax.set_xlim(0.88, 1.0)
        area_ax.set_xticks([0.90, 0.95, 1.0])
        area_ax.set_ylim(-0.5, 3.8)
        area_ax.text(
            0.0,
            1.04,
            "PPLX Decider " + ("1.2" if index == 0 else "1.3"),
            transform=area_ax.transAxes,
            fontsize=14,
        )
        for row, gain in enumerate(arm["paired_gains"].values()):
            low, high = gain["paired_bootstrap_95"]
            gain_ax.errorbar(
                gain["value"],
                2 - row,
                xerr=[[gain["value"] - low], [high - gain["value"]]],
                fmt="o",
                color=blue if row == 2 else grey,
                capsize=3,
                linewidth=2.6,
                zorder=3 if row == 2 else 2,
            )
        gain_ax.set_yticks(range(3), ["Rules", "Examples", "Labels"])
        gain_ax.set_xlabel("Paired area change [ΔAUC]")
        gain_ax.set_xlim(-0.025, 0.035)
        gain_ax.set_xticks([-0.02, 0.0, 0.02])
        gain_ax.axvline(0, color=grey, linewidth=1.2, linestyle=":", zorder=1)
        gain_ax.set_ylim(-0.5, 2.8)
        for ax in (area_ax, gain_ax):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(False)
    fig.subplots_adjust(
        left=0.20, right=0.97, bottom=0.10, top=0.93, wspace=0.36, hspace=0.65
    )
    save_figure(fig, FIGURE_DIR / "area-and-gain.svg")
    save_figure(fig, run / "area-and-gain.png")
    plt.close(fig)
    print("FIGURE mechanical text bounds and overlap checks passed", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--plant-negative-control", type=Path)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.check:
        failures = check(json.loads(args.check.read_text()))
        for failure in failures:
            print("FAILED " + failure)
        print("CHECK " + ("FAILED" if failures else "PASSED"))
        return int(bool(failures))
    if args.plant_negative_control:
        write_json(
            args.plant_negative_control, plant(json.loads(REPORT_PATH.read_text()))
        )
        print("PLANTED scored-name quotation in dequoted rules cell")
        return 0
    if args.run is None:
        parser.error("--run is required")
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        report = json.loads(REPORT_PATH.read_text())
        HTML_PATH.write_text(render_html(report))
        draw_figure(report, run)
        return 0
    if os.environ.get("SLURM_JOB_PARTITION") != "all_debug":
        raise ValueError("all_debug_required")
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING)
    inputs = load_inputs()
    states = [
        {"record": name_reading._row_text(inputs["records"][row["name"]])}
        for row in inputs["samples"]
    ]
    jobs = [
        {
            "model": model,
            "rules_version": "3.4-dequoted" if cell == "dequoted" else "3.5",
            "question": inputs["questions"][cell],
            "states": states,
        }
        for model in MODELS
        for cell in ("dequoted", "updated")
    ]
    write_json(
        run / "requests.json",
        {
            "names": [row["name"] for row in inputs["samples"]],
            "questions": inputs["questions"],
            "jobs": [
                {"model": j["model"], "rules_version": j["rules_version"]} for j in jobs
            ],
        },
    )
    collector = SHARED["collect"]
    collector.__globals__["MODELS"] = MODELS
    measured, spend, _routes = asyncio.run(collector(run, jobs, inputs["samples"], 0.0))
    placement = {
        "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
    }
    report = create_report(inputs, measured, spend, placement, run)
    failures = check(report)
    if failures:
        raise ValueError("report_check:" + ",".join(failures))
    write_json(REPORT_PATH, report)
    print(
        f"MEASURED models=2 cells=4 names=292 rotations=3 spend={spend:.6f} usd",
        flush=True,
    )
    HTML_PATH.write_text(render_html(report))
    draw_figure(report, run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
