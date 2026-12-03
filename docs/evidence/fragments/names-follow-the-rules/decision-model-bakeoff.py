"""Measure typed break probabilities against independently committed hand reads.

Raw request receipts and scheduler logs stay in the supplied run directory.
Only the compact scored report and checked figure are repository artifacts.
"""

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

MODELS = (
    "typesafe/jev-1.14",
    "google/gemini-decision-1",
    "openai/gpt-6-luna-decisions",
    "liquid/d1.3-ultra",
    "perplexity/pplx-decider-v1.3:free",
    "nace-ai/drex-max",
    "baseten/bison-1",
    "microsoft/microsoft-decision-1.1",
)
FALLBACK = "perplexity/pplx-decider-v1.2"
MISSES = (
    "duration",
    "radius",
    "ion_skewness",
    "pressure_bessel_1",
    "perturbed_gyrocenter_pressure_bessel_0",
    "thermal_ion_power_at_inside_flux_surface",
    "neutral_particle_flux_at_wall_due_to_pumping",
    "total_particle_source_rate_due_to_neutral_beam_shinethrough",
)
FRAGMENTS = Path(__file__).parent
REPORT = FRAGMENTS / "decision-model-bakeoff.json"
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_DIGEST = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"
FIGURES = ROOT / "docs/figures/names-follow-the-rules/decision-model-bakeoff"
CEILING = 10.0
BOOTSTRAPS = 2000


def write_json(path, value):
    options = {"separators": (",", ":")} if path == REPORT else {"indent": 1}
    path.write_text(json.dumps(value, allow_nan=False, **options) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    if digest(SNAPSHOT) != SNAPSHOT_DIGEST:
        raise ValueError("snapshot_digest")
    records = {
        r["sn_id"]: r for r in map(json.loads, SNAPSHOT.read_text().splitlines())
    }
    samples, excluded, provenance = [], [], []
    for suffix in ("", "-confirmation", "-third"):
        path = FRAGMENTS / f"catalog-model-reading-hand-read{suffix}.json"
        hand = json.loads(path.read_text())
        provenance.append(
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": digest(path),
                "seed": hand["seed"],
                "rules_version": hand["rules_version"],
            }
        )
        for item in hand["rows"]:
            row = {"name": item["name"], "seed": hand["seed"], "hand": item["hand"]}
            if row["hand"] == "edge_case":
                excluded.append(row)
            else:
                if row["hand"] not in ("conforms", "breaks_a_rule"):
                    raise ValueError("unknown_hand_label")
                samples.append(row)
    names = [r["name"] for r in samples + excluded]
    if len(names) != 300 or len(set(names)) != 300:
        raise ValueError("hand_sample_identity")
    reference = json.loads((FRAGMENTS / "catalog-model-reading.json").read_text())
    ref = {
        r["name"]: int(r["result"] == "breaks_a_rule") for r in reference["every_name"]
    }
    for row in samples:
        row["reader_flag"] = ref[row["name"]]
        row["broken"] = int(row["hand"] == "breaks_a_rule")
        if row["name"] not in records:
            raise ValueError("name_missing_from_snapshot")
    return records, samples, excluded, provenance


def questions():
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


def states_for(records, samples):
    true = [{"record": _row_text(records[r["name"]])} for r in samples]
    conforming = [i for i, r in enumerate(samples) if not r["broken"]]
    # A cyclic derangement preserves the donor population without self-pairs.
    donors = conforming[1:] + conforming[:1]
    controls, bindings = [], []
    for index, donor_index in zip(conforming, donors, strict=True):
        name, donor = samples[index]["name"], samples[donor_index]["name"]
        row = dict(records[donor])
        row["sn_id"] = name
        controls.append({"record": _row_text(row)})
        bindings.append({"name": name, "donor": donor, "true_index": index})
    return true + controls, bindings


def interval(success, count):
    if not count:
        return {"count": int(success), "total": 0, "rate": None, "wilson_95": [0, 1]}
    p, z = success / count, 1.959963984540054
    scale = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / scale
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / scale
    return {
        "count": int(success),
        "total": int(count),
        "rate": p,
        "wilson_95": [max(0, centre - half), min(1, centre + half)],
    }


def rates(labels, flags):
    yes = labels == 1
    return {
        "detection": interval(int(flags[yes].sum()), int(yes.sum())),
        "false_alarm": interval(int(flags[~yes].sum()), int((~yes).sum())),
    }


def select_threshold(labels, probabilities, fixed=None):
    fixed = np.zeros(len(labels), dtype=bool) if fixed is None else fixed
    candidates = [math.nextafter(1.0, math.inf)] + sorted(
        {p for p in probabilities if p >= 0}, reverse=True
    )
    choices = []
    for threshold in candidates:
        flags = (probabilities >= threshold) | fixed
        fp = int(flags[labels == 0].sum())
        if fp <= math.floor(0.1 * (labels == 0).sum()):
            choices.append((int(flags[labels == 1].sum()), -fp, threshold))
    return float(max(choices)[2]) if choices else None


def detection_curve(labels, probabilities):
    available = probabilities >= 0
    available_positive = (labels[available] == 1).sum()
    available_negative = (labels[available] == 0).sum()
    if not available_positive:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])
    if not available_negative:
        maximum = available_positive / (labels == 1).sum()
        return np.array([0.0, 0.0, 1.0]), np.array([0.0, maximum, maximum])
    x, y, _ = roc_curve(labels[available], probabilities[available])
    x *= (labels[available] == 0).sum() / (labels == 0).sum()
    y *= (labels[available] == 1).sum() / (labels == 1).sum()
    if x[-1] < 1:
        x, y = np.append(x, 1), np.append(y, y[-1])
    return x, y


def auc_interval(labels, probabilities, samples):
    rng = np.random.default_rng(20261205)
    groups = [
        np.array(
            [
                i
                for i, row in enumerate(samples)
                if row["seed"] == seed and row["broken"] == label
            ],
            dtype=int,
        )
        for seed in sorted({r["seed"] for r in samples})
        for label in (0, 1)
    ]
    values = []
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        x, y = detection_curve(labels[index], probabilities[index])
        values.append(auc(x, y))
    x, y = detection_curve(labels, probabilities)
    return {
        "value": float(auc(x, y)),
        "bootstrap_95": np.quantile(values, [0.025, 0.975]).tolist(),
        "replicates": BOOTSTRAPS,
        "resampling": "within seed and hand class",
    }


def score(samples, probabilities, combined=False, exclude_refusals=False):
    if exclude_refusals:
        answered = [
            (row, p)
            for row, p in zip(samples, probabilities, strict=True)
            if p is not None
        ]
        samples, probabilities = [r for r, _ in answered], [p for _, p in answered]
    labels = np.array([r["broken"] for r in samples])
    probabilities = np.array([p if p is not None else -1.0 for p in probabilities])
    reader = np.array([r["reader_flag"] for r in samples], dtype=bool)
    fixed = reader if combined else np.zeros(len(samples), dtype=bool)
    curve_scores = np.where(reader, 1.0, probabilities) if combined else probabilities
    by_name = {r["name"]: i for i, r in enumerate(samples)}

    def miss_flags(flags):
        return {
            name: bool(flags[by_name[name]])
            if flags is not None and name in by_name
            else None
            for name in MISSES
        }

    rotations = []
    for seed in sorted({r["seed"] for r in samples}):
        train = np.array([r["seed"] == seed for r in samples])
        threshold = select_threshold(labels[train], probabilities[train], fixed[train])
        flags = (probabilities >= threshold) | fixed if threshold is not None else None
        rotations.append(
            {
                "calibration_seed": seed,
                "test_seeds": sorted({r["seed"] for r in samples if r["seed"] != seed}),
                "threshold": threshold,
                "calibration": rates(labels[train], flags[train])
                if flags is not None
                else None,
                "held_out": rates(labels[~train], flags[~train])
                if flags is not None
                else None,
                "misses_flagged": miss_flags(flags),
            }
        )
    threshold = select_threshold(labels, probabilities, fixed)
    flags = (probabilities >= threshold) | fixed if threshold is not None else None
    x, y = detection_curve(labels, curve_scores)
    return {
        "scored_names": len(samples),
        "auc": auc_interval(labels, curve_scores, samples),
        "rotations": rotations,
        "pooled_at_most_10pct": {
            "threshold": threshold,
            "rates": rates(labels, flags) if flags is not None else None,
            "misses_flagged": miss_flags(flags),
        },
        "curve": {"false_alarm": x.tolist(), "detection": y.tolist()},
        "at_probability_half_by_seed": {
            str(seed): rates(labels[mask], (curve_scores >= 0.5)[mask])
            for seed in sorted({r["seed"] for r in samples})
            if (mask := np.array([r["seed"] == seed for r in samples])).any()
        },
    }


def separation(true, mismatch):
    delta = np.array(mismatch) - np.array(true)
    rng = np.random.default_rng(20261206)
    means = [
        float(rng.choice(delta, len(delta), replace=True).mean())
        for _ in range(BOOTSTRAPS)
    ]
    bounds = np.quantile(means, [0.025, 0.975]).tolist()
    return {
        "pairs": len(delta),
        "true_mean": float(np.mean(true)),
        "mismatched_mean": float(np.mean(mismatch)),
        "mean_paired_increase": float(delta.mean()),
        "paired_bootstrap_95": bounds,
        "increased_fraction": float((delta > 0).mean()),
        "separated": bool(bounds[0] > 0 and delta.mean() >= 0.1),
        "criterion": "paired mean increase at least 0.10 and bootstrap lower bound above zero",
    }


def check(report):
    failures = []
    if report.get("status") != "complete":
        failures.append("complete_measurement")
    if report.get("spend", {}).get("usd", math.inf) > CEILING:
        failures.append("spend_ceiling")
    if set(report.get("models", {})) != set(MODELS):
        failures.append("eight_models")
    for model, result in report.get("models", {}).items():
        control = result.get("control", {})
        probabilities = result.get("probabilities", [])
        mismatched = result.get("mismatched_probabilities", [])
        bindings = report.get("control_bindings", [])
        pairs = [
            (probabilities[b["true_index"]], p)
            for b, p in zip(bindings, mismatched, strict=True)
            if probabilities[b["true_index"]] is not None and p is not None
        ]
        delta = np.array([b - a for a, b in pairs])
        if (
            not len(delta)
            or delta.mean() < 0.1
            or control.get("paired_bootstrap_95", [0])[0] <= 0
            or not control.get("separated")
        ):
            failures.append(f"definition_separation:{model}")
        if len(delta) and not math.isclose(
            float(delta.mean()), control.get("mean_paired_increase", math.inf)
        ):
            failures.append(f"control_receipt_consistency:{model}")
        if len(result.get("probabilities", [])) != report.get("scored_names"):
            failures.append(f"complete_probabilities:{model}")
        refused = [
            r["name"]
            for r, p in zip(report["samples"], probabilities, strict=True)
            if p is None
        ]
        if refused != result.get("refusals", {}).get("scored_names"):
            failures.append(f"refusal_receipt_consistency:{model}")
        for treatment in (result, result.get("refusals_excluded", {})):
            if len(treatment.get("rotations", [])) != 3:
                failures.append(f"three_rotations:{model}")
            for rotation in treatment.get("rotations", []):
                if rotation["calibration"]["false_alarm"]["rate"] > 0.1:
                    failures.append(f"calibration_false_alarm:{model}")
    if report.get("spend", {}).get("upper_bound_usd", math.inf) > CEILING:
        failures.append("spend_upper_bound")
    return failures


async def collect(run, states, bindings):
    original_post = decision_transport._apost_decisions
    observed = {}

    async def observed_post(headers, body, timeout):
        response = await original_post(headers, body, timeout)
        try:
            payload = response.json()
        except ValueError:
            payload = {"unreadable_body": response.text[:1000]}
        try:
            decision_transport._parse_decisions_response(response, body["questions"])
            accepted = True
        except Exception:
            accepted = False
        state_hash = hashlib.sha256(json.dumps(body["state"]).encode()).hexdigest()
        observed[body["model"], state_hash] = {
            "status": response.status_code,
            "payload": payload,
        }
        with (run / "endpoint-responses.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "model": body["model"],
                        "state_sha256": hashlib.sha256(
                            json.dumps(body["state"]).encode()
                        ).hexdigest(),
                        "http_status": response.status_code,
                        "payload": payload,
                        "accepted": accepted,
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
    catalog = {r["id"]: r for r in catalog_response.json()["data"]}
    write_json(
        run / "model-catalog.json", {m: catalog.get(m) for m in (*MODELS, FALLBACK)}
    )
    raw_path = run / "decisions-receipts.jsonl"
    receipts = (
        [json.loads(line) for line in raw_path.read_text().splitlines()]
        if raw_path.exists()
        else []
    )
    total = sum(r["usd"] for r in receipts)
    caveat = (
        json.loads((run / "cost-caveat.json").read_text())
        if (run / "cost-caveat.json").exists()
        else {}
    )
    total += caveat.get("unrecorded_cost_upper_bound_usd", 0)
    completed = {(r["requested_model"], r["index"]): r for r in receipts}
    q = questions()
    hashes = {
        hashlib.sha256(json.dumps(s).encode()).hexdigest(): i
        for i, s in enumerate(states)
    }

    def save(row):
        with raw_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        receipts.append(row)
        completed[row["requested_model"], row["index"]] = row

    # Recover a captured refusal before any new call, so it cannot be retried.
    for line in (
        (run / "endpoint-responses.jsonl").read_text().splitlines()
        if (run / "endpoint-responses.jsonl").exists()
        else []
    ):
        event = json.loads(line)
        payload = event["payload"]
        if payload.get("answers", {}).get("breaks", {}).get("type") != "refusal":
            continue
        index, model = hashes[event["state_sha256"]], event["model"]
        requested = MODELS[4] if model == FALLBACK else model
        if (requested, index) not in completed:
            save(
                {
                    "requested_model": requested,
                    "served_model": payload.get("model", model),
                    "route": model,
                    "index": index,
                    "answers": payload["answers"],
                    "refusal": True,
                    "usd": payload["usage"]["cost"],
                    "response_id": payload.get("id"),
                    "utc": datetime.now(UTC).isoformat(),
                }
            )
            total += payload["usage"]["cost"]
    for requested in MODELS:
        selected = [
            r
            for r in receipts
            if r["requested_model"] == requested and r.get("route") == FALLBACK
        ]
        model = FALLBACK if selected else requested
        pricing = (catalog.get(model) or {}).get("pricing")
        if not pricing:
            raise ValueError(f"model_not_in_catalog:{model}")
        start = 0
        while start < len(states):
            indices = [
                i
                for i in range(start, min(start + 8, len(states)))
                if (requested, i) not in completed
                or (
                    model == FALLBACK
                    and completed[requested, i].get("route") != FALLBACK
                )
            ]
            if not indices:
                start += 8
                continue
            # UTF-8 bytes bound token count conservatively; reserve output and
            # per-request prices too, before any requests in the batch launch.
            reserve = sum(
                (len(json.dumps({"state": states[i], "questions": q}).encode()) + 1024)
                * float(pricing.get("prompt", 0))
                + 1024 * float(pricing.get("completion", 0))
                + float(pricing.get("request", 0))
                for i in indices
            )
            if total + reserve > CEILING:
                raise ValueError(f"spend_reservation:{total}+{reserve}>{CEILING}")
            releases = []
            answers, spent = await decide_batch(
                [states[i] for i in indices],
                q,
                model=model,
                service="standard-names",
                concurrency=8,
                budget_seconds=180,
                reported=releases,
            )
            total += spent
            rate_limited = False
            failures = []
            for index, answer in zip(indices, answers, strict=True):
                event = observed.get(
                    (
                        model,
                        hashlib.sha256(json.dumps(states[index]).encode()).hexdigest(),
                    ),
                    {},
                )
                payload = event.get("payload", {})
                refused = (
                    payload.get("answers", {}).get("breaks", {}).get("type")
                    == "refusal"
                )
                if answer is None:
                    if not refused:
                        if model == MODELS[4] and event.get("status") == 429:
                            rate_limited = True
                            continue
                        failures.append(
                            f"unobserved_answer:{requested}:{index}:{event}"
                        )
                        continue
                    total += payload["usage"]["cost"]
                row = {
                    "requested_model": requested,
                    "served_model": payload.get("model", model),
                    "route": model,
                    "index": index,
                    "answers": payload["answers"] if refused else answer[0],
                    "refusal": refused,
                    "usd": payload["usage"]["cost"] if refused else answer[1],
                    "response_id": payload.get("id"),
                    "releases_in_batch": releases,
                    "utc": datetime.now(UTC).isoformat(),
                }
                save(row)
            print(
                f"batch {requested} {start}: {sum(a is not None for a in answers)}/{len(indices)} spend={total:.6f}",
                flush=True,
            )
            if rate_limited:
                print(
                    f"FALLBACK {requested} rate-limited; score a complete arm on {FALLBACK}",
                    flush=True,
                )
                model, pricing, start = FALLBACK, catalog[FALLBACK]["pricing"], 0
                continue
            if failures:
                raise ValueError("; ".join(failures))
            start += 8
    return completed


def render(report):
    def table(headers, rows):
        return (
            "<table><thead><tr>"
            + "".join(f"<th>{escape(h)}</th>" for h in headers)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
            )
            + "</tbody></table>"
        )

    def rate(value):
        if value is None:
            return "unattainable"
        return f"{value['count']}/{value['total']} ({value['rate']:.1%}; {value['wilson_95'][0]:.1%}–{value['wilson_95'][1]:.1%})"

    def area(value):
        return f"{value['value']:.3f} [{value['bootstrap_95'][0]:.3f}, {value['bootstrap_95'][1]:.3f}]"

    arms = {**report["models"], "best model plus current reader": report["combined"]}
    summaries, rotations, controls, refusals, misses = [], [], [], [], []
    for model, result in arms.items():
        for treatment, scored in [
            ("refusals unflagged", result),
            ("refusals excluded", result["refusals_excluded"]),
        ]:
            point = scored["pooled_at_most_10pct"]["rates"]
            summaries.append(
                [
                    escape(model),
                    treatment,
                    str(scored["scored_names"]),
                    area(scored["auc"]),
                    rate(point["detection"]) if point else "unattainable",
                    rate(point["false_alarm"]) if point else "unattainable",
                ]
            )
            for rotation in scored["rotations"]:
                held = rotation["held_out"]
                rotations.append(
                    [
                        escape(model),
                        treatment,
                        str(rotation["calibration_seed"]),
                        str(rotation["threshold"]),
                        rate(held["detection"]) if held else "unattainable",
                        rate(held["false_alarm"]) if held else "unattainable",
                    ]
                )
            misses.append(
                [escape(model), treatment]
                + [
                    "excluded"
                    if scored["pooled_at_most_10pct"]["misses_flagged"][name] is None
                    else "flagged"
                    if scored["pooled_at_most_10pct"]["misses_flagged"][name]
                    else "missed"
                    for name in MISSES
                ]
            )
        if model in report["models"]:
            c, f = result["control"], result["refusals"]
            controls.append(
                [
                    escape(model),
                    str(c["pairs"]),
                    f"{c['true_mean']:.3f}",
                    f"{c['mismatched_mean']:.3f}",
                    f"{c['mean_paired_increase']:.3f} [{c['paired_bootstrap_95'][0]:.3f}, {c['paired_bootstrap_95'][1]:.3f}]",
                    result["control_verdict"],
                    f"{result['usd']:.9f}",
                ]
            )
            refusals.append(
                [
                    escape(model),
                    str(f["count"]),
                    escape(", ".join(f["scored_names"]) or "none"),
                    escape(", ".join(f["control_names"]) or "none"),
                    escape(", ".join(result["served_models"])),
                ]
            )
    reference = report["current_reader"]
    reference_rows = [
        [
            "pooled",
            rate(reference["fixed_operating_point"]["detection"]),
            rate(reference["fixed_operating_point"]["false_alarm"]),
        ]
    ]
    for seed, point in reference["at_probability_half_by_seed"].items():
        reference_rows.append(
            [
                seed + (" (exposed during tuning)" if seed == "20261202" else ""),
                rate(point["detection"]),
                rate(point["false_alarm"]),
            ]
        )
    fragments = [
        "<article><h1>Decision models measured on broken standard names</h1>",
        f"<p>{report['scored_names']} scored names; {len(report['excluded_edge_cases'])} hand edge cases excluded. Rules {report['rules_version']}. Known spend USD {report['spend']['usd']:.9f}; conservative upper bound USD {report['spend']['upper_bound_usd']:.9f} of USD 10. All calls and scoring ran on all_debug.</p>",
        '<figure><img src="/imas-codex/figures/names-follow-the-rules/decision-model-bakeoff/detection.svg" alt="Detection against false alarms for eight decision models, with refusals unflagged and excluded, and current reader as a point"><figcaption>Pooled curves. A refusal never flags a name. The dashed curve excludes each model’s refused names. The current reader point uses all 292 scored labels. The control swaps each conforming name’s entire definition record, including unit and source descriptions, using a fixed cyclic derangement.</figcaption></figure>',
        "<p>Every arm received identical questions and states, verified against the saved request document. Thresholds maximize detection on one calibration seed at at most 10% false alarms, with ties resolved by fewer false alarms and then the higher threshold. They transfer unchanged to the other two seeds. Held-out false alarms may exceed 10%. Pooled operating points are descriptive and use all labels. Curves with refusals unflagged can stop below full detection; their area extends horizontally to false-alarm rate one. Refusal exclusion is performed before calibration and scoring. Bootstrap intervals use 2,000 resamples within seed and class; Wilson intervals describe rates conditional on the selected threshold.</p>",
        "<h2>Detection and false alarms at the pooled 10% operating point</h2>",
        table(
            [
                "Model",
                "Refusal treatment",
                "Scored names",
                "Detection-curve area [bootstrap 95%]",
                "Detection [Wilson 95%]",
                "False alarms [Wilson 95%]",
            ],
            summaries,
        ),
        "<h2>Threshold transfer between seeds</h2>",
        table(
            [
                "Model",
                "Refusal treatment",
                "Calibration seed",
                "Threshold",
                "Held-out detection [Wilson 95%]",
                "Held-out false alarms [Wilson 95%]",
            ],
            rotations,
        ),
        "<h2>Current reader reference</h2>",
        f"<p>Fixed binary verdicts from the committed rules-3.3 report, with area {area(reference['auc'])}. It was not rerun. Seed 20261202 was open during reader tuning.</p>",
        table(
            ["Sample", "Detection [Wilson 95%]", "False alarms [Wilson 95%]"],
            reference_rows,
        ),
        "<h2>Definition control and spend</h2><p>Clear separation requires a mean paired increase of at least 0.10 and a paired-bootstrap lower bound above zero. Pairs where either answer refuses are excluded here; the JSON also reports the operational score-zero treatment for control refusals. Each model’s spend includes all its captured observations. The first Luna refusal predates raw response capture and has an unknown charge bounded above at USD 0.0013189, included only in the total upper bound. Its duplicate refusal was captured; the resumed run did not retry refusals.</p>",
        table(
            [
                "Model",
                "Paired observations",
                "True mean",
                "Mismatched mean",
                "Paired increase [95%]",
                "Definition reading",
                "Known USD",
            ],
            controls,
        ),
        "<h2>Refusals</h2><p>Counts below are unique request observations, including the mismatched arm. Historical repeated attempts remain in the receipts and spend account.</p>",
        table(
            [
                "Model",
                "Refusal count",
                "Scored names refused",
                "Mismatched records refused",
                "Served builds",
            ],
            refusals,
        ),
        "<h2>The eight reference misses</h2><p>Flags below use the pooled at-most-10% threshold. The JSON also records flags at every transferred threshold.</p>",
        table(["Model", "Refusal treatment", *MISSES], misses),
        "<h2>Record meanings</h2>"
        + "".join(f"<pre>{escape(r['record'])}</pre>" for r in report["miss_records"]),
        "<h2>Excluded hand edge cases</h2>"
        + table(
            ["Seed", "Name"],
            [
                [str(r["seed"]), escape(r["name"])]
                for r in report["excluded_edge_cases"]
            ],
        ),
        f"<p>Recommendation for consideration: {escape(report['best_model'])}, ranked by mean held-out detection among models passing the definition control, with detection-curve area as tie-breaker. This selection uses the measured labels and needs a fresh sample before choosing a repair reader. The lead chooses the model.</p>",
        "</article>\n",
    ]
    return "\n".join(fragments)


def main():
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
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING)
    run = args.run.resolve()
    records, samples, excluded, provenance = inputs()
    states, bindings = states_for(records, samples)
    request_document = {
        "questions": questions(),
        "states": states,
        "bindings": bindings,
    }
    if (run / "requests.json").exists() and json.loads(
        (run / "requests.json").read_text()
    ) != request_document:
        raise ValueError("common_questions_or_states_changed")
    write_json(run / "requests.json", request_document)
    print(
        f"INPUTS {len(samples)} scored {len(excluded)} excluded; rules={rules_version()}; host={socket.gethostname()}; job={os.environ.get('SLURM_JOB_ID')}",
        flush=True,
    )
    raw = asyncio.run(collect(run, states, bindings))
    report = {
        "status": "complete",
        "rules_version": rules_version(),
        "scored_names": len(samples),
        "samples": samples,
        "excluded_edge_cases": excluded,
        "label_inputs": provenance,
        "snapshot_sha256": SNAPSHOT_DIGEST,
        "question": questions(),
        "control_bindings": bindings,
        "placement": {
            "host": socket.gethostname(),
            "job": os.environ.get("SLURM_JOB_ID"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
        },
        "models": {},
    }
    for model in MODELS:
        probabilities = [
            raw[model, i]["answers"]["breaks"].get("noul") for i in range(len(samples))
        ]
        mismatched = [
            raw[model, len(samples) + i]["answers"]["breaks"].get("noul")
            for i in range(len(bindings))
        ]
        result = score(samples, probabilities)
        if any(p is None for p in probabilities):
            excluded_score = score(samples, probabilities, exclude_refusals=True)
        else:
            excluded_score = dict(result)
        paired = [
            (probabilities[b["true_index"]], p)
            for b, p in zip(bindings, mismatched, strict=True)
            if probabilities[b["true_index"]] is not None and p is not None
        ]
        refusal_names = [
            r["name"] for r, p in zip(samples, probabilities, strict=True) if p is None
        ]
        refusal_controls = [
            b["name"] for b, p in zip(bindings, mismatched, strict=True) if p is None
        ]
        control = separation([a for a, _ in paired], [b for _, b in paired])
        result.update(
            probabilities=probabilities,
            mismatched_probabilities=mismatched,
            control=control,
            control_refusals_not_flagged=separation(
                [probabilities[b["true_index"]] or 0 for b in bindings],
                [p or 0 for p in mismatched],
            ),
            control_verdict="reads the definition"
            if control["separated"]
            else "not reading the definition",
            refusals_excluded=excluded_score,
            refusals={
                "count": len(refusal_names) + len(refusal_controls),
                "scored_count": len(refusal_names),
                "scored_names": refusal_names,
                "control_count": len(refusal_controls),
                "control_names": refusal_controls,
            },
            served_models=sorted(
                {r["served_model"] for (m, _), r in raw.items() if m == model}
            ),
            usd=sum(
                r["usd"]
                for r in map(
                    json.loads,
                    (run / "decisions-receipts.jsonl").read_text().splitlines(),
                )
                if r["requested_model"] == model
            ),
        )
        report["models"][model] = result
    eligible = [
        (
            np.mean([r["held_out"]["detection"]["rate"] for r in result["rotations"]]),
            result["auc"]["value"],
            model,
        )
        for model, result in report["models"].items()
        if result["control"]["separated"]
    ]
    if not eligible:
        write_json(REPORT, report)
        raise ValueError("no_model_reads_definition")
    best = max(eligible)[2]
    report["best_model"] = best
    report["combined"] = score(
        samples, report["models"][best]["probabilities"], combined=True
    )
    report["combined"]["refusals_excluded"] = score(
        samples,
        report["models"][best]["probabilities"],
        combined=True,
        exclude_refusals=True,
    )
    reference = score(samples, [r["reader_flag"] for r in samples])
    labels = np.array([r["broken"] for r in samples])
    reference["fixed_operating_point"] = rates(
        labels, np.array([r["reader_flag"] for r in samples])
    )
    report["current_reader"] = reference
    caveat = (
        json.loads((run / "cost-caveat.json").read_text())
        if (run / "cost-caveat.json").exists()
        else {}
    )
    known_spend = sum(
        r["usd"]
        for r in map(
            json.loads, (run / "decisions-receipts.jsonl").read_text().splitlines()
        )
    )
    report["spend"] = {
        "usd": known_spend,
        "upper_bound_usd": known_spend
        + caveat.get("unrecorded_cost_upper_bound_usd", 0),
        "unrecorded_attempt": caveat,
        "ceiling_usd": CEILING,
        "source": "endpoint usage.cost in durable receipts",
    }
    report["method"] = {
        "common_question_sha256": hashlib.sha256(
            json.dumps(questions()).encode()
        ).hexdigest(),
        "threshold_selection": "maximize calibration detection with false alarms <=10%; tie-break on fewer false alarms then larger threshold; apply unchanged to other two seeds",
        "primary_treatment": "refusals never flagged; -1 is an internal sentinel, not an assigned probability",
        "auc_refusal_treatment": "integrate attainable detection curve, with refusals never flagged; extend horizontally to false-alarm rate one, not upward to full detection",
        "secondary_treatment": "exclude model's refused names before calibration, test scoring and bootstrap",
        "control_refusal_treatment": "primary control excludes a pair if either response refuses; secondary control assigns operational flag score zero to refusals",
        "control_capture": "donor definition, unit, documentation and source descriptions travel together; only name retained from recipient",
        "reader_tuning": "seed 20261202 was open during reader tuning; other seeds are reported separately",
    }
    report["miss_records"] = [
        {"name": name, "record": _row_text(records[name])} for name in MISSES
    ]
    write_json(REPORT, report)
    REPORT.with_suffix(".html").write_text(render(report))
    print(
        f"MEASURED {len(MODELS)} models; best={best}; spend={report['spend']['usd']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
