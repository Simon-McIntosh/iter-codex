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
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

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
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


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
        set(probabilities), reverse=True
    )
    choices = []
    for threshold in candidates:
        flags = (probabilities >= threshold) | fixed
        fp = int(flags[labels == 0].sum())
        if fp <= math.floor(0.1 * (labels == 0).sum()):
            choices.append((int(flags[labels == 1].sum()), -fp, threshold))
    return max(choices)[2] if choices else None


def auc_interval(labels, probabilities, samples):
    rng = np.random.default_rng(20261205)
    groups = [
        np.array(
            [
                i
                for i, row in enumerate(samples)
                if row["seed"] == seed and row["broken"] == label
            ]
        )
        for seed in sorted({r["seed"] for r in samples})
        for label in (0, 1)
    ]
    values = []
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        values.append(roc_auc_score(labels[index], probabilities[index]))
    return {
        "value": float(roc_auc_score(labels, probabilities)),
        "bootstrap_95": np.quantile(values, [0.025, 0.975]).tolist(),
        "replicates": BOOTSTRAPS,
        "resampling": "within seed and hand class",
    }


def score(samples, probabilities, combined=False):
    labels = np.array([r["broken"] for r in samples])
    probabilities = np.array(probabilities)
    reader = np.array([r["reader_flag"] for r in samples], dtype=bool)
    fixed = reader if combined else np.zeros(len(samples), dtype=bool)
    curve_scores = (
        np.maximum(probabilities, reader.astype(float)) if combined else probabilities
    )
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
                "misses_flagged": {
                    name: bool(
                        flags[
                            next(i for i, r in enumerate(samples) if r["name"] == name)
                        ]
                    )
                    if flags is not None
                    else None
                    for name in MISSES
                },
            }
        )
    threshold = select_threshold(labels, probabilities, fixed)
    flags = (probabilities >= threshold) | fixed if threshold is not None else None
    x, y, _ = roc_curve(labels, curve_scores)
    return {
        "auc": auc_interval(labels, curve_scores, samples),
        "rotations": rotations,
        "pooled_at_most_10pct": {
            "threshold": threshold,
            "rates": rates(labels, flags) if flags is not None else None,
            "misses_flagged": {
                name: bool(
                    flags[next(i for i, r in enumerate(samples) if r["name"] == name)]
                )
                if flags is not None
                else None
                for name in MISSES
            },
        },
        "curve": {"false_alarm": x.tolist(), "detection": y.tolist()},
        "per_seed": {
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
        true = [probabilities[b["true_index"]] for b in bindings]
        delta = np.array(mismatched) - np.array(true)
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
    return failures


async def collect(run, states, bindings):
    original_post = decision_transport._apost_decisions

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
    completed = {(r["requested_model"], r["index"]): r for r in receipts}
    q = questions()
    for requested in MODELS:
        model = requested
        pricing = (catalog.get(model) or {}).get("pricing")
        if not pricing:
            raise ValueError(f"model_not_in_catalog:{model}")
        for start in range(0, len(states), 8):
            indices = [
                i
                for i in range(start, min(start + 8, len(states)))
                if (requested, i) not in completed
            ]
            if not indices:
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
            for index, answer in zip(indices, answers, strict=True):
                if answer is None:
                    continue
                row = {
                    "requested_model": requested,
                    "served_model": model,
                    "index": index,
                    "answers": answer[0],
                    "usd": answer[1],
                    "releases_in_batch": releases,
                    "utc": datetime.now(UTC).isoformat(),
                }
                with raw_path.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                receipts.append(row)
                completed[requested, index] = row
            print(
                f"batch {requested} {start}: {sum(a is not None for a in answers)}/{len(indices)} spend={total:.6f}",
                flush=True,
            )
            if any(answer is None for answer in answers):
                raise ValueError(
                    f"incomplete_batch:{requested}:{start}; inspect endpoint log before retry or allowed rate-limit fallback"
                )
    return completed


def render(report):
    rows = []
    for name, result in report["models"].items():
        a = result["auc"]
        point = result["pooled_at_most_10pct"]["rates"]
        c = result["control"]
        rows.append(
            f"<tr><td>{escape(name)}</td><td>{a['value']:.3f} "
            f"[{a['bootstrap_95'][0]:.3f}, {a['bootstrap_95'][1]:.3f}]</td>"
            f"<td>{point['detection']['count']}/{point['detection']['total']}</td>"
            f"<td>{point['false_alarm']['count']}/{point['false_alarm']['total']}</td>"
            f"<td>{c['mean_paired_increase']:.3f} [{c['paired_bootstrap_95'][0]:.3f}, "
            f"{c['paired_bootstrap_95'][1]:.3f}]</td><td>{result['usd']:.6f}</td></tr>"
        )
    rotations = []
    for name, result in {
        **report["models"],
        "best plus reader": report["combined"],
    }.items():
        for rotation in result["rotations"]:
            point = rotation["held_out"]

            def cell(key, point=point):
                item = point[key]
                return f"{item['count']}/{item['total']} ({item['rate']:.1%}; {item['wilson_95'][0]:.1%}–{item['wilson_95'][1]:.1%})"

            rotations.append(
                f"<tr><td>{escape(name)}</td><td>{rotation['calibration_seed']}</td>"
                f"<td>{rotation['threshold']:.6g}</td><td>{cell('detection')}</td><td>{cell('false_alarm')}</td></tr>"
            )
    return "<article><h1>Decision models measured on broken standard names</h1>" + (
        f"<p>{report['scored_names']} scored names; {len(report['excluded_edge_cases'])} hand edge cases excluded. "
        f"Spend USD {report['spend']['usd']:.6f} of USD 10. No graph access. Rules {report['rules_version']}.</p>"
        '<figure><img src="/imas-codex/figures/names-follow-the-rules/decision-model-bakeoff/detection.svg" '
        'alt="Detection against false alarms for each decision model and current reader">'
        "<figcaption>Pooled detection curves; the reference reader is a fixed point. Thresholds in the next table "
        "are calibrated on one seed and applied to the other two; their false-alarm rate may exceed 10% on unseen names.</figcaption></figure>"
        "<p>The pooled 10% operating points are descriptive, selected on all labels. "
        "AUROC intervals use 2,000 bootstrap resamples within seed and class. Wilson intervals describe "
        "binomial rates and do not include threshold-selection uncertainty. The first seed was exposed during "
        "reference-reader tuning; its results are reported separately in the JSON.</p>"
        "<table><thead><tr><th>Model</th><th>AUROC [95%]</th><th>Detection at pooled ≤10% false alarms</th>"
        "<th>False alarms</th><th>Mismatched minus true probability [95%]</th><th>USD</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table><h2>Threshold transfer between seeds</h2><table><thead><tr>"
        "<th>Model</th><th>Calibration seed</th><th>Threshold</th><th>Held-out detection [Wilson 95%]</th>"
        "<th>Held-out false alarms [Wilson 95%]</th></tr></thead><tbody>"
        + "".join(rotations)
        + "</tbody></table>"
        f"<p>Recommendation for consideration: {escape(report['best_model'])}, selected by mean held-out detection "
        "among models passing the definition control, with AUROC as tie-breaker. This selection uses these labels "
        "and needs a fresh sample before a model is chosen for repair. The lead makes that choice.</p>"
        "<p>The JSON carries every probability, each of the eight reference misses, all three threshold rotations, "
        "the best model combined with the reader, reference rates by seed, and control donor bindings.</p></article>\n"
    )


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
    write_json(
        run / "requests.json",
        {"questions": questions(), "states": states, "bindings": bindings},
    )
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
            raw[model, i]["answers"]["breaks"]["noul"] for i in range(len(samples))
        ]
        mismatched = [
            raw[model, len(samples) + i]["answers"]["breaks"]["noul"]
            for i in range(len(bindings))
        ]
        result = score(samples, probabilities)
        result.update(
            probabilities=probabilities,
            mismatched_probabilities=mismatched,
            control=separation(
                [probabilities[b["true_index"]] for b in bindings], mismatched
            ),
            usd=sum(r["usd"] for (m, _), r in raw.items() if m == model),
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
    reference = score(samples, [r["reader_flag"] for r in samples])
    labels = np.array([r["broken"] for r in samples])
    reference["fixed_operating_point"] = rates(
        labels, np.array([r["reader_flag"] for r in samples])
    )
    report["current_reader"] = reference
    report["spend"] = {
        "usd": sum(r["usd"] for r in raw.values()),
        "ceiling_usd": CEILING,
        "source": "endpoint usage.cost in durable receipts",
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
