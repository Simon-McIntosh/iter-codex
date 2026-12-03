#!/usr/bin/env python3
"""Replay path facets on frozen labels and independently observed outcomes.

The measurement reuses the seat builders, decision loop and bootstrap primitives.
Inputs and full call receipts stay in the supplied run directory. The compact
report retains every scored identity, label provenance and prediction. Unlabelled
paths carry no decision scores and are never sent to an arm.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REPORT = HERE / "discovery-relevance.json"
HANDOFF = HERE / "discovery-relevance-to-label.json"
NEGATIVE = HERE / "discovery-relevance-negative-control.log"
FACILITIES = ("jt-60sa", "tcv", "jet")
CEILING = 5.0


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    if path.parent == HERE and len(text.encode()) > 300_000:
        raise ValueError(f"artifact-size: {path.name} exceeds repository data limit")
    path.write_text(text)


def load_seat():
    """Load the measurement owner without changing its source or configuration."""
    spec = importlib.util.spec_from_file_location(
        "seat_measurement", HERE / "seat-replacement.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def interval(rows, model, *, other=None):
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    paired = [
        r
        for r in rows
        if r["scores"].get(model) is not None
        and (other is None or r["scores"].get(other) is not None)
    ]
    labels = [r["label"] for r in paired]
    result = {
        "point": None,
        "lower": None,
        "upper": None,
        "level": 0.95,
        "n_resamples": 0,
        "seed": 123,
    }
    if len(set(labels)) == 2:
        result = bootstrap_interval(
            labels,
            [r["scores"][model] for r in paired],
            scores_b=[r["scores"][other] for r in paired] if other else None,
            copy_groups=[r["copy_group"] for r in paired],
        )
    return {
        **result,
        "n": len(paired),
        "positive": sum(labels),
        "negative": len(labels) - sum(labels),
    }


def prepare(run: Path, seat) -> tuple[list[dict], list[dict]]:
    from iter_codex.discovery.base.facility import get_facility
    from iter_codex.discovery.paths.scorer import build_path_judgment_state

    fragment = ROOT / "docs/evidence/fragments/discovery-judgments-through-jev"
    labelled = json.loads((fragment / "labelled-paths-widened.json").read_text())
    stored = {
        r["path"]: r for r in json.loads((fragment / "labelled-paths.json").read_text())
    }
    snapshot = json.loads((run / "graph-preflight.json").read_text())
    outcomes = json.loads((run / "graph-outcomes.json").read_text())
    configs = {f: get_facility(f) for f in FACILITIES}
    graph = {r["id"]: r["row"] for r in snapshot["original"]}
    for key, values in outcomes.items():
        if key.endswith("_all_source_paths"):
            graph.update({r["id"]: r["row"] for r in values})
    for f in FACILITIES:
        graph.update({r["row"]["id"]: r["row"] for r in snapshot[f + "_paths"]})
    rows = []
    for item in labelled:
        unit = "jt-60sa:" + item["path"]
        original = item["path"] in stored
        source = stored[item["path"]] if original else graph[unit]
        if source is None:
            raise ValueError(f"missing-state: no observed row for {unit}")
        rows.append(
            {
                "unit": unit,
                "facility": "jt-60sa",
                "path": item["path"],
                "label": int(item["label"]),
                "cohort": "original-control" if original else "rebuilt-state",
                "label_source": {
                    "kind": "frozen-manual-fixture",
                    "producer": "manual review",
                    "path": str(
                        (fragment / "labelled-paths-widened.json").relative_to(ROOT)
                    ),
                },
                "source_evidence": "Frozen manual label; scope in path-jev-prototype.html.",
                "copy_group": unit,
                "state_source": "frozen fixture"
                if original
                else "indexed FacilityPath read",
                "state": build_path_judgment_state(
                    source, "jt-60sa", configs["jt-60sa"]
                ),
                "scores": {},
            }
        )
    print(
        f"REPRODUCTION labelled={len(labelled)} recorded_states={sum(r['cohort'] == 'original-control' for r in rows)} omitted={sum(r['cohort'] == 'rebuilt-state' for r in rows)}",
        flush=True,
    )
    assert (
        len(rows) == 158 and sum(r["cohort"] == "original-control" for r in rows) == 136
    )
    known = {r["unit"] for r in rows}
    candidates = {f: {} for f in FACILITIES}
    rejected = Counter()
    for f in FACILITIES:
        for item in outcomes[f + "_outcomes"]:
            path = str(Path(item["source_file"]).parent)
            unit = f + ":" + path
            text = item["text"] or ""
            literal = item["literal"] or ""
            same_facility = str(item["signal_id"]).startswith(f + ":")
            literal_present = literal and literal.casefold() in text.casefold()
            # JET PPF calls in an ingested function are a direct content outcome;
            # a reference resolved into another facility is never its evidence.
            ppf = (
                re.search(r"(?m)^\s*[^#%\n]*\bppfget\s*\([^\n]+", text)
                if f == "jet"
                else None
            )
            if not (same_facility and literal_present) and ppf is None:
                rejected["unconfirmed-or-cross-facility-reference"] += 1
                continue
            source = graph.get(unit)
            if unit in known or source is None or source.get("alias_of_id"):
                continue
            witness = ppf.group(0).strip()[:220] if ppf else literal
            evidence = {
                "file": item["source_file"],
                "chunk": item["chunk_id"],
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "observed": witness,
            }
            if ppf is None:
                evidence.update(
                    reference=item["reference_id"], signal=item["signal_id"]
                )
            candidate = {
                "unit": unit,
                "facility": f,
                "path": path,
                "label": 1,
                "cohort": "added-outcome",
                "label_source": {
                    "kind": "ingested-data-access-content"
                    if ppf
                    else "literal-resolved-signal",
                    "producer": "ingestion observation",
                },
                "source_evidence": evidence,
                "copy_group": f + ":content:" + evidence["text_sha256"],
                "state_source": "indexed FacilityPath read",
                "state": build_path_judgment_state(source, f, configs[f]),
                "scores": {},
            }
            # Choose the witness deterministically, independently of predictions.
            if unit not in candidates[f] or digest(evidence) < digest(
                candidates[f][unit]["source_evidence"]
            ):
                candidates[f][unit] = candidate
        for item in snapshot[f + "_paths"]:
            source = item["row"]
            unit = source["id"]
            observed_empty = (
                source.get("listed_at")
                and source.get("total_files") == 0
                and source.get("total_dirs") == 0
                and source.get("terminal_reason") == "empty"
            )
            if (
                unit in known
                or unit in candidates[f]
                or source.get("alias_of_id")
                or not observed_empty
            ):
                continue
            candidates[f][unit] = {
                "unit": unit,
                "facility": f,
                "path": source["path"],
                "label": 0,
                "cohort": "added-outcome",
                "label_source": {
                    "kind": "observed-empty-listing",
                    "producer": "filesystem scanner",
                },
                "source_evidence": {
                    "listed_at": source["listed_at"],
                    "total_files": 0,
                    "total_dirs": 0,
                    "graph_id": unit,
                },
                "copy_group": unit,
                "state_source": "indexed FacilityPath read",
                "state": build_path_judgment_state(source, f, configs[f]),
                "scores": {},
            }
    counts = {f: len(v) for f, v in candidates.items()}
    # Trim only a majority facility. Every other eligible outcome is retained.
    largest = max(counts, key=counts.get)
    cap = min(counts[largest], sum(counts.values()) - counts[largest])
    selected = []
    for f in FACILITIES:
        pool = sorted(candidates[f].values(), key=lambda r: digest(r["unit"]))
        if f == largest:
            # Preserve a minority label class when balancing facility counts.
            classes = {
                label: [r for r in pool if r["label"] == label] for label in (0, 1)
            }
            minority = min(classes, key=lambda x: len(classes[x]))
            pool = (
                classes[minority][:cap]
                + classes[1 - minority][: max(0, cap - len(classes[minority]))]
            )
        selected.extend(pool)
    rows.extend(selected)
    shortfall = max(0, 400 - len(rows))
    known.update(r["unit"] for r in selected)
    blind = {f: [] for f in FACILITIES}
    for f in FACILITIES:
        for item in snapshot[f + "_paths"]:
            source = item["row"]
            if (
                source["id"] in known
                or source.get("alias_of_id")
                or not source.get("listed_at")
                or source.get("terminal_reason")
                in {"excluded", "access_denied", "empty"}
            ):
                continue
            state = build_path_judgment_state(source, f, configs[f])
            blind[f].append(
                {
                    "unit": source["id"],
                    "facility": f,
                    "path": source["path"],
                    "label": None,
                    "label_source": None,
                    "directory": state["directory"],
                }
            )
        blind[f].sort(key=lambda r: digest("blind-sample:123:" + r["unit"]))
    sample = []
    while len(sample) < shortfall:
        progress = False
        for f in FACILITIES:
            if blind[f] and len(sample) < shortfall:
                sample.append(blind[f].pop())
                progress = True
        if not progress:
            raise ValueError("blind-sample: insufficient listed, non-excluded paths")
    handoff = {
        "target": 400,
        "labelled": len(rows),
        "shortfall": shortfall,
        "seed": 123,
        "method": "facility round-robin over SHA256 ranks; bounded first 1200 indexed paths per facility; selected before arm calls",
        "instructions": "Label from independent source inspection or operational outcomes; retain label_source. No predicted scores are supplied.",
        "rows": sample,
    }
    write_json(HANDOFF, handoff)
    write_json(
        run / "measurement-inputs.json",
        {
            "rows": rows,
            "eligible_outcomes": counts,
            "added_facilities": dict(Counter(r["facility"] for r in selected)),
            "rejected_evidence": dict(rejected),
            "snapshot_sha256": {
                name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                for name in ("graph-preflight.json", "graph-outcomes.json")
            },
        },
    )
    print(
        f"PREPARED labelled={len(rows)} added={len(selected)} to_label={shortfall} facilities={dict(Counter(r['facility'] for r in selected))}",
        flush=True,
    )
    return rows, sample


async def measure(run: Path, seat) -> None:
    import iter_codex.discovery.base.judgment as judgment
    import iter_codex.discovery.base.llm as llm
    from iter_codex.discovery.paths.scorer import (
        PURPOSE_SCORE_NAMES,
        build_path_judgment_questions,
    )

    rows, _ = prepare(run, seat)
    questions = build_path_judgment_questions()
    facets = [
        name
        for name in PURPOSE_SCORE_NAMES
        if name not in {"score_visualization", "score_documentation"}
    ]
    calls = []
    spent = 0.0
    reserved = 0.0
    original_http = llm._apost_decisions
    original_call = seat._ORIGINAL_ACALL

    async def receipt_http(headers, body, timeout):
        nonlocal spent
        response = await original_http(headers, body, timeout)
        receipt = {"model": body["model"], "http_status": response.status_code}
        try:
            payload = response.json()
            cost = payload.get("usage", {}).get("cost")
            receipt.update(cost_usd=cost, served_model=payload.get("model"))
            if (
                isinstance(cost, int | float)
                and not isinstance(cost, bool)
                and math.isfinite(cost)
                and cost >= 0
            ):
                spent += cost
            elif response.status_code == 200:
                raise ValueError(
                    "spend-receipt: successful response has no usable cost"
                )
        finally:
            with (run / "http-receipts.jsonl").open("a") as stream:
                stream.write(json.dumps(receipt) + "\n")
        return response

    async def measured_call(model, state, questions, **kwargs):
        nonlocal reserved
        # A conservative reservation leaves room for every in-flight request.
        if spent + reserved + 0.10 > CEILING:
            raise RuntimeError("spend-reservation: USD 5 ceiling reached")
        reserved += 0.10
        started = time.monotonic()
        releases = []
        record = {"model": model, "state_sha256": digest(state)}
        try:
            answers, cost = await original_call(
                model,
                state,
                questions,
                **{**kwargs, "max_retries": 1, "record_release": releases.append},
            )
            record.update(
                status="ok", cost_usd=cost, answers=answers, served_models=releases
            )
            return answers, cost
        except Exception as exc:
            record.update(status="failed", fault=f"{type(exc).__name__}: {exc}"[:400])
            raise
        finally:
            reserved -= 0.10
            record["latency_s"] = time.monotonic() - started
            calls.append(record)
            with (run / "decision-receipts.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")

    llm._apost_decisions = receipt_http
    judgment.acall_decisions = measured_call
    for _name, model in seat.ARMS:
        results, _ = await judgment.decide_batch(
            [r["state"] for r in rows],
            questions,
            model=model,
            service="discovery-relevance",
            concurrency=8,
            budget_seconds=600,
        )
        for row, result in zip(rows, results, strict=True):
            row["scores"][model] = (
                max(
                    float(result[0][field]["score"])
                    / (len(questions[field]["criteria"]) - 1)
                    for field in facets
                )
                if result
                else None
            )
        write_json(
            run / "predictions-checkpoint.json",
            {"rows": rows, "spend_usd": spent, "completed_model": model},
        )
        print(
            f"ARM {model} scored={sum(r['scores'][model] is not None for r in rows)}/{len(rows)} spend_total_usd={spent:.8f}",
            flush=True,
        )
    compact = [
        {k: v for k, v in row.items() if k not in {"state", "path", "state_source"}}
        | {"state_sha256": digest(row["state"])}
        for row in rows
    ]
    arms = {}
    for _name, model in seat.ARMS:
        records = [c for c in calls if c["model"] == model]
        arms[model] = {
            "auc": interval(compact, model),
            "per_facility": {
                f: interval([r for r in compact if r["facility"] == f], model)
                for f in FACILITIES
            },
            "failed": sum(r["scores"].get(model) is None for r in compact),
            "cost_usd": sum(c.get("cost_usd", 0) for c in records),
            "median_latency_s": sorted(c["latency_s"] for c in records)[
                len(records) // 2
            ],
            "served_models": sorted(
                {release for c in records for release in c.get("served_models", [])}
            ),
            "faults": dict(
                Counter(c.get("fault") for c in records if c["status"] != "ok")
            ),
        }
    differences = {
        m: interval(compact, m, other=seat.JEV) for m in arms if m != seat.JEV
    }
    best = max(
        differences,
        key=lambda m: (
            differences[m]["point"]
            if differences[m]["point"] is not None
            else -math.inf
        ),
    )
    delta = differences[best]
    recommend = (
        best if delta["lower"] is not None and delta["lower"] > 0 else "no change"
    )
    control = interval(
        [r for r in compact if r["cohort"] == "original-control"], seat.JEV
    )
    reference = json.loads((HERE / "seat-replacement.json").read_text())["seats"][0][
        "arms"
    ][seat.JEV_KEY]["measure"]["auc"]
    report = {
        "status": "measured",
        "revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "metric": "maximum of nine facet Score expectations divided by top level; ROC AUC",
        "questions_sha256": digest(questions),
        "state_builder": "iter_codex.discovery.paths.scorer.build_path_judgment_state",
        "question_builder": "iter_codex.discovery.paths.scorer.build_path_judgment_questions",
        "interval_method": "95% percentile bootstrap over copy groups; 1000 draws, seed 123; paired differences use identical units and draws",
        "spend_usd": spent,
        "spend_ceiling_usd": CEILING,
        "rows": compact,
        "cohort_summary": {
            "labelled": len(compact),
            "original_labels": 158,
            "rebuilt_states": 22,
            "added": len(compact) - 158,
            "added_facilities": dict(
                Counter(
                    r["facility"] for r in compact if r["cohort"] == "added-outcome"
                )
            ),
            "copy_groups": len({r["copy_group"] for r in compact}),
            "eligible_outcomes": json.loads(
                (run / "measurement-inputs.json").read_text()
            )["eligible_outcomes"],
            "selection": "Retain all eligible observed outcomes outside the largest facility; cap that facility at the others' combined count, preserving its minority class. This bounds additions to at most half from any one facility.",
            "read_bounds": "First 1200 indexed FacilityPaths and first 1500 indexed DataReferences per named facility; at most 12 incoming chunks per resolved reference and 2000 reference/chunk rows per facility. No graph-wide absence claim.",
        },
        "arms": arms,
        "control": {
            "replay": control,
            "recorded": reference,
            "passes": reference["lower"] <= control["point"] <= reference["upper"],
        },
        "paired_differences_against_jev": differences,
        "recommendation": {
            "arm": recommend,
            "candidate": best,
            "paired_difference": delta,
            "reason": "Exploratory paired improvement"
            if recommend != "no change"
            else "The best candidate's paired 95% interval spans zero; retain the seat.",
        },
        "inputs": {
            "run_directory": str(run),
            "measurement_inputs": str(run / "measurement-inputs.json"),
            "decision_receipts": str(run / "decision-receipts.jsonl"),
            "http_receipts": str(run / "http-receipts.jsonl"),
        },
        "limitations": [
            "Bounded observation cohort, not a random facility census; production admission affects which content was ingested.",
            "Perfect empirical separation with very few examples of one label class can collapse a facility's bootstrap interval to [1, 1]. TCV and JET exhibit this effect; it does not establish perfect performance on unseen paths.",
            "An empty listing is a negative at its observation time, not evidence that a path stays empty.",
            "Literal reference labels require matching-facility resolved signals and occurrence in ingested source; JET positives use directly observed PPF calls.",
            "Copied positive witnesses share a content-hash bootstrap group; unrecognised copies and related empty directories can remain correlated.",
            "Cross-facility links and unconfirmed literals were excluded; an empty ITER outcome cohort is not a graph-wide absence claim.",
            "Paired intervals are nominal, exploratory comparisons without multiplicity adjustment; no seat change is made.",
        ],
    }
    write_json(REPORT, report)
    render(report)
    print(
        f"MEASURED rows={len(compact)} original=158 added={len(compact) - 158} spend_usd={spent:.8f} recommendation={recommend}",
        flush=True,
    )


def render(report: dict) -> None:
    def fmt(value):
        return (
            "undefined (one label class)"
            if value["point"] is None
            else f"{value['point']:.4f} [{value['lower']:.4f}, {value['upper']:.4f}]"
        )

    cells = []
    for model, result in report["arms"].items():
        for facility, value in [
            ("overall", result["auc"]),
            *result["per_facility"].items(),
        ]:
            cells.append(
                f"<tr><td><code>{html.escape(model)}</code></td><td>{facility}</td><td>{value['n']}</td><td>{value['positive']}/{value['negative']}</td><td>{fmt(value)}</td></tr>"
            )
    comparisons = [
        f"<tr><td><code>{html.escape(model)}</code></td><td>{value['n']}</td><td>{fmt(value)}</td></tr>"
        for model, value in report["paired_differences_against_jev"].items()
    ]
    handoff = json.loads(HANDOFF.read_text())
    added = [r for r in report["rows"] if r["cohort"] == "added-outcome"]
    counts = Counter((r["facility"], r["label"]) for r in added)
    distribution = "; ".join(
        f"{f}: {counts[f, 1]} positive, {counts[f, 0]} negative" for f in FACILITIES
    )
    recommendation = report["recommendation"]
    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Discovery relevance measurement</title><link rel="stylesheet" href="/_shared/foundation.css"><link rel="stylesheet" href="/_shared/dashboard.css"></head><body><main class="plan-doc">
<h1>Discovery relevance on independent path outcomes</h1>
<p><strong>{html.escape(recommendation["arm"])}</strong>. {html.escape(recommendation["reason"])} Best candidate: <code>{html.escape(recommendation["candidate"])}</code>; paired area difference {fmt(recommendation["paired_difference"])}.</p>
<p>All 158 frozen labels were replayed, including 22 states rebuilt with the production builder. {len(added)} independently labelled outcomes were added; {handoff["shortfall"]} paths await manual labels. Added outcomes: {distribution}. No facility contributes more than half the additions.</p>
<p>Labels are raw listing outcomes or ingested data-access content. Every path's witness and label source is in the <a href="/imas-codex/evidence/fragments/decision-model-seats/discovery-relevance.json">report</a>. The <a href="/imas-codex/evidence/fragments/decision-model-seats/discovery-relevance-to-label.json">blind handoff</a> has no predicted scores. It was selected before any model calls and is excluded from all measures.</p>
<h2>Facet-gate area and 95% intervals</h2><table><thead><tr><th>Arm</th><th>Facility</th><th>Scored</th><th>Positive/negative</th><th>Area [95% interval]</th></tr></thead><tbody>{"".join(cells)}</tbody></table>
<h2>Paired difference against Jev</h2><table><thead><tr><th>Arm</th><th>Same paths</th><th>Area difference [95% interval]</th></tr></thead><tbody>{"".join(comparisons)}</tbody></table>
<p>Original 136-path Jev control: {fmt(report["control"]["replay"])}; recorded area {report["control"]["recorded"]["point"]:.4f} with interval [{report["control"]["recorded"]["lower"]:.4f}, {report["control"]["recorded"]["upper"]:.4f}]. Control passes: {report["control"]["passes"]}.</p>
<p>Calls ran in job {report["job_id"]} on {report["partition"]}. Actual reported spend: USD {report["spend_usd"]:.8f} of USD {CEILING:.2f} authorised. The remainder was unnecessary for this fixed replay. Intervals use {html.escape(report["interval_method"])}.</p>
<h2>Limits of the result</h2><ul>{"".join("<li>" + html.escape(x) + "</li>" for x in report["limitations"])}</ul>
<p>The paired measures apply to the observed cohort. They do not establish population-wide superiority or authorise a seat change. Undefined facility estimates are shown explicitly when only one label class is available.</p>
</main></body></html>"""
    (HERE / "discovery-relevance.html").write_text(content)


def check(report: dict, seat, *, recompute=True) -> list[str]:
    from iter_codex.discovery.base.evaluation import roc_auc

    failures = []

    def require(condition, name):
        if not condition:
            failures.append(name)

    rows = report.get("rows", [])
    require(
        [roc_auc([0, 1], values) for values in ([0.2, 0.8], [0.8, 0.2], [0.5, 0.5])]
        == [1.0, 0.0, 0.5],
        "auc-instrument-controls",
    )
    models = [model for _, model in seat.ARMS]
    arm_names = [name for name, _ in seat.ARMS]
    require(bool(rows), "label-source: empty cohort")
    for row in rows:
        source = row.get("label_source")
        text = json.dumps(source).casefold()
        require(
            bool(source)
            and not any(
                m.casefold() in text or m.split("/")[-1].casefold() in text
                for m in [*models, *arm_names]
            ),
            f"label-source: arm-made or absent label for {row.get('unit')}",
        )
        require(
            row.get("label") in (0, 1) and bool(row.get("source_evidence")),
            "label-provenance",
        )
    require(len({r["unit"] for r in rows}) == len(rows), "unique-paths")
    require(
        sum(r["cohort"] == "original-control" for r in rows) == 136,
        "original-control-count",
    )
    require(
        sum(r["cohort"] == "rebuilt-state" for r in rows) == 22, "rebuilt-state-count"
    )
    fixture = json.loads(
        (
            ROOT
            / "docs/evidence/fragments/discovery-judgments-through-jev/labelled-paths-widened.json"
        ).read_text()
    )
    require(
        {
            r["unit"]: r["label"]
            for r in rows
            if r["cohort"] in {"original-control", "rebuilt-state"}
        }
        == {"jt-60sa:" + r["path"]: int(r["label"]) for r in fixture},
        "frozen-label-identities",
    )
    added = [r for r in rows if r["cohort"] == "added-outcome"]
    require(
        bool(added)
        and max(Counter(r["facility"] for r in added).values()) * 2 <= len(added),
        "facility-stratification",
    )
    require(set(report.get("arms", {})) == set(models), "five-arms")
    for model in models:
        require(
            all(
                r["scores"].get(model) is not None and 0 <= r["scores"][model] <= 1
                for r in rows
            ),
            f"complete-scores:{model}",
        )
        if recompute:
            require(
                report["arms"][model]["auc"] == interval(rows, model),
                f"recomputed-area:{model}",
            )
            for f in FACILITIES:
                require(
                    report["arms"][model]["per_facility"][f]
                    == interval([r for r in rows if r["facility"] == f], model),
                    f"recomputed-facility:{model}:{f}",
                )
    require(0 < report.get("spend_usd", math.inf) <= CEILING, "spend-ceiling")
    require(
        report.get("partition") == "all_debug" and bool(report.get("job_id")),
        "compute-placement",
    )
    control = interval([r for r in rows if r["cohort"] == "original-control"], seat.JEV)
    recorded = report["control"]["recorded"]
    reference = json.loads((HERE / "seat-replacement.json").read_text())["seats"][0][
        "arms"
    ][seat.JEV_KEY]["measure"]["auc"]
    require(recorded == reference, "recorded-control-identity")
    require(
        control["point"] is not None
        and recorded["lower"] <= control["point"] <= recorded["upper"],
        "jev-control",
    )
    require(
        report["control"]["replay"] == control and report["control"]["passes"],
        "control-derived-from-predictions",
    )
    for model in models[1:]:
        require(
            report["paired_differences_against_jev"][model]
            == interval(rows, model, other=seat.JEV),
            f"paired-difference:{model}",
        )
    rec = report["recommendation"]
    delta = report["paired_differences_against_jev"][rec["candidate"]]
    expected = (
        rec["candidate"]
        if delta["lower"] is not None and delta["lower"] > 0
        else "no change"
    )
    require(
        rec["arm"] == expected and rec["paired_difference"] == delta,
        "paired-recommendation",
    )
    handoff = json.loads(HANDOFF.read_text())
    require(
        len(rows) + len(handoff["rows"]) >= 400
        and len(handoff["rows"]) == max(0, 400 - len(rows)),
        "target-or-blind-shortfall",
    )
    require(
        all(
            r["label"] is None and r["label_source"] is None and "scores" not in r
            for r in handoff["rows"]
        ),
        "blind-handoff",
    )
    require(
        not ({r["unit"] for r in rows} & {r["unit"] for r in handoff["rows"]}),
        "handoff-disjoint",
    )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    seat = load_seat()
    if args.prepare:
        if args.run_dir is None:
            parser.error("--prepare requires --run-dir")
        prepare(args.run_dir, seat)
        return 0
    if args.write:
        if args.run_dir is None:
            parser.error("--write requires --run-dir")
        if (args.run_dir / "decision-receipts.jsonl").exists():
            parser.error("Existing call receipts: do not repeat paid calls in this run")
        asyncio.run(measure(args.run_dir, seat))
    report = json.loads(args.report.read_text())
    if args.negative_control:
        if args.run_dir is None:
            parser.error("--negative-control requires --run-dir")
        report["rows"][-1]["label_source"]["producer"] = seat.JEV
        planted = args.run_dir / "arm-made-label-report.json"
        write_json(planted, report)
        command = [
            "uv",
            "run",
            "--no-sync",
            "--directory",
            str(ROOT),
            "python",
            str(Path(__file__).resolve()),
            "--check",
            "--report",
            str(planted),
        ]
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        text = (
            f"# revision: {report['revision']} tree: {ROOT}\n"
            f"# command: {shlex.join(command)}\n"
            "# mutation: one added label source names an arm under test\n"
            + result.stdout
            + result.stderr
            + f"EXIT={result.returncode}\n"
        )
        NEGATIVE.write_text(text)
        print(text, end="")
        return (
            1 if result.returncode == 1 and "FAIL label-source:" in result.stdout else 2
        )
    failures = check(report, seat)
    for failure in failures:
        print("FAIL " + failure)
    if not failures:
        print(
            f"CHECK passed rows={len(report['rows'])} arms={len(report['arms'])} control={report['control']['passes']} spend_usd={report['spend_usd']:.8f}"
        )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
