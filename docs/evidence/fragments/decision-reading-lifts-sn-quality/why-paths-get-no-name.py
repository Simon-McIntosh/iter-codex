"""Replay production extraction and audit blind quantity judgments without graph writes."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
import logging
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/r-20261204T180625279329-why-paths-get-no-name"
)
INPUT = Path("/home/ITER/mcintos/.cache/imas-codex-s17-evidence")
PREFIX = "decision-reading-lifts-sn-quality-s17"
OUT = Path(__file__).with_suffix(".json")
SEED = 20261204


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def interval(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [centre - half, centre + half]


def replay():
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.sources import dd

    logging.getLogger(dd.__name__).setLevel(logging.WARNING)
    source = json.loads((INPUT / f"{PREFIX}.json").read_text())
    original = source["dispositions"]
    rows = {}
    drops = {}
    events = []
    target_functions = {
        "_apply_typed_dd_resolutions",
        "_apply_unit_overrides",
        "_qualify_sources",
        "enrich_paths",
    }

    def trace(frame, event, result):
        name = frame.f_code.co_name
        filename = frame.f_code.co_filename
        if not filename.endswith(
            ("/sources/dd.py", "/sources/dd_qualifier.py", "/enrichment.py")
        ):
            return None
        if event == "return" and name == "qualify_dd" and result is not None:
            candidate = frame.f_locals["candidate"]
            if not result.eligible:
                drops.setdefault(
                    candidate.source_id,
                    {
                        "stage": "qualification",
                        "reason": result.reason_code,
                        "detail": result.reason_detail,
                        "code": "iter_codex/standard_names/sources/dd_qualifier.py",
                        "line": frame.f_lineno,
                    },
                )
        if event == "call" and name in target_functions:
            incoming = frame.f_locals.get("results", frame.f_locals.get("paths", []))
            for row in incoming:
                rows.setdefault(row["path"], dict(row))
        if event == "return" and name in target_functions and isinstance(result, list):
            incoming = frame.f_locals.get("results", frame.f_locals.get("paths", []))
            kept = {row["path"] for row in result}
            for row in incoming:
                if row["path"] not in kept and row["path"] not in drops:
                    detail = frame.f_locals.get("skip_records", [])
                    reason = next(
                        (r for r in detail if r.get("source_id") == row["path"]), {}
                    )
                    drops[row["path"]] = {
                        "stage": name,
                        "reason": reason.get("skip_reason", name),
                        "detail": reason.get(
                            "skip_reason_detail",
                            "Removed by production stage; see raw trace",
                        ),
                        "code": "iter_codex/standard_names/sources/dd.py",
                        "line": frame.f_lineno,
                    }
            events.append(
                {
                    "function": name,
                    "input_unique": len({r["path"] for r in incoming}),
                    "output_unique": len(kept),
                }
            )
        return trace

    yielded = set()
    cached = sys.argv[1] == "recover"
    if cached:
        previous = json.loads((RUN / "trace-raw.json").read_text())
        rows.update(previous["rows"])
        drops.update(previous["drops"])
        events.extend(previous["events"])
        yielded.update(previous["yielded"])
    sys.settrace(trace)
    try:
        paths = list(original)
        for start in range(0, 0 if cached else len(paths), 40):
            batches = dd.extract_dd_candidates(
                explicit_paths=paths[start : start + 40],
                force=True,
                write_skipped=False,
                max_batch_size=25,
            )
            yielded.update(item["path"] for batch in batches for item in batch.items)
            write(
                RUN / "replay-progress.json",
                {
                    "processed": start + len(paths[start : start + 40]),
                    "dropped": len(drops),
                    "yielded": len(yielded),
                },
            )
    finally:
        sys.settrace(None)
    write(
        RUN / "trace-raw.json",
        {"rows": rows, "drops": drops, "yielded": sorted(yielded), "events": events},
    )
    absent = [p for p in paths if p not in rows]
    if absent:
        with GraphClient() as gc:
            probe = gc.query(
                "UNWIND $paths AS path OPTIONAL MATCH (n:IMASNode {id:path}) OPTIONAL MATCH (n)-[:IN_IDS]->(ids:IDS) RETURN path, n.id AS found, n.lifecycle_status AS lifecycle_status, n.description AS description, n.documentation AS documentation, n.unit AS unit, n.data_type AS data_type, collect(ids.id) AS ids",
                paths=absent,
            )
            for row in probe:
                rows[row["path"]] = row
                if row["found"] is None:
                    reason = "node_absent"
                elif row["lifecycle_status"] == "removed":
                    reason = "lifecycle_removed"
                elif not row["ids"]:
                    reason = "missing_ids_relationship"
                else:
                    continue
                drops[row["path"]] = {
                    "stage": "extraction_query",
                    "reason": reason,
                    "detail": row,
                    "code": "iter_codex/standard_names/sources/dd.py",
                    "line": 653,
                }
    raw_skips = json.loads((INPUT / f"{PREFIX}-compose-skips.json").read_text())
    composer = collections.defaultdict(list)
    for batch in raw_skips["raw"]:
        for item in batch["raw"]:
            if item.get("reason"):
                composer[item["source_id"]].append(item["reason"])
    batch = json.loads((INPUT / f"{PREFIX}-batch.json").read_text())
    for b in batch["batches"]:
        for item in b["items"]:
            rows.setdefault(item["path"], item)
    records = []
    for path, disposition in original.items():
        if disposition == "qualifies":
            continue
        attribution = drops.get(path)
        if disposition == "dropped_by_composition" and path in yielded:
            attribution = {
                "stage": "composition",
                "reason": "composition_no_form",
                "detail": composer.get(path, []),
                "provenance": "original production composition receipts supplied as evidence; extraction replay confirms admission",
            }
        records.append(
            {
                "path": path,
                "original": disposition,
                "attribution": attribution,
                "replayed_extraction_yields": path in yielded,
            }
        )
    controls = [
        p
        for p, d in original.items()
        if d == "qualifies" and p in yielded and p not in drops
    ]
    result = {
        "revision": __import__("subprocess")
        .check_output(["git", "rev-parse", "HEAD"], text=True)
        .strip(),
        "seed": SEED,
        "pool_size": 3018,
        "draw_size": 1400,
        "graph_writes": False,
        "spend_usd": 0,
        "records": records,
        "negative_control": {
            "path": controls[0] if controls else None,
            "drop_stage": None,
            "passes": bool(controls),
        },
        "trace": events,
        "input_hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in INPUT.glob("*.json")
        },
        "extraction_reproduced": sum(
            p in drops
            for p, d in original.items()
            if d == "dropped_by_dd_qualification"
        ),
        "unattributed": sum(r["attribution"] is None for r in records),
    }
    write(RUN / "production-rows.json", rows)
    write(OUT, result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ["extraction_reproduced", "unattributed", "negative_control"]
            }
        ),
        flush=True,
    )


async def read_blind():
    from iter_codex.discovery.base.llm import acall_decisions
    from iter_codex.settings import get_model

    data = json.loads(OUT.read_text())
    rows = json.loads((RUN / "production-rows.json").read_text())
    groups = collections.defaultdict(list)
    for record in data["records"]:
        if record["attribution"]:
            groups[record["attribution"]["reason"]].append(record["path"])
    rng = random.Random(SEED)
    sampled = []
    for reason in sorted(groups):
        sampled.extend(rng.sample(sorted(groups[reason]), min(20, len(groups[reason]))))
    rng.shuffle(sampled)
    packet = [
        {
            k: rows[p].get(k)
            for k in [
                "path",
                "description",
                "documentation",
                "unit",
                "data_type",
                "parent_description",
            ]
        }
        for p in sampled
    ]
    write(RUN / "blind-packet.json", packet)
    judgments = []
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(8)
    question = {
        "nameable": {
            "type": "noul",
            "instructions": "Does this record carry a physical quantity a standard name should state? Answer the probability of yes. Physical quantities include engineering geometry, durations, counts, dimensionless physical parameters, and plasma observables. Exclude identifiers, topology bookkeeping, generic configurable slots with no determinate physical meaning, and axes used only to index data. Decide from the definition and context, not merely the spelling. No dropping-stage information is available.",
        }
    }

    async def one(row):
        async with sem:
            if data["spend_usd"] >= 4:
                raise RuntimeError(
                    "USD 4 spend stop leaves USD 1 headroom for in-flight calls"
                )
            answers, cost = await acall_decisions(
                get_model("sn-name-reading-whole-rule"),
                {"record": json.dumps(row)},
                question,
                service="standard-names",
            )
            probability = answers["nameable"]["noul"]
            async with lock:
                data["spend_usd"] += float(cost or 0)
                judgments.append(
                    {
                        "path": row["path"],
                        "probability_nameable": probability,
                        "nameable": probability >= 0.5,
                        "cost_usd": cost,
                    }
                )
                write(RUN / "blind-judgments.json", judgments)
                write(OUT, data)

    await asyncio.gather(*(one(row) for row in packet))
    data["blind_reader"] = {
        "model": get_model("sn-name-reading-whole-rule"),
        "threshold": 0.5,
        "sample_unit": "qualification reason or composer stage",
        "question": question,
        "judgments": judgments,
        "blind": "only production path/description/documentation/unit/type/parent definition; no stage or reason",
    }
    by_path = {r["path"]: r for r in judgments}
    summary = []
    for reason, paths in sorted(groups.items()):
        selected = [by_path[p] for p in paths if p in by_path]
        wrong = sum(r["nameable"] for r in selected)
        ci = interval(wrong, len(selected))
        row = {
            "reason": reason,
            "count": len(paths),
            "sample_n": len(selected),
            "wrong_n": wrong,
            "wrong_share": wrong / len(selected),
            "wilson_95": ci,
            "extrapolated_pool_wrong_count": 3018
            * len(paths)
            / 1400
            * wrong
            / len(selected),
            "pool_interval": [3018 * len(paths) / 1400 * x for x in ci],
        }
        if ci[0] > 0.1:
            row["causes"] = [
                r
                for r in data["records"]
                if r["path"] in by_path
                and by_path[r["path"]]["nameable"]
                and r["path"] in paths
            ][:3]
        summary.append(row)
    data["summary"] = summary
    data["completed"] = data["unattributed"] == 0 and all(
        r["sample_n"] == min(20, r["count"]) for r in summary
    )
    write(OUT, data)
    print(
        json.dumps(
            {
                "attributed": len(data["records"]) - data["unattributed"],
                "blind_read": len(judgments),
                "spend_usd": data["spend_usd"],
                "summary": summary,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] in ("replay", "recover"):
        replay()
    elif sys.argv[1] == "read":
        asyncio.run(read_blind())


def report():
    import html

    import matplotlib.pyplot as plt

    from iter_codex.plotting.style import CANVAS, SUBJECT, save_figure, use_style

    data = json.loads(OUT.read_text())
    if isinstance(data["records"], dict):
        data = json.loads((RUN / "full-attribution.json").read_text())
    data["reason_receipts_missing"] = sum(
        r["attribution"]["stage"] == "composition" and not r["attribution"]["detail"]
        for r in data["records"]
    )
    data["completed"] = (
        data.get("completed", False) and data["reason_receipts_missing"] == 0
    )
    data["stage_counts"] = dict(
        collections.Counter(r["attribution"]["stage"] for r in data["records"])
    )
    data["reason_counts"] = dict(
        collections.Counter(r["attribution"]["reason"] for r in data["records"])
    )
    control = data["negative_control"]
    selection = json.loads((INPUT / f"{PREFIX}-selection.json").read_text())
    control["composed_name"] = next(
        row["current"]["name"]
        for row in selection["paths"]
        if row["path"] == control["path"]
    )
    write(RUN / "full-attribution.json", data)
    summary = data.get("summary", [])
    if summary:
        use_style()
        fig, ax = plt.subplots(figsize=CANVAS)
        fig.subplots_adjust(left=0.34, right=0.95, top=0.94, bottom=0.15)
        for index, row in enumerate(summary):
            value = row["wrong_share"] * 100
            low, high = [v * 100 for v in row["wilson_95"]]
            ax.errorbar(
                value,
                index,
                xerr=[[value - low], [high - value]],
                fmt="o",
                color=SUBJECT,
                capsize=3,
            )
        ax.set_yticks(
            range(len(summary)), [s["reason"].replace("_", " ") for s in summary]
        )
        ax.set_xlabel("Drops judged nameable [%]")
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.invert_yaxis()
        path = (
            ROOT
            / "docs/figures/decision-reading-lifts-sn-quality/why-paths-get-no-name/wrongly-dropped.svg"
        )
        receipt = save_figure(fig, path)
        fig.savefig(RUN / "figure-preview.png", dpi=100)
        write(RUN / "figure-check.json", receipt)
    rows = json.loads((RUN / "production-rows.json").read_text())
    table = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(v))}</td>"
            for v in [
                s["reason"],
                s["count"],
                f"{s['wrong_n']}/{s['sample_n']}",
                f"{100 * s['wrong_share']:.1f}% ({100 * s['wilson_95'][0]:.1f}–{100 * s['wilson_95'][1]:.1f})",
                f"{s['extrapolated_pool_wrong_count']:.1f}",
            ]
        )
        + "</tr>"
        for s in summary
    )
    examples = []
    for group in summary:
        for record in group.get("causes", []):
            p = record["path"]
            attr = next(r["attribution"] for r in data["records"] if r["path"] == p)
            examples.append(
                f"<li><code>{html.escape(p)}</code>: {html.escape(str(rows[p].get('description', '')))}. Decision: {html.escape(str(attr.get('detail')))}. Code: {html.escape(str(attr.get('code', 'original composer receipt')))}:{attr.get('line', '')}.</li>"
            )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="docs-project" content="imas-codex"><meta name="reckon-type" content="evidence"><meta name="plan-slug" content="why-paths-get-no-name"><meta name="plan-title" content="Why paths get no name"><meta name="plan-summary" content="Production extraction replay and blind readings of dropped physical quantities"><meta name="plan-evidence-for" content="decision-reading-lifts-sn-quality"><title>Why paths get no name</title><link rel="stylesheet" href="/_shared/foundation.css"><link rel="stylesheet" href="/_shared/dashboard.css"></head><body><main class="plan-doc"><h1>Why paths get no name</h1><p><strong>Replay provenance:</strong> {data.get("composition_replay", {}).get("covered", 0)} of the 79 composition paths without historical reasons now carry fresh model reasons; {data["reason_receipts_missing"]} remain missing after local service timeouts. The calls ran on all_debug with a 00:59:00 allocation. Fresh reasons are labeled replay, not original-run explanations. Original reasons remain for 75 composition paths. Completion remains false unless every path has a reason.</p><p><strong>Lifecycle membership:</strong> {data.get("current_dd_membership", {}).get("present")} of the 657 graph-removed paths are present under their exact spellings in installed DD 4.1.1; {data.get("current_dd_membership", {}).get("absent")} are absent. The canonical package-backed index independently agrees, with known-present equilibrium/time_slice and magnetics/ip/data controls. The coordinator reports 17,216 graph nodes marked removed and a stale historical-deprecation mechanism. This finding is retained as supplied, but its three examples are absent under their exact spellings in installed 4.1.0 and 4.1.1. In particular, equilibrium/time_slice/boundary_separatrix/closest_wall_point/z is absent while equilibrium/time_slice/boundary/closest_wall_point/z is present: the latter uses the current boundary container. No graph reconciliation was performed.</p><p>The nameability estimate for removed paths does not itself establish a wrongful current-DD rejection. Blind vector and timestamp judgments require adjudication before repair.</p><p>{len(data["records"]) - data["unattributed"]} of 1,253 drops attributed; {data["extraction_reproduced"]} extraction drops reproduced. Spend USD {data["spend_usd"]:.6f} of USD 5. Production extraction ran on all_debug with write_skipped=False. Composition reasons retain explicit original-run or fresh-replay provenance; replay used production templates with an additional per-path outcome/reason audit field.</p><p>Seed {SEED}; draw 1,400 from 3,018. Twenty paths per reason, or all paths for smaller groups, were shuffled and read by the configured decision reader without stage or rejection reason. Probability at least 0.5 means nameable. Wilson intervals describe this reader's judgments, not adjudicated human truth. Pool extrapolation multiplies the observed stage proportion by 3,018 and the sampled nameable fraction; its interval conditions on the observed stage count.</p><table><thead><tr><th>Reason</th><th>Drops</th><th>Judged nameable</th><th>Share and 95% Wilson interval</th><th>Pool estimate</th></tr></thead><tbody>{table}</tbody></table><figure><img src="/imas-codex/figures/decision-reading-lifts-sn-quality/why-paths-get-no-name/wrongly-dropped.svg" alt="Nameable shares by dropping reason"><figcaption>Blind reader nameable shares, with Wilson 95% intervals. Each point names one production rejection reason.</figcaption></figure><p>Negative control: {html.escape(str(data["negative_control"]))}.</p><ul>{"".join(examples)}</ul><p><a href="/imas-codex/evidence/fragments/decision-reading-lifts-sn-quality/why-paths-get-no-name.json">Machine-readable attribution</a>. Large raw receipts, blind packet and judgments reside in the run directory recorded by the manifest.</p></main></body></html>"""
    OUT.with_suffix(".html").write_text(page)
    reasons = {}
    compact = {}
    for row in data["records"]:
        attr = row["attribution"]
        if attr is None:
            compact[row["path"]] = None
            continue
        key = attr["reason"]
        if key == "composition_no_form":
            compact[row["path"]] = {
                "reason": key,
                "detail": attr["detail"],
                "provenance": attr.get("provenance"),
                "replay": attr.get("replay"),
            }
        else:
            compact[row["path"]] = key
            reasons.setdefault(key, attr)
    data["records"] = compact
    data["reasons"] = reasons
    data["raw_receipt"] = str(RUN / "full-attribution.json")
    if "current_dd_membership" in data:
        data["current_dd_membership"].pop("paths", None)
        data["current_dd_membership"]["per_path_receipt"] = str(
            RUN / "current-dd-membership.json"
        )
    write(OUT, data)
    assert OUT.stat().st_size <= 300000, OUT.stat().st_size
    print(
        json.dumps(
            {
                "record_bytes": OUT.stat().st_size,
                "completed": data.get("completed"),
                "blind_read": len(data.get("blind_reader", {}).get("judgments", [])),
            }
        )
    )


if __name__ == "__main__" and sys.argv[1] == "report":
    report()


def current_dictionary_membership(data):
    import importlib.metadata
    import xml.etree.ElementTree as ET

    import imas_data_dictionaries

    xml = imas_data_dictionaries.get_dd_xml("4.1.1")
    root = ET.fromstring(xml)
    assert root.findtext("version") == "4.1.1"
    paths = {}

    def walk(element, prefix):
        for field in element.findall("field"):
            path = prefix + "/" + field.attrib["name"]
            paths[path] = dict(field.attrib)
            walk(field, path)

    for ids in root.findall("IDS"):
        walk(ids, ids.attrib["name"])
    assert len(paths) > 10000 and "equilibrium/time_slice" in paths
    selected = [
        r["path"]
        for r in data["records"]
        if r["attribution"]["reason"] == "lifecycle_removed"
    ]
    checks = {
        p: {
            "present": p in paths,
            "lifecycle_status": paths.get(p, {}).get("lifecycle_status"),
        }
        for p in selected
    }
    controls = [
        "langmuir_probes/probe/position_static/r",
        "mhd/ggd/j_tor/values",
        "equilibrium/time_slice/boundary_separatrix/closest_wall_point/z",
    ]
    receipt = {
        "dd_version": "4.1.1",
        "package": "imas-data-dictionaries",
        "package_version": importlib.metadata.version("imas-data-dictionaries"),
        "module_file": imas_data_dictionaries.__file__,
        "xml_sha256": hashlib.sha256(xml).hexdigest(),
        "dictionary_path_count": len(paths),
        "cohort_size": len(selected),
        "present": sum(r["present"] for r in checks.values()),
        "absent": sum(not r["present"] for r in checks.values()),
        "paths": checks,
        "positive_controls": {p: paths.get(p) for p in controls},
        "coordinator_finding": {
            "removed_node_count": 17216,
            "mechanism": "Graph lifecycle_status was stamped removed when deprecated at a historical version and not cleared on reappearance; graph removed is not proof of absence from the current DD.",
            "examples": [
                {
                    "path": controls[0],
                    "deprecated_in": "3.24.0",
                    "present_in": "4.1.0",
                    "lifecycle": "alpha",
                },
                {"path": controls[1], "deprecated_in": "4.0.0", "present_in": "4.1.0"},
                {"path": controls[2], "deprecated_in": "4.0.0", "present_in": "4.1.0"},
            ],
            "provenance": "coordinator finding supplied at resume; membership independently checked against installed DD 4.1.1",
        },
    }
    assert len(selected) == 657
    write(RUN / "current-dd-membership.json", receipt)
    print(
        json.dumps(
            {k: receipt[k] for k in ["dd_version", "cohort_size", "present", "absent"]}
        ),
        flush=True,
    )
    return receipt


async def replay_missing_composition():
    from typing import Literal

    from pydantic import BaseModel, Field, model_validator

    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.settings import get_model, get_reasoning_effort
    from iter_codex.standard_names.context import build_compose_context
    from iter_codex.standard_names.models import StandardNameComposeBatch

    data = json.loads((RUN / "full-attribution.json").read_text())
    data["current_dd_membership"] = current_dictionary_membership(data)
    missing = {
        r["path"]
        for r in data["records"]
        if r["attribution"]["stage"] == "composition" and not r["attribution"]["detail"]
    }
    assert len(missing) == 79
    original = json.loads((INPUT / f"{PREFIX}-batch.json").read_text())
    resume_raw = (
        json.loads((RUN / "composition-replay-raw.json").read_text())
        if (RUN / "composition-replay-raw.json").exists()
        else []
    )
    covered = set()
    for response in resume_raw:
        for key in [
            "dispositions",
            "additional_dispositions",
            "skipped",
            "vocab_gaps",
            "attachments",
            "candidates",
        ]:
            for entry in response.get(key, []) or []:
                if isinstance(entry, dict) and (
                    entry.get("reason") or entry.get("rationale") or key == "candidates"
                ):
                    covered.add(entry.get("source_id"))
    from iter_codex.standard_names.enrichment import build_batch_context

    remaining_items = [
        item
        for batch in original["batches"]
        for item in batch["items"]
        if item["path"] in missing - covered
    ]
    original["batches"] = [
        {
            "index": start,
            "items": remaining_items[start : start + 20],
            "group_key": "audit-replay",
            "existing_names": [],
            "context": build_batch_context(
                remaining_items[start : start + 20], "audit-replay"
            ),
        }
        for start in range(0, len(remaining_items), 20)
    ]
    context = build_compose_context()
    context["compose_scored_examples"] = []
    receipts = []
    raw_receipts = resume_raw

    class Decision(BaseModel):
        source_id: str
        outcome: Literal[
            "candidate", "attachment", "skipped", "vocab_gap", "reported"
        ] = "reported"
        reason: str = Field(min_length=1)

    class AuditBatch(StandardNameComposeBatch):
        dispositions: list[Decision] = Field(default_factory=list)

        @model_validator(mode="before")
        @classmethod
        def preserve_raw(cls, value):
            raw_receipts.append(value)
            write(RUN / "composition-replay-raw.json", raw_receipts)
            return value

    semaphore = asyncio.Semaphore(4)

    async def one(batch):
        items = [item for item in batch["items"] if item["path"] in missing]
        if not items:
            return
        messages = [
            {
                "role": "system",
                "content": render_prompt("sn/generate_name_system", context),
            },
            {
                "role": "user",
                "content": render_prompt(
                    "sn/generate_name_dd",
                    {
                        **context,
                        "items": items,
                        "ids_name": batch["group_key"],
                        "existing_names": batch["existing_names"],
                        "cluster_context": batch["context"],
                    },
                )
                + "\n\nAudit receipt: compose normally using the production rules. In the additional dispositions field, report every provided source_id exactly once, its actual output category (candidate, attachment, skipped, vocab_gap), and the specific reason for that outcome. Never omit a path. This is a fresh run; do not infer or explain any historical decision.",
            },
        ]
        record = {
            "batch": batch["index"],
            "paths": [item["path"] for item in items],
            "provenance": "fresh authorized composition replay; not an original-run reason",
            "model": get_model("sn-compose"),
        }
        async with semaphore:
            try:
                result, cost, tokens = await acall_llm_structured(
                    model=get_model("sn-compose"),
                    messages=messages,
                    response_model=AuditBatch,
                    service="standard-names",
                    reasoning_effort=get_reasoning_effort("sn-compose"),
                    max_retries=1,
                    timeout=150,
                )
                record.update(
                    {
                        "ok": True,
                        "cost_usd": float(cost or 0),
                        "response": result.model_dump(mode="json"),
                    }
                )
            except Exception as exc:
                record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            receipts.append(record)
            write(RUN / "composition-replay.json", receipts)
            print(
                json.dumps(
                    {
                        "batch": batch["index"],
                        "ok": record["ok"],
                        "completed_batches": len(receipts),
                    }
                ),
                flush=True,
            )

    await asyncio.gather(*(one(batch) for batch in original["batches"]))
    decisions = {}
    for receipt in receipts:
        if receipt["ok"]:
            for decision in receipt["response"]["dispositions"]:
                if decision["source_id"] in receipt["paths"]:
                    decisions[decision["source_id"]] = {
                        **decision,
                        "batch": receipt["batch"],
                        "provenance": receipt["provenance"],
                    }
    for row in data["records"]:
        if row["path"] in missing and row["path"] in decisions:
            row["attribution"]["detail"] = [decisions[row["path"]]["reason"]]
            row["attribution"]["replay"] = decisions[row["path"]]
            row["attribution"]["provenance"] = (
                "fresh authorized composition replay; historical reason not recovered"
            )
    data["composition_replay"] = {
        "path_count": len(missing),
        "covered": len(decisions),
        "receipts": str(RUN / "composition-replay.json"),
        "raw_receipts": str(RUN / "composition-replay-raw.json"),
        "outcomes": dict(collections.Counter(d["outcome"] for d in decisions.values())),
        "cost_usd": sum(r.get("cost_usd", 0) for r in receipts),
        "decisions": decisions,
        "prompt_change": "Production composition templates and response schema plus required per-path outcome/reason audit field; only missing-reason paths replayed in their original batch context.",
    }
    data["spend_usd"] += data["composition_replay"]["cost_usd"]
    data["reason_receipts_missing"] = 79 - len(decisions)
    data["completed"] = len(decisions) == 79
    write(RUN / "full-attribution.json", data)
    write(OUT, data)
    assert len(decisions) == 79, f"Only {len(decisions)}/79 fresh reasons returned"
    print(
        json.dumps(
            {
                "replay_covered": len(decisions),
                "outcomes": data["composition_replay"]["outcomes"],
                "local_cost_usd": data["composition_replay"]["cost_usd"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__" and sys.argv[1] == "compose-missing":
    asyncio.run(replay_missing_composition())


def recover_composition_reasons():
    data = json.loads((RUN / "full-attribution.json").read_text())
    raw = json.loads((RUN / "composition-replay-raw.json").read_text())
    missing = {
        r["path"]
        for r in data["records"]
        if r["attribution"]["stage"] == "composition"
        and (not r["attribution"]["detail"] or "replay" in r["attribution"])
    }
    decisions = {}
    for response_index, response in enumerate(raw):
        if not isinstance(response, dict):
            continue
        for key in [
            "dispositions",
            "additional_dispositions",
            "skipped",
            "vocab_gaps",
            "attachments",
            "candidates",
        ]:
            for entry in response.get(key, []) or []:
                if not isinstance(entry, dict):
                    continue
                source = entry.get("source_id") or entry.get("path")
                if source not in missing:
                    continue
                reason = entry.get("reason") or entry.get("rationale")
                outcome = entry.get("outcome") or entry.get("category") or key
                if not reason and key == "candidates":
                    reason = "Fresh replay emitted a candidate: " + str(
                        entry.get("description", "")
                    )
                if reason:
                    decisions[source] = {
                        "source_id": source,
                        "reason": reason,
                        "outcome": outcome,
                        "raw_response": response_index,
                        "raw_field": key,
                        "provenance": "fresh authorized production composition replay; not an original-run reason",
                    }
    assert decisions, "No fresh model reasons survived"
    for row in data["records"]:
        if row["path"] in decisions:
            row["attribution"].update(
                {
                    "detail": [decisions[row["path"]]["reason"]],
                    "replay": decisions[row["path"]],
                    "provenance": "fresh authorized replay; historical reason not recovered",
                }
            )
    for row in data["records"]:
        if row["attribution"]["stage"] == "composition":
            row["attribution"].update(
                {"code": "iter_codex/llm/prompts/sn/generate_name_dd.md", "line": 283}
            )
    data["composition_replay"] = {
        "path_count": 79,
        "covered": len(decisions),
        "outcomes": dict(collections.Counter(d["outcome"] for d in decisions.values())),
        "cost_usd": 0,
        "raw_receipts": str(RUN / "composition-replay-raw.json"),
        "parser_note": "Audit-only outcome/category and dispositions envelope differences normalized from saved raw responses; source identities and model reasons are retained verbatim. No reason inferred from path spelling.",
        "prompt_change": "Production templates plus an audit request for per-source output category and reason; Only missing-reason paths replayed; retry combines up to 20 original items using production build_batch_context after smaller requests stalled.",
    }
    data["current_dd_membership"] = json.loads(
        (RUN / "current-dd-membership.json").read_text()
    )
    data["current_dd_membership"]["crosscheck"] = json.loads(
        (RUN / "dictionary-crosscheck.json").read_text()
    )
    data["reason_receipts_missing"] = 79 - len(decisions)
    data["completed"] = len(decisions) == 79
    data["limitations"] = [
        "75 composition reasons retain original-run provenance; 79 are fresh replay reasons and cannot establish historical causality.",
        "Nameability judgments remain the original single blind reader, without human adjudication.",
        "Coordinator lifecycle finding retained as supplied; its three claimed present paths are absent under those exact spellings in installed DD 4.1.0 and 4.1.1. All 657 cohort paths are absent from installed 4.1.1; canonical index and known-present controls agree.",
    ]
    write(RUN / "full-attribution.json", data)
    write(OUT, data)
    print(
        json.dumps(
            {
                "fresh_reasons": len(decisions),
                "dd_present": data["current_dd_membership"]["present"],
                "dd_absent": data["current_dd_membership"]["absent"],
                "outcomes": data["composition_replay"]["outcomes"],
            }
        )
    )


if __name__ == "__main__" and sys.argv[1] == "recover-reasons":
    recover_composition_reasons()
