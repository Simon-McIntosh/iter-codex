#!/usr/bin/env python3
"""Replay frozen mapping candidate pairs through the production question builder.

The archived IDS-routed shortlists hold retrieval constant. This measures pair
ranking, rather than a new IDS-routing or retrieval experiment. States and
questions are captured from judge_candidates and replayed through decide_batch.
The report keeps raw and accepted test labels separate. Bootstrap groups are
sources, so correlated candidates are never treated as independent samples.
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
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LABELS = HERE / "mapping-candidate-labels.json"
REPORT = HERE / "mapping-candidates.json"
PAGE = HERE / "mapping-candidates.html"
CEILING = 5.0
CONTROL_MODEL = "typesafe/jev-1.13"


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def file_record(path: Path) -> dict[str, str]:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_base():
    spec = importlib.util.spec_from_file_location(
        "seat_measurement", HERE / "seat-replacement.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._judgment.acall_decisions = module._ORIGINAL_ACALL
    return module


def fixture() -> dict[str, Any]:
    data = json.loads(LABELS.read_text())
    if digest(data["rows"]) != data["rows_sha256"]:
        raise ValueError(
            "label_digest: committed canonical rows do not match their digest"
        )
    assert len(data["rows"]) == 163
    assert Counter(row["split"] for row in data["rows"]) == {
        "dev": 87,
        "test": 75,
        None: 1,
    }
    for row in data["rows"]:
        for label in (row["raw"], row["adjudicated"]):
            if label is not None:
                assert not label.get("failed")
                assert bool(label["nodes"]) != label["none"]
                assert not label["none"] or label["reason"].strip()
    return data


def capture_requests(
    data: dict[str, Any], archive: Path, run_dir: Path
) -> dict[str, Any]:
    from iter_codex.graph.client import GraphClient
    from iter_codex.ids import candidates as seat
    from iter_codex.ids.workers import _facility_block
    from iter_codex.models.constants import SearchMode
    from iter_codex.search.search_strategy import SearchHit

    historical_path = archive / "jev/judgments_test.json"
    historical = json.loads(historical_path.read_text())
    tests = [row for row in data["rows"] if row["split"] == "test"]
    assert set(historical) == {row["source"]["id"] for row in tests}
    paths = sorted({p for row in historical.values() for p in row["paths"]})
    metadata = {}
    with GraphClient() as gc:
        for start in range(0, len(paths), 100):
            rows = gc.query(
                "UNWIND $paths AS pid MATCH (n:IMASNode {id: pid}) "
                "OPTIONAL MATCH (n)-[:HAS_PARENT]->(parent:IMASNode) "
                "RETURN n.id AS id, n.documentation AS documentation, n.unit AS unit, "
                "n.data_type AS data_type, n.physics_domain AS physics_domain, "
                "parent.documentation AS parent_documentation",
                paths=paths[start : start + 100],
            )
            metadata.update({row["id"]: row for row in rows})
    missing = sorted(set(paths) - metadata.keys())
    if missing:
        raise ValueError(
            f"candidate_metadata: {len(missing)} archived nodes absent, e.g. {missing[:3]}"
        )
    assert metadata and any(row.get("documentation") for row in metadata.values())
    requests = {}
    for row in tests:
        source = row["source"]
        sid = source["id"]
        selected = historical[sid]["paths"]
        if not selected:
            requests[sid] = {"paths": [], "state": None, "questions": {}}
            continue
        candidates = [
            seat.Candidate(
                hit=SearchHit(
                    path=p,
                    documentation=metadata[p].get("documentation") or "",
                    units=metadata[p].get("unit"),
                    data_type=metadata[p].get("data_type"),
                    physics_domain=metadata[p].get("physics_domain"),
                    ids_name=p.split("/")[0],
                    score=0.0,
                    rank=index + 1,
                    search_mode=SearchMode.HYBRID,
                ),
                parent_documentation=metadata[p].get("parent_documentation"),
            )
            for index, p in enumerate(selected)
        ]
        source_state = {
            key: source.get(key)
            for key in ("id", "description", "group_key", "keywords", "member_count")
        }
        source_state["physics_domain"] = source.get("pd")
        captured = {}

        def capture(_model, state, questions, captured=captured, **_kwargs):
            captured.update(state=state, questions=questions)
            return None

        with (
            patch.object(seat, "decide_one", capture),
            patch.object(seat, "judgments_available", return_value=True),
        ):
            seat.judge_candidates(
                source_state, _facility_block(source["facility"]), candidates
            )
        assert len(captured["questions"]) == len(selected)
        requests[sid] = {"paths": selected, **captured}
    snapshot = {
        "requests": requests,
        "requests_sha256": digest(requests),
        "historical": historical,
        "historical_source": file_record(historical_path),
        "metadata": metadata,
        "candidate_metadata_count": len(metadata),
        "builder": file_record(Path(seat.__file__)),
        "prompt": file_record(
            ROOT / "iter_codex/llm/prompts/mapping/candidate_judgment.md"
        ),
        "limitations": [
            "Frozen archived IDS-routed top-20 paths isolate candidate pair judgment; IDS routing and retrieval are not remeasured.",
            "Source text is the frozen sample. Representative text/unit were not archived with judgments and are not reconstructed.",
            "Candidate and parent documentation are read from the current graph, saved with the exact request snapshot.",
            "The production builder asks same_quantity only; the historical probe also asked same_object and used a different facility block.",
            "Historical and control Jev is typesafe/jev-1.13; the typesafe/jev-1.14 comparison arm is scored separately.",
        ],
    }
    save(run_dir / "requests.json", snapshot)
    print(
        f"REQUESTS sources={len(requests)} nonempty={sum(bool(x['paths']) for x in requests.values())} metadata={len(metadata)} digest={snapshot['requests_sha256']}",
        flush=True,
    )
    return snapshot


def pair_arrays(rows, predictions, shortlists, label_key):
    labels, scores, groups = [], [], []
    for row in rows:
        sid = row["source"]["id"]
        label = row[label_key]
        if label is None or label["none"] or predictions.get(sid) is None:
            continue
        wanted = set(label["nodes"])
        for path, score in zip(shortlists[sid], predictions[sid], strict=True):
            labels.append(int(path in wanted))
            scores.append(score)
            groups.append(sid)
    return labels, scores, groups


def measures(rows, predictions, shortlists, label_key, base):
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    labels, scores, groups = pair_arrays(rows, predictions, shortlists, label_key)
    auc = (
        bootstrap_interval(labels, scores, copy_groups=groups)
        if len(set(labels)) == 2
        else {"point": None, "lower": None, "upper": None, "level": 0.95}
    )
    top_hits = top_total = labelled = recoverable = 0
    rank_hits = dict.fromkeys((1, 3, 5, 10), 0)
    none_labels, none_scores, none_groups = [], [], []
    for row in rows:
        label = row[label_key]
        sid = row["source"]["id"]
        values = predictions.get(sid)
        if label is None or values is None:
            continue
        paths = shortlists[sid]
        order = sorted(range(len(paths)), key=lambda index: -values[index])
        none_labels.append(int(label["none"]))
        none_scores.append(1 - max(values) if values else 1.0)
        none_groups.append(sid)
        if label["none"]:
            continue
        labelled += 1
        wanted = set(label["nodes"])
        if wanted.intersection(paths):
            recoverable += 1
            top_total += 1
            top_hits += int(paths[order[0]] in wanted)
        for k in rank_hits:
            rank_hits[k] += int(bool(wanted.intersection(paths[i] for i in order[:k])))
    none_auc = (
        bootstrap_interval(none_labels, none_scores, copy_groups=none_groups)
        if len(set(none_labels)) == 2
        else {"point": None, "lower": None, "upper": None, "level": 0.95}
    )
    return {
        "pair_auc": auc,
        "pairs": len(labels),
        "positive_pairs": sum(labels),
        "source_groups": len(set(groups)),
        "labelled_sources_scored": labelled,
        "recoverable_sources": recoverable,
        "top1_recoverable": base._wilson(top_hits, top_total),
        "reranked_recall": {
            str(k): base._wilson(hit, labelled) for k, hit in rank_hits.items()
        },
        "none_detection_auc": none_auc,
        "test_sources": len(rows),
        "scored_sources": sum(
            predictions.get(row["source"]["id"]) is not None for row in rows
        ),
    }


def paired_difference(rows, predictions, incumbent, shortlists, label_key):
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    common = {
        row["source"]["id"]
        for row in rows
        if predictions.get(row["source"]["id"]) is not None
        and incumbent.get(row["source"]["id"]) is not None
    }
    subset = [row for row in rows if row["source"]["id"] in common]
    y, a, groups = pair_arrays(subset, predictions, shortlists, label_key)
    yb, b, groups_b = pair_arrays(subset, incumbent, shortlists, label_key)
    assert y == yb and groups == groups_b
    if len(set(y)) < 2:
        return {"point": None, "lower": None, "upper": None, "level": 0.95}
    return bootstrap_interval(y, a, scores_b=b, copy_groups=groups)


def question_batches(questions, limit=None):
    """Partition named independent questions without changing their definitions."""
    items = list(questions.items())
    width = limit or max(1, len(items))
    return [dict(items[start : start + width]) for start in range(0, len(items), width)]


def arm_summary(key, model, requests, predictions, calls, base, question_limit=None):
    stats = base._arm_stats(
        calls, sum(value is not None for value in predictions.values())
    )
    stats["refusal_reasons"] = sorted(
        {
            call["fault"]
            or "transport exception with empty text; see the initial measurement log"
            for call in calls
            if call["status"] == "transport"
        }
    )
    stats["answered_calls"] = sum(call["status"] == "ok" for call in calls)
    stats["empty_shortlist_sources"] = sum(
        not request["paths"] for request in requests.values()
    )
    stats["releases"] = sorted(
        {release for call in calls for release in call.get("releases", [])}
    )
    attempted = {call["source"] for call in calls}
    stats["unattempted_sources"] = sum(
        value is None and sid not in attempted for sid, value in predictions.items()
    )
    return {
        "model": model,
        "predictions": predictions,
        "requests_sha256": digest(requests),
        **stats,
        "expected_requests": sum(
            len(question_batches(request["questions"], question_limit))
            for request in requests.values()
        ),
        "question_partition": {
            "max_questions_per_request": question_limit,
            "split_states": sum(
                len(request["questions"]) > question_limit
                for request in requests.values()
            )
            if question_limit
            else 0,
            "state_unchanged": True,
            "merge_by": "question_name",
        },
    }


async def measure_arm(
    key, model, requests, run_dir, base, total_spent, *, question_limit=None
):
    from iter_codex.discovery.base import judgment, llm as transport
    from iter_codex.discovery.base.llm import DecisionsValidationError, fault_text

    original = judgment.acall_decisions
    original_post = transport._apost_decisions
    calls = []
    predictions = {}
    fatal = False
    current_sid = ""

    async def receipt(headers, body, timeout):
        response = await original_post(headers, body, timeout)
        try:
            payload = response.json()
        except ValueError:
            payload = {"unreadable_body": response.text[:2000]}
        with (run_dir / "http-receipts.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "arm": key,
                        "source": current_sid,
                        "status_code": response.status_code,
                        "state_sha256": digest(body["state"]),
                        "questions_sha256": digest(body["questions"]),
                        "question_names": list(body["questions"]),
                        "payload": payload,
                    }
                )
                + "\n"
            )
        return response

    async def timed(model_id, state, questions, **kwargs):
        nonlocal fatal
        started = time.perf_counter()
        served = []
        record = {"source": current_sid, "model": model_id}
        try:
            if total_spent[0] >= CEILING - 0.1:
                raise RuntimeError("spend ceiling reserve reached")
            answers, spent = await original(
                model_id,
                state,
                questions,
                service=kwargs["service"],
                max_retries=2,
                record_release=served.append,
            )
            total_spent[0] += spent
            record.update(status="ok", cost_usd=spent, fault="", releases=served)
            callback = kwargs.get("record_release")
            if callback:
                for release in served:
                    callback(release)
            return answers, spent
        except Exception as exc:
            message = fault_text(exc)
            record.update(
                status="malformed"
                if isinstance(exc, DecisionsValidationError)
                else "transport",
                cost_usd=0.0,
                fault=message[:2000],
                releases=served,
            )
            if any(
                marker in message
                for marker in (
                    "HTTP 400",
                    "HTTP 401",
                    "HTTP 402",
                    "HTTP 403",
                    "HTTP 404",
                    "HTTP 422",
                    "spend ceiling",
                )
            ):
                fatal = True
            raise
        finally:
            record["latency_s"] = time.perf_counter() - started
            calls.append(record)
            with (run_dir / "calls.jsonl").open("a") as stream:
                stream.write(json.dumps({"arm": key, **record}) + "\n")

    judgment.acall_decisions = timed
    transport._apost_decisions = receipt
    try:
        for sid, request in requests.items():
            current_sid = sid
            if not request["paths"]:
                predictions[sid] = []
            elif fatal:
                predictions[sid] = None
            else:
                answers = {}
                complete = True
                for questions in question_batches(request["questions"], question_limit):
                    result, _spent = await judgment.decide_batch(
                        [request["state"]],
                        questions,
                        model=model,
                        service="imas-mapping",
                        concurrency=1,
                        budget_seconds=150,
                    )
                    if result[0] is None:
                        complete = False
                        break
                    assert not answers.keys() & result[0][0].keys(), (
                        "question_merge: duplicate names"
                    )
                    answers.update(result[0][0])
                if complete:
                    assert answers.keys() == request["questions"].keys(), (
                        "question_merge: missing names"
                    )
                predictions[sid] = (
                    [
                        float(answers[f"same_quantity_{i}"]["noul"])
                        for i in range(len(request["paths"]))
                    ]
                    if complete
                    else None
                )
            save(
                run_dir / f"{key}.json",
                {"model": model, "predictions": predictions, "calls": calls},
            )
    finally:
        judgment.acall_decisions = original
        transport._apost_decisions = original_post
    return arm_summary(key, model, requests, predictions, calls, base, question_limit)


def recommendation(report):
    if not report["control"]["passes"]:
        return {
            "arm": "no change",
            "reason": "replay defect: historical-model Jev control falls outside the archived Jev interval",
        }
    incumbent = report["arms"]["jev-1.14"]
    proposals = []
    for key, arm in report["arms"].items():
        if key == "jev-1.14" or arm["scored"] != 75 or incumbent["scored"] != 75:
            continue
        raw = arm["difference_vs_jev"]["raw"]
        adj = arm["difference_vs_jev"]["adjudicated"]
        a = arm["measure"]["adjudicated"]["pair_auc"]
        b = incumbent["measure"]["adjudicated"]["pair_auc"]
        if (
            adj["lower"] is not None
            and adj["lower"] > 0
            and raw["lower"] is not None
            and raw["lower"] > 0
            and a["lower"] > b["upper"]
        ):
            proposals.append((adj["point"], key))
    if not proposals:
        return {
            "arm": "no change",
            "reason": "no fully scored challenger has non-overlapping adjudicated intervals and a positive paired difference on both label sets",
        }
    key = max(proposals)[1]
    return {
        "arm": key,
        "difference": report["arms"][key]["difference_vs_jev"],
        "reason": "paired improvement on both label sets and non-overlapping adjudicated intervals",
    }


async def write_report(run_dir, archive, base, prior_path=None):
    data = fixture()
    for source in data["sources"]:
        path = Path(source["path"])
        assert file_record(path)["sha256"] == source["sha256"], (
            f"archive_digest: {path}"
        )
    prior = json.loads(prior_path.read_text()) if prior_path else None
    if prior:
        snapshot_path = Path(prior["requests"]["path"])
        assert file_record(snapshot_path) == prior["requests"], (
            "request_snapshot_digest"
        )
        snapshot = json.loads(snapshot_path.read_text())
        assert digest(snapshot["requests"]) == prior["requests_sha256"]
        save(run_dir / "input-report.json", prior)
    else:
        snapshot = capture_requests(data, archive, run_dir)
        snapshot_path = run_dir / "requests.json"
    requests = snapshot["requests"]
    shortlists = {sid: value["paths"] for sid, value in requests.items()}
    rows = [row for row in data["rows"] if row["split"] == "test"]
    old_predictions = {
        sid: value["same_quantity"] for sid, value in snapshot["historical"].items()
    }
    old_measure = measures(rows, old_predictions, shortlists, "adjudicated", base)
    assert round(old_measure["pair_auc"]["point"], 4) == 0.9242, "historical_auc"
    assert old_measure["top1_recoverable"]["hits"] == 20
    assert old_measure["top1_recoverable"]["total"] == 25
    print(
        f"POSITIVE CONTROL archived AUC={old_measure['pair_auc']['point']:.6f}; top1=20/25",
        flush=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    execution = {
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "host": os.uname().nodename,
    }
    assert execution["partition"] == "all_debug", (
        "execution_partition: calls require all_debug"
    )
    limitations = [
        text
        for text in snapshot["limitations"]
        if not text.startswith("Historical Jev was")
    ]
    limitations.append(
        "Historical and control Jev is typesafe/jev-1.13; typesafe/jev-1.14 is a separate comparison arm."
    )
    report = {
        "seat": "mapping-candidates",
        "status": "in-progress",
        "split": "test",
        "revision": revision,
        "label_digest": data["rows_sha256"],
        "label_file": file_record(LABELS),
        "requests": file_record(snapshot_path),
        "requests_sha256": snapshot["requests_sha256"],
        "shortlists": shortlists,
        "arms": {},
        "recorded_jev": {
            "model": CONTROL_MODEL,
            "published_auc": 0.9242,
            "measure": old_measure,
            "source": snapshot["historical_source"],
        },
        "reliability": data["reliability"],
        "limitations": limitations,
        "metric": "same_quantity pair AUC over labelled test sources; none excluded from pair AUC and separately measured by none-detection AUC",
        "intervals": "95% percentile bootstrap over source groups, 1000 draws, seed 123; Wilson for top1 and recall shares; paired source bootstrap for differences",
        "spend_ceiling_usd": CEILING,
        "spend_usd": prior["spend_usd"] if prior else 0.0,
        "execution": execution,
        "executions": [],
        "builder": snapshot["builder"],
        "prompt": snapshot["prompt"],
    }
    prior_calls = []
    if prior:
        report["prior_report"] = file_record(run_dir / "input-report.json")
        report["executions"].append(
            {"revision": prior["revision"], **prior["execution"]}
        )
        report["superseded_control"] = {
            "model": prior["arms"]["jev-1.14"]["model"],
            "outcome": prior["control"],
            "reason": "Different-model comparison superseded by a typesafe/jev-1.13 control; typesafe/jev-1.14 remains a comparison arm.",
        }
        prior_calls = [
            json.loads(line)
            for line in Path(prior["receipt_summary"]["calls_source"]["path"])
            .read_text()
            .splitlines()
        ]
    report["executions"].append({"revision": revision, **execution})
    total_spent = [report["spend_usd"]]
    for key, model in base.ARMS:
        previous = prior["arms"][key] if prior else None
        predictions = dict(previous["predictions"]) if previous else {}
        missing = {
            sid: request
            for sid, request in requests.items()
            if predictions.get(sid) is None
        }
        calls = [call for call in prior_calls if call["arm"] == key]
        limit = 16 if key == "drex-max" else None
        if missing:
            fresh = await measure_arm(
                key, model, missing, run_dir, base, total_spent, question_limit=limit
            )
            predictions.update(fresh["predictions"])
            calls.extend(json.loads((run_dir / f"{key}.json").read_text())["calls"])
        arm = arm_summary(key, model, requests, predictions, calls, base, limit)
        arm["measure"] = {
            label_key: measures(rows, predictions, shortlists, label_key, base)
            for label_key in ("raw", "adjudicated")
        }
        arm["reused_scored_sources"] = (
            sum(value is not None for value in previous["predictions"].values())
            if previous
            else 0
        )
        report["arms"][key] = arm
        report["spend_usd"] = total_spent[0]
        save(REPORT, report)
        print(
            f"ARM {key} scored={arm['scored']}/75 calls={arm['calls']} refusals={arm['refusals']} split_states={arm['question_partition']['split_states']} spend={arm['spend_usd']:.8f} AUC={arm['measure']['adjudicated']['pair_auc']['point']}",
            flush=True,
        )
    historical_control = await measure_arm(
        "historical-jev-control", CONTROL_MODEL, requests, run_dir, base, total_spent
    )
    historical_control["measure"] = {
        label_key: measures(
            rows, historical_control["predictions"], shortlists, label_key, base
        )
        for label_key in ("raw", "adjudicated")
    }
    report["same_model_control"] = historical_control
    report["spend_usd"] = total_spent[0]
    incumbent = report["arms"]["jev-1.14"]["predictions"]
    for arm in report["arms"].values():
        arm["difference_vs_jev"] = {
            label_key: paired_difference(
                rows, arm["predictions"], incumbent, shortlists, label_key
            )
            for label_key in ("raw", "adjudicated")
        }
    report["control"] = base._control(
        historical_control["measure"]["adjudicated"]["pair_auc"],
        old_measure["pair_auc"],
    )
    report["replay_defect"] = not report["control"]["passes"]
    report["replay_differences"] = [
        text for text in limitations if not text.startswith("Historical and control")
    ]
    report["recommendation"] = recommendation(report)
    report["status"] = (
        "measured"
        if all(arm["scored"] == 75 for arm in report["arms"].values())
        else "partial: endpoint refusals or unanswered sources"
    )
    report["receipt_sources"] = {
        "calls": file_record(run_dir / "calls.jsonl"),
        "http": file_record(run_dir / "http-receipts.jsonl"),
    }
    save(REPORT, report)
    write_page(report)
    print(
        f"CONTROL model={CONTROL_MODEL} scored={historical_control['scored']}/75 AUC={historical_control['measure']['adjudicated']['pair_auc']['point']} interval=[{old_measure['pair_auc']['lower']}, {old_measure['pair_auc']['upper']}] passes={report['control']['passes']}",
        flush=True,
    )
    print(
        f"RESULT status={report['status']} replay_defect={report['replay_defect']} recommendation={report['recommendation']['arm']} spend_usd={report['spend_usd']:.8f}",
        flush=True,
    )
    return check_report(report, base)


def check_report(report, base):
    from sklearn.metrics import roc_auc_score

    errors = []
    data = fixture()
    if report.get("label_digest") != digest(data["rows"]):
        errors.append(
            "label_digest: report digest differs from committed canonical label rows"
        )
    if report.get("label_file", {}).get("sha256") != file_record(LABELS)["sha256"]:
        errors.append(
            "label_file_digest: report digest differs from committed label file"
        )
    if set(report.get("arms", {})) != {key for key, _model in base.ARMS}:
        errors.append("arms: report must contain every declared arm")
    tests = [row for row in data["rows"] if row["split"] == "test"]
    test_ids = {row["source"]["id"] for row in tests}
    if set(report.get("shortlists", {})) != test_ids:
        errors.append("test_split: shortlist sources differ from frozen test rows")
    for key, model in (*base.ARMS, ("historical-jev-control", CONTROL_MODEL)):
        arm = (
            report.get("same_model_control")
            if key == "historical-jev-control"
            else report.get("arms", {}).get(key)
        )
        if arm is None:
            errors.append(f"arm_missing: {key}")
            continue
        if arm["model"] != model or arm["requests_sha256"] != report["requests_sha256"]:
            errors.append(f"request_identity: {key}")
        policy = arm.get("question_partition", {})
        expected_limit = 16 if key == "drex-max" else None
        expected_split = (
            sum(len(paths) > 16 for paths in report["shortlists"].values())
            if expected_limit
            else 0
        )
        if (
            policy.get("max_questions_per_request") != expected_limit
            or policy.get("split_states") != expected_split
            or policy.get("state_unchanged") is not True
            or policy.get("merge_by") != "question_name"
        ):
            errors.append(f"question_partition: {key}")
        if set(arm["predictions"]) != test_ids:
            errors.append(f"prediction_coverage: {key}")
        for sid, values in arm["predictions"].items():
            if values is not None and (
                len(values) != len(report["shortlists"][sid])
                or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values)
            ):
                errors.append(f"prediction_shape: {key}/{sid}")
        for label_key in ("raw", "adjudicated"):
            labels, scores, _groups = pair_arrays(
                tests, arm["predictions"], report["shortlists"], label_key
            )
            point = roc_auc_score(labels, scores) if len(set(labels)) == 2 else None
            saved = arm["measure"][label_key]["pair_auc"]["point"]
            if (
                point is None
                and saved is not None
                or point is not None
                and (saved is None or abs(point - saved) > 1e-10)
            ):
                errors.append(f"pair_auc: {key}/{label_key}")
    if not 0 <= report["spend_usd"] <= CEILING:
        errors.append("spend_ceiling: actual cost outside authorized range")
    if report.get("execution", {}).get("partition") != "all_debug":
        errors.append("execution_partition: calls did not run on all_debug")
    incumbent = report.get("same_model_control")
    if incumbent is not None and report.get("control"):
        control = base._control(
            incumbent["measure"]["adjudicated"]["pair_auc"],
            report["recorded_jev"]["measure"]["pair_auc"],
        )
        if control != report["control"] or report.get("replay_defect") != (
            not control["passes"]
        ):
            errors.append(
                "replay_control: stored outcome differs from the historical-model control"
            )
        if recommendation(report) != report.get("recommendation"):
            errors.append(
                "recommendation: does not follow measured differences and replay control"
            )
    else:
        errors.append("replay_control: absent")
    for error in errors:
        print(f"CHECK FAILED: {error}", flush=True)
    if errors:
        return 1
    print(
        "CHECK PASSED: label_digest label_file_digest arms test_split request_identity prediction_shape pair_auc spend_ceiling execution_partition replay_control recommendation",
        flush=True,
    )
    return 0


def write_page(report):
    def interval(value):
        if value["point"] is None:
            return "unavailable"
        return f"{value['point']:.4f} [{value['lower']:.4f}, {value['upper']:.4f}]"

    text = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Mapping candidate seat measurement</title><link rel="stylesheet" href="/_shared/foundation.css"></head><body><main>',
        '<h1 id="mapping-candidates">Mapping candidate seat measurement</h1>',
        f"<p>Status: {html.escape(report['status'])}. Recommendation: <strong>{html.escape(report['recommendation']['arm'])}</strong>: {html.escape(report['recommendation']['reason'])}.</p>",
        "<p>The original 163 sources are preserved: 87 development, 75 test and one null split. Only the frozen test split is scored. Accepted test labels include 45 unchanged labels and 30 adjudicated disagreements; 23 labels changed. Two labelling models agreed exactly on 19/30 sources (0.6333). These are model-generated labels, not expert ground truth.</p>",
        "<p>Four frozen sources have empty shortlists and need no model call. Scored-source counts include those four. Failed calls are excluded from metrics, never assigned a zero score. Successful saved answers are reused; earlier refusals remain in the call record.</p>",
        f"<p>Primary measure: {html.escape(report['metric'])}. Intervals: {html.escape(report['intervals'])}.</p>",
        f"<p>Archived Jev AUC {report['recorded_jev']['published_auc']}: {interval(report['recorded_jev']['measure']['pair_auc'])}; same-model control <code>{CONTROL_MODEL}</code>: {interval(report['same_model_control']['measure']['adjudicated']['pair_auc'])}, <strong>{'PASS' if report['control']['passes'] else 'REPLAY DEFECT'}</strong>. {html.escape(report['control']['detail'])}. The Jev 1.14 comparison arm is independent of this historical replay check.</p>",
        f"<p>Drex alone needed question splitting: {report['arms']['drex-max']['question_partition']['split_states']} of 75 states had more than 16 questions. Each request carries the identical full state and at most 16 unchanged named questions; answers merge by question name. No question is dropped or renumbered.</p>",
        "<table><thead><tr><th>Arm</th><th>Scored sources</th><th>Answered model calls</th><th>Raw AUC [95%]</th><th>Accepted AUC [95%]</th><th>Accepted paired difference from Jev [95%]</th><th>Spend [USD]</th></tr></thead><tbody>",
    ]
    for arm in report["arms"].values():
        text.append(
            f"<tr><td>{html.escape(arm['model'])}</td><td>{arm['scored']}/75</td><td>{arm['answered_calls']}/{arm['expected_requests']}</td><td>{interval(arm['measure']['raw']['pair_auc'])}</td><td>{interval(arm['measure']['adjudicated']['pair_auc'])}</td><td>{interval(arm['difference_vs_jev']['adjudicated'])}</td><td>{arm['spend_usd']:.8f}</td></tr>"
        )
    text.append(
        "</tbody></table><h2>Ranking and none detection</h2><table><thead><tr><th>Arm</th><th>Label set</th><th>Top-1 on recoverable [95%]</th><th>Recall@5 [95%]</th><th>None-detection AUC [95%]</th></tr></thead><tbody>"
    )
    for arm in report["arms"].values():
        for label_key, value in arm["measure"].items():
            text.append(
                f"<tr><td>{html.escape(arm['model'])}</td><td>{label_key}</td><td>{interval(value['top1_recoverable'])}</td><td>{interval(value['reranked_recall']['5'])}</td><td>{interval(value['none_detection_auc'])}</td></tr>"
            )
    text.append("</tbody></table><h2>Failures and limitations</h2><ul>")
    for arm in report["arms"].values():
        for reason in arm["refusal_reasons"]:
            text.append(f"<li>{html.escape(arm['model'])}: {html.escape(reason)}</li>")
    for limitation in report["limitations"]:
        text.append(f"<li>{html.escape(limitation)}</li>")
    text.append(
        f'</ul><p>Actual reported spend USD {report["spend_usd"]:.8f}; ceiling USD {CEILING:.2f}. Execution partition {html.escape(str(report["execution"]["partition"]))}, job {html.escape(str(report["execution"]["job_id"]))}. Label rows SHA-256 <code>{report["label_digest"]}</code>. Exact requests and call receipts are retained at <code>{html.escape(report["requests"]["path"])}</code>.</p><p><a href="/imas-codex/evidence/fragments/decision-model-seats/mapping-candidate-labels.json">Committed labels</a> · <a href="/imas-codex/evidence/fragments/decision-model-seats/mapping-candidates.json">Machine-readable results</a> · <a href="/imas-codex/evidence/fragments/decision-model-seats/mapping-candidates.py">Reproduction script</a></p></main></body></html>'
    )
    PAGE.write_text("\n".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="reuse scored sources and exact saved requests from an existing report",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(
            "/home/ITER/mcintos/.config/reckon/crew/reports/imas-codex/mapping-candidate-selection"
        ),
    )
    args = parser.parse_args()
    base = load_base()
    if args.check:
        return check_report(json.loads(args.check.read_text()), base)
    if not args.write or args.run_dir is None:
        parser.error("--write requires --run-dir, or use --check REPORT")
    return asyncio.run(
        write_report(args.run_dir.resolve(), args.archive.resolve(), base, args.resume)
    )


if __name__ == "__main__":
    raise SystemExit(main())
