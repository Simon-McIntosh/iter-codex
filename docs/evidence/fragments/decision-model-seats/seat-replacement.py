#!/usr/bin/env python3
"""Measure every Jev seat against the leading decision models on its own labelled set.

Each seat is replayed on the committed labelled set that measured it, through the
seat's own state and question builders, against five decision arms.  The set's
own measure (the metric it was originally scored by) is computed for every arm
with a 95% interval, beside median latency, spend, refusals and malformed
answers.  Jev's replay must land inside the interval of the set's originally
recorded Jev result; a replay that misses is a replay defect, reported and not
scored.

Two modes:

    --write   measure the arms and write the JSON report and its HTML page.
    --check   verify a report's replay controls; exit 1 naming the failed check.

Every call goes through ``iter_codex.discovery.base.judgment.decide_batch`` (and
the seat entry points that call it), with a thin wrapper around the transport
seam that records one call's latency, cost and failure kind.

Seat -> labelled set:

    discovery-relevance  discovery-judgments-through-jev/labelled-paths-widened.json
    sn-judge             sn-judgment-evaluation/golden-name-acceptable.json
    sn-domain-tree       sn-catalog-grouping/scg-domain-path-measure-results.json
    mapping-candidates   none committed (labels were written to a run report dir)
"""

from __future__ import annotations

import argparse
import asyncio
import html
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from iter_codex.standard_names import benchmark

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
JEV = "typesafe/jev-1.14"
JEV_KEY = "jev-1.14"
ARMS = (
    ("jev-1.14", "typesafe/jev-1.14"),
    ("pplx-decider-v1.3", "perplexity/pplx-decider-v1.3:free"),
    ("pplx-decider-v1.2", "perplexity/pplx-decider-v1.2"),
    ("drex-max", "nace-ai/drex-max"),
    ("microsoft-decision-1.1", "microsoft/microsoft-decision-1.1"),
)
_ARMS = ARMS
SPEND_CEILING_USD = 10.0
CONCURRENCY = 8


def _load_env() -> None:
    """Load the checkout's .env so the decisions key resolves; never print it."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env()

import iter_codex.discovery.base.judgment as _judgment  # noqa: E402
from iter_codex.discovery.base.evaluation import bootstrap_interval  # noqa: E402
from iter_codex.discovery.base.facility import get_facility  # noqa: E402
from iter_codex.discovery.base.judgment import decide_batch  # noqa: E402
from iter_codex.discovery.base.llm import DecisionsValidationError  # noqa: E402

# ---------------------------------------------------------------------------
# Transport instrumentation
# ---------------------------------------------------------------------------
# The wrapper sits on the seam ``decide_batch`` awaits, so every call a seat
# makes — including one inside ``review_names`` or ``decide_domain_tree`` — is
# recorded once, with its own latency, reported cost and failure kind.

_CALLS: list[dict[str, Any]] = []
_ACTIVE: dict[str, Any] = {"set": None, "arm": None}
_SPENT = {"usd": 0.0}
_ORIGINAL_ACALL = _judgment.acall_decisions


async def _timed_acall(model, state, questions, **kwargs):  # noqa: ANN001, ANN003
    started = time.perf_counter()
    try:
        answers, cost = await _ORIGINAL_ACALL(model, state, questions, **kwargs)
    except DecisionsValidationError as exc:
        _CALLS.append(
            {
                "set": _ACTIVE["set"],
                "arm": _ACTIVE["arm"],
                "status": "malformed",
                "latency_s": time.perf_counter() - started,
                "cost_usd": 0.0,
                "fault": str(exc)[:300],
            }
        )
        raise
    except asyncio.CancelledError:
        _CALLS.append(
            {
                "set": _ACTIVE["set"],
                "arm": _ACTIVE["arm"],
                "status": "cancelled",
                "latency_s": time.perf_counter() - started,
                "cost_usd": 0.0,
                "fault": "",
            }
        )
        raise
    except Exception as exc:  # noqa: BLE001 - a failed judgement is data
        _CALLS.append(
            {
                "set": _ACTIVE["set"],
                "arm": _ACTIVE["arm"],
                "status": "transport",
                "latency_s": time.perf_counter() - started,
                "cost_usd": 0.0,
                "fault": str(exc)[:300],
            }
        )
        raise
    _CALLS.append(
        {
            "set": _ACTIVE["set"],
            "arm": _ACTIVE["arm"],
            "status": "ok",
            "latency_s": time.perf_counter() - started,
            "cost_usd": float(cost or 0.0),
            "fault": "",
        }
    )
    _SPENT["usd"] += float(cost or 0.0)
    if _SPENT["usd"] > SPEND_CEILING_USD - 0.5:
        raise RuntimeError(
            f"spend {_SPENT['usd']:.4f} reaches the USD {SPEND_CEILING_USD} ceiling"
        )
    return answers, cost


_judgment.acall_decisions = _timed_acall


# ---------------------------------------------------------------------------
# Statistics


def _wilson(hits: int, total: int) -> dict[str, Any]:
    """Wilson score interval, taken from the standard-names benchmark module."""
    if total == 0:
        return {"point": None, "lower": None, "upper": None, "level": 0.95}
    lower, upper = benchmark.wilson_interval(hits, total)
    return {
        "point": round(hits / total, 6),
        "lower": round(lower, 6),
        "upper": round(upper, 6),
        "level": 0.95,
        "total": total,
        "hits": hits,
    }


def _auc_interval(labels: list[int], scores: list[float], **kwargs) -> dict[str, Any]:
    if len(set(labels)) < 2 or not scores:
        return {
            "point": None,
            "lower": None,
            "upper": None,
            "level": 0.95,
            "n_resamples": 0,
            "seed": 123,
        }
    return bootstrap_interval(labels, scores, **kwargs)


def _arm_stats(calls: list[dict[str, Any]], scored: int) -> dict[str, Any]:
    latencies = sorted(call["latency_s"] for call in calls if call["status"] == "ok")
    return {
        "calls": len(calls),
        "scored": scored,
        "refusals": sum(1 for call in calls if call["status"] == "transport"),
        "malformed": sum(1 for call in calls if call["status"] == "malformed"),
        "cancelled": sum(1 for call in calls if call["status"] == "cancelled"),
        "refusal_reasons": sorted(
            {call["fault"][:140] for call in calls if call["status"] == "transport"}
        ),
        "spend_usd": round(sum(call["cost_usd"] for call in calls), 8),
        "median_latency_s": (
            round(statistics.median(latencies), 4) if latencies else None
        ),
        "p90_latency_s": (
            round(latencies[min(len(latencies) - 1, int(0.9 * len(latencies)))], 4)
            if latencies
            else None
        ),
    }


def _control(
    measure: dict[str, Any], recorded: dict[str, Any], *, split: str | None = None
) -> dict[str, Any]:
    """Whether a replay landed inside the recorded result's 95% interval."""
    lower, upper = recorded.get("lower"), recorded.get("upper")
    point = measure.get("point")
    passes = (
        point is not None
        and lower is not None
        and upper is not None
        and lower <= point <= upper
    )
    return {
        "split": split,
        "replay": point,
        "recorded": recorded,
        "passes": passes,
        "detail": (
            f"replay {point:.4f} against recorded [{lower:.4f}, {upper:.4f}]"
            if point is not None and lower is not None and upper is not None
            else "no usable replay or recorded estimate"
        ),
    }


def _endpoint_rejections() -> list[dict[str, Any]]:
    """Every arm the decisions endpoint refused, per seat, with its reason."""
    out: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for call in _CALLS:
        if call["status"] in ("transport", "malformed"):
            groups.setdefault((call["set"], call["arm"]), []).append(call)
    for (set_name, arm), calls in sorted(groups.items()):
        out.append(
            {
                "set": set_name,
                "arm": arm,
                "status": calls[0]["status"],
                "calls": len(calls),
                "reason": sorted({call["fault"][:180] for call in calls})[0],
            }
        )
    return out


def _pointer(data: Any, path: list[str]) -> Any:
    for key in path:
        data = data[key]
    return data


def _recorded_from_source(labelled: dict[str, Any]) -> dict[str, Any] | None:
    """The set's recorded Jev result, recomputed from the evidence it names.

    The report stores where its record came from, never only the interval: a
    control regenerated after a regression in the comparison cannot launder a
    different interval past the check, which reads the source file itself.
    """
    source = labelled.get("recorded_source") or {}
    kind, path = source.get("kind"), source.get("path")
    if not kind or not path:
        return None
    data = json.loads((ROOT / path).read_text())
    if kind == "fixture_bootstrap":
        base = json.loads(
            (
                ROOT
                / "docs/evidence/fragments/discovery-judgments-through-jev/labelled-paths.json"
            ).read_text()
        )
        replayed = {row["path"] for row in base}
        rows = [row for row in data if row["path"] in replayed]
        score_field = source.get("score_field", "scan_relevance")
        label_field = source.get("label_field", "label")
        return _auc_interval(
            [int(row[label_field]) for row in rows],
            [float(row[score_field]) for row in rows],
        )
    if kind == "results_interval":
        return dict(_pointer(data, source["pointer"]))
    if kind == "results_counts":
        block = _pointer(data, source["pointer"])
        return _wilson(block["correct"], block["total"])
    raise ValueError(f"unknown recorded_source kind {kind!r}")


def _splits_from_source(labelled: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every recorded per-split interval, recomputed from the named result file."""
    source = labelled.get("recorded_source") or {}
    if source.get("kind") != "results_counts":
        return {}
    data = json.loads((ROOT / source["path"]).read_text())
    return {
        split: _wilson(block["tree"]["correct"], block["tree"]["total"])
        for split, block in data["per_split"].items()
    }


def _seat_control(seat: dict[str, Any]) -> dict[str, Any] | None:
    """The seat's control, derived from the Jev arm's own measure."""
    arms = seat.get("arms") or {}
    labelled = seat.get("labelled_set") or {}
    if JEV_KEY not in arms or "recorded_jev" not in labelled:
        return None
    measure = arms[JEV_KEY]["measure"]
    recorded = _recorded_from_source(labelled) or labelled["recorded_jev"]
    if seat["seat"] == "sn-domain-tree":
        # Like with like: the held-out split is the one whose recorded answers
        # were not produced while that measure tuned the guidance, and it is
        # the split the arm's own measure block now reports.
        control = _control(measure.get("accuracy") or {}, recorded, split="validation")
        control["per_split"] = {
            split: _control(value, interval)
            for split, value in (measure.get("per_split") or {}).items()
            if (interval := _splits_from_source(labelled).get(split))
        }
        return control
    key = "auc" if "auc" in measure else "accuracy"
    return _control(measure.get(key) or {}, recorded)


def attach_controls(seats: list[dict[str, Any]]) -> None:
    """Store each seat's control block beside its arms."""
    for seat in seats:
        control = _seat_control(seat)
        if control is not None:
            seat["control"] = control


def _calls_for(set_name: str, arm: str) -> list[dict[str, Any]]:
    return [call for call in _CALLS if call["set"] == set_name and call["arm"] == arm]


# ---------------------------------------------------------------------------
# Seat 1: discovery-relevance


async def measure_discovery_relevance(limit: int | None = None) -> dict[str, Any]:
    from iter_codex.discovery.paths.scorer import (
        PURPOSE_SCORE_NAMES,
        build_path_judgment_questions,
        build_path_judgment_state,
    )

    # The set's own measure is the exploratory facet gate: the maximum of the
    # nine Score positions divided by their top level, excluding the
    # visualization and documentation Scores (path-jev-prototype).
    facet_names = [
        name
        for name in PURPOSE_SCORE_NAMES
        if name not in ("score_visualization", "score_documentation")
    ]

    fragment = ROOT / "docs/evidence/fragments/discovery-judgments-through-jev"
    widened = json.loads((fragment / "labelled-paths-widened.json").read_text())
    stored = {
        row["path"]: row
        for row in json.loads((fragment / "labelled-paths.json").read_text())
    }
    facility = get_facility("jt-60sa")
    rows = [row for row in widened if row["path"] in stored]
    if limit:
        rows = rows[:limit]
    states = [
        build_path_judgment_state(stored[row["path"]], "jt-60sa", facility)
        for row in rows
    ]
    questions = build_path_judgment_questions()
    labels = [int(row["label"]) for row in rows]

    recorded_scores = [float(row["scan_relevance"]) for row in rows]
    recorded = _auc_interval(labels, recorded_scores)

    arms: dict[str, Any] = {}
    for arm_name, arm_model in _ARMS:
        _ACTIVE.update({"set": "discovery-relevance", "arm": arm_name})
        results, _cost = await decide_batch(
            states,
            questions,
            model=arm_model,
            service="discovery-relevance",
            concurrency=CONCURRENCY,
        )
        scores: list[float | None] = []
        incomplete = 0
        for result in results:
            if result is None:
                scores.append(None)
                continue
            try:
                answers = result[0]
                scores.append(
                    max(
                        float(answers[name]["score"])
                        / (len(questions[name]["criteria"]) - 1)
                        for name in facet_names
                    )
                )
            except Exception:  # noqa: BLE001 - an incomplete answer scores nothing
                scores.append(None)
                incomplete += 1
        scored_labels = [
            label for label, s in zip(labels, scores, strict=True) if s is not None
        ]
        scored = [s for s in scores if s is not None]
        arms[arm_name] = {
            "model": arm_model,
            "measure": {
                "name": "facet gate AUC against the path label",
                "auc": _auc_interval(scored_labels, scored),
                "n": len(scored),
                "incomplete_answers": incomplete,
            },
            **_arm_stats(_calls_for("discovery-relevance", arm_name), len(scored)),
        }
        print(f"[discovery] {arm_name} done ({len(scored)} scored)", flush=True)

    return {
        "seat": "discovery-relevance",
        "labelled_set": {
            "name": "JT-60SA widened path labels",
            "path": "docs/evidence/fragments/discovery-judgments-through-jev/labelled-paths-widened.json",
            "state_source": "docs/evidence/fragments/discovery-judgments-through-jev/labelled-paths.json",
            "rows": len(widened),
            "replayed_rows": len(rows),
            "rows_without_recorded_state": len(widened) - len(rows),
            "measure": "facet gate AUC against the path label",
            "recorded_jev": recorded,
            "recorded_source": {
                "kind": "fixture_bootstrap",
                "path": "docs/evidence/fragments/discovery-judgments-through-jev/labelled-paths-widened.json",
                "score_field": "scan_relevance",
                "label_field": "label",
                "subset": "rows with a stored state",
            },
            "state_builder": "build_path_judgment_state (discovery/paths/scorer.py)",
            "question_builder": "build_path_judgment_questions (discovery/paths/scorer.py)",
        },
        "arms": arms,
    }


_NAME_QUERY = """
UNWIND $names AS name
OPTIONAL MATCH (sn:StandardName {id:name})
RETURN name, sn.description AS description, sn.documentation AS documentation,
  sn.kind AS kind, sn.unit AS unit, sn.source_paths AS source_paths,
  sn.physical_base AS physical_base, sn.subject AS subject,
  sn.component AS component, sn.coordinate AS coordinate,
  sn.position AS position, sn.process AS process,
  sn.physics_domain AS physics_domain, sn.links AS links
"""


def _batches(values: list[Any], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _name_states(names: list[str]) -> dict[str, dict[str, Any]]:
    """Graph context per name, mirroring the set's own measurement harness."""
    from collections import defaultdict

    from iter_codex.graph.client import GraphClient

    graph = GraphClient()
    entries: dict[str, dict[str, Any]] = {}
    for group in _batches(names, 80):
        for row in graph.query(_NAME_QUERY, names=group):
            entries[row["name"]] = row
    if len(entries) != len(names):
        raise RuntimeError(f"graph returned {len(entries)} of {len(names)} names")

    source_paths = sorted(
        {
            source[3:]
            for row in entries.values()
            for source in row["source_paths"] or []
            if source.startswith("dd:")
        }
    )
    dd: dict[str, dict[str, Any]] = {}
    for group in _batches(source_paths, 80):
        for row in graph.query(
            "MATCH (dd:IMASNode) WHERE dd.id IN $paths "
            "RETURN dd.id AS path, dd.documentation AS documentation, "
            "dd.data_type AS data_type, dd.node_type AS node_type, "
            "dd.cocos_transformation_type AS cocos_label",
            paths=group,
        ):
            dd[row["path"]] = row

    all_names = graph.query(
        "MATCH (sn:StandardName) RETURN sn.id AS id, sn.description AS description, "
        "sn.physical_base AS physical_base LIMIT 6000"
    )
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_names:
        if row["physical_base"]:
            by_base[row["physical_base"]].append(row)

    for name, row in entries.items():
        paths = [
            source[3:]
            for source in row["source_paths"] or []
            if source.startswith("dd:")
        ]
        source_docs = [dd[path] for path in paths if path in dd]
        candidates = (
            by_base.get(row["physical_base"], []) if row["physical_base"] else []
        )
        tokens = set(name.split("_"))
        ranked = sorted(
            (candidate for candidate in candidates if candidate["id"] != name),
            key=lambda candidate: (
                -len(tokens & set(candidate["id"].split("_"))),
                candidate["id"],
            ),
        )[:5]
        row["dd_source_docs"] = source_docs[:12]
        row["sibling_names"] = [
            {"id": candidate["id"], "description": candidate["description"]}
            for candidate in ranked
        ]
        row["nearby_existing_names"] = [candidate["id"] for candidate in ranked]
        row["existing_names"] = [candidate["id"] for candidate in ranked]
        row["path"] = paths[0] if paths else None
        row["cocos_label"] = next(
            (source["cocos_label"] for source in source_docs if source["cocos_label"]),
            None,
        )
    return entries


@lru_cache(maxsize=1)
def _set_review_score() -> Any:
    """``_score`` from the script that produced the recorded Jev review result.

    That script reads ``RECKON_MEASURE_RUN`` at import time for paths it uses
    only when it measures; this module imports the function without measuring,
    so a scratch directory satisfies the name.
    """
    path = (
        ROOT
        / "docs/evidence/fragments/sn-review-through-jev/srtj-name-review-measure-run.py"
    )
    previous = os.environ.get("RECKON_MEASURE_RUN")
    os.environ.setdefault(
        "RECKON_MEASURE_RUN", tempfile.mkdtemp(prefix="name-review-score")
    )
    try:
        spec = importlib.util.spec_from_file_location("srtj_name_review_measure", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"no loader for {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            os.environ.pop("RECKON_MEASURE_RUN", None)
        else:
            os.environ["RECKON_MEASURE_RUN"] = previous
    return module._score


async def measure_sn_judge(limit: int | None = None) -> dict[str, Any]:
    from iter_codex.standard_names.context import rerank_name_comparators
    from iter_codex.standard_names.review.checks import load_review_checks
    from iter_codex.standard_names.review.jev_review import (
        NAME_AXIS,
        SERVICE,
        build_name_state,
        name_question_table,
    )

    fixture_path = (
        ROOT
        / "docs/evidence/fragments/sn-judgment-evaluation/golden-name-acceptable.json"
    )
    fixture = json.loads(fixture_path.read_text())
    canonical: dict[str, dict[str, Any]] = {}
    for row in fixture:
        name = row["canonical_unit"]
        if name in canonical:
            if (
                canonical[name]["label"] != row["label"]
                or canonical[name]["split"] != row["split"]
            ):
                raise ValueError(f"canonical unit {name} disagrees across fixture rows")
        else:
            canonical[name] = row
    # The recorded Jev result is reported per split; validation is the held-out
    # split, so it is the set this measurement scores.
    names = sorted(
        name for name, row in canonical.items() if row["split"] == "validation"
    )
    if limit:
        names = names[:limit]
    entries = _name_states(names)
    checks = [check for check in load_review_checks()[0] if check.axis == NAME_AXIS]
    items = [
        {**entries[name], "id": name, "canonical_unit": name}
        for name in names
        if entries[name]["description"]
    ]
    labels = [int(canonical[item["id"]]["label"]) for item in items]

    # The seat's own sibling rerank spends under the sn-judge seat, so it is run
    # once with the recorded arm's model and the resulting order handed to every
    # arm. That keeps the states identical across arms and reproduces the
    # ordering the recorded result was produced with.
    _ACTIVE.update({"set": "sn-judge-state", "arm": JEV_KEY})
    for item in items:
        pool = item.get("sibling_names") or []
        if pool:
            ordered, _cost, _seat = await rerank_name_comparators(
                [item], pool, model=JEV
            )
            item["sibling_names"] = list(ordered)
    print(f"[sn-judge] sibling order prepared for {len(items)} names", flush=True)

    states = [
        build_name_state(item, sibling_names=item.get("sibling_names"))
        for item in items
    ]
    questions = name_question_table(checks)

    recorded = json.loads(
        (
            ROOT
            / "docs/evidence/fragments/sn-review-through-jev/srtj-name-review-measure-results.json"
        ).read_text()
    )["splits"]["validation"]["jev"]["auc"]

    arms: dict[str, Any] = {}
    for arm_name, arm_model in _ARMS:
        _ACTIVE.update({"set": "sn-judge", "arm": arm_name})
        results, _cost = await decide_batch(
            states,
            questions,
            model=arm_model,
            service=SERVICE,
            concurrency=CONCURRENCY,
        )
        scores = [
            _set_review_score()(result[0], checks) if result is not None else None
            for result in results
        ]
        scored_labels = [
            label for label, s in zip(labels, scores, strict=True) if s is not None
        ]
        scored = [s for s in scores if s is not None]
        arms[arm_name] = {
            "model": arm_model,
            "measure": {
                "name": "review score AUC against the defensibility label",
                "auc": _auc_interval(scored_labels, scored),
                "n": len(scored),
                "incomplete_answers": scores.count(None),
            },
            **_arm_stats(_calls_for("sn-judge", arm_name), len(scored)),
        }
        print(f"[sn-judge] {arm_name} done ({len(scored)} scored)", flush=True)

    state_calls = _calls_for("sn-judge-state", JEV_KEY)
    return {
        "seat": "sn-judge",
        "labelled_set": {
            "name": "Golden A name defensibility labels (validation split)",
            "path": "docs/evidence/fragments/sn-judgment-evaluation/golden-name-acceptable.json",
            "recorded_path": "docs/evidence/fragments/sn-review-through-jev/srtj-name-review-measure-results.json",
            "rows": len(fixture),
            "replayed_rows": len(items),
            "measure": "review score AUC against the defensibility label",
            "recorded_jev": recorded,
            "recorded_source": {
                "kind": "results_interval",
                "path": "docs/evidence/fragments/sn-review-through-jev/srtj-name-review-measure-results.json",
                "pointer": ["splits", "validation", "jev", "auc"],
            },
            "state_builder": "build_name_state (standard_names/review/jev_review.py)",
            "question_builder": "name_question_table (standard_names/review/jev_review.py)",
            "sibling_order": (
                "reranked once with the recorded arm's model and reused by every "
                "arm, so all arms read identical states"
            ),
            "shared_state_preparation": {
                "calls": len(state_calls),
                "spend_usd": round(sum(c["cost_usd"] for c in state_calls), 8),
                "refusals": sum(1 for c in state_calls if c["status"] == "transport"),
                "malformed": sum(1 for c in state_calls if c["status"] == "malformed"),
            },
        },
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Seat 3: sn-domain-tree


async def measure_sn_domain_tree(limit: int | None = None) -> dict[str, Any]:
    from iter_codex.graph.client import GraphClient
    from iter_codex.graph.dd_domain_classifier import (
        decide_domain_tree,
        gather_classification_context,
    )

    results_path = (
        ROOT
        / "docs/evidence/fragments/sn-catalog-grouping/scg-domain-path-measure-results.json"
    )
    measure = json.loads(results_path.read_text())
    answers: dict[str, dict[str, Any]] = measure["path_answers"]
    path_ids = sorted(answers)
    if limit:
        path_ids = path_ids[:limit]
    graph = GraphClient()
    contexts, _cost = [], 0.0
    for group in _batches(path_ids, 100):
        contexts.extend(gather_classification_context(graph, group))
    present = {row["id"] for row in contexts}
    path_ids = [pid for pid in path_ids if pid in present]
    contexts = [row for row in contexts if row["id"] in present]
    labels = [answers[pid]["label"] for pid in path_ids]
    splits = [answers[pid]["split"] for pid in path_ids]

    recorded_hits = sum(
        1 for pid in path_ids if answers[pid]["tree"] == answers[pid]["label"]
    )
    recorded = _wilson(recorded_hits, len(path_ids))
    # The control compares the held-out split, the only split whose recorded
    # answers were not produced while that measure tuned the guidance.
    validation = measure["per_split"]["validation"]["tree"]
    recorded_held_out = _wilson(validation["correct"], validation["total"])

    arms: dict[str, Any] = {}
    for arm_name, arm_model in _ARMS:
        _ACTIVE.update({"set": "sn-domain-tree", "arm": arm_name})
        decisions, _cost = await decide_domain_tree(
            contexts, model=arm_model, concurrency=CONCURRENCY
        )
        by_id = {decision["id"]: decision for decision in decisions if decision}
        predicted: list[str | None] = [
            (decision["physics_domain"] if decision else None)
            for decision in (by_id.get(pid) for pid in path_ids)
        ]
        scored = [
            (label, choice)
            for label, choice in zip(labels, predicted, strict=True)
            if choice is not None
        ]
        hits = sum(1 for label, choice in scored if label == choice)
        per_split = {}
        for split in sorted(set(splits)):
            rows = [
                (label, choice, s)
                for label, choice, s in zip(labels, predicted, splits, strict=True)
                if s == split and choice is not None
            ]
            per_split[split] = _wilson(
                sum(1 for label, choice, _ in rows if label == choice), len(rows)
            )
        arms[arm_name] = {
            "model": arm_model,
            "measure": {
                "name": "path-level domain accuracy on the held-out split",
                "accuracy": per_split.get("validation") or _wilson(hits, len(scored)),
                "accuracy_all_paths": _wilson(hits, len(scored)),
                "per_split": per_split,
                "n": len(
                    [
                        1
                        for s, choice in zip(splits, predicted, strict=True)
                        if s == "validation" and choice is not None
                    ]
                ),
                "n_all_paths": len(scored),
                "incomplete_answers": predicted.count(None),
            },
            **_arm_stats(_calls_for("sn-domain-tree", arm_name), len(scored)),
        }
        print(f"[sn-domain-tree] {arm_name} done ({len(scored)} scored)", flush=True)

    return {
        "seat": "sn-domain-tree",
        "labelled_set": {
            "name": "DD path labels from the 147 named owners",
            "path": "docs/evidence/fragments/sn-catalog-grouping/scg-domain-path-measure-results.json",
            "rows": measure["path_label_count"],
            "replayed_rows": len(path_ids),
            "measure": "path-level domain accuracy on the held-out split",
            "recorded_jev": recorded_held_out,
            "recorded_jev_overall": recorded,
            "recorded_per_split": measure["per_split"],
            "recorded_source": {
                "kind": "results_counts",
                "path": "docs/evidence/fragments/sn-catalog-grouping/scg-domain-path-measure-results.json",
                "pointer": ["per_split", "validation", "tree"],
                "split": "validation",
            },
            "state_builder": "gather_classification_context (graph/dd_domain_classifier.py)",
            "question_builder": "build_category_question / build_domain_question (graph/dd_domain_classifier.py)",
        },
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Report assembly and control check


def build_recommendations(report: dict[str, Any]) -> dict[str, Any]:
    """Per-seat recommendation: name the best arm unless its interval overlaps Jev's."""
    out: dict[str, Any] = {}
    for seat in report["seats"]:
        arm_blocks = seat.get("arms") or {}
        control = seat.get("control") or {}
        if arm_blocks and JEV_KEY in arm_blocks and not control.get("passes"):
            measure = arm_blocks[JEV_KEY]["measure"]
            key = "auc" if "auc" in measure else "accuracy"
            observed = None
            for name, block in arm_blocks.items():
                if name == JEV_KEY:
                    continue
                value = block["measure"][key]
                if value.get("point") is None:
                    continue
                if observed is None or value["point"] > observed["point"]:
                    observed = {"arm": name, "model": block["model"], **value}
            out[seat["seat"]] = {
                "recommendation": "no change",
                "reason": (
                    "the Jev replay missed the set's recorded result "
                    f"({control.get('detail', 'no control')}); the seat's arms are "
                    "reported but not scored"
                ),
                "arm": None,
                "difference": None,
                "difference_interval": None,
                "observed_best": observed,
            }
            continue
        if not arm_blocks or JEV_KEY not in arm_blocks:
            out[seat["seat"]] = {
                "recommendation": "no change",
                "reason": "no committed labelled set measures this seat",
                "arm": None,
                "difference": None,
                "difference_interval": None,
            }
            continue
        key = "auc" if "auc" in arm_blocks[JEV_KEY]["measure"] else "accuracy"
        base = arm_blocks[JEV_KEY]["measure"][key]
        # Paired bootstrap of the difference over the units both arms scored is
        # not available from aggregate blocks; the report states the arm
        # interval beside the Jev interval and calls a change only when the
        # point estimates separate with non-overlapping intervals.
        best_name, best = None, None
        for name, block in arm_blocks.items():
            if name == "jev-1.14":
                continue
            value = block["measure"][key]
            if value.get("point") is None:
                continue
            if best is None or value["point"] > best["measure"][key]["point"]:
                best_name, best = name, block
        if best_name is None or base.get("point") is None:
            out[seat["seat"]] = {
                "recommendation": "no change",
                "reason": "no arm produced a scorable point estimate",
                "arm": None,
                "difference": None,
                "difference_interval": None,
            }
            continue
        best_value = best["measure"][key]
        overlap = not (
            best_value["lower"] is not None
            and base["upper"] is not None
            and best_value["lower"] > base["upper"]
        )
        out[seat["seat"]] = {
            "recommendation": "no change" if overlap else f"replace with {best_name}",
            "arm": best_name,
            "model": best["model"],
            "measure": key,
            "jev": base,
            "arm_interval": best_value,
            "difference": round(best_value["point"] - base["point"], 6),
            "difference_interval": {
                "lower": round((best_value["lower"] or 0) - (base["upper"] or 0), 6),
                "upper": round((best_value["upper"] or 0) - (base["lower"] or 0), 6),
                "level": 0.95,
                "method": "difference of the two arms' 95% intervals (conservative)",
            },
            "reason": (
                "the best arm's interval overlaps Jev's, so the difference is not "
                "resolved by this set"
                if overlap
                else "the best arm's interval lies entirely above Jev's"
            ),
        }
    return out


def replay_defects(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Every seat whose Jev replay misses the set's recorded Jev interval.

    The replay point is read from the Jev arm's own measure, never from the
    control block, so a report whose arm numbers were altered fails here.
    """
    defects: list[dict[str, Any]] = []
    for seat in report["seats"]:
        arms = seat.get("arms") or {}
        control = seat.get("control")
        if control is None or JEV_KEY not in arms:
            continue
        jev = arms[JEV_KEY]["measure"]
        split = control.get("split")
        if split:
            measure = (jev.get("per_split") or {}).get(split) or {}
            label = f"{split} "
        else:
            measure = jev.get("auc") if "auc" in jev else jev.get("accuracy") or {}
            label = ""
        recorded = control.get("recorded") or {}
        point = measure.get("point")
        lower, upper = recorded.get("lower"), recorded.get("upper")
        if point is None:
            defects.append(
                {
                    "check": "replay",
                    "seat": seat["seat"],
                    "detail": f"Jev replay produced no {label}point estimate",
                }
            )
            continue
        if lower is None or upper is None:
            defects.append(
                {
                    "check": "replay",
                    "seat": seat["seat"],
                    "detail": "the set records no usable Jev interval",
                }
            )
            continue
        if not (lower <= point <= upper):
            defects.append(
                {
                    "check": "replay",
                    "seat": seat["seat"],
                    "detail": (
                        f"{label}replay {point:.4f} is outside the recorded Jev "
                        f"interval [{lower:.4f}, {upper:.4f}]"
                    ),
                    "replay": measure,
                    "recorded": recorded,
                }
            )
    return defects


def _intervals_differ(left: dict[str, Any], right: dict[str, Any]) -> bool:
    for field in ("point", "lower", "upper"):
        a, b = left.get(field), right.get(field)
        if a is None or b is None:
            if a is not b:
                return True
            continue
        if abs(float(a) - float(b)) > 1e-6:
            return True
    return False


def check_report(report: dict[str, Any]) -> int:
    """Verify that a written report's numbers agree with the evidence it cites.

    The check does not re-measure and does not trust the control it is judging:
    each seat's recorded interval is recomputed from the evidence file the seat
    names, and each per-split interval from that file's own counts. A control
    regenerated after a regression in the comparison therefore differs from the
    source and fails, while a report that honestly records a missed replay
    still passes.
    """
    problems: list[dict[str, Any]] = []
    derived = replay_defects(report)
    derived_seats = {defect["seat"] for defect in derived}
    stated = {defect["seat"] for defect in report.get("replay_defects") or []}
    for seat_name in sorted(derived_seats ^ stated):
        problems.append(
            {
                "check": "replay",
                "seat": seat_name,
                "detail": "the stated defect list disagrees with the arm numbers",
            }
        )
    for seat in report["seats"]:
        control = seat.get("control")
        if control is None:
            continue
        labelled = seat.get("labelled_set") or {}
        source = _recorded_from_source(labelled)
        if source is None:
            problems.append(
                {
                    "check": "control",
                    "seat": seat["seat"],
                    "detail": "the seat names no evidence its record can be checked against",
                }
            )
            continue
        if _intervals_differ(control.get("recorded") or {}, source):
            problems.append(
                {
                    "check": "control",
                    "seat": seat["seat"],
                    "detail": (
                        "the stored recorded interval differs from the one the "
                        "cited evidence file gives"
                    ),
                }
            )
        arms = seat.get("arms") or {}
        replay_measure = arms[JEV_KEY]["measure"]
        key = "auc" if "auc" in replay_measure else "accuracy"
        point = replay_measure[key].get("point")
        expected = (
            point is not None
            and source.get("lower") is not None
            and source["lower"] <= point <= source["upper"]
        )
        if bool(control.get("passes")) != expected:
            problems.append(
                {
                    "check": "control",
                    "seat": seat["seat"],
                    "detail": (
                        "the stored control verdict disagrees with the replay "
                        "against the cited evidence"
                    ),
                }
            )
        source_splits = _splits_from_source(labelled)
        for split, block in (control.get("per_split") or {}).items():
            interval = source_splits.get(split)
            if interval is None:
                problems.append(
                    {
                        "check": "control",
                        "seat": f"{seat['seat']}:{split}",
                        "detail": "the cited evidence carries no such split",
                    }
                )
                continue
            if _intervals_differ(block.get("recorded") or {}, interval):
                problems.append(
                    {
                        "check": "control",
                        "seat": f"{seat['seat']}:{split}",
                        "detail": "the stored split interval differs from the cited evidence",
                    }
                )
            replay = (replay_measure.get("per_split") or {}).get(split) or {}
            split_point = replay.get("point")
            split_expected = (
                split_point is not None
                and interval.get("lower") is not None
                and interval["lower"] <= split_point <= interval["upper"]
            )
            if bool(block.get("passes")) != split_expected:
                problems.append(
                    {
                        "check": "control",
                        "seat": f"{seat['seat']}:{split}",
                        "detail": "the stored split verdict disagrees with the evidence",
                    }
                )
    for problem in problems:
        print(
            f"CHECK FAILED: {problem['check']} — {problem['seat']}: "
            f"{problem['detail']}",
            flush=True,
        )
    if problems:
        print(f"report check failed on {len(problems)} item(s)", flush=True)
        return 1
    print(
        f"report check passed: {len(derived)} honest replay defect(s), and every "
        "stored interval and verdict agrees with the evidence file it cites",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# HTML


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _observed_cell(observed: dict[str, Any] | None) -> str:
    if not observed:
        return "—"
    return (
        f"{html.escape(observed['arm'])}: {_fmt(observed.get('point'), 4)} "
        f"[{_fmt(observed.get('lower'), 4)}, {_fmt(observed.get('upper'), 4)}]"
    )


def render_html(report: dict[str, Any]) -> str:
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Every Jev seat measured against the leading decision models</title>",
        "<style>body{font:14px/1.45 system-ui,sans-serif;margin:2rem;max-width:70rem}"
        "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #bbb;"
        "padding:.3rem .5rem;text-align:right}th:first-child,td:first-child{text-align:left}"
        "code{background:#f4f4f4;padding:0 .2rem}h2{margin-top:2rem}</style></head><body>",
        "<h1>Every Jev seat measured against the leading decision models</h1>",
        "<p>Each seat is replayed on the committed labelled set that measured it, "
        "through the seat's own state and question builders, against five decision "
        "arms. Intervals are 95%: percentile bootstrap for AUC, Wilson for a share.</p>",
    ]
    for seat in report["seats"]:
        block = seat.get("arms") or {}
        labelled = seat["labelled_set"]
        parts.append(f"<h2>{html.escape(seat['seat'])}</h2>")
        if not block:
            parts.append(
                "<p>No committed labelled set measures this seat. "
                f"{html.escape(labelled.get('reason', ''))}</p>"
            )
            continue
        parts.append(
            f"<p>Set: <code>{html.escape(labelled['path'])}</code> — "
            f"{labelled['replayed_rows']} of {labelled['rows']} rows replayed. "
            f"Measure: {html.escape(labelled['measure'])}.</p>"
        )
        key = "auc" if "auc" in block[JEV_KEY]["measure"] else "accuracy"
        control = seat.get("control") or {}
        control_text = (
            "passes"
            if control.get("passes")
            else "FAILS — replay defect, arms not scored"
        )
        parts.append(
            f"<p>Control: {control_text} — {html.escape(control.get('detail', ''))}</p>"
        )
        recorded = labelled["recorded_jev"]
        parts.append(
            "<table><thead><tr><th>Arm</th><th>Model</th>"
            f"<th>{key}</th><th>95% interval</th><th>n</th>"
            "<th>median latency (s)</th><th>spend (USD)</th>"
            "<th>refusals</th><th>malformed</th></tr></thead><tbody>"
        )
        parts.append(
            "<tr><td><em>recorded Jev</em></td><td><code>typesafe/jev-1.14</code></td>"
            f"<td>{_fmt(recorded.get('point'), 4)}</td>"
            f"<td>[{_fmt(recorded.get('lower'), 4)}, {_fmt(recorded.get('upper'), 4)}]</td>"
            "<td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>"
        )
        for name in [arm[0] for arm in ARMS if arm[0] in block]:
            arm = block[name]
            value = arm["measure"][key]
            parts.append(
                "<tr>"
                f"<td>{html.escape(name)}</td>"
                f"<td><code>{html.escape(arm['model'])}</code></td>"
                f"<td>{_fmt(value.get('point'), 4)}</td>"
                f"<td>[{_fmt(value.get('lower'), 4)}, {_fmt(value.get('upper'), 4)}]</td>"
                f"<td>{arm['measure']['n']}</td>"
                f"<td>{_fmt(arm['median_latency_s'], 3)}</td>"
                f"<td>{arm['spend_usd']:.6f}</td>"
                f"<td>{arm['refusals']}</td><td>{arm['malformed']}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")
        if "per_split" in block[JEV_KEY]["measure"]:
            parts.append(
                "<table><thead><tr><th>Split</th><th>Jev accuracy</th>"
                "<th>95% interval</th><th>recorded tree accuracy</th></tr></thead><tbody>"
            )
            for split, value in block[JEV_KEY]["measure"]["per_split"].items():
                rec = (
                    labelled.get("recorded_per_split", {})
                    .get(split, {})
                    .get("tree", {})
                )
                parts.append(
                    f"<tr><td>{html.escape(split)}</td>"
                    f"<td>{_fmt(value.get('point'), 4)}</td>"
                    f"<td>[{_fmt(value.get('lower'), 4)}, {_fmt(value.get('upper'), 4)}]</td>"
                    f"<td>{_fmt(rec.get('accuracy'), 4)}</td></tr>"
                )
            parts.append("</tbody></table>")
    rejections = report.get("endpoint_rejections") or []
    if rejections:
        parts.append("<h2>Endpoint rejections</h2>")
        parts.append(
            "<p>These calls were refused by the decisions endpoint itself, not "
            "lost in transport. They are counted as refusals and score nothing.</p>"
        )
        parts.append(
            "<table><thead><tr><th>Seat</th><th>Arm</th><th>status</th>"
            "<th>calls</th><th>reason</th></tr></thead><tbody>"
        )
        for row in rejections:
            parts.append(
                f"<tr><td>{html.escape(row['set'])}</td>"
                f"<td>{html.escape(row['arm'])}</td>"
                f"<td>{html.escape(row['status'])}</td>"
                f"<td>{row['calls']}</td>"
                f"<td>{html.escape(row['reason'])}</td></tr>"
            )
        parts.append("</tbody></table>")
    parts.append("<h2>Recommendation</h2>")
    parts.append(
        "<table><thead><tr><th>Seat</th><th>Recommendation</th><th>Arm</th>"
        "<th>difference</th><th>difference interval</th>"
        "<th>best observed arm on an unscored seat</th><th>reason</th>"
        "</tr></thead><tbody>"
    )
    for seat_name, rec in report["recommendations"].items():
        diff = rec.get("difference")
        interval = rec.get("difference_interval") or {}
        parts.append(
            f"<tr><td>{html.escape(seat_name)}</td>"
            f"<td>{html.escape(rec['recommendation'])}</td>"
            f"<td>{html.escape(str(rec.get('arm') or '—'))}</td>"
            f"<td>{_fmt(diff, 4)}</td>"
            f"<td>[{_fmt(interval.get('lower'), 4)}, {_fmt(interval.get('upper'), 4)}]</td>"
            f"<td>{_observed_cell(rec.get('observed_best'))}</td>"
            f"<td>{html.escape(rec.get('reason', ''))}</td></tr>"
        )
    parts.append("</tbody></table>")
    parts.append(
        f"<p>Total spend: USD {report['spend']['usd']:.6f} of a USD "
        f"{report['spend']['ceiling_usd']:.0f} ceiling. "
        f"Placement: {html.escape(report['placement']['detail'])}.</p>"
    )
    parts.append("</body></html>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Entry point


def _placement() -> dict[str, Any]:
    job = os.environ.get("SLURM_JOB_ID")
    partition = os.environ.get("SLURM_JOB_PARTITION")
    return {
        "job": job,
        "partition": partition,
        "host": os.uname().nodename,
        "detail": (
            f"every call ran in Slurm job {job} on partition {partition}"
            if job
            else "ran outside Slurm on the submitting node"
        ),
    }


async def run(limit: int | None = None, sets: str | None = None) -> dict[str, Any]:
    wanted = {name.strip() for name in sets.split(",")} if sets else None
    measured: list[dict[str, Any]] = []
    if wanted is None or "discovery-relevance" in wanted:
        measured.append(await measure_discovery_relevance(limit))
    if wanted is None or "sn-judge" in wanted:
        measured.append(await measure_sn_judge(limit))
    if wanted is None or "sn-domain-tree" in wanted:
        measured.append(await measure_sn_domain_tree(limit))
    mapping = {
        "seat": "mapping-candidates",
        "labelled_set": {
            "name": None,
            "reason": (
                "the 163-source labelled set (candidate-labels.html) was written to a "
                "run report directory, not committed; no committed labels exist"
            ),
            "path": None,
        },
        "arms": {},
    }
    report = {
        "status": "measured",
        "arms": [{"name": name, "model": model} for name, model in ARMS],
        "seats": [*measured, mapping],
        "spend": {"usd": round(_SPENT["usd"], 8), "ceiling_usd": SPEND_CEILING_USD},
        "placement": _placement(),
    }
    attach_controls(report["seats"])
    report["endpoint_rejections"] = _endpoint_rejections()
    report["recommendations"] = build_recommendations(report)
    report["replay_defects"] = replay_defects(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="measure and write the report"
    )
    parser.add_argument(
        "--check", metavar="REPORT", help="verify a report's replay controls"
    )
    parser.add_argument(
        "--recontrol",
        metavar="REPORT",
        help="recompute a written report's controls, recommendations and HTML",
    )
    parser.add_argument("--out", default=str(HERE / "seat-replacement.json"))
    parser.add_argument("--html-out", default=str(HERE / "seat-replacement.html"))
    parser.add_argument("--limit", type=int, default=None, help="first N rows per set")
    parser.add_argument("--arms", default=None, help="comma-separated arm names to run")
    parser.add_argument("--sets", default=None, help="comma-separated seats to measure")
    args = parser.parse_args()

    if args.check:
        report = json.loads(Path(args.check).read_text())
        return check_report(report)
    if args.recontrol:
        path = Path(args.recontrol)
        report = json.loads(path.read_text())
        attach_controls(report["seats"])
        report["recommendations"] = build_recommendations(report)
        report["replay_defects"] = replay_defects(report)
        path.write_text(json.dumps(report, indent=1) + "\n")
        Path(args.html_out).write_text(render_html(report))
        print(
            f"recontrolled {args.recontrol}; {len(report['replay_defects'])} defect(s)"
        )
        return 0
    if not args.write:
        parser.error("one of --write, --check or --recontrol is required")

    global _ARMS
    if args.arms:
        wanted = {name.strip() for name in args.arms.split(",")}
        _ARMS = tuple(arm for arm in ARMS if arm[0] in wanted)
    report = asyncio.run(run(limit=args.limit, sets=args.sets))
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    Path(args.html_out).write_text(render_html(report))
    defects = report["replay_defects"]
    print(
        f"wrote {args.out} and {args.html_out}; spend USD {report['spend']['usd']:.6f}",
        flush=True,
    )
    for defect in defects:
        print(f"REPLAY DEFECT: {defect['seat']}: {defect['detail']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
