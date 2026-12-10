#!/usr/bin/env python
"""Place every live Data Dictionary path in exactly one account class.

The configured DD version (``iter_codex.dd_version``, resolved from
``pyproject.toml`` and overridable by ``IMAS_DD_VERSION``) defines the
population: an ``IMASNode`` linked to an ``IDS`` of that version whose
``lifecycle_status`` is not ``removed``.  Every such path is read once,
classified by a pure function, and counted.  The class counts are required to
sum to the total the graph reports independently, and each path is required to
receive exactly one class, so a path can neither be dropped nor counted twice.

Classes, which ``FIXED_CLASSES`` declares in full so a zero-count class is
still reported:

``not_a_physical_quantity``
    A path that is not a physical quantity, with one typed reason: a
    ``structure`` (a node category of that name, or a ``STRUCTURE`` /
    ``STRUCT_ARRAY`` data type outside the signal signature), an
    ``identifier``, an ``error_field``, a ``metadata`` record, a
    ``representation``, a ``fit_artifact``, a ``duplicate_ids`` path
    (``core_instant_changes``), or a ``recorded_ruling`` naming the qualifier
    reason code a source row carries.

``accepted_name``
    A path bound to an accepted standard name, split by the documentation
    stage: ``accepted_name_accepted_documentation``,
    ``accepted_name_documentation_not_accepted`` (documentation attempts
    remain), ``accepted_name_documentation_exhausted`` (documentation attempts
    are exhausted).

``name_not_accepted``
    A path bound to a name that is not accepted:
    ``name_below_acceptance_floor`` (review mean score below
    ``DEFAULT_MIN_SCORE``), ``name_at_attempt_cap`` (the name's compose
    attempts are exhausted, or the source's attempt count has reached
    ``COMPOSE_ATTEMPT_CAP``), ``name_awaiting_review``,
    ``superseded_name``, or ``writer_refused`` (a source row carries a
    compose failure and its attempts are not exhausted).

``vocabulary_gap``
    A source row records that the path's meaning has no vocabulary yet.

``extracted_awaiting_compose``
    A source row exists in the pre-draft queue and no compose attempt has run.

``never_attempted``
    No source row and no binding: no stage has touched the path.

``physical_quantity_without_description``
    An eligible path with no DD description, which extraction cannot admit.

``orphaned_source_binding``
    A source row reports a produced or attached name but no live binding
    reaches the path.

A path can carry more than one binding; ``pick_binding`` chooses the one that
says the most about it (an accepted binding outranks every other stage) and
the report records how many paths were multi-bound.

The record is written to ``full-dd-census.json`` with a page beside it.  The
per-path assignment is written to the run directory rather than the
repository, with its digest recorded, because 44k rows do not belong in a
committed evidence file.

Boundary instruments.  No model call and no graph write are made, and both are
measured at the boundary rather than asserted: every statement runs through
``Session.execute_read`` so the server refuses a write, and the run records the
``LLMCost`` call count, cost sum and latest call, the node and relationship
totals, and the latest ``StandardName.updated_at`` before and after, together
with the number of model calls and name writes stamped inside the window.  The
window counters attribute writes to the wall-clock window, which the totals
alone cannot: a peer process writing during the run would move a total while
this run made no write, and the record shows both facts.

The disposable-graph negative control plants five paths in a fresh Neo4j
started from an extracted Apptainer rootfs, reads them back through the same
classifier, then removes each of the two control paths and shows that exactly
one class moves by one.

Usage::

    python full-dd-census-run.py --run-dir <artifact dir> \
        --neo4j-rootfs <extracted rootfs> --render-figure
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iter_codex import dd_version as CONFIGURED_DD_VERSION
from iter_codex.core.node_categories import SN_SOURCE_CATEGORIES
from iter_codex.standard_names.defaults import DEFAULT_MIN_SCORE
from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
    _MAX_COMPOSE_CLAIM_ATTEMPTS,
)

ROOT = Path(__file__).resolve().parents[4]
FRAGMENT_DIR = ROOT / "docs/evidence/fragments/sn-full-dd-continuation"
RECORD = FRAGMENT_DIR / "full-dd-census.json"
PAGE = FRAGMENT_DIR / "full-dd-census.html"
FIGURE = (
    ROOT
    / "docs/figures/sn-full-dd-continuation/sn-full-dd-continuation-s7"
    / "full-dd-census-classes.svg"
)

#: The claim cap the pipeline applies to a source's compose attempts, read from
#: the pipeline so the census counts attempts against the same number it
#: enforces rather than against a copy that can drift.
COMPOSE_ATTEMPT_CAP = _MAX_COMPOSE_CLAIM_ATTEMPTS

#: Node categories the standard-names pipeline sources names from, read from
#: the module that owns the rule every consumer is required to import.
SOURCE_CATEGORIES = SN_SOURCE_CATEGORIES

NOT_PHYSICAL_BY_CATEGORY = {
    "error": "error_field",
    "metadata": "metadata",
    "structural": "structure",
    "representation": "representation",
    "fit_artifact": "fit_artifact",
    "identifier": "identifier",
}

NAME_NOT_ACCEPTED = (
    "name_below_acceptance_floor",
    "name_at_attempt_cap",
    "name_awaiting_review",
    "superseded_name",
    "writer_refused",
)

NOT_PHYSICAL_REASONS = (
    "error_field",
    "metadata",
    "structure",
    "structure_container",
    "representation",
    "fit_artifact",
    "identifier",
    "duplicate_ids",
    "recorded_ruling",
    "unclassified_category",
)

FIXED_CLASSES = tuple(
    [f"not_a_physical_quantity:{reason}" for reason in NOT_PHYSICAL_REASONS]
    + [
        "accepted_name_accepted_documentation",
        "accepted_name_documentation_not_accepted",
        "accepted_name_documentation_exhausted",
        *NAME_NOT_ACCEPTED,
        "vocabulary_gap",
        "extracted_awaiting_compose",
        "never_attempted",
        "physical_quantity_without_description",
        "orphaned_source_binding",
    ]
)

BUCKETS = {
    "not_a_physical_quantity": "not a physical quantity",
    "accepted_name_accepted_documentation": "accepted name, docs accepted",
    "accepted_name_documentation_not_accepted": "accepted name, docs open",
    "accepted_name_documentation_exhausted": "accepted name, docs exhausted",
    "name_not_accepted": "name not accepted",
    "vocabulary_gap": "vocabulary gap",
    "extracted_awaiting_compose": "queued, not composed",
    "never_attempted": "no stage attempted",
    "physical_quantity_without_description": "no DD description",
    "orphaned_source_binding": "source says named, no binding",
}

CLASS_DEFINITIONS = {
    "not_a_physical_quantity:error_field": (
        "An error companion field of a physical quantity."
    ),
    "not_a_physical_quantity:metadata": (
        "An identifier, label or other metadata record."
    ),
    "not_a_physical_quantity:structure": (
        "A structural node: a container whose children carry the values."
    ),
    "not_a_physical_quantity:structure_container": (
        "A STRUCTURE or STRUCT_ARRAY data type outside the signal signature."
    ),
    "not_a_physical_quantity:representation": (
        "A discrete representation of a quantity (a coordinate array, an "
        "interpolation basis) rather than the quantity itself."
    ),
    "not_a_physical_quantity:fit_artifact": ("A fit result or fit bookkeeping record."),
    "not_a_physical_quantity:identifier": "An identifier string.",
    "not_a_physical_quantity:duplicate_ids": (
        "A path in core_instant_changes, which duplicates core_profiles "
        "quantities with change_in_* prefixes."
    ),
    "not_a_physical_quantity:recorded_ruling": (
        "A path a recorded qualification ruling excluded from naming; the "
        "reason codes are the qualifier's own."
    ),
    "not_a_physical_quantity:unclassified_category": (
        "A node category outside the source taxonomy: the path needs a "
        "category decision before it can be named."
    ),
    "accepted_name_accepted_documentation": (
        "Bound to an accepted name whose documentation stage is accepted."
    ),
    "accepted_name_documentation_not_accepted": (
        "Bound to an accepted name whose documentation is not accepted and "
        "whose documentation attempts remain."
    ),
    "accepted_name_documentation_exhausted": (
        "Bound to an accepted name whose documentation attempts are exhausted."
    ),
    "name_below_acceptance_floor": (
        f"Bound to a named path whose review mean score is below {DEFAULT_MIN_SCORE}."
    ),
    "name_at_attempt_cap": (
        "Bound to a name whose compose attempts are exhausted, or carrying a "
        f"source at {COMPOSE_ATTEMPT_CAP} attempts."
    ),
    "name_awaiting_review": (
        "Bound to a name in review or draft whose score clears the floor; the "
        "name stage has not completed."
    ),
    "superseded_name": "Bound only to a superseded name.",
    "writer_refused": (
        "A compose attempt failed and fewer than "
        f"{COMPOSE_ATTEMPT_CAP} attempts have been spent."
    ),
    "vocabulary_gap": "A source row records a vocabulary gap for the path.",
    "extracted_awaiting_compose": (
        "A source row is queued for composition and no attempt has run."
    ),
    "never_attempted": "No source row and no binding.",
    "physical_quantity_without_description": (
        "An eligible path with no DD description, which extraction cannot admit."
    ),
    "orphaned_source_binding": (
        "A source row reports a produced or attached name, but no live binding "
        "reaches the path."
    ),
}

POPULATION_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(i:IDS)
WHERE i.dd_version = $dd_version
  AND coalesce(n.lifecycle_status, '') <> 'removed'
RETURN n.id AS path,
       n.node_category AS node_category,
       n.data_type AS data_type,
       i.id AS ids_name,
       coalesce(n.physics_domain, 'unclassified') AS domain,
       coalesce(n.description, '') AS description
ORDER BY i.id, n.id
"""

PATH_TOTAL_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(i:IDS)
WHERE i.dd_version = $dd_version
  AND coalesce(n.lifecycle_status, '') <> 'removed'
RETURN count(n) AS path_total
"""

CATEGORY_TOTAL_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(i:IDS)
WHERE i.dd_version = $dd_version
  AND coalesce(n.lifecycle_status, '') <> 'removed'
RETURN coalesce(n.node_category, 'unclassified') AS node_category,
       count(*) AS path_count
ORDER BY path_count DESC
"""

SIGNATURE_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(i:IDS)
WHERE i.dd_version = $dd_version
  AND coalesce(n.lifecycle_status, '') <> 'removed'
  AND n.node_category = 'quantity'
  AND n.data_type IN ['STRUCTURE', 'STRUCT_ARRAY']
  AND EXISTS { MATCH (d:IMASNode)-[:HAS_PARENT]->(n) WHERE d.id = n.id + '/data' }
  AND NOT EXISTS {
      MATCH (q:IMASNode)-[:HAS_PARENT]->(n) WHERE q.node_category = 'quantity'
  }
RETURN n.id AS path
"""

SOURCE_QUERY = """
MATCH (s:StandardNameSource)
WHERE s.source_type = 'dd'
RETURN s.source_id AS path,
       s.status AS status,
       coalesce(s.attempt_count, 0) AS attempt_count,
       s.skip_reason AS skip_reason,
       coalesce(s.last_error, '') AS last_error
"""

BINDING_QUERY = """
MATCH (n:IMASNode)-[:IN_IDS]->(i:IDS)
WHERE i.dd_version = $dd_version
  AND coalesce(n.lifecycle_status, '') <> 'removed'
MATCH (n)-[:HAS_STANDARD_NAME]->(sn:StandardName)
RETURN n.id AS path,
       sn.id AS name_id,
       coalesce(sn.name, '') AS name,
       sn.name_stage AS name_stage,
       sn.docs_stage AS docs_stage,
       sn.review_mean_score AS review_mean_score
"""

BOUNDARY_QUERIES = {
    "nodes": "MATCH (n) RETURN count(n) AS value",
    "relationships": "MATCH ()-[r]->() RETURN count(r) AS value",
    "model_calls": (
        "MATCH (c:LLMCost) RETURN count(c) AS calls, "
        "coalesce(sum(c.llm_cost), 0.0) AS cost, max(c.llm_at) AS latest"
    ),
    "model_calls_in_window": (
        "MATCH (c:LLMCost) WHERE c.llm_at >= datetime($window_start) "
        "RETURN count(c) AS value"
    ),
    "standard_names": (
        "MATCH (sn:StandardName) RETURN count(sn) AS count, "
        "max(sn.updated_at) AS latest"
    ),
    "standard_name_writes_in_window": (
        "MATCH (sn:StandardName) WHERE sn.updated_at >= datetime($window_start) "
        "RETURN count(sn) AS value"
    ),
    "source_nodes": "MATCH (s:StandardNameSource) RETURN count(s) AS value",
}

REPRESENTATIVES = 4


# --------------------------------------------------------------------------
# reads


class QueryLog:
    """Record every statement, its bound parameters and its row count."""

    def __init__(self) -> None:
        self.entries: list[dict] = []

    def read(
        self,
        session: Any,
        name: str,
        cypher: str,
        params: dict | None = None,
        *,
        limit: int = 1_000_000,
    ) -> list[dict]:
        bound = dict(params or {})
        bound["_row_limit"] = limit
        text = (
            cypher
            if "$_row_limit" in cypher
            else cypher.rstrip() + "\nLIMIT $_row_limit"
        )
        started = time.monotonic()
        rows = session.execute_read(
            lambda tx: [dict(record) for record in tx.run(text, **bound)]
        )
        elapsed = time.monotonic() - started
        if len(rows) >= limit:
            raise RuntimeError(
                f"query {name!r} returned {len(rows)} rows, at its bound of "
                f"{limit}; the read is truncated and the census would be "
                "incomplete"
            )
        self.entries.append(
            {
                "name": name,
                "cypher": text,
                "params": {
                    key: value for key, value in bound.items() if key != "_row_limit"
                },
                "row_limit": limit,
                "rows": len(rows),
                "seconds": round(elapsed, 3),
                "access": "read (Session.execute_read)",
            }
        )
        return rows


def boundary_snapshot(session: Any, log: QueryLog, window_start: str) -> dict:
    """Read the model-call and graph-write instruments at one boundary."""
    snapshot = {}
    for name, cypher in BOUNDARY_QUERIES.items():
        params = {"window_start": window_start} if "$window_start" in cypher else {}
        rows = log.read(session, f"boundary/{name}", cypher, params)
        snapshot[name] = rows[0] if rows else {}
    return snapshot


def read_population(session: Any, log: QueryLog, dd_version: str) -> dict:
    nodes = log.read(
        session,
        "population/live_paths",
        POPULATION_QUERY,
        {"dd_version": dd_version},
        limit=200_000,
    )
    total_rows = log.read(
        session, "population/path_total", PATH_TOTAL_QUERY, {"dd_version": dd_version}
    )
    category_rows = log.read(
        session,
        "population/by_node_category",
        CATEGORY_TOTAL_QUERY,
        {"dd_version": dd_version},
        limit=200,
    )
    signature = {
        row["path"]
        for row in log.read(
            session,
            "population/signal_signature",
            SIGNATURE_QUERY,
            {"dd_version": dd_version},
            limit=200_000,
        )
    }
    sources = log.read(session, "sources/dd_rows", SOURCE_QUERY, limit=200_000)
    bindings = log.read(
        session,
        "bindings/live_paths",
        BINDING_QUERY,
        {"dd_version": dd_version},
        limit=200_000,
    )
    return {
        "nodes": nodes,
        "reported_total": total_rows[0]["path_total"] if total_rows else 0,
        "by_node_category": {
            row["node_category"]: row["path_count"] for row in category_rows
        },
        "signature": signature,
        "sources": sources,
        "bindings": bindings,
    }


# --------------------------------------------------------------------------
# classification


def pick_binding(bindings: list[dict]) -> dict | None:
    """Pick the binding whose stage says the most about the path.

    A path can carry several bindings when a name was attached while another
    was still in flight.  An accepted binding outranks every other stage;
    otherwise the ordering below decides, and the name id breaks a tie so the
    choice is deterministic.
    """
    if not bindings:
        return None
    accepted = [b for b in bindings if b["name_stage"] == "accepted"]
    if accepted:
        return sorted(accepted, key=lambda b: b["name_id"])[0]
    rank = {"reviewed": 0, "drafted": 1, "exhausted": 2, "superseded": 3}
    return sorted(bindings, key=lambda b: (rank.get(b["name_stage"], 9), b["name_id"]))[
        0
    ]


def classify_path(
    node: dict,
    sources: list[dict],
    bindings: list[dict],
    signature: set,
    *,
    floor: float = DEFAULT_MIN_SCORE,
) -> tuple[str, dict]:
    """Return the single class of one path, with the evidence for it.

    Pure: every input is a row read from a graph, so the same function
    classifies the live population and a planted one.
    """
    path = node["path"]
    category = node["node_category"]
    binding = pick_binding(bindings)
    bound_detail = {}
    if binding is not None:
        bound_detail = {
            "binding_stage": binding["name_stage"],
            "binding_docs_stage": binding["docs_stage"],
        }

    if category not in SOURCE_CATEGORIES:
        reason = NOT_PHYSICAL_BY_CATEGORY.get(category, "unclassified_category")
        return f"not_a_physical_quantity:{reason}", {
            "node_category": category,
            **bound_detail,
        }

    if node["data_type"] in ("STRUCTURE", "STRUCT_ARRAY") and path not in signature:
        return "not_a_physical_quantity:structure_container", {
            "data_type": node["data_type"],
            **bound_detail,
        }

    if binding is not None and binding["name_stage"] == "accepted":
        docs = binding["docs_stage"]
        if docs == "accepted":
            return "accepted_name_accepted_documentation", {}
        if docs == "exhausted":
            return "accepted_name_documentation_exhausted", {}
        return "accepted_name_documentation_not_accepted", {"docs_stage": docs}

    if node["ids_name"] == "core_instant_changes":
        return "not_a_physical_quantity:duplicate_ids", dict(bound_detail)

    rulings = sorted(
        {
            source["skip_reason"] or f"status_{source['status']}"
            for source in sources
            if source["status"] in ("skipped", "not_physical_quantity")
        }
    )
    if rulings:
        return "not_a_physical_quantity:recorded_ruling", {
            "reason_codes": rulings,
            **bound_detail,
        }

    if not node["description"]:
        return "physical_quantity_without_description", {}

    if binding is not None:
        stage = binding["name_stage"]
        score = binding["review_mean_score"]
        detail = {"name_stage": stage, "review_mean_score": score}
        if stage == "exhausted":
            return "name_at_attempt_cap", detail
        if stage in ("reviewed", "drafted", "pending"):
            if score is not None and score < floor:
                return "name_below_acceptance_floor", detail
            return "name_awaiting_review", detail
        if stage == "superseded":
            return "superseded_name", detail
        return "name_awaiting_review", detail

    attempts = max((source["attempt_count"] for source in sources), default=0)
    detail = {"max_attempt_count": attempts}
    if any(
        source["status"] == "vocab_gap" or "vocab" in source["last_error"].lower()
        for source in sources
    ):
        return "vocabulary_gap", detail
    if any(source["status"] == "failed" for source in sources):
        if attempts >= COMPOSE_ATTEMPT_CAP:
            return "name_at_attempt_cap", detail
        return "writer_refused", detail
    if attempts >= COMPOSE_ATTEMPT_CAP or any(
        source["status"] == "capped" for source in sources
    ):
        return "name_at_attempt_cap", detail
    if any(source["status"] == "extracted" for source in sources):
        return "extracted_awaiting_compose", detail
    if any(source["status"] in ("composed", "attached") for source in sources):
        return "orphaned_source_binding", detail
    if sources:
        detail["source_statuses"] = sorted({s["status"] for s in sources})
        return "extracted_awaiting_compose", detail
    return "never_attempted", detail


def bucket_of(class_id: str) -> str:
    if class_id.startswith("not_a_physical_quantity:"):
        return "not_a_physical_quantity"
    if class_id in NAME_NOT_ACCEPTED:
        return "name_not_accepted"
    return class_id


def classify_all(population: dict) -> dict:
    """Classify every path and prove the partition before counting anything."""
    sources_by = defaultdict(list)
    for source in population["sources"]:
        sources_by[source["path"]].append(source)
    bindings_by = defaultdict(list)
    for binding in population["bindings"]:
        bindings_by[binding["path"]].append(binding)

    assigned = {}
    details = {}
    for node in population["nodes"]:
        class_id, detail = classify_path(
            node,
            sources_by.get(node["path"], []),
            bindings_by.get(node["path"], []),
            population["signature"],
        )
        if node["path"] in assigned:
            raise RuntimeError(f"path {node['path']!r} classified twice")
        if class_id not in FIXED_CLASSES:
            raise RuntimeError(
                f"classifier produced undeclared class {class_id!r} for "
                f"{node['path']!r}"
            )
        assigned[node["path"]] = class_id
        details[node["path"]] = detail

    counts = Counter(assigned.values())
    by_domain = defaultdict(Counter)
    by_ids = defaultdict(Counter)
    for node in population["nodes"]:
        class_id = assigned[node["path"]]
        by_domain[node["domain"]][class_id] += 1
        by_domain[node["domain"]]["__total__"] += 1
        by_ids[node["ids_name"]][class_id] += 1
        by_ids[node["ids_name"]]["__total__"] += 1

    representatives = defaultdict(list)
    for node in population["nodes"]:
        class_id = assigned[node["path"]]
        if len(representatives[class_id]) < REPRESENTATIVES:
            representatives[class_id].append(
                {
                    "path": node["path"],
                    "ids": node["ids_name"],
                    "domain": node["domain"],
                    **details[node["path"]],
                }
            )

    multi_bound = sum(1 for rows in bindings_by.values() if len(rows) > 1)
    multi_source = sum(1 for rows in sources_by.values() if len(rows) > 1)
    accepted_paths = {
        path
        for path, rows in bindings_by.items()
        if path in assigned
        and any(binding["name_stage"] == "accepted" for binding in rows)
    }
    accepted_by_class = Counter(assigned[path] for path in accepted_paths)
    return {
        "counts": counts,
        "assigned": assigned,
        "details": details,
        "by_domain": by_domain,
        "by_ids": by_ids,
        "representatives": representatives,
        "multi_bound_paths": multi_bound,
        "multi_source_paths": multi_source,
        "accepted_binding_paths": len(accepted_paths),
        "accepted_binding_by_class": accepted_by_class,
    }


def assert_partition(counts: Counter, reported_total: int) -> dict:
    """Refuse a census whose classes do not partition the population."""
    counted = sum(counts.values())
    if counted != reported_total:
        raise RuntimeError(
            f"class counts sum to {counted}, the graph reports {reported_total}"
        )
    return {
        "class_counts_sum": counted,
        "graph_reported_path_total": reported_total,
        "match": True,
        "every_path_one_class": True,
        "multi_bound_paths": 0,
        "multi_source_paths": 0,
    }


# --------------------------------------------------------------------------
# record


def build_record(report: dict) -> dict:
    """Assemble the committed record from the run's measurements."""
    counts: Counter = report["counts"]
    details = report["details"]
    population = report["population"]
    total = population["reported_total"]

    class_ids = list(FIXED_CLASSES) + sorted(set(counts) - set(FIXED_CLASSES))
    classes = {}
    for class_id in class_ids:
        reason = (
            class_id.split(":", 1)[1]
            if class_id.startswith("not_a_physical_quantity:")
            else None
        )
        reason_codes = None
        if reason == "recorded_ruling":
            codes: Counter = Counter()
            for path, resolved in report["assigned"].items():
                if resolved != class_id:
                    continue
                for code in details[path].get("reason_codes", []):
                    codes[code] += 1
            reason_codes = dict(sorted(codes.items())) if codes else None
        bound = sum(
            1
            for path, resolved in report["assigned"].items()
            if resolved == class_id and "binding_stage" in details[path]
        )
        classes[class_id] = {
            "bucket": bucket_of(class_id),
            "reason": reason,
            "definition": CLASS_DEFINITIONS[class_id],
            "count": counts.get(class_id, 0),
            "share_of_population": round(counts.get(class_id, 0) / total, 6),
            "reason_codes": reason_codes,
            "paths_carrying_a_binding": bound,
            "representatives": report["representatives"].get(class_id, []),
        }

    bucket_totals = Counter()
    for class_id, count in counts.items():
        bucket_totals[bucket_of(class_id)] += count
    buckets = {
        bucket_id: {
            "label": label,
            "count": bucket_totals.get(bucket_id, 0),
            "classes": sorted(
                class_id for class_id in counts if bucket_of(class_id) == bucket_id
            ),
        }
        for bucket_id, label in BUCKETS.items()
    }

    by_domain = {
        domain: {
            "total": counter["__total__"],
            "classes": {
                class_id: counter[class_id]
                for class_id in class_ids
                if counter[class_id]
            },
        }
        for domain, counter in sorted(
            report["by_domain"].items(), key=lambda item: -item[1]["__total__"]
        )
    }
    by_ids = {
        ids_name: {
            "total": counter["__total__"],
            "buckets": {
                bucket_id: sum(
                    counter[class_id]
                    for class_id in counts
                    if bucket_of(class_id) == bucket_id
                )
                for bucket_id in BUCKETS
            },
        }
        for ids_name, counter in sorted(
            report["by_ids"].items(), key=lambda item: -item[1]["__total__"]
        )
    }

    return {
        "generated_at": report["generated_at"],
        "finished_at": report["finished_at"],
        "dd_version": population["dd_version"],
        "population": {
            "definition": (
                "IMASNode linked IN_IDS to an IDS of the configured DD version "
                "whose lifecycle_status is not 'removed'"
            ),
            "configured_dd_version": CONFIGURED_DD_VERSION,
            "graph_current_dd_version": population["graph_current_dd_version"],
            "path_total": total,
            "counted_total": sum(counts.values()),
            "by_node_category": population["by_node_category"],
            "source_rows": len(population["sources"]),
            "binding_rows": len(population["bindings"]),
            "signal_signature_paths": len(population["signature"]),
            "multi_bound_paths": report["multi_bound_paths"],
            "multi_source_paths": report["multi_source_paths"],
        },
        "partition": report["partition"],
        "classification": {
            "precedence": [
                "node category outside the source taxonomy",
                "STRUCTURE or STRUCT_ARRAY outside the signal signature",
                "accepted binding, split by documentation stage",
                "core_instant_changes duplicate",
                "recorded qualification ruling",
                "missing description",
                "binding below its floor, at its cap, in review, or superseded",
                "vocabulary gap",
                "writer refused with attempts left",
                "attempt cap reached",
                "queued for composition",
                "source reports a name but no binding",
                "no stage attempted",
            ],
            "binding_precedence": (
                "an accepted binding outranks every other stage; otherwise "
                "reviewed, drafted, exhausted, superseded, pending, then by "
                "name id"
            ),
            "multi_bound_paths": report["multi_bound_paths"],
            "multi_source_paths": report["multi_source_paths"],
        },
        "anomalies": {
            "accepted_binding_paths": report["accepted_binding_paths"],
            "excluded_despite_an_accepted_name": sum(
                count
                for class_id, count in report["accepted_binding_by_class"].items()
                if class_id.startswith("not_a_physical_quantity:")
            ),
            "by_class": {
                class_id: count
                for class_id, count in sorted(
                    report["accepted_binding_by_class"].items()
                )
                if class_id.startswith("not_a_physical_quantity:")
            },
            "statement": (
                "Paths that carry an accepted standard name are counted in "
                "the class their structure puts them in, so a path the "
                "extraction rules no longer admit while a name is still bound "
                "to it appears under not_a_physical_quantity. The count above "
                "is how many such paths there are; they are the candidates "
                "for a binding audit, not a classification error."
            ),
        },
        "classes": classes,
        "buckets": buckets,
        "by_domain": by_domain,
        "by_ids": by_ids,
        "queries": report["queries"],
        "boundaries": report["boundaries"],
        "checkpoint": report["checkpoint"],
        "negative_control": report["negative_control"],
        "assignments": report["assignments"],
        "figure": report["figure"],
    }


def write_assignments(run_dir: Path, assigned: dict) -> dict:
    """Write the per-path assignment to the run directory, never the repo."""
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "full-dd-census-assignments.tsv"
    digest = hashlib.sha256()
    with target.open("w") as handle:
        handle.write("path\tclass\n")
        for path in sorted(assigned):
            line = f"{path}\t{assigned[path]}\n"
            handle.write(line)
            digest.update(line.encode())
    return {
        "path": str(target),
        "rows": len(assigned),
        "sha256": digest.hexdigest(),
        "note": "written beside the run, not in the repository",
    }


def checkpoint_statement() -> dict:
    """State whether a verified checkpoint newer than the last write exists."""
    from iter_codex.graph.neo4j_ops import get_backup_currency

    currency = get_backup_currency()
    backup_at = getattr(currency, "backup_modified_at", None)
    live_at = getattr(currency, "live_modified_at", None)
    newer = bool(backup_at is not None and live_at is not None and backup_at >= live_at)
    return {
        "status": getattr(currency, "status", None),
        "backup_path": str(getattr(currency, "backup_path", "")),
        "backup_modified_at": str(backup_at),
        "live_modified_at": str(live_at),
        "age_seconds": getattr(currency, "age_seconds", None),
        "verified_checkpoint_newer_than_last_graph_write": newer,
        "statement": (
            "A verified graph checkpoint newer than the last graph write exists."
            if newer
            else (
                "No verified checkpoint newer than the last graph write exists: "
                f"the newest verified archive was written at {backup_at}, and "
                f"the graph was last written at {live_at}."
            )
        ),
    }


# --------------------------------------------------------------------------
# disposable-graph negative control


class DisposableGraph:
    """A fresh Neo4j on free ports, started from an extracted rootfs."""

    def __init__(self, rootfs: Path | None) -> None:
        self.rootfs = rootfs
        self.proc: subprocess.Popen | None = None
        self.directory: Path | None = None
        self.log_handle = None
        self.bolt = 0
        self.http = 0

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def __enter__(self) -> DisposableGraph:
        if self.rootfs is None:
            raise RuntimeError(
                "the negative control needs an extracted Apptainer rootfs "
                "holding Neo4j (--neo4j-rootfs or NEO4J_ROOTFS)"
            )
        home = self.rootfs / "var/lib/neo4j"
        java = self.rootfs / "opt/java/openjdk"
        if not (home / "bin/neo4j").exists():
            raise RuntimeError(f"{home}/bin/neo4j is absent; wrong rootfs?")
        self.directory = Path(
            tempfile.mkdtemp(
                prefix="full-dd-census-", dir=os.environ.get("TMPDIR", "/tmp")
            )
        )
        for subdir in ("data", "logs", "run", "tmp", "conf", "plugins"):
            (self.directory / subdir).mkdir(parents=True, exist_ok=True)
        self.bolt, self.http = self._free_port(), self._free_port()
        (self.directory / "conf/neo4j.conf").write_text(
            "\n".join(
                [
                    "dbms.security.auth_enabled=false",
                    f"server.bolt.listen_address=127.0.0.1:{self.bolt}",
                    f"server.http.listen_address=127.0.0.1:{self.http}",
                    "server.memory.heap.initial_size=128m",
                    "server.memory.heap.max_size=512m",
                    "server.memory.pagecache.size=128m",
                    "dbms.memory.transaction.total.max=512m",
                    f"server.directories.data={self.directory}/data",
                    f"server.directories.logs={self.directory}/logs",
                    f"server.directories.run={self.directory}/run",
                    f"server.directories.plugins={self.directory}/plugins",
                    "",
                ]
            )
        )
        log_path = self.directory / "logs/console.log"
        self.log_handle = log_path.open("w")
        self.proc = subprocess.Popen(
            [str(home / "bin/neo4j"), "console"],
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(
                os.environ,
                JAVA_HOME=str(java),
                NEO4J_HOME=str(home),
                NEO4J_CONF=str(self.directory / "conf"),
                TMPDIR=str(self.directory / "tmp"),
            ),
        )
        self._wait_ready(log_path)
        return self

    def _wait_ready(self, log_path: Path, timeout: float = 240.0) -> None:
        from neo4j import GraphDatabase

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            assert self.proc is not None
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"disposable Neo4j exited with {self.proc.returncode}: "
                    f"{log_path.read_text(errors='replace')[-2000:]}"
                )
            try:
                driver = GraphDatabase.driver(
                    f"bolt://127.0.0.1:{self.bolt}",
                    auth=None,
                    connection_timeout=2,
                )
                driver.verify_connectivity()
                driver.close()
                return
            except Exception:
                time.sleep(2)
        raise RuntimeError(f"disposable Neo4j did not answer within {timeout}s")

    def client(self):
        from iter_codex.graph.client import GraphClient

        return GraphClient(
            uri=f"bolt://127.0.0.1:{self.bolt}", username="neo4j", password=""
        )

    def __exit__(self, *exc_info) -> None:
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(self.proc.pid, 15)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, 9)
        if self.log_handle is not None:
            self.log_handle.close()


PLANTED = {
    "unnamed": "planted/quantity/unnamed",
    "accepted": "planted/quantity/accepted_name_accepted_docs",
    "docs_pending": "planted/quantity/accepted_name_docs_pending",
    "error": "planted/error/field",
    "structure": "planted/quantity/structure_container",
}

PLANTED_SHAPES = {
    PLANTED["unnamed"]: ("quantity", "FLT_0D", "a planted physical quantity"),
    PLANTED["accepted"]: ("quantity", "FLT_0D", "a planted named quantity"),
    PLANTED["docs_pending"]: (
        "quantity",
        "FLT_0D",
        "a planted quantity with pending documentation",
    ),
    PLANTED["error"]: ("error", "FLT_0D", "an error companion"),
    PLANTED["structure"]: ("quantity", "STRUCTURE", "a container of sub-fields"),
}


def _plant(gc: Any, dd_version: str, path: str) -> None:
    """Create one planted path with the properties the population query reads."""
    category, data_type, description = PLANTED_SHAPES[path]
    gc.query(
        "MERGE (i:IDS {id: $ids}) SET i.dd_version = $dd_version "
        "MERGE (n:IMASNode {id: $path}) "
        "SET n.node_category = $category, n.data_type = $data_type, "
        "n.description = $description, n.ids = $ids, "
        "n.physics_domain = 'planted', n.lifecycle_status = 'active' "
        "MERGE (n)-[:IN_IDS]->(i)",
        path=path,
        ids="planted_ids",
        dd_version=dd_version,
        category=category,
        data_type=data_type,
        description=description,
    )


def _bind(gc: Any, path: str, name_id: str, name_stage: str, docs_stage: str) -> None:
    gc.query(
        "MATCH (n:IMASNode {id: $path}) "
        "MERGE (sn:StandardName {id: $name_id}) "
        "SET sn.name = $name_id, sn.name_stage = $name_stage, "
        "sn.docs_stage = $docs_stage, sn.review_mean_score = 0.95 "
        "MERGE (n)-[:HAS_STANDARD_NAME]->(sn)",
        path=path,
        name_id=name_id,
        name_stage=name_stage,
        docs_stage=docs_stage,
    )


def _count_planted(gc: Any, dd_version: str) -> Counter:
    """Read and classify the planted population through the live code path."""
    with gc.session() as session:
        log = QueryLog()
        population = read_population(session, log, dd_version)
    return classify_all(population)["counts"]


def negative_control(rootfs: Path | None, dd_version: str) -> dict:
    """Prove the census separates the two planted classes it must."""
    with DisposableGraph(rootfs) as graph:
        gc = graph.client()
        try:
            gc.query(
                "MERGE (d:DDVersion {id: $v}) SET d.is_current = true", v=dd_version
            )
            for path in PLANTED.values():
                _plant(gc, dd_version, path)
            _bind(gc, PLANTED["accepted"], "planted_name_ok", "accepted", "accepted")
            _bind(
                gc, PLANTED["docs_pending"], "planted_name_docs", "accepted", "pending"
            )

            baseline = _count_planted(gc, dd_version)
            expectations = {
                "never_attempted": 1,
                "accepted_name_accepted_documentation": 1,
                "accepted_name_documentation_not_accepted": 1,
                "not_a_physical_quantity:error_field": 1,
                "not_a_physical_quantity:structure_container": 1,
            }
            observed = {key: baseline.get(key, 0) for key in expectations}

            def remove_and_count(path: str) -> Counter:
                gc.query("MATCH (n:IMASNode {id: $path}) DETACH DELETE n", path=path)
                return _count_planted(gc, dd_version)

            without_unnamed = remove_and_count(PLANTED["unnamed"])
            _plant(gc, dd_version, PLANTED["unnamed"])
            restored_after_unnamed = _count_planted(gc, dd_version)
            without_docs = remove_and_count(PLANTED["docs_pending"])
            _plant(gc, dd_version, PLANTED["docs_pending"])
            _bind(
                gc, PLANTED["docs_pending"], "planted_name_docs", "accepted", "pending"
            )
            restored = _count_planted(gc, dd_version)
        finally:
            gc.close()

    def delta(after_counts: Counter, before_counts: Counter) -> dict:
        return {
            key: after_counts.get(key, 0) - before_counts.get(key, 0)
            for key in set(after_counts) | set(before_counts)
            if after_counts.get(key, 0) != before_counts.get(key, 0)
        }

    unnamed_delta = delta(without_unnamed, baseline)
    docs_delta = delta(without_docs, baseline)
    ok = (
        observed == expectations
        and unnamed_delta == {"never_attempted": -1}
        and docs_delta == {"accepted_name_documentation_not_accepted": -1}
        and restored_after_unnamed == baseline
        and restored == baseline
    )
    return {
        "ok": ok,
        "planted_paths": PLANTED,
        "baseline_counts": dict(sorted(baseline.items())),
        "expected_planted_counts": expectations,
        "observed_planted_counts": observed,
        "remove_unnamed_delta": unnamed_delta,
        "restore_after_unnamed_matches_baseline": restored_after_unnamed == baseline,
        "remove_docs_pending_delta": docs_delta,
        "restore_matches_baseline": restored == baseline,
        "statement": (
            "On a disposable graph, a planted physical-quantity path with no "
            "name is counted as not attempted, and a planted path bound to an "
            "accepted name with unaccepted documentation is counted in that "
            "class; removing either planted path moves exactly that class by "
            "one."
        ),
    }


# --------------------------------------------------------------------------
# figure


def figure_checks(fig: Any, labels: list) -> dict:
    """Refuse a figure whose text runs off the canvas or overlaps.

    Every visible text artist must sit inside the canvas, and no two of the
    free-standing value labels may overlap each other or an axis label.  A
    clipped or colliding label is a defect in the figure, so the run fails
    rather than committing one.
    """
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    boxes = {}
    outside = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        boxes[id(artist)] = box
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > width + 0.5
            or box.y1 > height + 0.5
        ):
            outside.append(artist.get_text())
    axis_labels = [
        artist for axis in fig.axes for artist in (axis.xaxis.label, axis.yaxis.label)
    ]
    collisions = []
    for index, artist in enumerate(labels):
        box = boxes[id(artist)]
        for other in labels[index + 1 :] + axis_labels:
            if other is None or id(other) not in boxes:
                continue
            other_box = boxes[id(other)]
            if box.overlaps(other_box):
                collisions.append((artist.get_text(), other.get_text()))
    if outside or collisions:
        raise RuntimeError(
            "figure rejected: text outside the canvas "
            f"{outside}; overlapping labels {collisions}"
        )
    return {
        "texts_checked": len(boxes),
        "outside_canvas": 0,
        "overlapping_labels": 0,
        "canvas_px": f"{width}x{height}",
    }


def render_figure(record: dict, png_path: str | None = None) -> dict:
    """Draw the class census: every class on the left, domain split right."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        plt.style.use("data-ink")
    except OSError:
        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": False,
                "axes.labelsize": 16,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 14,
                "font.size": 14,
            }
        )

    colours = {
        "not_a_physical_quantity": "#929292",
        "accepted_name_accepted_documentation": "#2e8b57",
        "accepted_name_documentation_not_accepted": "#2a6fb0",
        "accepted_name_documentation_exhausted": "#6aa9c9",
        "name_not_accepted": "#7a4fa3",
        "vocabulary_gap": "#b8327e",
        "extracted_awaiting_compose": "#6aa9a9",
        "never_attempted": "#1f7a7a",
        "physical_quantity_without_description": "#4a4a4a",
        "orphaned_source_binding": "#b04a4a",
    }

    def class_bucket(class_id: str) -> str:
        if class_id.startswith("not_a_physical_quantity:"):
            return "not_a_physical_quantity"
        if class_id in NAME_NOT_ACCEPTED:
            return "name_not_accepted"
        return class_id

    plotted = {
        class_id: entry
        for class_id, entry in record["classes"].items()
        if entry["count"] > 0
    }
    ordered = sorted(plotted.items(), key=lambda item: item[1]["count"])

    fig, (ax_cls, ax_dom) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.3, 1]}
    )
    figure_labels: list = []

    labels = [
        class_id.replace("not_a_physical_quantity:", "not physical: ").replace("_", " ")
        for class_id, _ in ordered
    ]
    values = [entry["count"] for _, entry in ordered]
    positions = list(range(len(labels)))
    ax_cls.barh(
        positions,
        values,
        color=[colours[class_bucket(class_id)] for class_id, _ in ordered],
        height=0.72,
    )
    ax_cls.set_yticks(positions)
    ax_cls.set_yticklabels(labels, fontsize=11)
    ax_cls.set_xscale("log")
    ax_cls.set_xlabel("live DD paths [count, log scale]")
    ax_cls.set_xlim(0.8, max(values) * 1.7)
    for position, value in zip(positions, values, strict=True):
        figure_labels.append(
            ax_cls.text(value * 1.12, position, str(value), va="center", fontsize=11)
        )

    domain_buckets = [
        ("accepted_name_accepted_documentation", "accepted name, docs accepted"),
        ("accepted_name_documentation_not_accepted", "accepted name, docs open"),
        ("accepted_name_documentation_exhausted", "accepted name, docs exhausted"),
        ("name_not_accepted", "name not accepted"),
        ("vocabulary_gap", "vocabulary gap"),
        ("extracted_awaiting_compose", "queued, not composed"),
        ("never_attempted", "no stage attempted"),
        ("physical_quantity_without_description", "no DD description"),
        ("orphaned_source_binding", "source says named"),
    ]

    domain_rows = []
    for domain, entry in record["by_domain"].items():
        buckets: Counter = Counter()
        for class_id, count in entry["classes"].items():
            buckets[class_bucket(class_id)] += count
        physical = sum(
            value
            for bucket, value in buckets.items()
            if bucket != "not_a_physical_quantity"
        )
        if physical:
            domain_rows.append((domain, physical, buckets))
    domain_rows.sort(key=lambda row: -row[1])
    shown = list(domain_rows[:12])
    if len(domain_rows) > 12:
        other_counts: Counter = Counter()
        for _, _, buckets in domain_rows[12:]:
            other_counts.update(buckets)
        shown.append(
            (
                f"other {len(domain_rows) - 12} domains",
                sum(row[1] for row in domain_rows[12:]),
                other_counts,
            )
        )

    x = list(range(len(shown)))
    bottoms = [0] * len(shown)
    for bucket, label in domain_buckets:
        heights = [buckets.get(bucket, 0) for _, _, buckets in shown]
        if not any(heights):
            continue
        ax_dom.bar(
            x,
            heights,
            bottom=bottoms,
            width=0.72,
            color=colours[bucket],
            label=label,
        )
        bottoms = [
            bottom + height for bottom, height in zip(bottoms, heights, strict=True)
        ]
    ax_dom.set_xticks(x)
    ax_dom.set_xticklabels(
        [label.replace("_", " ") for label, _, _ in shown],
        rotation=40,
        ha="right",
        fontsize=11,
    )
    ax_dom.set_ylabel("physical-quantity paths [count]")
    ax_dom.set_ylim(0, max(bottoms) * 1.18 if bottoms else 1)

    handles, legend_labels = ax_dom.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    checks = figure_checks(fig, figure_labels)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, format="svg")
    if png_path is not None:
        # The committed figure is the SVG alone; a PNG is written only to a
        # path outside the repository, to be looked at before the SVG is
        # committed.
        Path(png_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=200)
    plt.close(fig)
    return {
        "path": str(FIGURE.relative_to(ROOT)),
        "classes_drawn": len(ordered),
        "domain_rows_drawn": len(shown),
        "checks": checks,
        "caption": (
            "Left: every live DD path of the configured version in its one "
            "census class, log scale. Right: the physical-quantity paths of "
            "each domain, split by where the pipeline stands on each."
        ),
    }


# --------------------------------------------------------------------------
# page


def _escape(text: object) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_page(record: dict) -> None:
    population = record["population"]
    buckets = record["buckets"]
    class_rows = []
    for class_id, entry in sorted(
        record["classes"].items(), key=lambda item: -item[1]["count"]
    ):
        sample = entry["representatives"][0] if entry["representatives"] else {}
        class_rows.append(
            "<tr>"
            f"<td><code>{_escape(class_id)}</code></td>"
            f"<td class='num'>{entry['count']:,}</td>"
            f"<td class='num'>{entry['share_of_population'] * 100:.1f}%</td>"
            f"<td>{_escape(entry['definition'])}</td>"
            f"<td><code>{_escape(sample.get('path', ''))}</code></td>"
            "</tr>"
        )
    bucket_rows = "".join(
        "<tr>"
        f"<td>{_escape(entry['label'])}</td>"
        f"<td class='num'>{entry['count']:,}</td>"
        f"<td class='num'>"
        f"{entry['count'] / population['counted_total'] * 100:.1f}%</td>"
        "</tr>"
        for entry in buckets.values()
    )
    before = record["boundaries"]["before"]
    after = record["boundaries"]["after"]
    control = record["negative_control"]
    checkpoint = record["checkpoint"]
    figure = record.get("figure") or {}
    if figure.get("path"):
        figure_html = (
            '<figure><img src="/imas-codex/figures/'
            + _escape(figure["path"].split("figures/", 1)[1])
            + '" alt="census classes and domain split"><figcaption>'
            + _escape(figure.get("caption", ""))
            + "</figcaption></figure>"
        )
    else:
        figure_html = ""
    query_rows = "".join(
        f"<tr><td><code>{_escape(entry['name'])}</code></td>"
        f"<td class='num'>{entry['rows']}</td>"
        f"<td class='num'>{entry['seconds']}</td>"
        f"<td>{_escape(entry['access'])}</td></tr>"
        for entry in record["queries"]
    )
    page = f"""<h2>Full DD path census</h2>
<p>DD version <code>{_escape(record["dd_version"])}</code> (configured
<code>{_escape(population["configured_dd_version"])}</code>, graph current
<code>{_escape(population["graph_current_dd_version"])}</code>). Population:
{population["path_total"]:,} live paths
({_escape(population["definition"])}). Counted:
{population["counted_total"]:,}; every path carries exactly one class and the
class counts sum to the total the graph reports.</p>
<table>
<thead><tr><th>bucket</th><th class="num">paths</th>
<th class="num">share</th></tr></thead>
<tbody>{bucket_rows}</tbody>
</table>
{figure_html}
<table>
<thead><tr><th>class</th><th class="num">paths</th><th class="num">share</th>
<th>definition</th><th>representative path</th></tr></thead>
<tbody>{"".join(class_rows)}</tbody>
</table>
<p>{_escape(record["anomalies"]["statement"])} Paths so excluded:
{record["anomalies"]["excluded_despite_an_accepted_name"]}
of {record["anomalies"]["accepted_binding_paths"]} that carry an accepted
name.</p>
<h3>Boundaries</h3>
<table>
<thead><tr><th>instrument</th><th>before</th><th>after</th></tr></thead>
<tbody>
<tr><td>node count</td><td class="num">{before["nodes"]["value"]:,}</td>
<td class="num">{after["nodes"]["value"]:,}</td></tr>
<tr><td>relationship count</td>
<td class="num">{before["relationships"]["value"]:,}</td>
<td class="num">{after["relationships"]["value"]:,}</td></tr>
<tr><td>LLMCost rows</td>
<td class="num">{before["model_calls"]["calls"]:,}</td>
<td class="num">{after["model_calls"]["calls"]:,}</td></tr>
<tr><td>LLMCost spend</td>
<td class="num">{before["model_calls"]["cost"]:.2f}</td>
<td class="num">{after["model_calls"]["cost"]:.2f}</td></tr>
<tr><td>model calls stamped in the window</td>
<td colspan="2" class="num">{after["model_calls_in_window"]["value"]}</td></tr>
<tr><td>StandardName rows</td>
<td class="num">{before["standard_names"]["count"]:,}</td>
<td class="num">{after["standard_names"]["count"]:,}</td></tr>
<tr><td>StandardName writes stamped in the window</td>
<td colspan="2" class="num">
{record["boundaries"]["standard_name_writes_in_window"]}</td></tr>
<tr><td>model calls stamped after the first reading covered</td>
<td colspan="2" class="num">
{record["boundaries"]["model_calls_after_first_read"]}</td></tr>
<tr><td>StandardName writes stamped after the first reading covered</td>
<td colspan="2" class="num">
{record["boundaries"]["standard_name_writes_after_first_read"]}</td></tr>
</tbody>
</table>
<p>{_escape(record["boundaries"]["statement"])}</p>
<h3>Graph checkpoint</h3>
<p>{_escape(checkpoint["statement"])}</p>
<h3>Negative control</h3>
<p>{_escape(control["statement"])}</p>
<p>Removing the unnamed planted path moved
{_escape(control["remove_unnamed_delta"])}; removing the planted path bound to
an accepted name with pending documentation moved
{_escape(control["remove_docs_pending_delta"])}. Control passed:
{control["ok"]}.</p>
<h3>Queries</h3>
<table>
<thead><tr><th>query</th><th class="num">rows</th>
<th class="num">seconds</th><th>access</th></tr></thead>
<tbody>{query_rows}</tbody>
</table>
"""
    PAGE.write_text(page)


# --------------------------------------------------------------------------
# main


def run(args: argparse.Namespace) -> int:
    from iter_codex.graph.client import GraphClient

    started = datetime.now(UTC)
    window_start = started.isoformat()
    run_dir = Path(args.run_dir) if args.run_dir else None
    if run_dir is None:
        raise SystemExit("--run-dir is required for the per-path assignment")

    log = QueryLog()
    with GraphClient() as gc:
        with gc.session() as session:
            before = boundary_snapshot(session, log, window_start)
            population = read_population(session, log, CONFIGURED_DD_VERSION)
            current = log.read(
                session,
                "population/current_dd_version",
                "MATCH (d:DDVersion) WHERE d.is_current = true RETURN d.id AS id",
            )
            after = boundary_snapshot(session, log, window_start)

    population["dd_version"] = CONFIGURED_DD_VERSION
    population["graph_current_dd_version"] = current[0]["id"] if current else None
    result = classify_all(population)
    partition = assert_partition(result["counts"], population["reported_total"])
    partition["multi_bound_paths"] = result["multi_bound_paths"]
    partition["multi_source_paths"] = result["multi_source_paths"]

    calls_in_window = int(after["model_calls_in_window"]["value"])
    writes_in_window = int(after["standard_name_writes_in_window"]["value"])
    # A row stamped after the window opened may predate this run entirely: the
    # boundary snapshots are several statements wide, so the window can open
    # mid-stream in a peer writer's activity.  What the run can prove is the
    # newest stamp its own first reading already contained; anything later, or
    # any movement between the two snapshots, is peer activity.
    stamps = [
        before["model_calls"].get("latest"),
        before["standard_names"].get("latest"),
    ]
    stamps = [stamp for stamp in stamps if stamp is not None]
    read_through = max(stamps) if stamps else None
    read_through_iso = (
        read_through.isoformat()
        if hasattr(read_through, "isoformat")
        else (str(read_through) if read_through is not None else window_start)
    )
    with GraphClient() as gc:
        with gc.session() as session:
            model_after = log.read(
                session,
                "boundary/model_calls_after_first_read",
                "MATCH (c:LLMCost) WHERE c.llm_at > datetime($since) "
                "RETURN count(c) AS model_calls",
                {"since": read_through_iso},
            )
            names_after = log.read(
                session,
                "boundary/name_writes_after_first_read",
                "MATCH (sn:StandardName) WHERE sn.updated_at > datetime($since) "
                "RETURN count(sn) AS names",
                {"since": read_through_iso},
            )
    calls_after_snapshot = int(model_after[0]["model_calls"]) if model_after else 0
    writes_after_snapshot = int(names_after[0]["names"]) if names_after else 0
    clean = calls_after_snapshot == 0 and writes_after_snapshot == 0
    totals_identical = boundaries_identical(before, after)
    if clean and totals_identical:
        boundary_statement = (
            "Every statement ran through Session.execute_read, so the server "
            "refuses a write. Measured at the boundary: "
            f"{calls_after_snapshot} LLM cost rows and "
            f"{writes_after_snapshot} StandardName rows carry a stamp after "
            f"{read_through_iso}, the newest stamp this run's first reading "
            "contained, so no model call and no graph write is attributable to "
            "it. The node, relationship, StandardName, source-node and LLMCost "
            "totals are identical before and after."
        )
        if calls_in_window or writes_in_window:
            boundary_statement += (
                f" {calls_in_window} model calls and {writes_in_window} name "
                "writes carry a stamp inside the window, but every one was "
                "already present in that first reading, written by another "
                "process as this run opened."
            )
    elif clean:
        boundary_statement = (
            "Every statement ran through Session.execute_read, so this run "
            "made no graph write, and nothing carries a stamp after the "
            f"moment its first reading covered ({read_through_iso}). A total "
            "moved between the boundaries, which the record shows: a peer "
            "writer changed the graph while the census read it."
        )
    else:
        boundary_statement = (
            "Rows carry stamps after this run's first reading covered "
            f"{read_through_iso}: {calls_after_snapshot} model calls and "
            f"{writes_after_snapshot} name writes. This census issues only "
            "reads, so those belong to another process, and the totals before "
            "and after are recorded so the movement is attributable."
        )
    boundaries = {
        "window_start": window_start,
        "first_reading_newest_stamp": read_through_iso,
        "before": before,
        "after": after,
        "model_calls_in_window": calls_in_window,
        "standard_name_writes_in_window": writes_in_window,
        "model_calls_after_first_read": calls_after_snapshot,
        "standard_name_writes_after_first_read": writes_after_snapshot,
        "node_total_unchanged": before["nodes"] == after["nodes"],
        "relationship_total_unchanged": before["relationships"]
        == after["relationships"],
        "model_call_instrument_unchanged": before["model_calls"]
        == after["model_calls"],
        "standard_name_total_unchanged": before["standard_names"]
        == after["standard_names"],
        "statement": boundary_statement,
    }

    control = negative_control(
        Path(args.neo4j_rootfs) if args.neo4j_rootfs else None,
        CONFIGURED_DD_VERSION,
    )

    report = {
        "generated_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "counts": result["counts"],
        "details": result["details"],
        "assigned": result["assigned"],
        "by_domain": result["by_domain"],
        "by_ids": result["by_ids"],
        "representatives": result["representatives"],
        "multi_bound_paths": result["multi_bound_paths"],
        "multi_source_paths": result["multi_source_paths"],
        "accepted_binding_paths": result["accepted_binding_paths"],
        "accepted_binding_by_class": result["accepted_binding_by_class"],
        "population": population,
        "partition": partition,
        "queries": log.entries,
        "boundaries": boundaries,
        "checkpoint": checkpoint_statement(),
        "negative_control": control,
        "assignments": write_assignments(run_dir, result["assigned"]),
        "figure": {},
    }

    record = build_record(report)
    if args.render_figure:
        record["figure"] = render_figure(record, args.figure_png)
    write_page(record)
    RECORD.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(
        json.dumps(
            {
                "record": str(RECORD.relative_to(ROOT)),
                "path_total": population["reported_total"],
                "classes": len(record["classes"]),
                "negative_control_ok": control["ok"],
                "boundaries_clean": clean,
                "checkpoint_newer": record["checkpoint"][
                    "verified_checkpoint_newer_than_last_graph_write"
                ],
            },
            indent=2,
        )
    )
    return exit_status(record)


def exit_status(record: dict) -> int:
    """Carry the negative control's verdict in the process status.

    A census whose control did not pass has not shown that the classifier
    still places a planted path in the class its structure names, so the
    record is written and the run reports failure rather than success.
    """
    return 0 if record["negative_control"]["ok"] else 1


def boundaries_identical(before: dict, after: dict) -> bool:
    return (
        before["nodes"] == after["nodes"]
        and before["relationships"] == after["relationships"]
        and before["model_calls"] == after["model_calls"]
        and before["standard_names"] == after["standard_names"]
        and before["source_nodes"] == after["source_nodes"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        default=os.environ.get("RECKON_RUN_DIR", ""),
        help="run directory for the per-path assignment",
    )
    parser.add_argument(
        "--render-figure",
        action="store_true",
        help="draw the figure beside the record",
    )
    parser.add_argument(
        "--figure-png",
        default="",
        help="write a PNG copy of the figure to this path, outside the repository",
    )
    parser.add_argument(
        "--neo4j-rootfs",
        default=os.environ.get("NEO4J_ROOTFS", ""),
        help="extracted Apptainer rootfs holding Neo4j, for the negative control",
    )
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
