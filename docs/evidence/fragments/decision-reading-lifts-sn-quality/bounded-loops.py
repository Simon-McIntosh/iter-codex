"""Capture review-loop causes before running bounded catalog repairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.graph_store.graph_doc_links import _doc_link_mismatches
from iter_codex.standard_names.pools import pool_admission_params, pool_admission_where
from iter_codex.standard_names.review.holds import open_holds


def observe(output: Path, inventory: Path) -> None:
    """Read the fixed before cohort, including its source bindings and costs."""
    before = json.loads(inventory.read_text())
    ids = sorted(
        {
            row["id"]
            for key in ("stuck_before", "successors_before")
            for row in before[key]
        }
    )
    started = monotonic()
    with GraphClient() as graph:
        rows = graph.query(
            """
            UNWIND $ids AS wanted
            MATCH (sn:StandardName {id:wanted})
            OPTIONAL MATCH (sn)-[:HAS_UNIT]->(unit:Unit)
            CALL (sn) {
                OPTIONAL MATCH (sn)-[:HAS_REVIEW]->(review:StandardNameReview)
                RETURN count(CASE WHEN review.review_axis='docs' THEN 1 END) AS docs_reviews,
                       count(CASE WHEN review.review_axis='name' THEN 1 END) AS name_reviews
            }
            CALL (sn) {
                OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
                WHERE coalesce(source.status,'') <> 'stale'
                OPTIONAL MATCH (source)-[:FROM_DD_PATH]->(dd:IMASNode)
                RETURN collect(DISTINCT {path:source.id, description:coalesce(dd.documentation,source.description)}) AS bindings
            }
            RETURN sn.id AS id, sn.name_stage AS name_stage, sn.docs_stage AS docs_stage,
                   sn.description AS description, sn.documentation AS documentation,
                   coalesce(unit.id,sn.unit) AS unit, sn.physics_domain AS physics_domain,
                   sn.run_id AS run_id, sn.claim_token AS claim_token,
                   toString(sn.claimed_at) AS claimed_at, sn.edit_status AS edit_status,
                   sn.reviewer_score_name AS reviewer_score_name,
                   sn.reviewer_score_docs AS reviewer_score_docs,
                   sn.reviewer_comments_name AS reviewer_comments_name,
                   sn.reviewer_comments_docs AS reviewer_comments_docs,
                   sn.docs_chain_length AS docs_chain_length,
                   sn.refine_attempts AS refine_attempts, docs_reviews, name_reviews,
                   [binding IN bindings WHERE binding.path IS NOT NULL] AS bindings,
                   [(next:StandardName)-[:REFINED_FROM]->(sn) | next.id] AS successors
            ORDER BY id
            """,
            ids=ids,
        )
        profile = graph.graph_name
        by_id = {row["id"]: row for row in rows}
        assert len(by_id) == len(rows), (
            "Multiple unit rows make the observation ambiguous"
        )
        control_id = "krypton_ion_density_at_magnetic_axis"
        control = by_id[control_id]
        assert control["bindings"] and any(
            binding["description"] for binding in control["bindings"]
        ), "Known source binding did not pass the instrument"
        review_control = by_id[
            "flux_surface_averaged_parallel_current_density_at_constraint_position"
        ]
        assert review_control["docs_reviews"] >= 993, (
            "Known reviews did not pass the instrument"
        )
        for row in rows:
            row["holds"] = open_holds(row["id"], "docs", graph=graph)
            row["source_descriptions"] = sorted(
                {
                    binding["description"]
                    for binding in row["bindings"]
                    if binding["description"]
                }
            )
    result = {
        "observation_kind": "bounded_identity_observation",
        "captured_at": datetime.now(UTC).isoformat(),
        "graph_name": profile,
        "inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
        "requested": len(ids),
        "observed": len(rows),
        "missing": sorted(set(ids) - by_id.keys()),
        "positive_controls": {
            "source_binding": control_id,
            "source_paths": [binding["path"] for binding in control["bindings"]],
            "review_identity": review_control["id"],
            "known_docs_reviews": review_control["docs_reviews"],
        },
        "elapsed_seconds": monotonic() - started,
        "rows": rows,
    }
    output.write_text(
        json.dumps(result, indent=1, default=str, ensure_ascii=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "observation_kind",
                    "graph_name",
                    "requested",
                    "observed",
                    "missing",
                    "positive_controls",
                    "elapsed_seconds",
                )
            }
        ),
        flush=True,
    )


def census(output: Path) -> None:
    with GraphClient() as graph:
        control = graph.query(
            "MATCH (sn:StandardName) RETURN count(sn) AS candidates, "
            "count(sn.id) AS with_id, count(sn.name) AS wrong_key"
        )[0]
        assert control["candidates"] > 0 and control["with_id"] == control["candidates"]
        rows = graph.query(
            """
            MATCH (sn:StandardName)
            CALL (sn) {
                OPTIONAL MATCH (sn)-[:HAS_REVIEW]->(review:StandardNameReview)
                RETURN count(CASE WHEN review.review_axis = 'docs' THEN 1 END) AS docs_reviews,
                       count(CASE WHEN review.review_axis = 'name' THEN 1 END) AS name_reviews
            }
            WITH sn, docs_reviews, name_reviews
            WHERE docs_reviews > 20 OR name_reviews > 20
            RETURN sn.id AS id, sn.name_stage AS name_stage,
                   sn.docs_stage AS docs_stage, sn.description AS description,
                   sn.documentation AS documentation, sn.docs_chain_length AS docs_chain_length,
                   sn.reviewer_score_docs AS reviewer_score_docs,
                   sn.docs_review_quorum_shortfall AS docs_review_quorum_shortfall,
                   docs_reviews, name_reviews
            ORDER BY docs_reviews DESC, sn.id
            """
        )
        for row in rows:
            row["link_mismatches"] = _doc_link_mismatches(graph, row["documentation"])
            row["holds"] = open_holds(row["id"], "docs", graph=graph)
            row["review_methods"] = graph.query(
                "MATCH (:StandardName {id: $id})-[:HAS_REVIEW]->(r:StandardNameReview) "
                "RETURN r.review_axis AS axis, r.resolution_method AS method, count(r) AS n",
                id=row["id"],
            )
            row["pools"] = [
                pool
                for pool in (
                    "review_name",
                    "refine_name",
                    "generate_docs",
                    "review_docs",
                    "refine_docs",
                    "enrich_parents",
                )
                if graph.query(
                    f"MATCH (sn:StandardName {{id: $id}}) WHERE {pool_admission_where(pool)} RETURN sn.id AS id",
                    id=row["id"],
                    **pool_admission_params(),
                )
            ]
        successors = graph.query(
            """
            MATCH (sn:StandardName)-[:REFINED_FROM]->(predecessor:StandardName)
            WHERE sn.edit_mode = 'rename'
              AND toString(sn.edit_requested_at) >= '2026-12-04'
              AND toString(sn.edit_requested_at) < '2026-12-05T05:29:37'
            RETURN DISTINCT sn.id AS id, sn.description AS description,
                   sn.documentation AS documentation, sn.name_stage AS name_stage,
                   sn.docs_stage AS docs_stage, predecessor.id AS predecessor,
                   toString(sn.edit_requested_at) AS renamed_at
            ORDER BY id
            """
        )
        rename_control = graph.query(
            "MATCH (sn:StandardName {id: 'krypton_ion_density_at_magnetic_axis'}) "
            "OPTIONAL MATCH (sn)-[:REFINED_FROM]->(old:StandardName) "
            "RETURN sn.id AS id, sn.edit_mode AS edit_mode, "
            "toString(sn.edit_requested_at) AS edit_requested_at, "
            "toString(sn.created_at) AS created_at, sn.run_id AS run_id, collect(old.id) AS predecessors"
        )
        result = {
            "captured_at": datetime.now(UTC).isoformat(),
            "control": control,
            "stuck": rows,
            "successors": successors,
            "rename_control": rename_control,
            "causes": dict(
                Counter(
                    "name_not_accepted"
                    if row["name_stage"] != "accepted"
                    else "link_integrity_hold"
                    if row["link_mismatches"]
                    else "other_hold"
                    if row["holds"]
                    else "no_hold"
                    for row in rows
                )
            ),
        }
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(
        json.dumps(
            {
                "stuck": len(rows),
                "successors": len(successors),
                "causes": result["causes"],
                "control": control,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.inventory:
        observe(args.output, args.inventory)
    else:
        census(args.output)
