"""Capture review-loop causes before running bounded catalog repairs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.graph_store.graph_doc_links import _doc_link_mismatches
from iter_codex.standard_names.pools import pool_admission_params, pool_admission_where
from iter_codex.standard_names.review.holds import open_holds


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
    args = parser.parse_args()
    census(args.output)
