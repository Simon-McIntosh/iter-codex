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
from iter_codex.standard_names.defaults import DEFAULT_REFINE_ROTATIONS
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
            CALL (sn) {
                OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(event:StandardNameChange)
                WHERE event.operation IN ['pool_admission','pool_exhausted']
                RETURN collect({id:event.id, operation:event.operation, pool:event.origin,
                                fingerprint:event.from_name, scope:event.run_id,
                                reason:event.reason}) AS admission_events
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
                   [event IN admission_events WHERE event.id IS NOT NULL] AS admission_events,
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


def plan_cohort(output: Path, inventory: Path, observation: Path) -> None:
    """Preview sanctioned recovery paths for the fixed unsettled cohort."""
    from dataclasses import asdict

    from iter_codex.standard_names.edit import apply_edit, rescore_name

    before = json.loads(inventory.read_text())
    current = json.loads(observation.read_text())
    by_id = {row["id"]: row for row in current["rows"]}
    renamed = {
        row["id"]: row
        for row in before["successors_before"]
        if row["docs_stage"] != "accepted"
    }
    ids = sorted({row["id"] for row in before["stuck_before"]} | renamed.keys())
    plans = []
    with GraphClient() as graph:
        rename_rows = graph.query(
            "UNWIND $ids AS wanted MATCH (sn:StandardName {id:wanted}) OPTIONAL MATCH (sn)-[:REFINED_FROM]->(prior:StandardName) RETURN sn.id AS id,sn.edit_mode AS mode,sn.run_id AS run_id,collect(prior.id) AS predecessors",
            ids=sorted(renamed),
        )
        rename_by_id = {row["id"]: row for row in rename_rows}
        for name in ids:
            row = by_id[name]
            name_stage, docs_stage = row["name_stage"], row["docs_stage"]
            reason = None
            if name_stage in {"superseded", "archived", "approved", "contested"}:
                reason = row.get("reviewer_comments_name") or (
                    "Replaced by " + ", ".join(row["successors"])
                    if row["successors"]
                    else None
                )
            elif name_stage == "accepted" and docs_stage == "accepted":
                reason = "Both axes accepted"
            elif (
                name_stage in {"accepted", "exhausted"}
                and docs_stage == "exhausted"
                and row.get("reviewer_comments_docs")
            ):
                reason = row["reviewer_comments_docs"]
            item = {
                "id": name,
                "name_stage_before": name_stage,
                "docs_stage_before": docs_stage,
                "docs_reviews_before": row["docs_reviews"],
                "name_reviews_before": row["name_reviews"],
            }
            if reason:
                item.update(path="already_terminal", reason=reason)
            elif row.get("claim_token") or row.get("claimed_at"):
                item.update(path="refused", reason="Active ownership is preserved")
            elif (
                name in renamed
                and rename_by_id.get(name, {}).get("mode") == "rename"
                and rename_by_id[name].get("run_id")
                and renamed[name]["predecessor"] in rename_by_id[name]["predecessors"]
            ):
                scope = rename_by_id[name]["run_id"]
                scope_rows = graph.query(
                    "MATCH (sn:StandardName {run_id:$run_id}) RETURN sn.id AS id",
                    run_id=scope,
                )
                extra = sorted({entry["id"] for entry in scope_rows} - by_id.keys())
                if extra:
                    item.update(
                        path="refused",
                        reason="Rename scope contains unrecorded identities",
                        extra_ids=extra,
                    )
                else:
                    item.update(
                        path="resume_rename",
                        run_id=scope,
                        predecessor=renamed[name]["predecessor"],
                        scope_ids=[entry["id"] for entry in scope_rows],
                    )
            elif name_stage in {"reviewed", "exhausted"}:
                preview = rescore_name(name, stage_only=True, dry_run=True)
                item.update(
                    path="rescore" if preview.get("ok") else "refused", preview=preview
                )
            elif name_stage == "accepted":
                findings = "; ".join(
                    str(hold.get("finding") or hold.get("reason") or hold)
                    for hold in row["holds"]
                )
                hint = (
                    f"Regenerate the documentation of {name} from its bound source descriptions. Define the quantity denoted by the full name, including the named ion species, population, coordinate, averaging and normalization. Preserve its units and source-supported physics. Do not silently reinterpret the source quantity to fit the name. Resolve documentation checks: "
                    + findings
                )
                preview = apply_edit(
                    target=name,
                    hint=hint,
                    axis="docs",
                    scope="only_self",
                    origin="agent",
                    reason="Resolve an over-reviewed or unfinished description through bounded pipeline regeneration",
                    dry_run=True,
                    gc=graph,
                )
                item.update(
                    path="docs_hint" if preview.blocked is None else "refused",
                    hint=hint,
                    preview=asdict(preview),
                )
            else:
                item.update(
                    path="refused",
                    reason="Current lifecycle needs a separately governed transition",
                )
            plans.append(item)
    record = {
        "record_kind": "sanctioned_cohort_preview",
        "observation_sha256": hashlib.sha256(observation.read_bytes()).hexdigest(),
        "graph_name": current["graph_name"],
        "cohort_size": len(ids),
        "paths": dict(Counter(row["path"] for row in plans)),
        "rows": plans,
    }
    output.write_text(
        json.dumps(record, indent=1, ensure_ascii=False, default=str) + "\n"
    )
    print(
        json.dumps(
            {key: record[key] for key in ("cohort_size", "graph_name", "paths")}
        ),
        flush=True,
    )


def _scope_bills(graph: GraphClient, run_id: str | None) -> list[dict]:
    if not run_id:
        return []
    return graph.query(
        """MATCH (sn:StandardName {run_id:$run_id})-[:HAS_INTERNAL_CHANGE]->(attempt:StandardNameChange)
        WHERE attempt.operation='provider_attempt' AND attempt.run_id=$run_id
        OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(receipt:StandardNameChange {id:attempt.id+':receipt'})
        RETURN attempt.id AS id,attempt.origin AS runtime_run_id,
               toFloat(attempt.from_name) AS reserved,toFloat(receipt.from_name) AS billed,
               attempt.reason AS price_receipt ORDER BY id""",
        run_id=run_id,
    )


def _scope_state(graph: GraphClient, run_id: str | None, target: str) -> list[dict]:
    return graph.query(
        """MATCH (sn:StandardName) WHERE sn.run_id=$run_id OR sn.id=$id
        OPTIONAL MATCH (sn)-[:HAS_UNIT]->(unit:Unit)
        RETURN sn.id AS id,sn.run_id AS run_id,sn.name_stage AS name_stage,
               sn.docs_stage AS docs_stage,sn.reviewer_comments_name AS reviewer_comments_name,
               sn.reviewer_comments_docs AS reviewer_comments_docs,sn.claim_token AS claim_token,
               toString(sn.claimed_at) AS claimed_at,sn.description AS description,
               sn.documentation AS documentation,unit.id AS unit,
               toString(sn.docs_generated_at) AS docs_generated_at,
               sn.docs_model AS docs_model,
               coalesce(sn.generate_docs_count,0) AS generate_docs_count,
               sn.reviewer_score_name AS reviewer_score_name,sn.reviewer_score_docs AS reviewer_score_docs,
               [(source:StandardNameSource)-[:PRODUCED_NAME]->(sn) WHERE coalesce(source.status,'') <> 'stale' | source.id] AS source_paths
        ORDER BY id""",
        run_id=run_id,
        id=target,
    )


def reconcile_provider_cost(
    reported: float, attempts: list[dict], cost_rows: list[dict]
) -> dict:
    """Compare a rounded LLMCost aggregate with exact provider receipts.

    The cost writer stores each LLMCost at six decimal places. Its aggregate
    therefore has at most half a microdollar of rounding error per row. This
    allowance affects reconciliation only; provider bills remain unrounded.
    """
    import math
    from decimal import Decimal

    known = sum(
        (Decimal(str(row["billed"])) for row in attempts if row["billed"] is not None),
        Decimal(0),
    )
    unknown = sum(
        (Decimal(str(row["reserved"])) for row in attempts if row["billed"] is None),
        Decimal(0),
    )
    rounding = Decimal("0.0000005") * len(cost_rows)
    proven = (
        math.isfinite(reported)
        and reported >= 0
        and Decimal(str(reported)) <= known + unknown + rounding + Decimal("1e-12")
    )
    return {
        "known_billed_usd": float(known),
        "unknown_exposure_usd": float(unknown),
        "accounting_proven": proven,
        "reported_pipeline_cost": reported,
        "recorded_cost_rows": cost_rows,
        "summary_rounding_allowance_usd": float(rounding),
        "maximum_charge_usd": float(known + unknown),
    }


def settle_one(
    output: Path,
    plans: Path,
    name: str,
    cost_limit: float,
    rotation_cap: int = DEFAULT_REFINE_ROTATIONS,
) -> None:
    """Resume one sanctioned operation, retaining actual attempt receipts."""
    import fcntl
    import math
    import subprocess
    import time
    from dataclasses import asdict

    from iter_codex.standard_names.edit import (
        EditPlan,
        apply_edit,
        rescore_name,
        run_inline_review,
    )
    from iter_codex.standard_names.pool_limits import admission_limit

    if not math.isfinite(cost_limit) or not 0 < cost_limit <= 1:
        raise ValueError("One settlement needs a finite grant of at most USD 1")
    if admission_limit(rotation_cap) != rotation_cap:
        raise ValueError("Recovery rotation cap exceeds the existing pool bound")
    item = next(
        row for row in json.loads(plans.read_text())["rows"] if row["id"] == name
    )
    run_id = item.get("run_id")
    outcome = None
    operation = None
    error = None
    before_attempts = []
    with GraphClient() as graph:
        before_state = _scope_state(graph, run_id, name)
        before_attempts = _scope_bills(graph, run_id)
        try:
            if item["path"] == "resume_rename":
                current = next(row for row in before_state if row["id"] == name)
                if current["run_id"] != run_id:
                    raise ValueError(
                        "The historical rename scope changed before resumption"
                    )
                operation = EditPlan(
                    target=item["predecessor"],
                    mode="rename",
                    axis="name",
                    scope="only_self",
                    entry="review_name",
                    successor=name,
                    applied=True,
                    run_id=run_id,
                )
                outcome = run_inline_review(
                    operation,
                    cost_limit=cost_limit,
                    rotation_cap=rotation_cap,
                    gc=graph,
                )
            elif item["path"] == "docs_hint":
                current = next(row for row in before_state if row["id"] == name)
                if current.get("claim_token") or current.get("claimed_at"):
                    raise ValueError("Documentation hint refuses recorded ownership")
                # Timestamp scopes need distinct staging seconds within a batch.
                with (output.parent / "edit-admission.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    operation = apply_edit(
                        target=name,
                        hint=item["hint"],
                        axis="docs",
                        scope="only_self",
                        origin="agent",
                        reason="Resolve an over-reviewed or unfinished description through bounded pipeline regeneration",
                        gc=graph,
                    )
                    time.sleep(1.05)
                if operation.blocked or not operation.applied:
                    raise ValueError(
                        operation.blocked or "Documentation hint was not applied"
                    )
                run_id = operation.run_id
                if {row["id"] for row in _scope_state(graph, run_id, name)} != {name}:
                    raise ValueError("A fresh documentation scope is not exclusive")
                if _scope_bills(graph, run_id):
                    raise ValueError(
                        "A fresh edit unexpectedly already has provider attempts"
                    )
                sources = graph.query(
                    "MATCH (source:StandardNameSource {run_id:$run_id}) RETURN count(source) AS n",
                    run_id=run_id,
                )[0]["n"]
                if sources:
                    raise ValueError(
                        "Documentation-only scope unexpectedly includes source composition"
                    )
                outcome = run_inline_review(
                    operation,
                    cost_limit=cost_limit,
                    rotation_cap=rotation_cap,
                    gc=graph,
                )
            elif item["path"] == "rescore":
                with (output.parent / "edit-admission.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    recovered = rescore_name(
                        name, cost_limit=cost_limit, rotation_cap=rotation_cap
                    )
                    time.sleep(1.05)
                run_id = recovered.get("run_id")
                if not recovered.get("ok"):
                    raise ValueError(recovered.get("reason") or "Rescore refused")
                outcome = recovered.get("outcome")
                operation = {
                    key: value for key, value in recovered.items() if key != "outcome"
                }
            else:
                raise ValueError("This preview does not authorize a live recovery path")
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        after_state = _scope_state(graph, run_id, name)
        old_ids = {row["id"] for row in before_attempts}
        attempts = [
            row for row in _scope_bills(graph, run_id) if row["id"] not in old_ids
        ]
        runtime_ids = sorted({row["runtime_run_id"] for row in attempts})
        cost_rows = (
            graph.query(
                "MATCH (cost:LLMCost) WHERE cost.run_id IN $ids "
                "RETURN cost.id AS id,cost.run_id AS run_id,cost.llm_cost AS cost,"
                "cost.llm_model AS model,cost.phase AS phase ORDER BY id",
                ids=runtime_ids,
            )
            if runtime_ids
            else []
        )
    reported = float(getattr(outcome, "cost", 0) or 0)
    accounting = reconcile_provider_cost(reported, attempts, cost_rows)
    record = {
        "record_kind": "sanctioned_settlement_receipt",
        "completed": True,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "id": name,
        "path": item["path"],
        "run_id": run_id,
        "cost_limit": cost_limit,
        "rotation_cap": rotation_cap,
        "before": before_state,
        "after": after_state,
        "error": error,
        "operation": asdict(operation)
        if isinstance(operation, EditPlan)
        else operation,
        "outcome": asdict(outcome) if outcome is not None else None,
        "attempts": attempts,
        "provider_calls": len(attempts),
        **accounting,
        "maximum_charge_usd": accounting["maximum_charge_usd"]
        if accounting["accounting_proven"]
        else cost_limit,
    }
    output.write_text(
        json.dumps(record, indent=1, ensure_ascii=False, default=str) + "\n"
    )
    print(
        json.dumps(
            {
                key: record[key]
                for key in (
                    "record_kind",
                    "id",
                    "path",
                    "provider_calls",
                    "known_billed_usd",
                    "unknown_exposure_usd",
                    "accounting_proven",
                    "error",
                )
            }
        ),
        flush=True,
    )
    if not accounting["accounting_proven"]:
        raise RuntimeError(
            "Pipeline cost exceeds the durable provider receipts; stop paid work"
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
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--settle-one")
    parser.add_argument("--cost-limit", type=float, default=1.0)
    parser.add_argument("--rotation-cap", type=int, default=DEFAULT_REFINE_ROTATIONS)
    args = parser.parse_args()
    if args.plans and args.settle_one:
        settle_one(
            args.output, args.plans, args.settle_one, args.cost_limit, args.rotation_cap
        )
    elif args.inventory and args.observation:
        plan_cohort(args.output, args.inventory, args.observation)
    elif args.inventory:
        observe(args.output, args.inventory)
    else:
        census(args.output)
