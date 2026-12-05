"""Durable admission ceilings for StandardName worker pools.

Each unchanged name/document pair can enter a pool at most three times. All
six pools together admit one identity at most eighteen times in its edit
scope, even if a processor keeps changing text. Internal change events make
both counts survive worker restarts; the claim transaction owns their lock.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from iter_codex.standard_names.defaults import DEFAULT_REFINE_ROTATIONS

IDENTITY_POOLS = (
    "review_name",
    "refine_name",
    "generate_docs",
    "review_docs",
    "refine_docs",
    "enrich_parents",
)


def admission_limit(rotation_cap: int = DEFAULT_REFINE_ROTATIONS) -> int:
    """Keep every pool's bound at or below the configured refine ceiling."""
    if rotation_cap < 1:
        raise ValueError("rotation_cap must be positive")
    return min(3, DEFAULT_REFINE_ROTATIONS, rotation_cap)


def admit_claimed_names(
    transaction: Any,
    items: list[dict[str, Any]],
    *,
    pool: str,
    rotation_cap: int = DEFAULT_REFINE_ROTATIONS,
) -> list[dict[str, Any]]:
    """Charge a verified claim, or exhaust it before any processor can run.

    Counts are append-only StandardNameChange events. ``from_name`` carries
    the content fingerprint, ``to_name`` the identity and ``origin`` the
    pool. ``run_id`` fences the cumulative ceiling to one explicit edit scope;
    a pipeline restart does not reset a name's stored scope.
    """
    if pool not in IDENTITY_POOLS:
        raise ValueError(f"Unknown identity pool: {pool}")
    bound = admission_limit(rotation_cap)
    admitted = []
    for item in items:
        fingerprint = hashlib.sha256(
            json.dumps(
                [item["id"], item.get("description"), item.get("documentation")],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        rows = list(
            transaction.run(
                """
            MATCH (sn:StandardName {id: $id})
            WHERE sn.claim_token = $token AND sn.claim_seq = $sequence
            OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(event:StandardNameChange)
            WHERE event.operation = 'pool_admission'
            RETURN count(CASE WHEN coalesce(event.run_id, '') = coalesce(sn.run_id, '') THEN 1 END) AS total,
                   count(CASE WHEN event.origin = $pool AND event.from_name = $fingerprint THEN 1 END) AS unchanged
            """,
                id=item["id"],
                token=item.get("claim_token"),
                sequence=item.get("claim_seq"),
                pool=pool,
                fingerprint=fingerprint,
            )
        )
        if not rows:
            continue
        total, unchanged = int(rows[0]["total"]), int(rows[0]["unchanged"])
        exhausted = unchanged >= bound or total >= len(IDENTITY_POOLS) * bound
        reason = (
            f"{pool} admission limit: unchanged text {unchanged}/{bound}; "
            f"identity admissions {total}/{len(IDENTITY_POOLS) * bound}"
        )
        axis = (
            "docs"
            if pool in {"generate_docs", "review_docs", "refine_docs"}
            else "name"
        )
        stage_set = (
            f", sn.{axis}_stage = 'exhausted', sn.reviewer_comments_{axis} = $reason, "
            "sn.edit_status = CASE WHEN sn.edit_status = 'open' THEN 'exhausted' ELSE sn.edit_status END, "
            "sn.claim_token = null, sn.claimed_at = null"
            if exhausted
            else ""
        )
        written = list(
            transaction.run(
                f"""
            MATCH (sn:StandardName {{id: $id}})
            WHERE sn.claim_token = $token AND sn.claim_seq = $sequence
            SET sn.updated_at = datetime(){stage_set}
            CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(event:StandardNameChange {{
                id: $event_id, operation: $operation, from_name: $fingerprint,
                to_name: sn.id, origin: $pool, reason: $reason,
                run_id: sn.run_id, changed_at: datetime(), internal: true
            }})
            RETURN sn.id AS id
            """,
                id=item["id"],
                token=item.get("claim_token"),
                sequence=item.get("claim_seq"),
                event_id=f"pool-admission:{item['id']}:{item.get('claim_seq')}",
                operation="pool_exhausted" if exhausted else "pool_admission",
                fingerprint=fingerprint,
                pool=pool,
                reason=reason,
            )
        )
        if written and not exhausted:
            admitted.append(item)
    return admitted


def scoped_pending_counts(
    run_id: str, *, rotation_cap: int, min_score: float
) -> dict[str, int]:
    """Observe all pools after each completion so inline review drains docs."""
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.pools import (
        pool_admission_params,
        pool_admission_where,
    )

    calls = [
        f"CALL {{ MATCH (sn:StandardName) WHERE sn.run_id = $run_id AND ({pool_admission_where(pool, scoped_docs=True)}) RETURN count(sn) AS {pool} }}"
        for pool in IDENTITY_POOLS
    ]
    calls.append(
        "CALL { MATCH (source:StandardNameSource {run_id: $run_id, status: 'extracted'}) RETURN count(source) AS generate_name }"
    )
    with GraphClient() as graph:
        rows = graph.query(
            "\n".join(calls)
            + "\nRETURN "
            + ", ".join((*IDENTITY_POOLS, "generate_name")),
            run_id=run_id,
            **pool_admission_params(rotation_cap=rotation_cap, min_score=min_score),
        )
    if not rows:
        raise RuntimeError("Scoped pool observation returned no counts")
    return {key: int(rows[0][key]) for key in (*IDENTITY_POOLS, "generate_name")}


def exhaust_inline_docs(
    graph: Any, *, run_id: str, ids: list[str], reason: str
) -> list[str]:
    """Settle unaccepted documents after the scoped pipeline has stopped.

    A stopped name axis cannot make its pending document claimable. Exhaust
    that document with the stop reason as well; no caller sees a successful
    inline return carrying an unfinished description. Active foreign claims
    remain fenced and are reported by the caller's final state read.
    """
    rows = graph.query(
        """
        MATCH (sn:StandardName)
        WHERE sn.id IN $ids AND sn.run_id = $run_id
          AND NOT (coalesce(sn.docs_stage, '') IN ['accepted', 'exhausted'])
          AND sn.claim_token IS NULL AND sn.claimed_at IS NULL
        SET sn.docs_stage = 'exhausted', sn.reviewer_comments_docs = $reason,
            sn.edit_status = CASE WHEN sn.edit_status = 'open' THEN 'exhausted' ELSE sn.edit_status END,
            sn.updated_at = datetime()
        MERGE (event:StandardNameChange {id: 'inline-docs-stop:' + $run_id + ':' + sn.id})
        ON CREATE SET event.operation = 'pool_exhausted', event.to_name = sn.id,
                      event.origin = 'inline_review', event.reason = $reason,
                      event.run_id = $run_id, event.changed_at = datetime(), event.internal = true
        MERGE (sn)-[:HAS_INTERNAL_CHANGE]->(event)
        RETURN sn.id AS id
        """,
        ids=ids,
        run_id=run_id,
        reason=reason,
    )
    return [row["id"] for row in rows]
