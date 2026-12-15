"""Durable admission ceilings for StandardName worker pools.

Each unchanged name/document pair can enter a pool at most three times. All
six pools together admit one identity at most eighteen times in its edit
scope, even if a processor keeps changing text. Internal change events make
both counts survive worker restarts; the claim transaction owns their lock.

An attempt that returns no candidate for review is not charged. The claim
transaction still writes the admission event, because the ceiling must be
enforced before a processor runs, but an attempt that ends in a provider
refusal, a transport failure, or an exhausted spending ceiling writes a
``pool_admission_returned`` event beside it, and the counting query discounts
a returned admission. The return is a compensating event rather than a
deletion, so the operation can be undone and every counted attempt keeps its
record.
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

#: Pools whose attempt produces the candidate another pool then judges.
#: A review admission buys a verdict, not a candidate, so an unfunded or
#: refused cycle inside a quorum is not by itself an attempt that produced
#: nothing and the pools below are the ones a return applies to.
GENERATION_POOLS = frozenset({"refine_name", "generate_docs", "refine_docs"})

#: The three endings of an attempt that returned no candidate for review.
PROVIDER_REFUSAL = "provider_refusal"
TRANSPORT_FAILURE = "transport_failure"
SPENDING_CEILING = "spending_ceiling"
UNPRODUCED_ENDINGS = (PROVIDER_REFUSAL, TRANSPORT_FAILURE, SPENDING_CEILING)


def unproduced_attempt_ending(exc: BaseException) -> str | None:
    """Name why *exc* left the attempt with nothing to review, or ``None``.

    ``ProviderBudgetExhausted`` is the provider refusing the call against the
    account's own limit, so the whole batch of claims it interrupts returns
    nothing. A local ``BudgetExceeded`` (or any refusal by the run's budget
    manager to reserve) is this run's spending ceiling.
    A structured call that failed before any provider response received
    nothing at all, which is a transport failure; one that failed *after* a
    provider answered returned an answer, so it is not one of these endings
    and stays charged.
    """
    from iter_codex.discovery.base.llm import (
        LLMStructuredCallError,
        ProviderBudgetExhausted,
    )
    from iter_codex.standard_names.budget import BudgetExceeded, BudgetExposureUnknown

    if isinstance(exc, ProviderBudgetExhausted):
        return PROVIDER_REFUSAL
    if isinstance(exc, BudgetExceeded | BudgetExposureUnknown):
        return SPENDING_CEILING
    if isinstance(exc, LLMStructuredCallError):
        return TRANSPORT_FAILURE if exc.response_count <= 0 else None
    if isinstance(exc, ConnectionError | TimeoutError):
        return TRANSPORT_FAILURE
    return None


_RETURN_UNPRODUCED_ADMISSION = """
MATCH (sn:StandardName {id: $id})
WHERE sn.claim_token IS NOT NULL AND sn.claim_seq IS NOT NULL
WITH sn, 'pool-admission:' + sn.id + ':' + toString(sn.claim_seq)
     AS admission_id,
     'pool-admission-returned:' + sn.id + ':' + toString(sn.claim_seq)
     AS returned_id
OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(adm:StandardNameChange
                                             {id: admission_id})
WITH sn, adm, returned_id
WHERE adm IS NOT NULL AND adm.operation = 'pool_admission'
OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(existing:StandardNameChange
                                             {id: returned_id})
WITH sn, adm, returned_id, existing
WHERE existing IS NULL
CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(ret:StandardNameChange {
    id: returned_id, operation: 'pool_admission_returned',
    from_name: adm.from_name, to_name: sn.id, origin: $pool,
    reason: $reason, run_id: adm.run_id, changed_at: datetime(),
    internal: true
})
RETURN ret.id AS id
"""


def return_unproduced_admission(
    *,
    sn_id: str,
    pool: str,
    ending: str,
    graph: Any = None,
) -> bool:
    """Give back the admission the live claim charged, for an unproduced ending.

    Fenced on the claim the admission was written under: ``sn.claim_token``
    must still be held and ``sn.claim_seq`` names the exact admission event.
    A claim released before this runs leaves the admission in place, because
    the row no longer proves which attempt came back empty.
    """
    if pool not in GENERATION_POOLS:
        raise ValueError(f"Pool {pool!r} charges no generation attempt")
    if ending not in UNPRODUCED_ENDINGS:
        raise ValueError(f"Unknown unproduced ending: {ending!r}")
    reason = f"{pool} unproduced attempt: {ending}"
    query = _RETURN_UNPRODUCED_ADMISSION
    args = {"id": sn_id, "pool": pool, "reason": reason}
    if graph is not None:
        rows = list(graph.query(query, **args))
    else:
        from iter_codex.graph.client import GraphClient

        with GraphClient() as gc:
            rows = list(gc.query(query, **args))
    return bool(rows)


def return_unproduced_attempt(
    *,
    sn_id: str,
    pool: str,
    exc: BaseException,
    graph: Any = None,
) -> str | None:
    """Classify *exc* and return the charge when it names an unproduced ending.

    Returns the ending that was returned, or ``None`` when the exception is
    not one of the three or the pool does not charge a generation attempt.
    Never raises: a bookkeeping return must not cost an item its failure path.
    """
    ending = unproduced_attempt_ending(exc)
    if ending is None or pool not in GENERATION_POOLS:
        return None
    try:
        returned = return_unproduced_admission(
            sn_id=sn_id, pool=pool, ending=ending, graph=graph
        )
    except Exception:  # noqa: BLE001 — a return is best effort
        import logging

        logging.getLogger(__name__).debug(
            "could not return the unproduced %s admission for %s",
            pool,
            sn_id,
            exc_info=True,
        )
        return None
    return ending if returned else None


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
            WHERE event.operation IN ['pool_admission',
                                      'pool_admission_returned']
            WITH sn, [e IN collect(DISTINCT event) WHERE e IS NOT NULL] AS events
            WITH sn,
                 [e IN events WHERE e.operation = 'pool_admission'] AS charged,
                 [e IN events WHERE e.operation = 'pool_admission_returned']
                     AS returned
            // A returned admission bought no attempt that returned a
            // candidate, so it is discounted from both ceilings. The attempt
            // number is the last id segment, which both events carry.
            WITH sn,
                 [e IN charged
                  WHERE NOT any(r IN returned
                                WHERE last(split(r.id, ':'))
                                      = last(split(e.id, ':')))] AS remaining
            RETURN size([e IN remaining
                         WHERE coalesce(e.run_id, '') = coalesce(sn.run_id, '')])
                       AS total,
                   size([e IN remaining
                         WHERE e.origin = $pool
                           AND e.from_name = $fingerprint]) AS unchanged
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
