"""Restore attempts a lockout charged while its generation produced nothing.

The pool ceiling is enforced when a name is claimed, so an attempt whose
provider refused the call, whose transport failed, or whose spending ceiling
refused the reservation still wrote an admission. A name that spends all three
admissions that way is closed to every later regeneration on the same
description and documentation, although none of its attempts produced
anything to review.

This module returns those admissions: it writes a ``pool_admission_returned``
event beside each charged admission that produced no candidate, and resets the
stage the exhaustion parked. It changes no stored name, description or
documentation text. The operation is a plan (dry run) by default and is
manifest-bound on apply; ``undo`` removes the return events the record names
and restores the stages it recorded.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from iter_codex.standard_names.defaults import DEFAULT_ORPHAN_SWEEP_TIMEOUT_S
from iter_codex.standard_names.pool_limits import (
    PROVIDER_REFUSAL,
    SPENDING_CEILING,
    TRANSPORT_FAILURE,
    UNPRODUCED_ENDINGS,
    admission_limit,
)

DOCS_GENERATION_POOLS = ("generate_docs", "refine_docs")
DOCS_POOLS = ("generate_docs", "review_docs", "refine_docs")

#: Stage an exhaustion parked, and the stage that admission needs, per pool.
_RESUME_STAGE = {
    "generate_docs": "pending",
    "refine_docs": "reviewed",
}


def _seq(event_id: str) -> str:
    return event_id.rsplit(":", 1)[-1]


def active_standard_name_writers(graph: Any) -> dict[str, Any]:
    """Live standard-name writers, judged from durable claims.

    A claim older than the orphan-sweep window is not a writer: the sweep
    would have reclaimed it, so treating it as one would refuse forever after
    a crash.

    The check fails closed. Both statements are aggregations, so a healthy
    read always returns exactly one row; an empty result or a row without its
    count means the read did not complete, and the answer to "is anyone else
    writing?" is then unknown rather than no. An unknown answer refuses, the
    same as a live claim does, because a restore that runs beside an
    unobserved writer is the state this check exists to prevent.
    """
    rows = list(
        graph.query(
            """
            MATCH (sn:StandardName)
            WHERE sn.claim_token IS NOT NULL
              AND sn.claimed_at IS NOT NULL
              AND sn.claimed_at >
                  datetime() - duration({seconds: $ttl})
            RETURN count(sn) AS identities,
                   collect(sn.id)[..10] AS sample
            """,
            ttl=int(DEFAULT_ORPHAN_SWEEP_TIMEOUT_S),
        )
    )
    sources = list(
        graph.query(
            """
            MATCH (source:StandardNameSource)
            WHERE source.claim_token IS NOT NULL
              AND source.claimed_at IS NOT NULL
              AND source.claimed_at >
                  datetime() - duration({seconds: $ttl})
            RETURN count(source) AS sources,
                   collect(source.id)[..10] AS sample
            """,
            ttl=int(DEFAULT_ORPHAN_SWEEP_TIMEOUT_S),
        )
    )
    unreadable = [
        label
        for label, result, key in (
            ("identities", rows, "identities"),
            ("sources", sources, "sources"),
        )
        if not result or result[0].get(key) is None
    ]
    if unreadable:
        return {
            "active_identities": None,
            "active_sources": None,
            "sample": [],
            "readable": False,
            "unreadable": unreadable,
            "refused": True,
            "reason": "the writer check could not read "
            + " and ".join(unreadable)
            + ", so live writers are unknown",
        }
    identities = int(rows[0]["identities"])
    source_count = int(sources[0]["sources"])
    return {
        "active_identities": identities,
        "active_sources": source_count,
        "sample": list(rows[0]["sample"] if rows else [])
        + list(sources[0]["sample"] if sources else []),
        "readable": True,
        "unreadable": [],
        "refused": identities > 0 or source_count > 0,
    }


def docs_pool_claimable(graph: Any) -> dict[str, int]:
    """Count what the documentation pools' own admission query can claim."""
    from iter_codex.standard_names.pools import (
        pool_admission_params,
        pool_admission_where,
    )

    calls = [
        "CALL { MATCH (sn:StandardName) WHERE ("
        + pool_admission_where(pool)
        + f") RETURN count(sn) AS {pool} }}"
        for pool in DOCS_POOLS
    ]
    rows = list(
        graph.query(
            "\n".join(calls) + "\nRETURN " + ", ".join(DOCS_POOLS),
            **pool_admission_params(rotation_cap=admission_limit()),
        )
    )
    if not rows or any(rows[0].get(pool) is None for pool in DOCS_POOLS):
        # The three subqueries aggregate, so a complete read returns one row
        # with all three counts. Anything less is an unreadable count, and
        # reporting zero there would read as "no name can be claimed".
        raise RuntimeError(
            "the documentation pools' admission query returned no counts"
        )
    counts = {pool: int(rows[0][pool]) for pool in DOCS_POOLS}
    counts["total"] = sum(counts.values())
    return counts


_SCAN_QUERY = """
MATCH (sn:StandardName)
WHERE sn.docs_stage = $exhausted
OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(event:StandardNameChange)
WHERE event.operation IN ['pool_admission', 'pool_admission_returned',
                          'pool_exhausted', 'provider_attempt',
                          'provider_receipt', 'provider_refusal']
WITH sn, [x IN collect(DISTINCT event) WHERE x IS NOT NULL] AS events
RETURN sn.id AS id,
       sn.run_id AS run_id,
       sn.generate_docs_count AS generate_docs_count,
       sn.refine_docs_count AS refine_docs_count,
       sn.docs_chain_length AS docs_chain_length,
       [x IN events | {
           id: x.id, operation: x.operation, origin: x.origin,
           from_name: x.from_name, run_id: x.run_id,
           at: x.changed_at.epochMillis
       }] AS events
"""


def _plan_for_name(row: dict[str, Any]) -> dict[str, Any] | None:
    """Decide which admissions of one exhausted name produced nothing.

    The instrument is the provider record the attempt left, which carries the
    run that made it. Every model call writes a ``provider_attempt`` before it
    is made and a ``provider_receipt`` once the provider answers, so the events
    between an admission and the next admission of the same name say what that
    attempt got: a receipt means a candidate came back, a refusal with no
    receipt means the provider refused, an attempt with neither means the
    transport failed, and no attempt at all means the spending ceiling stopped
    the worker before it called. Only the first of those produced a candidate.

    The windows are sequential because one worker holds a name until it is
    done with it, so a receipt that arrives late is attributed to the attempt
    that made the call rather than to the one claimed after it.
    """
    sn_id = row["id"]
    run_id = row.get("run_id")
    in_scope = sorted(
        (
            e
            for e in (row.get("events") or [])
            if (e.get("run_id") or "") == (run_id or "")
        ),
        key=lambda e: e.get("at") or 0,
    )
    returned = {
        _seq(e["id"])
        for e in in_scope
        if e.get("operation") == "pool_admission_returned"
    }
    boundaries = [
        index
        for index, e in enumerate(in_scope)
        if e.get("operation")
        in ("pool_admission", "pool_admission_returned", "pool_exhausted")
    ]
    counters = {
        "generate_docs": int(row.get("generate_docs_count") or 0),
        "refine_docs": int(row.get("refine_docs_count") or 0),
    }
    chain = int(row.get("docs_chain_length") or 0)

    pools: dict[str, Any] = {}
    restore: list[dict[str, Any]] = []
    for pool in DOCS_GENERATION_POOLS:
        charged = 0
        produced = 0
        unproduced: list[dict[str, Any]] = []
        ending_counts = dict.fromkeys(UNPRODUCED_ENDINGS, 0)
        for index, event in enumerate(in_scope):
            if event.get("operation") != "pool_admission":
                continue
            if event.get("origin") != pool or _seq(event["id"]) in returned:
                continue
            charged += 1
            end = next((b for b in boundaries if b > index), len(in_scope))
            window = in_scope[index + 1 : end]
            if any(w.get("operation") == "provider_receipt" for w in window):
                produced += 1
                continue
            if any(w.get("operation") == "provider_refusal" for w in window):
                ending = PROVIDER_REFUSAL
            elif any(w.get("operation") == "provider_attempt" for w in window):
                ending = TRANSPORT_FAILURE
            else:
                ending = SPENDING_CEILING
            ending_counts[ending] += 1
            unproduced.append({"event": event, "ending": ending})
        if not charged:
            continue
        blocked = None
        if pool == "refine_docs" and chain >= admission_limit():
            # Refinement is additionally gated on the landed-docs chain, so
            # returning its admissions would change nothing the pool could
            # claim. Such a name stays closed and is recorded separately.
            blocked = "docs chain at its rotation cap"
        exhausted_marker = any(
            e.get("operation") == "pool_exhausted" and e.get("origin") == pool
            for e in in_scope
        )
        # The stage is reset only for the pool that parked it. A name can hold
        # admissions from a pool that never recorded the exhaustion, and
        # returning those would leave the name open at a stage nothing closed.
        ambiguous_pool = bool(unproduced) and not exhausted_marker
        pools[pool] = {
            "charged": charged,
            "produced": produced,
            "unproduced": len(unproduced),
            "unproduced_endings": ending_counts,
            "lifetime_candidates": counters[pool],
            "exhausted_marker": exhausted_marker,
            "ambiguous": ambiguous_pool,
            "blocked": blocked,
        }
        if blocked is None and not ambiguous_pool:
            for entry in unproduced:
                event = entry["event"]
                restore.append(
                    {
                        "sn_id": sn_id,
                        "pool": pool,
                        "admission_id": event["id"],
                        "ending": entry["ending"],
                        "returned_id": "pool-admission-returned:"
                        + event["id"].split(":", 1)[1],
                    }
                )

    if not pools:
        return None

    charged_total = sum(p["charged"] for p in pools.values())
    produced_total = sum(p["produced"] for p in pools.values())
    resumed_pools = {e["pool"] for e in restore}
    if "generate_docs" in resumed_pools:
        resume_stage = _RESUME_STAGE["generate_docs"]
    elif "refine_docs" in resumed_pools:
        resume_stage = _RESUME_STAGE["refine_docs"]
    else:
        resume_stage = None

    ambiguous = any(p["ambiguous"] for p in pools.values())
    reason = None
    if not restore:
        if ambiguous:
            reason = "the pool holding the attempts is not the one that closed the name"
        elif any(p["blocked"] for p in pools.values()):
            reason = next(p["blocked"] for p in pools.values() if p["blocked"])
        elif produced_total:
            reason = "every charged attempt produced a candidate for review"
        else:
            reason = "no unproduced attempt remains to return"
    if not restore:
        resume_stage = None

    return {
        "id": sn_id,
        "pools": pools,
        "charged": charged_total,
        "produced": produced_total,
        "restored": len(restore),
        "ambiguous": ambiguous,
        "reason": reason,
        "events": restore,
        "resume_stage": resume_stage,
    }


def plan_restore(graph: Any) -> dict[str, Any]:
    """Build the full plan without writing anything."""
    writers = active_standard_name_writers(graph)
    claimable_before = docs_pool_claimable(graph)
    rows = [dict(r) for r in graph.query(_SCAN_QUERY, exhausted="exhausted")]
    decisions = []
    for row in rows:
        decision = _plan_for_name(row)
        if decision is not None:
            decisions.append(decision)

    restored = [d for d in decisions if d["restored"]]
    closed = [
        {"id": d["id"], "pools": d["pools"], "produced": d["produced"]}
        for d in decisions
        if not d["restored"] and not d["ambiguous"] and d["produced"] > 0
    ]
    unrecoverable = [
        {"id": d["id"], "pools": d["pools"], "reason": d["reason"]}
        for d in decisions
        if not d["restored"]
        and not d["ambiguous"]
        and d["produced"] == 0
        and d["reason"]
    ]
    ambiguous = [
        {"id": d["id"], "pools": d["pools"], "reason": d["reason"]}
        for d in decisions
        if d["ambiguous"]
    ]
    return {
        "schema": "iter-codex.unproduced-admission-restore-plan",
        "scope": {
            "pools": list(DOCS_GENERATION_POOLS),
            "population": "names whose docs_stage is exhausted",
        },
        "writer_check": writers,
        "refused": writers["refused"],
        "names_exhausted": len(rows),
        "names_scanned": len(decisions),
        "names_restored": len(restored),
        "names_closed_with_produced_attempts": closed,
        "names_closed_without_recovery": unrecoverable,
        "names_ambiguous": ambiguous,
        "admissions_charged": sum(d["charged"] for d in restored),
        "admissions_restored": sum(d["restored"] for d in restored),
        "names": [
            {
                "id": d["id"],
                "pools": d["pools"],
                "charged": d["charged"],
                "produced": d["produced"],
                "restored": d["restored"],
                "resume_stage": d["resume_stage"],
            }
            for d in restored
        ],
        "events": [e for d in restored for e in d["events"]],
        "stage_resets": [
            {
                "id": d["id"],
                "from": "exhausted",
                "to": d["resume_stage"],
            }
            for d in restored
        ],
        "docs_pool_claimable_before": claimable_before,
    }


def plan_sha256(plan: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


_WRITE_RETURNS = """
UNWIND $rows AS row
MATCH (sn:StandardName {id: row.sn_id})
MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(adm:StandardNameChange
                                     {id: row.admission_id})
WHERE adm.operation = 'pool_admission'
OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(existing:StandardNameChange
                                             {id: row.returned_id})
WITH sn, adm, row, existing
WHERE existing IS NULL
CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(ret:StandardNameChange {
    id: row.returned_id, operation: 'pool_admission_returned',
    from_name: adm.from_name, to_name: sn.id, origin: row.pool,
    reason: $reason + ' (' + coalesce(row.ending, 'unrecorded') + ')',
    run_id: adm.run_id, changed_at: datetime(),
    internal: true
})
RETURN ret.id AS id
"""

_RESET_STAGES = """
UNWIND $rows AS row
MATCH (sn:StandardName {id: row.id})
WHERE sn.docs_stage = $exhausted
WITH sn, row,
     sn.reviewer_comments_docs AS prior_comments,
     sn.edit_status AS prior_edit_status
SET sn.docs_stage = row.to,
    sn.reviewer_comments_docs = null,
    sn.updated_at = datetime(),
    sn.edit_status = CASE WHEN sn.edit_status = $exhausted
                          THEN null ELSE sn.edit_status END
RETURN sn.id AS id,
       prior_comments AS reviewer_comments_docs_before,
       prior_edit_status AS edit_status_before
"""

_DROP_RETURNS = """
UNWIND $ids AS id
MATCH (ret:StandardNameChange {id: id})
WHERE ret.operation = 'pool_admission_returned'
DETACH DELETE ret
RETURN id
"""

_RESTORE_STAGES = """
UNWIND $rows AS row
MATCH (sn:StandardName {id: row.id})
WHERE sn.docs_stage = row.from
SET sn.docs_stage = row.to,
    sn.reviewer_comments_docs = CASE WHEN row.has_prior
                                     THEN row.reviewer_comments_docs
                                     ELSE sn.reviewer_comments_docs END,
    sn.edit_status = CASE WHEN row.has_prior
                          THEN row.edit_status
                          ELSE sn.edit_status END,
    sn.updated_at = datetime()
RETURN sn.id AS id
"""


def _text_digests(graph: Any, names: list[str]) -> dict[str, str]:
    rows = list(
        graph.query(
            """
            UNWIND $names AS id
            MATCH (sn:StandardName {id: id})
            RETURN sn.id AS id,
                   coalesce(sn.description, '') AS description,
                   coalesce(sn.documentation, '') AS documentation
            """,
            names=names,
        )
    )
    return {
        row["id"]: hashlib.sha256(
            json.dumps(
                [row["description"], row["documentation"]],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        for row in rows
    }


def apply_restore(
    graph: Any,
    plan: dict[str, Any],
    *,
    dry_run: bool,
    manifest_sha256: str | None,
) -> dict[str, Any]:
    """Write (or dry-run) the plan, returning the record for the run."""
    expected = plan_sha256(plan)
    if plan["refused"]:
        writers = plan["writer_check"]
        if not writers.get("readable", True):
            raise ValueError(
                f"{writers.get('reason')}: refusing to restore attempts while "
                "another writer may be active"
            )
        raise ValueError(
            "an active standard-name writer holds "
            f"{writers['active_identities']} identity claim(s) "
            f"and {writers['active_sources']} source claim(s): "
            "refusing to restore attempts under a live writer"
        )
    if not dry_run:
        if manifest_sha256 is None:
            raise ValueError("--apply requires --manifest-sha256")
        if manifest_sha256 != expected:
            raise ValueError(
                "the dry-run manifest no longer matches the graph: "
                f"expected {manifest_sha256}, planned {expected}"
            )

    names = [entry["id"] for entry in plan["names"]]
    before = _text_digests(graph, names)
    record = {
        "schema": "iter-codex.unproduced-admission-restore",
        "generated_at": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "applied": False,
        "manifest_sha256": expected,
        **{k: v for k, v in plan.items() if k != "events"},
    }
    # A dry run writes nothing, so only the before-read exists to report. The
    # text is compared by reading it again after a write, and there is no after
    # read here; saying "unchanged" from one reading would be a claim about a
    # write that did not happen.
    if not plan["events"]:
        record["docs_pool_claimable_after"] = plan["docs_pool_claimable_before"]
        record["returned_event_ids"] = []
        record["text_digests_read"] = len(before)
        return record

    if dry_run:
        record["docs_pool_claimable_after"] = None
        record["returned_event_ids"] = [e["returned_id"] for e in plan["events"]]
        record["text_digests_read"] = len(before)
        return record

    written = list(
        graph.query(
            _WRITE_RETURNS,
            rows=plan["events"],
            reason="unproduced admission restored",
        )
    )
    reset = list(
        graph.query(
            _RESET_STAGES,
            rows=plan["stage_resets"],
            exhausted="exhausted",
        )
    )
    prior = {row["id"]: row for row in reset}
    stage_resets = [
        {
            **entry,
            "prior_captured": entry["id"] in prior,
            "reviewer_comments_docs_before": prior.get(entry["id"], {}).get(
                "reviewer_comments_docs_before"
            ),
            "edit_status_before": prior.get(entry["id"], {}).get("edit_status_before"),
        }
        for entry in plan["stage_resets"]
    ]
    after = _text_digests(graph, names)
    changed = [name for name in names if before.get(name) != after.get(name)]
    record.update(
        {
            "applied": True,
            "returned_event_ids": [row["id"] for row in written],
            "stage_resets": stage_resets,
            "stages_reset": len(reset),
            "text_checked": len(names),
            "text_unchanged": len(names) - len(changed),
            "text_changed": changed,
            "docs_pool_claimable_after": docs_pool_claimable(graph),
        }
    )
    return record


def undo_restore(graph: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Remove the return events a record names and restore its stages."""
    ids = list(record.get("returned_event_ids") or [])
    deleted = list(graph.query(_DROP_RETURNS, ids=ids)) if ids else []
    stages = [
        {
            "id": entry["id"],
            "from": entry["to"],
            "to": entry["from"],
            "has_prior": bool(entry.get("prior_captured")),
            "reviewer_comments_docs": entry.get("reviewer_comments_docs_before"),
            "edit_status": entry.get("edit_status_before"),
        }
        for entry in record.get("stage_resets") or []
        if entry.get("to")
    ]
    restored = list(graph.query(_RESTORE_STAGES, rows=stages)) if stages else []
    return {
        "schema": "iter-codex.unproduced-admission-restore-undo",
        "deleted_return_events": len(deleted),
        "stages_restored": len(restored),
        "docs_pool_claimable": docs_pool_claimable(graph),
    }
