"""The ``sn edit`` engine — steered proposals ride the SN pipeline.

``iter-codex sn edit <sn>`` lets a human or agent attach a proposal to a
``StandardName`` that rides the normal generate → review → score pipeline
instead of hand-editing graph text directly. Four modes:

- **hint** — a steering direction is injected into generate/refine prompts;
  the pipeline still composes the candidate.  Re-enters at ``generate``.
- **rename** — a full replacement name skips generation and rides straight
  into name review.  Re-enters at ``review_name``.
- **docs** — full replacement documentation skips generation and rides
  straight into docs review.  Re-enters at ``review_docs``.
- **kind** — an exact in-place structural repair derived from the unchanged
  identity, validated through ISN, previewed before an explicit apply, and
  recorded without changing already-reviewed wording or lifecycle stages.

Locked decisions (see the SN edit-engine plan):

- Edit-steering fields are scalar properties on ``StandardName`` (see
  ``iter_codex.graph.models``: ``EditMode``, ``EditOrigin``, ``EditStatus``,
  ``EditScope``).
- Review receives ONLY the edit reason (intent) — never the proposal
  pre-approved. The reviewer still independently scores the candidate.
- A shared-base leaf edit (renaming a segment a leaf's siblings also carry)
  blocks.  It is never promoted automatically to a structural parent; a
  parent-scoped edit must be requested and reviewed explicitly.
- Cascade descendants never individually re-enter LLM review — the ROOT
  rename is the reviewed decision; descendants follow atomically once it is
  accepted (see :func:`iter_codex.standard_names.graph_ops
  .persist_reviewed_name` and :func:`iter_codex.standard_names.cascade
  .cascade_descendants_of`).

Validation-parity call graph (edit entry → accepted, gate by gate)
------------------------------------------------------------------
Every edit-origin artifact clears exactly the gates a pipeline-generated
name clears — there is no privileged accept path:

- **rename** — ``apply_edit`` → ``_apply_rename``:
  1. ISN grammar round-trip on the literal requested name
     (``cascade.isn_round_trip_ok``) — same round-trip the validate gate
     and the cascade apply run; a grammar-invalid name is refused up front.
  2. id-collision check against the live graph.
  3. shared-base / sibling desync guard (no leaf-to-parent promotion).
  4. ``persist_refined_name`` mints the ``drafted`` successor, then
     ``_stamp_successor_validation`` runs the FULL name-admission gate
     (:func:`iter_codex.standard_names.workers.validate_name_candidate`:
     grammar round-trip + ISN Pydantic/semantic/structural/canonical/
     description layers + post-generation audits) and stamps
     ``validation_status``.  A
     quarantined successor is skipped with a 0.0 review by the review
     worker and can never reach ``accepted`` — identical to a quarantined
     pipeline candidate.
  5. name review (``review_name`` pool → ``persist_reviewed_name``) scores
     it; ``score >= min_score`` accepts.
  6. on acceptance of a ``family``/``subtree`` rename, the descendant
     cascade is preflighted (round-trip + uniqueness of every descendant
     id) BEFORE the acceptance commits; any conflict refuses the
     acceptance (``name_stage`` stays ``reviewed``) and renames nothing.
- **docs** — ``apply_edit`` → ``_apply_docs``: ``name_stage='accepted'``,
  and the docs axis must not be held by a docs worker — ``docs_stage`` in
  ``pending`` / ``accepted`` / ``exhausted`` is admitted, ``drafted``,
  ``reviewed`` and ``refining`` are refused.  The race protection is the
  edit's own claim (``docs_stage`` → ``refining`` under a fresh claim
  token), which excludes every docs-pool writer.  Then
  ``protection.filter_protected`` (catalog-edit docs require
  ``--override-edits``), then ``persist_refined_docs`` → the ``review_docs``
  pool scores the replacement — the same docs gate a pipeline docs
  candidate rides.
- **hint** — ``apply_edit`` → ``_apply_hint``: resets the producing
  sources / docs so the name is REGENERATED through the ``generate_name`` /
  ``generate_docs`` pools; it therefore rides the pipeline's own gates by
  construction (nothing edit-specific to validate).

``--scope family`` never widens a leaf edit through ``HAS_PARENT``.  Grammar
ancestry groups structural forms but does not prove that their sources share
an owner, representation, or repair intent.  Cascade-bearing parent edits are
reviewed only when the parent itself is the explicit target.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from imas_standard_names.grammar import parser as _isn_parser
from neo4j.time import DateTime

from iter_codex.discovery.base.claims import retry_on_deadlock
from iter_codex.graph.client import GraphClient
from iter_codex.graph.models import EditMode, EditOrigin, EditScope, EditStatus
from iter_codex.standard_names.cascade import (
    isn_round_trip_ok as _isn_round_trip_ok,
    parent_segment_of_child,
    rename_cascade,
)
from iter_codex.standard_names.graph_store.graph_docs_persistence import (
    persist_refined_docs,
    reset_standard_name_docs,
)
from iter_codex.standard_names.graph_store.graph_foundation import (
    refined_from_cycle_guard_cypher,
)
from iter_codex.standard_names.graph_store.graph_refinement import persist_refined_name
from iter_codex.standard_names.kind_derivation import derive_kind

#: name_stage values eligible for a direct rename (superseded is handled
#: separately: eligible only when it has no successor; the stages below the
#: review entry point are handled by :func:`_stranded_rename_refusal`).
_RENAME_ELIGIBLE_STAGES = frozenset({"accepted", "reviewed", "exhausted", "drafted"})

#: name_stage values that sit below the review entry stage. A name resting
#: here has either not been minted yet or has been re-staged by a reseed.
_UNMINTED_NAME_STAGES = frozenset({"", "pending"})

#: StandardNameSource statuses whose composition has already been consumed —
#: the generate pool claims 'extracted' sources only, so a name produced
#: exclusively by sources in this set is never re-minted.
_LIVE_SOURCE_STATUSES = frozenset({"composed", "attached"})

_ENTRY_BY_MODE = {"rename": "review_name", "docs": "review_docs", "hint": "generate"}


_LINEAGE_REMOVAL_PREFLIGHT_QUERY = """
// REFINED_FROM_REMOVAL_PREFLIGHT
OPTIONAL MATCH (successor:StandardName {id: $successor_id})
OPTIONAL MATCH (predecessor:StandardName {id: $predecessor_id})
RETURN successor IS NOT NULL AS successor_exists,
       predecessor IS NOT NULL AS predecessor_exists,
       predecessor.name_stage AS predecessor_stage,
       COUNT { (successor)-[:REFINED_FROM]->(predecessor) } AS directed_edges,
       COUNT { (predecessor)-[:REFINED_FROM]->(successor) } AS reverse_edges,
       COUNT {
         (other:StandardName)-[:REFINED_FROM]->(predecessor)
         WHERE other <> successor
       } AS remaining_inbound,
       COUNT { (predecessor)-[:REFINED_FROM]->(:StandardName) }
         AS remaining_outbound
"""

_LINEAGE_REMOVAL_QUERY = """
// REMOVE_ONE_REFINED_FROM_RELATIONSHIP
MATCH (successor:StandardName {id: $successor_id}),
      (predecessor:StandardName {id: $predecessor_id})
MATCH (successor)-[lineage:REFINED_FROM]->(predecessor)
WITH successor, predecessor, collect(lineage) AS lineages,
     COUNT {
       (other:StandardName)-[:REFINED_FROM]->(predecessor)
       WHERE other <> successor
     } AS remaining_inbound,
     COUNT { (predecessor)-[:REFINED_FROM]->(:StandardName) }
       AS remaining_outbound
WHERE size(lineages) = 1
  AND (
    coalesce(predecessor.name_stage, '') <> 'superseded'
    OR remaining_inbound > 0
  )
WITH successor, predecessor, head(lineages) AS lineage,
     remaining_inbound, remaining_outbound
DELETE lineage
CREATE (change:StandardNameChange {
  id: $change_id,
  from_name: $predecessor_id,
  to_name: $successor_id,
  operation: 'remove_refined_from_relationship',
  reason: $reason,
  origin: 'lineage_adjudication',
  changed_at: datetime($changed_at),
  internal: true
})
MERGE (successor)-[:HAS_INTERNAL_CHANGE]->(change)
MERGE (predecessor)-[:HAS_INTERNAL_CHANGE]->(change)
RETURN change.id AS change_id,
       remaining_inbound,
       remaining_outbound
"""

_SOURCE_BACKING_REMOVAL_PREFLIGHT_QUERY = """
// FROM_DD_PATH_REMOVAL_PREFLIGHT
OPTIONAL MATCH (source:StandardNameSource {id: $source_id})
OPTIONAL MATCH (dd_path:IMASNode {id: $dd_path})
RETURN source IS NOT NULL AS source_exists,
       dd_path IS NOT NULL AS dd_path_exists,
       source.claim_token AS claim_token,
       source.claimed_at AS claimed_at,
       COUNT { (source)-[:FROM_DD_PATH]->(dd_path) } AS directed_edges,
       COUNT { (source)-[:FROM_DD_PATH]->(:IMASNode) } AS backing_count
"""

_SOURCE_BACKING_REMOVAL_QUERY = """
// REMOVE_ONE_FROM_DD_PATH_RELATIONSHIP
MATCH (source:StandardNameSource {id: $source_id}),
      (dd_path:IMASNode {id: $dd_path})
WHERE source.claim_token IS NULL
  AND source.claimed_at IS NULL
MATCH (source)-[backing:FROM_DD_PATH]->(dd_path)
WITH source, dd_path, collect(backing) AS backings,
     COUNT { (source)-[:FROM_DD_PATH]->(:IMASNode) } AS backing_count
WHERE size(backings) = 1
  AND backing_count > 1
OPTIONAL MATCH (source)-[:PRODUCED_NAME]->(owner:StandardName)
WITH source, dd_path, head(backings) AS backing, backing_count,
     collect(DISTINCT owner) AS owners
DELETE backing
CREATE (change:StandardNameChange {
  id: $change_id,
  from_name: $source_id,
  to_name: $dd_path,
  operation: 'remove_source_dd_path_backing',
  reason: $reason,
  origin: 'source_backing_adjudication',
  changed_at: datetime($changed_at),
  internal: true
})
FOREACH (owner IN owners |
  MERGE (owner)-[:HAS_INTERNAL_CHANGE]->(change)
)
RETURN change.id AS change_id,
       backing_count - 1 AS remaining_backings
"""


def remove_refined_from_relationship(
    successor_id: str,
    predecessor_id: str,
    *,
    reason: str,
    gc: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove one directed successor-to-predecessor lineage relationship.

    ``REFINED_FROM`` points from the newer identity to the identity it
    superseded. Removing one is an operator judgement, so a non-empty reason is
    required and the applied change is recorded as a ``StandardNameChange``.

    A superseded predecessor must retain at least one incoming successor edge
    after the requested deletion. Its outgoing predecessor lineage is measured
    too, but cannot substitute for a successor: without an incoming edge the
    superseded identity cannot resolve forward. A live predecessor needs no
    successor and may therefore lose its last incoming lineage edge.

    Returns ``{"ok": bool, ...}``; a refusal never writes.
    """
    successor_id = (successor_id or "").strip()
    predecessor_id = (predecessor_id or "").strip()
    reason = (reason or "").strip()
    if not successor_id or not predecessor_id:
        return {"ok": False, "reason": "both successor and predecessor are required"}
    if successor_id == predecessor_id:
        return {"ok": False, "reason": "successor and predecessor are the same name"}
    if not reason:
        raise ValueError("a non-empty lineage-removal reason is required")

    own = gc is None
    client: Any = GraphClient() if own else gc
    try:
        rows = list(
            client.query(
                _LINEAGE_REMOVAL_PREFLIGHT_QUERY,
                successor_id=successor_id,
                predecessor_id=predecessor_id,
            )
        )
        row = rows[0] if rows else {}
        missing = [
            name
            for name, exists in (
                (successor_id, row.get("successor_exists")),
                (predecessor_id, row.get("predecessor_exists")),
            )
            if not exists
        ]
        if missing:
            return {
                "ok": False,
                "reason": "standard-name endpoint(s) not found: " + ", ".join(missing),
            }

        directed_edges = int(row.get("directed_edges") or 0)
        direction = f"{successor_id!r} -[:REFINED_FROM]-> {predecessor_id!r}"
        if directed_edges == 0:
            reverse = ""
            if int(row.get("reverse_edges") or 0):
                reverse = (
                    f"; the reverse direction {predecessor_id!r} "
                    f"-[:REFINED_FROM]-> {successor_id!r} exists"
                )
            return {
                "ok": False,
                "reason": f"no REFINED_FROM relationship exists in checked direction {direction}{reverse}",
            }
        if directed_edges != 1:
            return {
                "ok": False,
                "reason": (
                    f"checked direction {direction} has {directed_edges} relationships; "
                    "exactly one is required"
                ),
            }

        remaining_inbound = int(row.get("remaining_inbound") or 0)
        remaining_outbound = int(row.get("remaining_outbound") or 0)
        predecessor_stage = row.get("predecessor_stage")
        if predecessor_stage == "superseded" and remaining_inbound == 0:
            return {
                "ok": False,
                "reason": (
                    f"removing {direction} would strand superseded predecessor "
                    f"{predecessor_id!r}: 0 remaining incoming successor edges "
                    f"and {remaining_outbound} remaining outgoing predecessor edges"
                ),
            }

        result = {
            "ok": True,
            "successor_id": successor_id,
            "predecessor_id": predecessor_id,
            "direction": direction,
            "predecessor_stage": predecessor_stage,
            "remaining_inbound": remaining_inbound,
            "remaining_outbound": remaining_outbound,
            "dry_run": dry_run,
        }
        if dry_run:
            return result

        change_id = f"sn-change:{uuid.uuid4()}"
        changed_at = datetime.now(UTC).isoformat()
        applied = list(
            client.query(
                _LINEAGE_REMOVAL_QUERY,
                successor_id=successor_id,
                predecessor_id=predecessor_id,
                change_id=change_id,
                reason=reason,
                changed_at=changed_at,
            )
        )
        if not applied:
            return {
                "ok": False,
                "reason": (
                    f"lineage changed before removal of {direction}; no relationship "
                    "or ledger record was written"
                ),
            }
        return {**result, "change_id": change_id}
    finally:
        if own:
            client.close()


def remove_source_dd_path_backing(
    source_id: str,
    dd_path: str,
    *,
    reason: str,
    gc: Any | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove one directed source-to-DD-path backing relationship.

    ``FROM_DD_PATH`` points from a ``StandardNameSource`` to the ``IMASNode``
    it represents. Removing a backing is an operator judgement, so a non-empty
    reason is required and the applied change is recorded as a
    ``StandardNameChange`` against every StandardName produced by the source.

    The source must retain at least one DD-path backing, and an active source
    claim prevents the removal from racing composition work. Returns
    ``{"ok": bool, ...}``; a refusal never writes.
    """
    source_id = (source_id or "").strip()
    dd_path = (dd_path or "").strip()
    reason = (reason or "").strip()
    if not source_id or not dd_path:
        return {"ok": False, "reason": "both source and DD path are required"}
    if not reason:
        raise ValueError("a non-empty source-backing-removal reason is required")

    own = gc is None
    client: Any = GraphClient() if own else gc
    try:
        rows = list(
            client.query(
                _SOURCE_BACKING_REMOVAL_PREFLIGHT_QUERY,
                source_id=source_id,
                dd_path=dd_path,
            )
        )
        row = rows[0] if rows else {}
        if not row.get("source_exists"):
            return {
                "ok": False,
                "reason": f"standard-name source not found: {source_id}",
            }
        if not row.get("dd_path_exists"):
            return {"ok": False, "reason": f"DD path not found: {dd_path}"}
        if row.get("claim_token") is not None or row.get("claimed_at") is not None:
            return {"ok": False, "reason": f"source {source_id!r} is actively claimed"}

        directed_edges = int(row.get("directed_edges") or 0)
        direction = f"{source_id!r} -[:FROM_DD_PATH]-> {dd_path!r}"
        if directed_edges == 0:
            return {
                "ok": False,
                "reason": (
                    "no FROM_DD_PATH relationship exists in checked direction "
                    f"{direction}"
                ),
            }
        if directed_edges != 1:
            return {
                "ok": False,
                "reason": (
                    f"checked direction {direction} has {directed_edges} relationships; "
                    "exactly one is required"
                ),
            }

        backing_count = int(row.get("backing_count") or 0)
        remaining_backings = backing_count - 1
        if remaining_backings < 1:
            return {
                "ok": False,
                "reason": (
                    f"removing {direction} would leave source {source_id!r} "
                    "with zero DD-path backings"
                ),
            }

        result = {
            "ok": True,
            "source_id": source_id,
            "dd_path": dd_path,
            "direction": direction,
            "backing_count": backing_count,
            "remaining_backings": remaining_backings,
            "dry_run": dry_run,
        }
        if dry_run:
            return result

        change_id = f"sn-change:{uuid.uuid4()}"
        changed_at = datetime.now(UTC).isoformat()
        applied = list(
            client.query(
                _SOURCE_BACKING_REMOVAL_QUERY,
                source_id=source_id,
                dd_path=dd_path,
                change_id=change_id,
                reason=reason,
                changed_at=changed_at,
            )
        )
        if not applied:
            return {
                "ok": False,
                "reason": (
                    f"source backing changed before removal of {direction}; no "
                    "relationship or ledger record was written"
                ),
            }
        return {
            **result,
            "change_id": change_id,
            "remaining_backings": int(applied[0]["remaining_backings"]),
        }
    finally:
        if own:
            client.close()


@dataclass(frozen=True)
class EditPlan:
    """Outcome of an :func:`apply_edit` invocation.

    Attributes
    ----------
    target:
        The StandardName id the edit was requested against (the id the
        caller passed in — for a family-scoped leaf rename this may differ
        from the node actually re-entering the pipeline; see ``actions``).
    mode:
        ``"hint" | "rename" | "docs"``.
    axis:
        ``"name" | "docs" | "both"``.
    scope:
        ``"only_self" | "family" | "subtree"``.
    entry:
        Pipeline stage the edit re-enters at: ``"generate" | "review_name"
        | "review_docs"``.
    successor:
        The new drafted StandardName id (rename mode only — a new node
        identity). ``None`` for docs/hint modes (same-id, in-place) or when
        blocked/dry-run.
    cascade_deferred:
        ``[{"from": ..., "to": ...}]`` descendant renames the root rename
        implies (subtree / family scope only). This is a *deferred* plan, not
        an outcome: nothing here is written when the edit is applied. The
        descendants keep their current ids until the successor reaches
        ``accepted``, at which point the acceptance hook re-walks the live
        subtree and applies the cascade in one transaction. A root that never
        reaches ``accepted`` leaves every entry here unperformed. Populated
        identically in ``dry_run``, which is why it must never be surfaced as
        completed work.
    blocked:
        Human-readable refusal reason, or ``None`` if the edit is valid.
    actions:
        Human-readable action lines — drives ``--dry-run`` CLI output.
    applied:
        ``False`` for ``dry_run`` or ``blocked`` outcomes.
    run_id:
        The ``sn-edit-<UTC timestamp>`` scope stamp written onto the touched
        SN (rename mode: the drafted successor; docs/hint modes: the
        target). Lets an operator run a surgical pool rotation over just
        this edit (``sn run --scope-run-id <id>``) instead of opening the
        whole backlog. ``None`` for ``dry_run`` or ``blocked`` outcomes —
        nothing was stamped.
    """

    target: str
    mode: str
    axis: str
    scope: str
    entry: str
    successor: str | None
    cascade_deferred: list[dict[str, str]] = field(default_factory=list)
    blocked: str | None = None
    actions: list[str] = field(default_factory=list)
    applied: bool = False
    run_id: str | None = None


@dataclass(frozen=True)
class InlineReviewResult:
    """Per-successor outcome of an inline review (:func:`run_inline_review`).

    Attributes
    ----------
    id:
        StandardName id the review scored.
    name_stage / docs_stage:
        Final lifecycle stage after the scoped review rotation
        (``accepted`` / ``reviewed`` / ``exhausted`` / …).
    edit_status:
        Edit lifecycle after review (``applied`` when accepted, ``exhausted``
        when the refine cap was reached below threshold, ``open`` when still
        mid-rotation — see :class:`iter_codex.graph.models.EditStatus`).
    reviewer_score_name / reviewer_score_docs:
        The winning reviewer score on the relevant axis, or ``None`` if the
        axis was not scored.
    accepted:
        ``True`` iff the relevant axis reached ``accepted`` — the gate was
        cleared with no privileged path. A below-threshold or exhausted
        successor reports ``accepted=False``; the score is the signal.
    """

    id: str
    name_stage: str | None
    docs_stage: str | None
    edit_status: str | None
    reviewer_score_name: float | None
    reviewer_score_docs: float | None
    accepted: bool


@dataclass(frozen=True)
class InlineReviewOutcome:
    """Result of running the review pipeline inline after ``sn edit`` staging.

    Attributes
    ----------
    ran:
        ``False`` when there was nothing to review (the edit did not apply,
        was blocked, or carries no scope stamp) — the caller staged only.
    run_id:
        The ``sn-edit-<ts>`` scope the review claimed against.
    cost:
        LLM spend (USD) of the inline review, from the run's authoritative
        ledger.
    stop_reason:
        Why the scoped run stopped (``no_eligible_work`` on a clean drain,
        ``budget_exhausted`` if the cost cap bound it, …).
    results:
        One :class:`InlineReviewResult` per touched successor (rename: the
        successor + any cascade descendants; docs/hint: the target).
    """

    ran: bool
    run_id: str | None
    cost: float
    stop_reason: str | None
    results: list[InlineReviewResult] = field(default_factory=list)

    @property
    def all_accepted(self) -> bool:
        """``True`` iff the review ran and every touched successor landed."""
        return self.ran and bool(self.results) and all(r.accepted for r in self.results)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _new_run_id() -> str:
    """A fresh ``sn-edit-<UTC compact timestamp>`` scope stamp.

    Passed to ``sn run --scope-run-id`` to restrict pool claims to exactly
    the SN(s) this edit touched.
    """
    return f"sn-edit-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def _base_token(name: str) -> str | None:
    """The ISN grammar's physical base token for *name*, or ``None`` if it
    fails to parse (treated conservatively by callers — "cannot prove the
    base is unchanged")."""
    try:
        return _isn_parser.parse(name).ir.base.token
    except Exception:
        return None


# Public export so sibling modules use a public name; the private spelling
# stays the implementation and remains the patch point in tests.
base_token = _base_token


def _grammar_segment_props(name: str) -> dict[str, str]:
    """Parsed ISN segment properties for a grammar-valid name.

    Stamped on a rename successor so the review gate scores grammar from
    the actual registered decomposition instead of reverse-engineering the
    vocabulary — a reviewer guessing at unregistered base tokens is part of
    the revert-to-original pull this tool exists to neutralize.
    """
    props: dict[str, str] = {}
    try:
        ir = _isn_parser.parse(name).ir
    except Exception:
        return props
    if ir.base is not None:
        props["physical_base"] = ir.base.token
    if ir.locus is not None:
        props["geometry"] = ir.locus.token
    try:
        from imas_standard_names import __version__ as _isn_version

        props["grammar_parse_version"] = _isn_version
    except Exception:
        pass
    return props


def _stamp_successor_validation(
    gc: GraphClient, successor: str, root_row: dict[str, Any]
) -> None:
    """Run the pipeline name-admission gate on a rename successor and stamp it.

    Overwrites the provisional ``validation_status`` persist_refined_name
    seeds so an edit-origin name is judged by exactly the gate a
    pipeline-generated candidate passes (grammar round-trip, ISN Pydantic /
    semantic / structural / canonical / description layers, post-generation
    audits).  A
    quarantined result cannot reach ``accepted`` — the name-review claim
    predicate requires ``validation_status='valid'``, so a quarantined name is
    never claimed for review and never scored.
    """
    from iter_codex.standard_names.worker_tasks.worker_compose_and_validate import (
        validate_name_candidate,
    )

    entry = {
        "id": successor,
        "kind": root_row.get("kind") or "scalar",
        "unit": root_row.get("unit"),
        "description": root_row.get("description") or "",
        "physics_domain": root_row.get("physics_domain"),
        "cocos_transformation_type": root_row.get("cocos_transformation_type"),
        # The row is the target's own fetch, which reads its producers from the
        # edges: the copied list is not on it. Hand the gate the provenance the
        # name really has, so a rename successor clears the same DD-provenance
        # audit a pipeline candidate clears instead of clearing it with none.
        "source_paths": _producing_source_ids(root_row),
    }
    issues, _summary, status = validate_name_candidate(entry)
    gc.query(
        """
        // EDIT_STAMP_VALIDATION
        MATCH (sn:StandardName {id: $id})
        SET sn.validation_status = $status,
            sn.validation_issues = $issues,
            sn.validated_at = datetime(),
            sn.updated_at = datetime()
        """,
        id=successor,
        status=status,
        issues=issues,
    )


def _stranded_rename_refusal(
    sn_id: str, stage: str | None, row: dict[str, Any]
) -> str | None:
    """Refusal text for a rename whose root sits outside the eligible stages.

    Returns ``None`` when the rename is admitted. Exactly one class of
    ineligible stage is admitted: a *stranded* name — one resting below the
    review entry stage that no pool can ever move, and whose identity is
    nonetheless real. Such a name has no other repair vehicle:

    * the generate pool claims ``StandardNameSource`` at ``status='extracted'``,
      so a name whose sources are all composed/attached is never re-minted;
    * the review pool claims ``name_stage='drafted'``, so nothing lifts it;
    * ``reconcile_reviewable_name_stage`` lifts only ``validation_status='valid'``
      names, and a quarantined name is excluded from the review claim anyway,
      so advancing one to 'drafted' would simply re-strand it there.

    The conditions below each hold back a name whose repair is something other
    than a rename:

    no ``name_stage`` at all
        The refine hand-off compare-and-sets the predecessor on its concrete
        stage, so a bare node cannot be handed off; it has to be minted first.
    ``has_successor``
        A refine already converged this name onto a successor; the successor
        carries the concept forward and is the node to edit. This generalises
        the superseded-with-successor guard to a name whose stage label was
        reset out from under it by a reseed.
    ``origin='derived'``
        A structural parent is named by the grammar peel, and the enrich-parents
        pool lifts it out of 'pending'; it is not renamed by hand.
    no live source
        Nothing produced this name, so there is no identity to rename.
    no description
        The name was never composed. Steering generation with a hint is the
        repair; renaming an empty placeholder only mints a second empty one.
    """
    if (stage or "") not in _UNMINTED_NAME_STAGES:
        return (
            f"{sn_id!r} has name_stage={stage!r} — not eligible for rename "
            "(must be accepted/reviewed/exhausted/drafted, or superseded with "
            "no successor)"
        )
    if not stage:
        return (
            f"{sn_id!r} carries no name_stage — not eligible for rename (the "
            "refine hand-off compares against a concrete predecessor stage, so "
            "a bare node has to be minted before it can be renamed)"
        )
    if row.get("has_successor"):
        return (
            f"{sn_id!r} rests at name_stage={stage!r} but a successor was "
            "already refined from it — edit the successor instead"
        )
    if (row.get("origin") or "") == "derived":
        return (
            f"{sn_id!r} is a derived structural parent at name_stage={stage!r} "
            "— not eligible for rename (its name follows from the grammar peel "
            "over its children)"
        )
    if not row.get("has_live_source"):
        return (
            f"{sn_id!r} has name_stage={stage!r} and no live source — not "
            "eligible for rename (nothing produced this name, so there is no "
            "identity to rename)"
        )
    if not (row.get("description") or "").strip():
        return (
            f"{sn_id!r} has name_stage={stage!r} and no description — not "
            "eligible for rename (it was never composed; steer generation with "
            "a hint instead)"
        )
    return None


def _blocked(
    target: str,
    mode: str,
    axis: str,
    scope: str,
    message: str,
    *,
    extra_actions: list[str] | None = None,
) -> EditPlan:
    actions = list(extra_actions or []) + [message]
    return EditPlan(
        target=target,
        mode=mode,
        axis=axis,
        scope=scope,
        entry=_ENTRY_BY_MODE[mode],
        successor=None,
        cascade_deferred=[],
        blocked=message,
        actions=actions,
        applied=False,
    )


def _fetch_target(gc: GraphClient, sn_id: str) -> dict[str, Any] | None:
    """Fetch the fields ``apply_edit`` needs to validate + persist an edit."""
    rows = gc.query(
        """
        // EDIT_FETCH_TARGET
        MATCH (sn:StandardName {id: $id})
        OPTIONAL MATCH (succ:StandardName)-[:REFINED_FROM]->(sn)
        WITH sn, succ IS NOT NULL AS has_successor
        RETURN sn.name_stage AS name_stage,
               sn.docs_stage AS docs_stage,
               sn.description AS description,
               sn.documentation AS documentation,
               sn.docs_model AS docs_model,
               sn.docs_generated_at AS docs_generated_at,
               sn.kind AS kind,
               sn.unit AS unit,
               sn.physics_domain AS physics_domain,
               sn.origin AS origin,
               sn.tags AS tags,
               coalesce(sn.chain_length, 0) AS chain_length,
               has_successor,
               EXISTS { MATCH (:StandardName)-[:HAS_PARENT]->(sn) } AS has_children,
               EXISTS {
                 MATCH (src:StandardNameSource)-[:PRODUCED_NAME]->(sn)
                 WHERE coalesce(src.source_type, '') <> 'derived'
                   AND coalesce(src.status, '') IN $live_source_statuses
               } AS has_live_source,
               [(src:StandardNameSource)-[:PRODUCED_NAME]->(sn) | src.id]
                 AS producing_source_ids
        """,
        live_source_statuses=sorted(_LIVE_SOURCE_STATUSES),
        id=sn_id,
    )
    if not rows:
        return None
    return dict(rows[0])


def _stamp_edit_fields(
    gc: GraphClient,
    sn_id: str,
    *,
    edit_mode: str,
    name_hint: str | None,
    docs_hint: str | None,
    edit_reason: str,
    edit_origin: str,
    edit_scope: str,
    edit_status: str,
    run_id: str,
) -> None:
    gc.query(
        """
        // EDIT_STAMP_FIELDS
        MATCH (sn:StandardName {id: $id})
        SET sn.edit_mode         = $edit_mode,
            sn.name_hint         = $name_hint,
            sn.docs_hint         = $docs_hint,
            sn.edit_reason       = $edit_reason,
            sn.edit_origin       = $edit_origin,
            sn.edit_scope        = $edit_scope,
            sn.edit_status       = $edit_status,
            sn.edit_requested_at = $edit_requested_at,
            sn.run_id            = $run_id,
            // A name-steering edit is new information: the evidence that
            // further refinement is futile was gathered without it, so the
            // rotation budget and its diagnosis are refunded. A docs-only
            // edit says nothing about the name axis and leaves both alone.
            sn.refine_attempts = CASE WHEN $name_hint IS NULL
                                      THEN sn.refine_attempts ELSE 0 END,
            sn.refine_stop_reason = CASE WHEN $name_hint IS NULL
                                         THEN sn.refine_stop_reason ELSE null END,
            sn.refine_stopped_at = CASE WHEN $name_hint IS NULL
                                        THEN sn.refine_stopped_at ELSE null END,
            sn.refine_collision_name = CASE
                WHEN $name_hint IS NULL
                THEN sn.refine_collision_name ELSE null END,
            sn.updated_at = datetime()
        """,
        id=sn_id,
        edit_mode=edit_mode,
        name_hint=name_hint,
        docs_hint=docs_hint,
        edit_reason=edit_reason,
        edit_origin=edit_origin,
        edit_scope=edit_scope,
        edit_status=edit_status,
        edit_requested_at=_now_iso(),
        run_id=run_id,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def apply_edit(
    *,
    target: str,
    hint: str | None = None,
    rename: str | None = None,
    docs: str | None = None,
    reason: str,
    axis: str | None = None,
    scope: str | None = None,
    origin: str = "human",
    override_edits: bool = False,
    include_accepted: bool = False,
    refine: bool = True,
    dry_run: bool = False,
    gc: GraphClient | None = None,
) -> EditPlan:
    """Attach a steered edit proposal to a StandardName.

    Exactly one of ``hint``/``rename``/``docs`` selects the mode. ``reason``
    is mandatory (injected into the review gate to neutralise the
    reviewer's revert-to-original pull). Raises :class:`ValueError` for
    malformed calls (wrong argument combination, missing reason, invalid
    axis/scope/origin); returns an :class:`EditPlan` with ``blocked`` set
    for runtime graph-state refusals (unknown target, ineligible stage,
    shared-base desync, cascade conflicts).

    ``override_edits`` / ``include_accepted`` (rename mode, family/subtree
    scope only) are the operator's opt-in to let the descendant cascade
    rename descendants that are catalog-edited (``origin='catalog_edit'``)
    or committed (``name_stage='accepted'``) respectively. Both default to
    ``False`` — without them, such descendants surface as cascade conflicts
    in the dry-run plan and block the edit rather than being silently
    clobbered. The recorded values are re-read at acceptance time so the
    post-review cascade reproduces exactly the operator's choice.

    ``refine`` (default ``True``) declares whether the attached proposal may
    be automatically refined (its wording rewritten) if review scores it
    below threshold. ``sn approve`` attaches human-approved catalog wording
    with ``refine=False`` so the proposal is stamped ``edit_refine=false`` —
    a durable review-only marker recording that the wording must be scored
    as-is and never silently mutated. It does not alter the attach itself;
    the approval caller enforces the accept-or-quarantine outcome.
    """
    provided = [
        name
        for name, val in (("hint", hint), ("rename", rename), ("docs", docs))
        if val
    ]
    if len(provided) != 1:
        raise ValueError(
            "apply_edit requires exactly one of hint, rename, or docs "
            f"(got: {provided or 'none'})"
        )
    mode = provided[0]

    if not reason or not reason.strip():
        raise ValueError("apply_edit requires a non-empty reason")

    if origin not in (EditOrigin.human.value, EditOrigin.agent.value):
        raise ValueError(f"origin must be 'human' or 'agent', got {origin!r}")

    if mode == "rename":
        axis = "name"
    elif mode == "docs":
        axis = "docs"
    else:  # hint
        if axis is None:
            axis = "name"
        if axis not in ("name", "docs", "both"):
            raise ValueError(f"axis={axis!r} invalid for hint mode (name|docs|both)")

    if scope is not None and scope not in (
        EditScope.only_self.value,
        EditScope.family.value,
        EditScope.subtree.value,
    ):
        raise ValueError(f"scope={scope!r} invalid (only_self|family|subtree)")

    owns_gc = gc is None
    if gc is None:
        gc = GraphClient()
    try:
        target_row = _fetch_target(gc, target)
        if target_row is None:
            return _blocked(
                target,
                mode,
                axis,
                scope or EditScope.only_self.value,
                f"target StandardName {target!r} not found",
            )

        is_parent = bool(target_row.get("has_children"))
        if scope is None:
            scope = EditScope.subtree.value if is_parent else EditScope.only_self.value

        if mode == "rename":
            plan = _apply_rename(
                gc,
                target=target,
                target_row=target_row,
                new_name=rename,
                reason=reason,
                origin=origin,
                scope=scope,
                is_parent=is_parent,
                override_edits=override_edits,
                include_accepted=include_accepted,
                dry_run=dry_run,
            )
        elif mode == "docs":
            plan = _apply_docs(
                gc,
                target=target,
                target_row=target_row,
                new_docs=docs,
                reason=reason,
                origin=origin,
                scope=scope,
                override_edits=override_edits,
                dry_run=dry_run,
            )
        else:
            plan = _apply_hint(
                gc,
                target=target,
                target_row=target_row,
                hint=hint,
                axis=axis,
                reason=reason,
                origin=origin,
                scope=scope,
                dry_run=dry_run,
            )

        # Durable review-only marker: when the caller disables auto-refine
        # (``sn approve`` folding human-approved wording), stamp the touched
        # node so its provenance records that the wording must be scored
        # as-is and never silently rewritten.
        if not refine and plan.applied and plan.blocked is None:
            stamped = plan.successor or target
            gc.query(
                """
                // EDIT_STAMP_REVIEW_ONLY
                MATCH (sn:StandardName {id: $id})
                SET sn.edit_refine = false,
                    sn.updated_at = datetime()
                """,
                id=stamped,
            )
        return plan
    finally:
        if owns_gc:
            gc.close()


def _validate_kind_candidate(name: str, kind: str, unit: str | None) -> list[str]:
    """Return hard pinned-ISN findings for one proposed kind assignment."""
    try:
        from imas_standard_names.models import create_standard_name_entry
        from imas_standard_names.validation import run_semantic_checks

        from iter_codex.standard_names.kind_derivation import to_isn_kind

        candidate: dict[str, str] = {
            "name": name,
            "kind": to_isn_kind(kind),
        }
        if unit:
            candidate["unit"] = unit
        elif kind != "metadata":
            return [f"{kind} entry requires an authoritative unit"]
        entry = create_standard_name_entry(candidate, name_only=True)
        return [
            issue
            for issue in run_semantic_checks({name: entry})
            if " WARNING - " not in issue and " INFO - " not in issue
        ]
    except Exception as exc:  # ISN exposes parse and model-validation failures.
        return [str(exc)]


def reclassify_kind(
    name: str,
    kind: str,
    *,
    reason: str,
    override_edits: bool = False,
    apply: bool = False,
    gc: GraphClient | None = None,
) -> dict[str, Any]:
    """Repair one stored structural kind through a validated, audited CAS.

    Kind is mechanically derived from the unchanged identity, so callers may
    only request the value returned by :func:`derive_kind`. The default is a
    zero-write preview; ``apply=True`` is an explicit second step. Reviewed
    wording and lifecycle stages are preserved because neither changes, while
    catalog-owned fields retain the standard ``--override-edits`` protection.
    """
    from iter_codex.standard_names.protection import filter_protected

    name = (name or "").strip()
    requested_kind = (kind or "").strip()
    reason = (reason or "").strip()
    if not name:
        return {"ok": False, "reason": "a standard name is required"}
    if not reason:
        return {"ok": False, "reason": "--reason is mandatory for a kind repair"}

    derived_kind = derive_kind(name)
    if requested_kind != derived_kind:
        return {
            "ok": False,
            "reason": (
                f"requested kind {requested_kind!r} disagrees with "
                f"derive_kind({name!r})={derived_kind!r}"
            ),
        }

    owns_gc = gc is None
    if gc is None:
        gc = GraphClient()
    try:
        rows = list(
            gc.query(
                """
                // KIND_RECLASSIFY_FETCH
                MATCH (n:StandardName {id: $id})
                RETURN n.kind AS kind, n.unit AS unit, n.origin AS origin,
                       n.name_stage AS name_stage, n.docs_stage AS docs_stage,
                       n.validation_status AS validation_status
                """,
                id=name,
            )
        )
        if not rows:
            return {"ok": False, "reason": f"standard name {name!r} not found"}
        before = dict(rows[0])

        protected_names = (
            {name}
            if before.get("origin") == "catalog_edit"
            or before.get("name_stage") == "approved"
            else set()
        )
        filtered, skipped = filter_protected(
            [{"id": name, "kind": requested_kind}],
            override=override_edits,
            protected_names=protected_names,
        )
        if skipped or "kind" not in filtered[0]:
            return {
                "ok": False,
                "reason": (
                    f"{name!r} has a catalog-protected kind; pass "
                    "--override-edits to authorize this exact field repair"
                ),
            }

        hard_findings = _validate_kind_candidate(
            name, requested_kind, before.get("unit")
        )
        if hard_findings:
            return {
                "ok": False,
                "reason": "pinned ISN rejected the proposed kind: "
                + "; ".join(hard_findings),
                "hard_findings": hard_findings,
            }

        result: dict[str, Any] = {
            "ok": True,
            "name": name,
            "from_kind": before.get("kind"),
            "to_kind": requested_kind,
            "unit": before.get("unit"),
            "name_stage": before.get("name_stage"),
            "docs_stage": before.get("docs_stage"),
            "validation_status": before.get("validation_status"),
            "dry_run": not apply,
            "noop": before.get("kind") == requested_kind,
            "hard_findings": [],
        }
        if not apply or result["noop"]:
            return result

        change_id = f"sn-change:{uuid.uuid4()}"
        changed_at = _now_iso()
        run_id = "sn-edit-kind-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        applied_rows = list(
            gc.query(
                """
                // KIND_RECLASSIFY_APPLY
                MATCH (n:StandardName {id: $id})
                WHERE n.kind = $from_kind
                  AND (n.unit = $unit
                       OR (n.unit IS NULL AND $unit IS NULL))
                  AND (n.name_stage = $name_stage
                       OR (n.name_stage IS NULL AND $name_stage IS NULL))
                  AND (n.docs_stage = $docs_stage
                       OR (n.docs_stage IS NULL AND $docs_stage IS NULL))
                  AND (n.validation_status = $validation_status
                       OR (n.validation_status IS NULL
                           AND $validation_status IS NULL))
                SET n.kind = $to_kind,
                    n.updated_at = datetime()
                CREATE (change:StandardNameChange {
                  id: $change_id,
                  from_name: $id,
                  to_name: $id,
                  operation: 'reclassify_kind',
                  reason: $reason,
                  origin: 'catalog_edit',
                  run_id: $run_id,
                  changed_at: datetime($changed_at),
                  internal: true
                })
                MERGE (n)-[:HAS_INTERNAL_CHANGE]->(change)
                RETURN n.kind AS kind, n.unit AS unit,
                       n.name_stage AS name_stage, n.docs_stage AS docs_stage,
                       n.validation_status AS validation_status,
                       change.id AS change_id
                """,
                id=name,
                from_kind=before.get("kind"),
                to_kind=requested_kind,
                unit=before.get("unit"),
                name_stage=before.get("name_stage"),
                docs_stage=before.get("docs_stage"),
                validation_status=before.get("validation_status"),
                change_id=change_id,
                reason=reason,
                run_id=run_id,
                changed_at=changed_at,
            )
        )
        if len(applied_rows) != 1:
            return {
                "ok": False,
                "reason": "kind repair compare-and-set lost; graph state changed",
            }
        applied_row = dict(applied_rows[0])
        result.update(
            dry_run=False,
            change_id=applied_row["change_id"],
            unit=applied_row["unit"],
            name_stage=applied_row["name_stage"],
            docs_stage=applied_row["docs_stage"],
            validation_status=applied_row["validation_status"],
        )
        return result
    finally:
        if owns_gc:
            gc.close()


_FOLD_LIVE_STAGES = frozenset(
    {"pending", "drafted", "reviewed", "accepted", "approved", "refining"}
)
_FOLD_PREDECESSOR_STAGES = frozenset(
    {"pending", "drafted", "reviewed", "accepted", "exhausted"}
)
_FOLD_REASON = "fold parser-invalid duplicate into accepted authoritative identity"
_FOLD_RECEIPT_TYPE = "standard_name_identity_fold"
_FOLD_RECEIPT_SCHEMA = 1

_FOLD_SNAPSHOT_QUERY = """
// ATOMIC_FOLD_SNAPSHOT
MATCH (old:StandardName {id: $old_id}),
      (target:StandardName {id: $into_id})
CALL (old, target) {
  MATCH (source:StandardNameSource)
  WHERE source.produced_sn_id IN [old.id, target.id]
     OR EXISTS { (source)-[:PRODUCED_NAME]->(old) }
     OR EXISTS { (source)-[:PRODUCED_NAME]->(target) }
     OR EXISTS {
       MATCH (source)-[:FROM_DD_PATH|FROM_SIGNAL]->(backing)
       WHERE EXISTS { (backing)-[:HAS_STANDARD_NAME]->(old) }
          OR EXISTS { (backing)-[:HAS_STANDARD_NAME]->(target) }
     }
  OPTIONAL MATCH (scalar_target:StandardName {id: source.produced_sn_id})
  WITH source, scalar_target
  RETURN collect({
    id: source.id,
    element_id: elementId(source),
    labels: labels(source),
    properties: properties(source),
    scalar_target: CASE WHEN scalar_target IS NULL THEN null ELSE {
      element_id: elementId(scalar_target),
      labels: labels(scalar_target),
      properties: properties(scalar_target),
      target_id: scalar_target.id,
      target_stage: scalar_target.name_stage
    } END,
    bindings: [(source)-[binding:PRODUCED_NAME]->(bound:StandardName) | {
      element_id: elementId(binding),
      properties: properties(binding),
      target_element_id: elementId(bound),
      target_labels: labels(bound),
      target_properties: properties(bound),
      target_id: bound.id,
      target_stage: bound.name_stage
    }],
    backing_refs: [(source)-[owner:FROM_DD_PATH|FROM_SIGNAL]->(backing) | {
      element_id: elementId(owner),
      properties: properties(owner),
      type: type(owner),
      backing_element_id: elementId(backing),
      backing_id: backing.id
    }]
  }) AS sources
}
CALL (old, target) {
  MATCH (backing)
  WHERE (backing:IMASNode OR backing:FacilitySignal)
    AND (
      EXISTS { (backing)-[:HAS_STANDARD_NAME]->(old) }
      OR EXISTS { (backing)-[:HAS_STANDARD_NAME]->(target) }
      OR EXISTS {
        MATCH (source:StandardNameSource)
              -[:FROM_DD_PATH|FROM_SIGNAL]->(backing)
        WHERE source.produced_sn_id IN [old.id, target.id]
           OR EXISTS { (source)-[:PRODUCED_NAME]->(old) }
           OR EXISTS { (source)-[:PRODUCED_NAME]->(target) }
      }
    )
  RETURN collect({
    id: backing.id,
    element_id: elementId(backing),
    labels: labels(backing),
    properties: properties(backing),
    owners: [(owner:StandardNameSource)
             -[owner_link:FROM_DD_PATH|FROM_SIGNAL]->(backing) | {
      source_id: owner.id,
      source_element_id: elementId(owner),
      relationship_element_id: elementId(owner_link),
      relationship_properties: properties(owner_link),
      relationship_type: type(owner_link)
    }],
    projections: [(backing)-[projection:HAS_STANDARD_NAME]
                  ->(projected:StandardName) | {
      element_id: elementId(projection),
      properties: properties(projection),
      target_element_id: elementId(projected),
      target_labels: labels(projected),
      target_properties: properties(projected),
      target_id: projected.id,
      target_stage: projected.name_stage
    }],
    units: [(backing)-[unit_link:HAS_UNIT]->(unit:Unit) | {
      element_id: elementId(unit_link),
      properties: properties(unit_link),
      unit_element_id: elementId(unit),
      unit_labels: labels(unit),
      unit_id: unit.id,
      unit_properties: properties(unit)
    }]
  }) AS backings
}
CALL (old, target) {
  OPTIONAL MATCH (start)-[relationship]->(end)
  WHERE start = old OR start = target OR end = old OR end = target
  WITH relationship, start, end
  WHERE relationship IS NOT NULL
  RETURN collect(DISTINCT {
    element_id: elementId(relationship),
    type: type(relationship),
    start_element_id: elementId(startNode(relationship)),
    end_element_id: elementId(endNode(relationship)),
    start_id: start.id,
    end_id: end.id,
    start_labels: labels(start),
    end_labels: labels(end),
    other_element_id: CASE
      WHEN start = old OR start = target THEN elementId(end)
      ELSE elementId(start)
    END,
    properties: properties(relationship)
  }) AS relationships
}
CALL (old, target) {
  MATCH (review:StandardNameReview)
  WHERE review.standard_name_id IN [old.id, target.id]
     OR EXISTS { (old)-[:HAS_REVIEW]->(review) }
     OR EXISTS { (target)-[:HAS_REVIEW]->(review) }
  RETURN collect({
    element_id: elementId(review),
    labels: labels(review),
    properties: properties(review),
    owners: [(owner:StandardName)-[link:HAS_REVIEW]->(review) | {
      owner_id: owner.id,
      element_id: elementId(link),
      properties: properties(link)
    }]
  }) AS reviews
}
CALL (old, target) {
  OPTIONAL MATCH (owner:StandardName)-[link:DOCS_REVISION_OF]
                 ->(revision:DocsRevision)
  WHERE owner = old OR owner = target
  WITH link, revision
  WHERE link IS NOT NULL
  RETURN collect({
    element_id: elementId(revision),
    labels: labels(revision),
    properties: properties(revision),
    owners: [(owner:StandardName)-[owner_link:DOCS_REVISION_OF]->(revision) | {
      owner_id: owner.id,
      element_id: elementId(owner_link),
      properties: properties(owner_link)
    }]
  }) AS revisions
}
CALL (old, target) {
  OPTIONAL MATCH (owner:StandardName)-[link:HAS_INTERNAL_CHANGE]
                 ->(change:StandardNameChange)
  WHERE owner = old OR owner = target
  WITH link, change
  WHERE link IS NOT NULL
  RETURN collect(DISTINCT {
    element_id: elementId(change),
    labels: labels(change),
    properties: properties(change),
    owners: [(owner:StandardName)-[owner_link:HAS_INTERNAL_CHANGE]->(change) | {
      owner_id: owner.id,
      element_id: elementId(owner_link),
      properties: properties(owner_link)
    }]
  }) AS changes
}
WITH old, target, sources, backings, relationships, reviews, revisions, changes,
     [(old)-[link:HAS_UNIT]->(unit:Unit) | {
       element_id: elementId(link), properties: properties(link),
       unit_element_id: elementId(unit), unit_labels: labels(unit),
       unit_id: unit.id, unit_properties: properties(unit)
     }] AS old_units,
     [(target)-[link:HAS_UNIT]->(unit:Unit) | {
       element_id: elementId(link), properties: properties(link),
       unit_element_id: elementId(unit), unit_labels: labels(unit),
       unit_id: unit.id, unit_properties: properties(unit)
     }] AS target_units
RETURN elementId(old) AS old_element_id,
       elementId(target) AS target_element_id,
       labels(old) AS old_labels,
       labels(target) AS target_labels,
       properties(old) AS old_properties,
       properties(target) AS target_properties,
       EXISTS { (old)-[:REFINED_FROM*1..]->(target) } AS cycle,
       sources,
       backings,
       relationships,
       reviews,
       revisions,
       changes,
       old_units,
       target_units
"""

_FOLD_LOCK_QUERY = """
// ATOMIC_FOLD_LOCK
MATCH (participant)
WHERE elementId(participant) IN $element_ids AND participant.id IS NOT NULL
SET participant.id = participant.id
RETURN count(participant) AS locked
"""

_FOLD_EVENT_QUERY = """
// ATOMIC_FOLD_EVENT
MATCH (old:StandardName {id: $old_id}),
      (target:StandardName {id: $into_id})
WHERE elementId(old) = $old_element_id
  AND elementId(target) = $target_element_id
CREATE (change:StandardNameChange {
  id: $change_id,
  from_name: $old_id,
  to_name: $into_id,
  operation: 'fold_identity',
  reason: $receipt,
  origin: 'catalog_edit',
  run_id: $run_id,
  changed_at: datetime($changed_at),
  internal: true
})
MERGE (old)-[:HAS_INTERNAL_CHANGE]->(change)
MERGE (target)-[:HAS_INTERNAL_CHANGE]->(change)
RETURN change.id AS change_id
"""

_FOLD_SOURCE_MUTATION_QUERY = """
// ATOMIC_FOLD_MOVE_SOURCES
MATCH (target:StandardName {id: $into_id})
WHERE elementId(target) = $target_element_id
CALL (target) {
  UNWIND $sources AS expected
  MATCH (source:StandardNameSource {id: expected.id})
  WHERE elementId(source) = expected.element_id
  OPTIONAL MATCH (source)-[binding:PRODUCED_NAME]->(bound:StandardName)
  WHERE elementId(binding) IN expected.remove_binding_element_ids
  WITH source, target, collect(binding) AS bindings
  FOREACH (binding IN bindings | DELETE binding)
  CREATE (source)-[:PRODUCED_NAME]->(target)
  SET source.produced_sn_id = target.id
  RETURN count(DISTINCT source) AS sources_moved
}
CALL (target) {
  UNWIND $backings AS expected
  MATCH (backing)
  WHERE elementId(backing) = expected.element_id
  OPTIONAL MATCH (backing)-[projection:HAS_STANDARD_NAME]
                 ->(bound:StandardName)
  WHERE elementId(projection) IN expected.remove_projection_element_ids
  WITH backing, target, expected, collect(projection) AS projections
  FOREACH (projection IN projections | DELETE projection)
  CREATE (backing)-[:HAS_STANDARD_NAME]->(target)
  SET backing.standard_name_id = CASE
    WHEN expected.has_standard_name_id THEN target.id
    ELSE backing.standard_name_id
  END
  RETURN count(DISTINCT backing) AS projections_moved
}
RETURN sources_moved, projections_moved
"""

#: Both participants take their modification stamp from ``$changed_at`` — the
#: same instant the fold's ledger event carries — rather than from the
#: transaction clock. The postflight exact-state proof compares a readback with
#: an expectation computed before any write, so a stamp the expectation cannot
#: name would make the proof refuse every fold. One declared instant lets both
#: sides derive the same value.
_FOLD_NAME_MUTATION_QUERY = (
    """
// ATOMIC_FOLD_MUTATE_NAMES
MATCH (old:StandardName {id: $old_id}),
      (target:StandardName {id: $into_id})
WHERE elementId(old) = $old_element_id
  AND elementId(target) = $target_element_id
SET old.superseded_from_stage = $predecessor_stage,
    old.name_stage = 'superseded',
    old.claim_token = null,
    old.claimed_at = null,
    old.source_paths = [],
    old.edit_status = CASE
      WHEN old.edit_status = 'open' THEN 'applied'
      ELSE old.edit_status
    END,
    old.updated_at = datetime($changed_at),
    target.source_paths = $target_paths,
    // The surviving spelling keeps or takes the richer documentation (see
    // _fold_carries_source_documentation); the caller computes both values so
    // the receipt's expected post-state names exactly what this writes. A
    // non-carry fold passes the target's own values back, a no-op.
    target.documentation = $target_documentation,
    target.docs_stage = $target_docs_stage,
    target.name_stage = coalesce($target_revived_stage, target.name_stage),
    // A revived tombstone leaves the terminal catalog axis with its stage: a
    // live identity must not stay hidden behind the 'superseded' status that
    // export reads to drop superseded names. $target_revived_status is set by
    // the caller only for a target the snapshot read as a superseded
    // tombstone, so a non-revival fold writes back the unchanged value.
    target.status = coalesce($target_revived_status, target.status),
    target.updated_at = datetime($changed_at)
"""
    + "FOREACH (lineage_write IN [1] | "
    + refined_from_cycle_guard_cypher("target", "old")
    + """
MERGE (target)-[lineage_edge:REFINED_FROM]->(old)
ON CREATE SET lineage_edge.writer = 'edit.supersede_into',
              lineage_edge.created_at = datetime($changed_at))
RETURN old.name_stage AS old_stage,
       old.superseded_from_stage AS predecessor_stage,
       target.name_stage AS target_stage
"""
)

_FOLD_POSTFLIGHT_QUERY = _FOLD_SNAPSHOT_QUERY.replace(
    "// ATOMIC_FOLD_SNAPSHOT", "// ATOMIC_FOLD_POSTFLIGHT", 1
)


class _FoldTransactionQuery:
    """Expose a caller-owned Neo4j transaction to attachment guards."""

    def __init__(self, transaction: Any) -> None:
        self._transaction = transaction

    def query(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        return [dict(row) for row in self._transaction.run(cypher, **params)]


def _fold_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _fold_json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_fold_json_safe(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted((_fold_json_safe(item) for item in value), key=repr)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if hasattr(value, "iso_format"):
        return value.iso_format()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _fold_cas_value(value: Any, *, key: str = "") -> Any:
    """Encode graph state deterministically without erasing scalar types."""
    if isinstance(value, dict):
        return [
            "mapping",
            [
                [str(name), _fold_cas_value(item, key=str(name))]
                for name, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            ],
        ]
    if isinstance(value, list | tuple):
        items = [_fold_cas_value(item) for item in value]
        if key == "labels" or value and all(isinstance(item, dict) for item in value):
            items.sort(
                key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
            )
        return [type(value).__name__, items]
    if isinstance(value, set | frozenset):
        items = [_fold_cas_value(item) for item in value]
        items.sort(
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
        )
        return [type(value).__name__, items]
    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        return ["float", repr(value)]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    scalar_type = f"{type(value).__module__}.{type(value).__qualname__}"
    if hasattr(value, "iso_format"):
        return [scalar_type, value.iso_format()]
    if hasattr(value, "isoformat"):
        return [scalar_type, value.isoformat()]
    return [scalar_type, str(value)]


def _fold_cas_signature(value: Any) -> str:
    encoded = json.dumps(
        _fold_cas_value(value), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _fold_sort_key(value: Any) -> str:
    return json.dumps(_fold_json_safe(value), sort_keys=True, separators=(",", ":"))


def _fold_normalize(value: Any, *, key: str = "") -> Any:
    if isinstance(value, dict):
        return {
            str(name): _fold_normalize(item, key=str(name))
            for name, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, list | tuple):
        normalized = [_fold_normalize(item) for item in value]
        if (
            key == "labels"
            or normalized
            and all(isinstance(item, dict) for item in normalized)
        ):
            normalized.sort(key=_fold_sort_key)
        return normalized
    return _fold_json_safe(value)


def _fold_snapshot(
    transaction: Any,
    old: str,
    into: str,
    *,
    query: str = _FOLD_SNAPSHOT_QUERY,
) -> dict[str, Any] | None:
    rows = list(
        transaction.run(
            query,
            old_id=old,
            into_id=into,
            live_stages=sorted(_FOLD_LIVE_STAGES),
        )
    )
    if not rows:
        return None
    if len(rows) != 1:
        raise RuntimeError("fold identity pair is not unique")
    raw_snapshot = dict(rows[0])
    snapshot = _fold_normalize(raw_snapshot)
    snapshot["_cas_signature"] = _fold_cas_signature(raw_snapshot)
    snapshot["fold_events"] = [
        change
        for change in snapshot.get("changes") or []
        if (change.get("properties") or {}).get("operation") == "fold_identity"
        and (change.get("properties") or {}).get("from_name") == old
        and (change.get("properties") or {}).get("to_name") == into
    ]
    return snapshot


def _fold_binding_ids(source: dict[str, Any]) -> list[str]:
    return [
        binding["target_id"]
        for binding in source.get("bindings") or []
        if binding.get("target_id")
    ]


def _fold_backing_map(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        backing["element_id"]: backing
        for backing in snapshot.get("backings") or []
        if backing.get("element_id")
    }


def _fold_old_backings(
    snapshot: dict[str, Any], old_sources: list[dict[str, Any]], old: str
) -> list[dict[str, Any]]:
    referenced = {
        ref["backing_element_id"]
        for source in old_sources
        for ref in source.get("backing_refs") or []
        if ref.get("backing_element_id")
    }
    return [
        backing
        for backing in snapshot.get("backings") or []
        if backing.get("element_id") in referenced
        or old
        in {
            projection.get("target_id")
            for projection in backing.get("projections") or []
        }
    ]


def _fold_source_rows(snapshot: dict[str, Any], old: str) -> list[dict[str, Any]]:
    old_projected = {
        backing["element_id"]
        for backing in snapshot.get("backings") or []
        if old
        in {
            projection.get("target_id")
            for projection in backing.get("projections") or []
        }
    }
    return [
        source
        for source in snapshot.get("sources") or []
        if (source.get("properties") or {}).get("produced_sn_id") == old
        or old in _fold_binding_ids(source)
        or any(
            ref.get("backing_element_id") in old_projected
            for ref in source.get("backing_refs") or []
        )
    ]


def _fold_refusal(reason: str) -> dict[str, Any]:
    return {"ok": False, "reason": reason}


def _fold_unit_authority(
    properties: dict[str, Any], unit_edges: list[dict[str, Any]], label: str
) -> tuple[str | None, str | None]:
    if len(unit_edges) > 1:
        return None, f"{label} has multiple HAS_UNIT authorities"
    scalar = properties.get("unit")
    edge = unit_edges[0].get("unit_id") if unit_edges else None
    if scalar and edge:
        from iter_codex.units.dd_unit_exceptions import canonical_or_none

        scalar_canonical = canonical_or_none(str(scalar))
        edge_canonical = canonical_or_none(str(edge))
        agree = (
            scalar_canonical == edge_canonical
            if scalar_canonical is not None and edge_canonical is not None
            else str(scalar) == str(edge)
        )
        if not agree:
            return None, f"{label} scalar unit disagrees with HAS_UNIT authority"
    return (str(edge or scalar) if edge or scalar else None), None


def _derive_rename_unit(
    gc: GraphClient, sn_id: str, predecessor_unit: str | None
) -> str | None:
    """Return unanimous DD unit authority for a renamed successor.

    A rename changes the asserted quantity, so the predecessor's unit is not
    successor authority. Every DD source migrated by the rename is resolved
    through its backing node and cardinality-one ``HAS_UNIT`` edge. The rename
    refuses incomplete or conflicting DD authority rather than selecting one
    source arbitrarily. Names without DD sources retain their existing unit;
    their signal-derived unit policy is outside this DD-specific boundary.
    """
    rows = gc.query(
        """
        // EDIT_DERIVE_RENAME_UNIT
        MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->
              (:StandardName {id: $id})
        WHERE source.source_type = 'dd'
        OPTIONAL MATCH (source)-[:FROM_DD_PATH]->(node:IMASNode)
        OPTIONAL MATCH (node)-[:HAS_UNIT]->(unit:Unit)
        WITH source, node, collect(DISTINCT unit.id) AS relationship_units
        RETURN source.id AS source_id,
               node.id AS dd_path,
               node.unit AS dd_unit,
               relationship_units AS dd_relationship_units
        ORDER BY source.id, node.id
        """,
        id=sn_id,
    )
    if not rows:
        return predecessor_unit

    from iter_codex.units.dd_unit_exceptions import canonical_or_none

    authorities: list[tuple[str, str]] = []
    for row in rows:
        source_id = str(row.get("source_id") or "<unknown>")
        dd_path = row.get("dd_path")
        if not dd_path:
            raise ValueError(
                f"rename unit derivation refused: DD source {source_id!r} "
                "has no backing IMASNode"
            )
        unit, refusal = _fold_unit_authority(
            {"unit": row.get("dd_unit")},
            [{"unit_id": value} for value in (row.get("dd_relationship_units") or [])],
            f"DD source {source_id!r}",
        )
        if refusal:
            raise ValueError(f"rename unit derivation refused: {refusal}")
        if unit is None:
            raise ValueError(
                f"rename unit derivation refused: DD source {source_id!r} "
                "has no unit authority"
            )
        canonical = canonical_or_none(unit)
        authorities.append((canonical or f"raw:{unit}", unit))

    canonical_units = {canonical for canonical, _unit in authorities}
    if len(canonical_units) != 1:
        units = sorted({unit for _canonical, unit in authorities})
        raise ValueError(
            "rename unit derivation refused: DD source cohort disagrees on "
            f"unit authority: {units}"
        )
    return authorities[0][1]


def _producing_source_ids(target_row: dict[str, Any]) -> list[str]:
    """The source ids ``PRODUCED_NAME`` binds to a fetched target.

    The cohort travels on the target fetch rather than on a read of its own,
    because that fetch is the one observation taken before any write — the
    rename empties the predecessor's side, so a later read cannot recover what
    it held. The edge is the source of truth for what produced a standard
    name; the ``produced_sn_id`` scalar mirrors it and is not consulted, since
    a mirror that has drifted is part of what the comparison exists to expose.
    """
    return sorted(
        {
            str(source_id)
            for source_id in target_row.get("producing_source_ids") or ()
            if source_id
        }
    )


#: Marked readback of what ``PRODUCED_NAME`` binds to one name right now.
#: Used only after the rename has written, to compare the successor's holdings
#: against the cohort the target fetch recorded.
_BOUND_SOURCES_QUERY = """
// EDIT_FETCH_BOUND_SOURCE_IDS
MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn:StandardName {id: $id})
RETURN source.id AS source_id
"""


def _bound_source_ids(gc: GraphClient, sn_id: str) -> list[str]:
    """The source ids bound to ``sn_id`` by ``PRODUCED_NAME`` at read time."""
    rows = gc.query(_BOUND_SOURCES_QUERY, id=sn_id)
    return sorted({row["source_id"] for row in rows if row.get("source_id")})


#: Marked readback of which bound sources the current data dictionary no
#: longer realises. A source goes stale when the DD path it points at is
#: removed, and such a binding can never satisfy a migration's
#: compare-and-set, so a rename that carried it would refuse a rename that has
#: nothing wrong with it.
_STALE_SOURCE_IDS_QUERY = """
// EDIT_FETCH_STALE_SOURCE_IDS
MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn:StandardName {id: $id})
WHERE coalesce(source.status, '') = 'stale'
RETURN source.id AS source_id
"""


def _stale_source_ids(gc: GraphClient, sn_id: str) -> set[str]:
    """The stale bound sources of ``sn_id`` at read time."""
    rows = gc.query(_STALE_SOURCE_IDS_QUERY, id=sn_id)
    return {row["source_id"] for row in rows if row.get("source_id")}


def _carry_rename_sources(
    gc: GraphClient,
    *,
    old_name: str,
    new_name: str,
    expected_source_ids: list[str],
    reason: str,
    origin: str,
    run_id: str,
) -> str:
    """Prove the successor of a rename holds the predecessor's producers.

    A rename moves an identity, and the sources that produced the old
    spelling produce the new one — the quantity did not change, only what it
    is called. When that carriage does not happen the failure is silent in
    the worst possible way: the export excludes an unsourced name at the
    population boundary, so the data-dictionary paths it backs resolve to no
    standard name while the batch accounting still closes at zero residue.
    Nothing in the receipt says the quantity left the batch.

    So the rename asserts the postcondition instead of assuming it. Any
    predecessor binding the successor does not hold is carried with
    :func:`retarget_standard_name_sources` — the one sanctioned mechanism,
    which moves the edge, its scalar mirror, the upstream
    ``HAS_STANDARD_NAME`` projection and both names' ``source_paths`` under a
    compare-and-set. A binding is never written by hand: the edge is the
    source of truth and the scalar is derived from it, which is how the
    mirror rotted the last time the two were written independently.

    A shortfall that survives the carry raises, because a rename that
    reports success while a data-dictionary path produces no standard name is
    worse than one that refuses: the refusal is repairable and the silent
    success is only found by an export weeks later. Dual binding raises for
    the same reason in the other direction — one source feeding two live
    names is its own defect, so the predecessor must claim none of them.

    Returns the receipt line describing what was carried.

    A binding whose data-dictionary path has been removed carries a stale
    status and can never satisfy a migration's compare-and-set. It is not
    carried and does not count as a shortfall: it stays recorded against the
    predecessor it produced, with the status that says its path is gone, and
    the receipt names it so the reader of the live name knows what the
    dictionary took away.
    """
    if not expected_source_ids:
        return f"no producing source bound to {old_name!r} — nothing to carry"

    # A binding whose DD path the current data dictionary no longer realises
    # cannot be carried: the migration's compare-and-set refuses a stale
    # source, and refusing every rename of a name that once sat on a removed
    # path would punish the name for the dictionary's history. It stays where
    # it is — recorded against the retired spelling with its stale status —
    # and the receipt names it.
    stale = sorted(_stale_source_ids(gc, old_name) & set(expected_source_ids))
    stale_note = (
        f"; {len(stale)} stale binding(s) stay with {old_name!r}, their "
        f"data-dictionary path removed: {', '.join(stale)}"
        if stale
        else ""
    )
    expected_source_ids = [
        source_id for source_id in expected_source_ids if source_id not in stale
    ]
    if not expected_source_ids:
        return (
            f"no live producing source bound to {old_name!r} — nothing to carry"
            f"{stale_note}"
        )

    held = set(_bound_source_ids(gc, new_name))
    stranded = [source_id for source_id in expected_source_ids if source_id not in held]
    carried = 0
    if stranded:
        from iter_codex.standard_names.provenance_lifecycle import (
            retarget_standard_name_sources,
        )

        still_on_predecessor = set(_bound_source_ids(gc, old_name))
        movable = sorted(
            source_id for source_id in stranded if source_id in still_on_predecessor
        )
        if movable:
            carried = retarget_standard_name_sources(
                gc,
                old_name,
                new_name,
                operation="human_edit",
                reason=reason,
                origin=origin,
                run_id=run_id,
                record_change=False,
                source_ids=movable,
                expected_current_bindings=dict.fromkeys(movable, old_name),
            )

    held = set(_bound_source_ids(gc, new_name))
    missing = [source_id for source_id in expected_source_ids if source_id not in held]
    if missing:
        raise RuntimeError(
            f"rename left {len(missing)} of {len(expected_source_ids)} producing "
            f"source(s) off {new_name!r}: {', '.join(missing)} — the "
            "data-dictionary path(s) they back now produce no standard name"
        )
    retained = [
        source_id
        for source_id in _bound_source_ids(gc, old_name)
        if source_id in set(expected_source_ids)
    ]
    if retained:
        raise RuntimeError(
            f"rename left {len(retained)} source(s) bound to both {old_name!r} "
            f"and {new_name!r}: {', '.join(retained)}"
        )
    if carried:
        return (
            f"carried {len(expected_source_ids)} producing source(s) to "
            f"{new_name!r} ({carried} by explicit migration){stale_note}"
        )
    return (
        f"verified {len(expected_source_ids)} producing source(s) on "
        f"{new_name!r}{stale_note}"
    )


def _fold_target_paths(
    snapshot: dict[str, Any],
    old_sources: list[dict[str, Any]],
    old_backings: list[dict[str, Any]],
    into: str,
) -> list[str]:
    old_source_ids = {source["id"] for source in old_sources}
    old_backing_ids = {backing["element_id"] for backing in old_backings}
    paths: set[str] = set()
    for backing in snapshot.get("backings") or []:
        projected = {
            projection.get("target_id")
            for projection in backing.get("projections") or []
        }
        if backing.get("element_id") not in old_backing_ids and into not in projected:
            continue
        labels = set(backing.get("labels") or [])
        if "IMASNode" in labels:
            paths.add("dd:" + backing["id"])
        elif "FacilitySignal" in labels:
            paths.add(backing["id"])
    for source in snapshot.get("sources") or []:
        if source["id"] not in old_source_ids and into not in _fold_binding_ids(source):
            continue
        properties = source.get("properties") or {}
        if (
            not source.get("backing_refs")
            and properties.get("source_type") == "derived"
        ):
            paths.add(properties.get("source_id") or source["id"])
    return sorted(path for path in paths if path)


def _fold_target_successor_names(
    relationships: list[dict[str, Any]], target_element_id: str
) -> set[str]:
    """Names with a direct REFINED_FROM edge onto ``target_element_id``."""
    return {
        relationship.get("start_id")
        for relationship in relationships
        if relationship.get("type") == "REFINED_FROM"
        and relationship.get("end_element_id") == target_element_id
    }


_FOLD_CHAIN_MAX_DEPTH = 64


@dataclass(frozen=True, slots=True)
class _FoldLineage:
    """What a reverse-REFINED_FROM walk from a tombstoned target found.

    ``successors`` holds the live names the lineage resolves to — the tip of
    the chain, which is the identity that inherited the target's meaning and
    therefore the name a caller should fold into instead. It is empty when
    the lineage is absent or dead-ends in tombstones of its own.
    ``closes_on_old`` marks the chain that terminates on the name currently
    being folded, and ``over_depth`` marks a walk that ran past its bound
    without resolving either.
    """

    successors: tuple[str, ...] = ()
    closes_on_old: bool = False
    over_depth: bool = False


def _fold_lineage_walk(
    transaction: Any, snapshot: dict[str, Any], old: str, into: str
) -> _FoldLineage:
    """Resolve ``into``'s successor by walking its REFINED_FROM descendants.

    Successor lineage is carried by the edges, so the walk is what answers
    who inherited a tombstoned spelling — the scalar summary of the same
    fact is written for a fraction of the population and cannot. Each hop
    descends only through a descendant confirmed superseded, so the names
    the walk returns are the live tip of the chain: an intermediate that is
    still live stops the walk exactly as a direct live successor would, and
    a branch leading to a different name anywhere along the way keeps the
    target spelling load-bearing.

    A chain whose only live descendant is ``old`` resolves no other holder.
    Reclaim can inspect that shape, while fold separately refuses its cycle.
    """
    element_id = snapshot["target_element_id"]
    relationships = snapshot.get("relationships") or []
    visited = {into}
    for _ in range(_FOLD_CHAIN_MAX_DEPTH):
        successors = _fold_target_successor_names(relationships, element_id)
        if successors == {old}:
            return _FoldLineage(closes_on_old=True)
        live = tuple(sorted(successors - {old}))
        if len(successors) != 1 or not live:
            return _FoldLineage(successors=live)
        (candidate,) = live
        if candidate in visited:
            return _FoldLineage()
        candidate_snapshot = _fold_snapshot(transaction, candidate, into)
        if candidate_snapshot is None or (
            candidate_snapshot["old_properties"].get("name_stage") != "superseded"
        ):
            return _FoldLineage(successors=live)
        visited.add(candidate)
        element_id = candidate_snapshot["old_element_id"]
        relationships = candidate_snapshot.get("relationships") or []
    return _FoldLineage(over_depth=True)


def _fold_tombstone_target_reason(
    transaction: Any, snapshot: dict[str, Any], old: str, into: str
) -> tuple[str | None, bool]:
    """Refuse a tombstoned fold target that is not a free identity.

    A tombstoned identity can be re-occupied only when nothing reads it: no
    successor lineage other than a chain of any depth that closes back onto
    the name now being folded into it, no sources bound to or projected onto
    it, and neither a parent nor a child. A target whose only live
    descendant, at the end of that chain, is the name being folded is a
    straight-line refinement chain closing on itself, not a third-party
    identity being taken; fold's cycle guard still refuses the reverse edge.
    Every intermediate must itself be superseded, with no other lineage of
    its own. Any other live descendant, or a chain that passes through a
    still-live intermediate, makes the spelling load-bearing, so the fold
    refuses and names the tip of the lineage as the identity holding the
    live meaning to fold into instead.

    The successor is resolved from the REFINED_FROM edges. A live descendant
    keeps the target identity occupied and the fold is refused.

    Returns ``(reason, closing_straight_chain)``.
    """
    lineage = _fold_lineage_walk(transaction, snapshot, old, into)
    if lineage.over_depth:
        return f"target {into!r} successor lineage exceeds walk depth", False
    if lineage.successors:
        return (
            f"target {into!r} is superseded and has successor lineage: "
            + ", ".join(lineage.successors)
            + " — fold into the successor instead"
        ), False
    closing_straight_chain = lineage.closes_on_old
    target_sources = _fold_source_rows(snapshot, into)
    if target_sources:
        return (
            f"target {into!r} is superseded and still carries "
            f"{len(target_sources)} source(s)"
        ), closing_straight_chain
    target_element_id = snapshot["target_element_id"]
    for relationship in snapshot.get("relationships") or []:
        if relationship.get("type") != "HAS_PARENT":
            continue
        if relationship.get("start_element_id") == target_element_id:
            return (
                f"target {into!r} is superseded and still has parent "
                f"{relationship.get('end_id')!r}"
            ), closing_straight_chain
        if relationship.get("end_element_id") == target_element_id:
            return (
                f"target {into!r} is superseded and still has child "
                f"{relationship.get('start_id')!r}"
            ), closing_straight_chain
    return None, closing_straight_chain


#: A recorded pre-tombstone stage that revival caps before re-entering the
#: pipeline: acceptance is a gate the review pool clears, never a side
#: effect of re-occupying a dead spelling, so a target that was 'accepted'
#: right before it was superseded is revived one hop short of that, at
#: 'reviewed' — eligible for refine_name pickup, exactly the pipeline entry
#: an ordinary below-threshold review outcome would leave it at.
_FOLD_REVIVAL_STAGE_CAP = {"accepted": "reviewed"}


#: Rank of a docs_stage by the authority of the documentation it carries. A
#: fold only consults it to break a tie between two sides that both hold
#: prose; the stage a reviewer reached is a stronger signal of the text's
#: quality than any length comparison, and an 'exhausted' docs cycle ranks
#: lowest because its text never cleared review.
_FOLD_DOCS_STAGE_RANK = {
    "accepted": 4,
    "reviewed": 3,
    "drafted": 2,
    "pending": 1,
    "exhausted": 0,
}


def _fold_holds_documentation(properties: dict[str, Any]) -> bool:
    """Whether a name carries real documentation text.

    Whitespace-only prose is a placeholder, not documentation, so it counts
    as empty here — the same way a name with no ``documentation`` slot does.
    """
    return bool((properties.get("documentation") or "").strip())


def _fold_carries_source_documentation(
    target_properties: dict[str, Any], source_properties: dict[str, Any]
) -> bool:
    """Whether a fold overwrites the target's documentation with the source's.

    A fold asserts the two spellings name one quantity, so the surviving
    identity should hold whichever side's documentation is richer rather than
    whichever spelling happened to be the target. The rule is stated as prose
    so it can be exercised: a documented side beats an undocumented or
    placeholder one; when both sides carry documentation the accepted docs
    stage beats a lower one. The incumbent target wins every tie — a fold
    never silently prefers the source's prose unless it is demonstrably
    richer, and prose is carried whole, never averaged or merged.
    """
    target_documented = _fold_holds_documentation(target_properties)
    source_documented = _fold_holds_documentation(source_properties)
    if target_documented != source_documented:
        return source_documented
    if not source_documented:
        return False
    target_rank = _FOLD_DOCS_STAGE_RANK.get(target_properties.get("docs_stage"), 0)
    source_rank = _FOLD_DOCS_STAGE_RANK.get(source_properties.get("docs_stage"), 0)
    return source_rank > target_rank


def _fold_target_documentation(
    target_properties: dict[str, Any], source_properties: dict[str, Any]
) -> tuple[Any, Any]:
    """The documentation and docs_stage the surviving target should hold.

    Both values come wholly from one side — the source when its documentation
    is the richer, the target otherwise — so the mutation query and the
    receipt's expected post-state write and compare the same pair.
    """
    if _fold_carries_source_documentation(target_properties, source_properties):
        return (
            source_properties.get("documentation"),
            source_properties.get("docs_stage"),
        )
    return target_properties.get("documentation"), target_properties.get("docs_stage")


def _fold_revival_stage(target_properties: dict[str, Any]) -> str:
    """The name_stage a tombstoned fold target is revived to.

    A fold onto a free tombstone re-occupies a dead identity rather than
    leaving the carried source's data-dictionary path with no live standard
    name at all. ``superseded_from_stage`` already records the stage the
    target held immediately before it was superseded, so revival restores
    exactly that — the state that was lost — capped through
    :data:`_FOLD_REVIVAL_STAGE_CAP` so revival always re-enters the review
    pipeline rather than granting acceptance outright. A target tombstoned
    before this field existed has no recorded prior stage; it revives to
    'drafted', the ordinary unreviewed entry point.

    Revival also restores the catalog ``status`` to 'draft' in the same
    mutation: the tombstone's 'superseded' status is the terminal axis export
    reads to exclude a spelling, so a revived identity that kept it would be
    live by stage and invisible to export at once.
    """
    stage = target_properties.get("superseded_from_stage") or "drafted"
    return _FOLD_REVIVAL_STAGE_CAP.get(stage, stage)


#: ``StandardNameChange`` operations that move an identity's own spelling —
#: a rename or supersede. These are the events that create ``REFINED_FROM``
#: lineage, and therefore the only events that can later reverse an edge by
#: renaming the identity back to the spelling it left. Every other ledger
#: operation cited in the fold tables (source moves, attachment repairs,
#: reconciles, ratification) touches ``from_name``/``to_name`` without
#: changing lineage, and must not be read as a rename.
_FOLD_LINEAGE_OPERATIONS = frozenset(
    {
        "human_edit",
        "regenerate",
        "refine",
        "backfill_refine",
        "fold",
        "fold_identity",
        "supersede_legacy_spelling",
        "supersede_into_ancestor",
        "source_migration_manifest",
    }
)


def _fold_successor_is_current(transaction: Any, old: str, successor_name: str) -> bool:
    """Whether ``successor_name`` currently claims ``old``'s meaning.

    The folder guard refuses a fold whose source has any other successor
    lineage, and ``REFINED_FROM`` records every claim a rename ever made —
    including the ones a later rename revoked. A succession that was reversed
    leaves its edge behind as history but no longer carries the meaning, so
    the edge alone refuses a legitimate fold forever.

    The ledger breaks the tie: the current successor is the name the most
    recent rename or supersede event brought the meaning to, provided that
    event has not itself been reverted. Of the lineage events touching this
    pair of spellings, the latest decides — an event from ``old`` onto
    ``successor_name`` makes the successor current, an event back onto
    ``old`` means the rename was reverted and the claim is dead. An edge with
    no ledger event at all (one that predates the change ledger) keeps the
    edge-existence reading, the conservative direction: a fold the ledger
    cannot vouch for is refused exactly as before.
    """
    # The change rows either name owns are recovered by re-snapshotting the
    # pair: the fold's own snapshot only carries rows the source or the fold
    # target hold, and the create event of a reversed rename lives on the
    # third-party successor instead.
    successor_snapshot = _fold_snapshot(transaction, successor_name, old)
    if successor_snapshot is None:
        return True
    names = frozenset({old, successor_name})
    events = []
    for change in successor_snapshot.get("changes") or []:
        properties = change.get("properties") or {}
        if properties.get("operation") not in _FOLD_LINEAGE_OPERATIONS:
            continue
        if frozenset({properties.get("from_name"), properties.get("to_name")}) != names:
            continue
        events.append(properties)
    if not events:
        return True
    events.sort(key=lambda properties: str(properties.get("changed_at") or ""))
    latest = events[-1]
    return latest.get("from_name") == old and latest.get("to_name") == successor_name


def _fold_guard_reason(
    transaction: Any, snapshot: dict[str, Any], old: str, into: str
) -> str | None:
    old_properties = snapshot["old_properties"]
    target_properties = snapshot["target_properties"]
    old_stage = old_properties.get("name_stage")
    if old_stage != "superseded" and old_stage not in _FOLD_PREDECESSOR_STAGES:
        return f"name {old!r} has unsupported predecessor stage {old_stage!r}"
    target_stage = target_properties.get("name_stage")
    if target_stage == "superseded":
        tombstone_reason, _ = _fold_tombstone_target_reason(
            transaction, snapshot, old, into
        )
        if tombstone_reason:
            return tombstone_reason
    elif target_stage != "accepted":
        return f"target {into!r} is name_stage={target_stage!r}, not 'accepted'"
    elif target_properties.get("validation_status") != "valid":
        return (
            f"target {into!r} is validation_status="
            f"{target_properties.get('validation_status')!r}, not 'valid'"
        )
    successors = [
        relationship
        for relationship in snapshot.get("relationships") or []
        if relationship.get("type") == "REFINED_FROM"
        and relationship.get("end_element_id") == snapshot["old_element_id"]
    ]
    direct = [
        relationship
        for relationship in successors
        if relationship.get("start_element_id") == snapshot["target_element_id"]
    ]
    if len(direct) > 1:
        return f"name {old!r} has duplicate target successor lineage"
    for relationship in successors:
        if relationship in direct:
            continue
        successor_name = relationship.get("start_id")
        if _fold_successor_is_current(transaction, old, successor_name):
            return f"name {old!r} has another successor lineage; fold is ambiguous"
    # A separate current successor is the more specific refusal; without one,
    # adding the reverse edge to an ancestor would close a lineage cycle.
    if snapshot.get("cycle"):
        reason = (
            f"{old!r} already descends from {into!r} (REFINED_FROM cycle) — cannot fold"
        )
        if target_stage == "superseded":
            return (
                f"{reason}; use sn edit {old!r} --rename {into!r} "
                "for the closing-lineage reclaim"
            )
        return reason

    for label, properties in (("old", old_properties), ("target", target_properties)):
        if (
            properties.get("claim_token") is not None
            or properties.get("claimed_at") is not None
        ):
            return f"{label} name is actively claimed"
    parseable, detail = _isn_round_trip_ok(into)
    if not parseable:
        return f"target {into!r} fails strict ISN parse/round-trip: {detail}"
    target_unit, unit_reason = _fold_unit_authority(
        target_properties, snapshot.get("target_units") or [], f"target {into!r}"
    )
    if unit_reason:
        return unit_reason

    for source in snapshot.get("sources") or []:
        properties = source.get("properties") or {}
        if (
            properties.get("claim_token") is not None
            or properties.get("claimed_at") is not None
        ):
            return f"source {source['id']!r} is actively claimed"
        if (
            properties.get("source_type") in {"dd", "signals"}
            and len(source.get("backing_refs") or []) != 1
        ):
            return f"source {source['id']!r} has ambiguous backing cardinality"

    old_sources = _fold_source_rows(snapshot, old)
    old_backings = _fold_old_backings(snapshot, old_sources, old)
    allowed = {old, into}
    for source in old_sources:
        scalar_target = source.get("scalar_target") or {}
        if (
            scalar_target.get("target_id") not in allowed
            and scalar_target.get("target_stage") in _FOLD_LIVE_STAGES
        ):
            return (
                f"source {source['id']!r} has a third live scalar target: "
                f"{scalar_target['target_id']}"
            )
        third_live = sorted(
            {
                binding["target_id"]
                for binding in source.get("bindings") or []
                if binding.get("target_id") not in allowed
                and binding.get("target_stage") in _FOLD_LIVE_STAGES
            }
        )
        if third_live:
            return f"source {source['id']!r} has third live bindings: " + ", ".join(
                third_live
            )
    source_ids = {source["id"] for source in snapshot.get("sources") or []}
    for backing in old_backings:
        owners = backing.get("owners") or []
        if len(owners) != 1 or owners[0].get("source_id") not in source_ids:
            return f"backing {backing['id']!r} has ambiguous owner cardinality"
        third_live = sorted(
            {
                projection["target_id"]
                for projection in backing.get("projections") or []
                if projection.get("target_id") not in allowed
                and projection.get("target_stage") in _FOLD_LIVE_STAGES
            }
        )
        if third_live:
            return (
                f"backing {backing['id']!r} has third live projections: "
                + ", ".join(third_live)
            )
        _, backing_unit_reason = _fold_unit_authority(
            backing.get("properties") or {},
            backing.get("units") or [],
            f"backing {backing['id']!r}",
        )
        if backing_unit_reason:
            return backing_unit_reason

    existing_paths = sorted(
        backing["id"]
        for backing in snapshot.get("backings") or []
        if "IMASNode" in set(backing.get("labels") or [])
        and into
        in {
            projection.get("target_id")
            for projection in backing.get("projections") or []
        }
    )
    from iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment import (
        _is_attachment_consistent,
    )

    backings = _fold_backing_map(snapshot)
    for source in old_sources:
        for reference in source.get("backing_refs") or []:
            backing = backings[reference["backing_element_id"]]
            if "IMASNode" not in set(backing.get("labels") or []):
                continue
            dd_unit, _ = _fold_unit_authority(
                backing.get("properties") or {},
                backing.get("units") or [],
                f"backing {backing['id']!r}",
            )
            ok, reason = _is_attachment_consistent(
                backing["id"],
                into,
                existing_sources=tuple(existing_paths),
                dd_unit=dd_unit,
                sn_unit=target_unit,
            )
            if not ok:
                return f"source {source['id']!r} attachment refused: {reason}"
            if backing["id"] not in existing_paths:
                existing_paths.append(backing["id"])
    return None


def _fold_relationship_semantics(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in record.items()
        if key not in {"element_id", "other_element_id"}
    }


def _fold_link_semantics(
    records: list[dict[str, Any]], *, node_element_id: bool = False
) -> list[dict[str, Any]]:
    result = []
    for record in records:
        item = deepcopy(record)
        if not node_element_id:
            item.pop("element_id", None)
        for nested_key in (
            "owners",
            "bindings",
            "backing_refs",
            "projections",
            "units",
        ):
            for nested in item.get(nested_key) or []:
                nested.pop("element_id", None)
                nested.pop("relationship_element_id", None)
        result.append(item)
    return _fold_normalize(result)


def _fold_receipt_summary(reason: str) -> dict[str, Any] | None:
    try:
        receipt = json.loads(reason)
    except (TypeError, ValueError):
        return None
    return {
        "receipt_type": receipt.get("receipt_type"),
        "schema_version": receipt.get("schema_version"),
        "run_id": receipt.get("run_id"),
        "old_id": receipt.get("old_id"),
        "into_id": receipt.get("into_id"),
    }


def _fold_verification_state(
    snapshot: dict[str, Any], *, fold_change_id: str | None = None
) -> dict[str, Any]:
    changes = []
    for change in snapshot.get("changes") or []:
        item = deepcopy(change)
        item.pop("element_id", None)
        for owner in item.get("owners") or []:
            owner.pop("element_id", None)
        properties = item.get("properties") or {}
        if properties.get("id") == fold_change_id:
            properties["reason"] = _fold_receipt_summary(properties.get("reason") or "")
        changes.append(item)
    excluded = {
        "PRODUCED_NAME",
        "HAS_STANDARD_NAME",
        "REFINED_FROM",
        "HAS_REVIEW",
        "DOCS_REVISION_OF",
        "HAS_INTERNAL_CHANGE",
        "HAS_UNIT",
    }
    return _fold_normalize(
        {
            "names": {
                "old": snapshot["old_properties"],
                "target": snapshot["target_properties"],
            },
            "sources": _fold_link_semantics(
                snapshot.get("sources") or [], node_element_id=True
            ),
            "backings": _fold_link_semantics(
                snapshot.get("backings") or [], node_element_id=True
            ),
            "lineage": [
                _fold_relationship_semantics(relationship)
                for relationship in snapshot.get("relationships") or []
                if relationship.get("type") == "REFINED_FROM"
            ],
            "other_relationships": [
                _fold_relationship_semantics(relationship)
                for relationship in snapshot.get("relationships") or []
                if relationship.get("type") not in excluded
            ],
            "reviews": _fold_link_semantics(
                snapshot.get("reviews") or [], node_element_id=True
            ),
            "revisions": _fold_link_semantics(
                snapshot.get("revisions") or [], node_element_id=True
            ),
            "changes": changes,
            "old_units": _fold_link_semantics(snapshot.get("old_units") or []),
            "target_units": _fold_link_semantics(snapshot.get("target_units") or []),
        }
    )


def _fold_expected_state(
    snapshot: dict[str, Any],
    old: str,
    into: str,
    predecessor_stage: str,
    old_sources: list[dict[str, Any]],
    old_backings: list[dict[str, Any]],
    target_paths: list[str],
    *,
    change_id: str,
    run_id: str,
    changed_at: str,
    include_domain_mutation: bool,
    target_revived_stage: str | None = None,
    target_revived_status: str | None = None,
) -> dict[str, Any]:
    expected = _fold_verification_state(snapshot)
    # A tombstoned target is revived to target_revived_stage (computed by
    # the caller only when the snapshot read it as 'superseded'); any other
    # target keeps the stage the snapshot read — the fold never touches an
    # already-live target's lifecycle.
    target_stage = target_revived_stage or snapshot["target_properties"].get(
        "name_stage"
    )
    old_source_ids = {source["id"] for source in old_sources}
    old_backing_ids = {backing["element_id"] for backing in old_backings}
    # The fold stamps both participants' modification time with the receipt's
    # own instant, so the expectation names the value the readback will carry.
    # Re-parsing normalises whatever ISO spelling the caller passed into the
    # form a graph readback renders, which is what the comparison sees.
    stamped_at = _fold_json_safe(DateTime.from_iso_format(changed_at))
    if include_domain_mutation:
        old_properties = expected["names"]["old"]
        old_properties.update(
            {
                "name_stage": "superseded",
                "superseded_from_stage": predecessor_stage,
                "source_paths": [],
                "updated_at": stamped_at,
            }
        )
        old_properties.pop("claim_token", None)
        old_properties.pop("claimed_at", None)
        if old_properties.get("edit_status") == "open":
            old_properties["edit_status"] = "applied"
        expected["names"]["target"]["source_paths"] = target_paths
        expected["names"]["target"]["updated_at"] = stamped_at
        # The surviving spelling keeps or takes the richer documentation; the
        # mutation query writes exactly these values, so the expected
        # post-state names the same choice. A None value removes the slot,
        # matching SET x = null, so an undocumented side leaves none behind.
        target_documentation, target_docs_stage = _fold_target_documentation(
            snapshot["target_properties"], snapshot["old_properties"]
        )
        for field, value in (
            ("documentation", target_documentation),
            ("docs_stage", target_docs_stage),
        ):
            if value is None:
                expected["names"]["target"].pop(field, None)
            else:
                expected["names"]["target"][field] = value
        if target_revived_stage is not None:
            expected["names"]["target"]["name_stage"] = target_revived_stage
        # A revived superseded tombstone returns to the ordinary catalog axis:
        # the mutation query writes the same value, so the expected post-state
        # names it and the postflight proof compares it.
        if target_revived_status is not None:
            expected["names"]["target"]["status"] = target_revived_status
        target_reference = {
            "target_element_id": snapshot["target_element_id"],
            "target_labels": snapshot["target_labels"],
            "target_properties": expected["names"]["target"],
            "target_id": into,
            "target_stage": target_stage,
        }
        for source in expected["sources"]:
            if (source.get("scalar_target") or {}).get("target_id") == into:
                source["scalar_target"] = {
                    "element_id": snapshot["target_element_id"],
                    "labels": snapshot["target_labels"],
                    "properties": expected["names"]["target"],
                    "target_id": into,
                    "target_stage": target_stage,
                }
            for binding in source["bindings"]:
                if binding.get("target_id") == into:
                    binding.update(target_reference)
            if source["id"] not in old_source_ids:
                continue
            source["properties"]["produced_sn_id"] = into
            source["scalar_target"] = {
                "element_id": snapshot["target_element_id"],
                "labels": snapshot["target_labels"],
                "properties": expected["names"]["target"],
                "target_id": into,
                "target_stage": target_stage,
            }
            source["bindings"] = [
                binding
                for binding in source["bindings"]
                if binding.get("target_id") not in {old, into}
            ] + [{"properties": {}, **target_reference}]
        for backing in expected["backings"]:
            for projection in backing["projections"]:
                if projection.get("target_id") == into:
                    projection.update(target_reference)
            if backing["element_id"] not in old_backing_ids:
                continue
            if "standard_name_id" in backing["properties"]:
                backing["properties"]["standard_name_id"] = into
            backing["projections"] = [
                projection
                for projection in backing["projections"]
                if projection.get("target_id") not in {old, into}
            ] + [{"properties": {}, **target_reference}]
        direct_lineage = [
            relationship
            for relationship in expected["lineage"]
            if relationship.get("start_id") == into
            and relationship.get("end_id") == old
        ]
        if not direct_lineage:
            expected["lineage"].append(
                {
                    "type": "REFINED_FROM",
                    "start_element_id": snapshot["target_element_id"],
                    "end_element_id": snapshot["old_element_id"],
                    "start_id": into,
                    "end_id": old,
                    "start_labels": snapshot["target_labels"],
                    "end_labels": snapshot["old_labels"],
                    "properties": {
                        "writer": "edit.supersede_into",
                        "created_at": stamped_at,
                    },
                }
            )
    event = {
        "labels": ["StandardNameChange"],
        "properties": {
            "id": change_id,
            "from_name": old,
            "to_name": into,
            "operation": "fold_identity",
            "reason": {
                "receipt_type": _FOLD_RECEIPT_TYPE,
                "schema_version": _FOLD_RECEIPT_SCHEMA,
                "run_id": run_id,
                "old_id": old,
                "into_id": into,
            },
            "origin": "catalog_edit",
            "run_id": run_id,
            "changed_at": changed_at,
            "internal": True,
        },
        "owners": [
            {"owner_id": old, "properties": {}},
            {"owner_id": into, "properties": {}},
        ],
    }
    expected["changes"].append(event)
    return _fold_normalize(expected)


def _fold_receipt(
    snapshot: dict[str, Any],
    old: str,
    into: str,
    predecessor_stage: str,
    old_sources: list[dict[str, Any]],
    old_backings: list[dict[str, Any]],
    target_paths: list[str],
    *,
    change_id: str,
    run_id: str,
    changed_at: str,
    target_revived_stage: str | None = None,
    target_revived_status: str | None = None,
) -> tuple[str, dict[str, Any]]:
    source_ids = sorted(source["id"] for source in old_sources)
    backing_ids = sorted(backing["id"] for backing in old_backings)
    receipt_snapshot = deepcopy(snapshot)
    receipt_snapshot.pop("_cas_signature", None)
    receipt = {
        "receipt_type": _FOLD_RECEIPT_TYPE,
        "schema_version": _FOLD_RECEIPT_SCHEMA,
        "mechanism": _FOLD_REASON,
        "run_id": run_id,
        "change_id": change_id,
        "old_id": old,
        "into_id": into,
        "predecessor_stage": predecessor_stage,
        "source_ids": source_ids,
        "backing_ids": backing_ids,
        "source_count": len(source_ids),
        "projection_count": len(backing_ids),
        "before": receipt_snapshot,
        "expected_after": _fold_expected_state(
            snapshot,
            old,
            into,
            predecessor_stage,
            old_sources,
            old_backings,
            target_paths,
            change_id=change_id,
            run_id=run_id,
            changed_at=changed_at,
            include_domain_mutation=True,
            target_revived_stage=target_revived_stage,
            target_revived_status=target_revived_status,
        ),
    }
    return json.dumps(receipt, sort_keys=True, separators=(",", ":")), receipt


def _fold_participant_ids(snapshot: dict[str, Any]) -> list[str]:
    participants = {snapshot["old_element_id"], snapshot["target_element_id"]}
    for key in ("sources", "backings", "reviews", "revisions", "changes"):
        participants.update(
            record["element_id"]
            for record in snapshot.get(key) or []
            if record.get("element_id")
        )
    participants.update(
        relationship["other_element_id"]
        for relationship in snapshot.get("relationships") or []
        if relationship.get("other_element_id")
    )
    for source in snapshot.get("sources") or []:
        scalar_target = source.get("scalar_target") or {}
        if scalar_target.get("element_id"):
            participants.add(scalar_target["element_id"])
        for binding in source.get("bindings") or []:
            if binding.get("target_element_id"):
                participants.add(binding["target_element_id"])
        for reference in source.get("backing_refs") or []:
            if reference.get("backing_element_id"):
                participants.add(reference["backing_element_id"])
    for backing in snapshot.get("backings") or []:
        for owner in backing.get("owners") or []:
            if owner.get("source_element_id"):
                participants.add(owner["source_element_id"])
        for projection in backing.get("projections") or []:
            if projection.get("target_element_id"):
                participants.add(projection["target_element_id"])
        for unit in backing.get("units") or []:
            if unit.get("unit_element_id"):
                participants.add(unit["unit_element_id"])
    for key in ("old_units", "target_units"):
        for unit in snapshot.get(key) or []:
            if unit.get("unit_element_id"):
                participants.add(unit["unit_element_id"])
    return sorted(participants)


def _fold_idempotent_result(
    snapshot: dict[str, Any], old: str, into: str, *, dry_run: bool
) -> dict[str, Any]:
    events = snapshot.get("fold_events") or []
    if len(events) != 1:
        return _fold_refusal("superseded identity has missing or ambiguous fold ledger")
    event = events[0]
    properties = event.get("properties") or {}
    try:
        receipt = json.loads(properties.get("reason") or "")
    except (TypeError, ValueError):
        return _fold_refusal("superseded identity has an unreadable fold receipt")
    required = {
        "receipt_type",
        "schema_version",
        "mechanism",
        "run_id",
        "change_id",
        "old_id",
        "into_id",
        "predecessor_stage",
        "source_ids",
        "backing_ids",
        "source_count",
        "projection_count",
        "before",
        "expected_after",
    }
    if set(receipt) != required:
        return _fold_refusal("superseded identity fold receipt has schema drift")
    if (
        receipt.get("receipt_type") != _FOLD_RECEIPT_TYPE
        or receipt.get("schema_version") != _FOLD_RECEIPT_SCHEMA
        or receipt.get("mechanism") != _FOLD_REASON
        or receipt.get("change_id") != properties.get("id")
        or receipt.get("run_id") != properties.get("run_id")
    ):
        return _fold_refusal("superseded identity fold receipt has typed-ledger drift")
    if receipt.get("old_id") != old or receipt.get("into_id") != into:
        return _fold_refusal(
            "superseded identity fold receipt targets a different pair"
        )
    if (
        len(receipt["source_ids"]) != receipt["source_count"]
        or len(receipt["backing_ids"]) != receipt["projection_count"]
    ):
        return _fold_refusal("fold receipt cardinalities are inconsistent")
    current = _fold_verification_state(snapshot, fold_change_id=properties["id"])
    if current != receipt.get("expected_after"):
        return _fold_refusal("superseded identity graph drifted from its receipt")
    return {
        "ok": True,
        "old_id": old,
        "into_id": into,
        "old_prior_stage": receipt["predecessor_stage"],
        "already_superseded": True,
        "sources_carried": receipt["source_count"],
        "sources_would_strand": 0,
        "projections_carried": receipt["projection_count"],
        "attachments_rejected": 0,
        "attachments_detached": 0,
        "change_id": properties["id"],
        "run_id": properties["run_id"],
        "dry_run": dry_run,
    }


@retry_on_deadlock()
def supersede_into(
    old: str,
    into: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Atomically fold one identity into an accepted authoritative target.

    The transaction snapshots every identity-bearing scalar and relationship,
    writes a typed before/expected-after receipt, locks the snapshotted nodes by
    assigning their immutable identifiers to themselves, rechecks the complete
    state, applies only the declared fold fields and edges, then compares the
    complete semantic post-state with the receipt before commit.
    """
    old = (old or "").strip()
    into = (into or "").strip()
    if not old or not into:
        return _fold_refusal("both old and target names are required")
    if old == into:
        return _fold_refusal("old and target are the same name")

    with GraphClient() as graph:
        with graph.session() as session:
            transaction = session.begin_transaction()
            try:
                snapshot = _fold_snapshot(transaction, old, into)
                if snapshot is None:
                    transaction.rollback()
                    return _fold_refusal(
                        f"name {old!r} or target {into!r} was not found"
                    )
                guard_reason = _fold_guard_reason(transaction, snapshot, old, into)
                if guard_reason:
                    transaction.rollback()
                    return _fold_refusal(guard_reason)
                if snapshot["old_properties"].get("name_stage") == "superseded":
                    result = _fold_idempotent_result(
                        snapshot, old, into, dry_run=dry_run
                    )
                    transaction.rollback()
                    return result

                old_sources = _fold_source_rows(snapshot, old)
                old_backings = _fold_old_backings(snapshot, old_sources, old)
                predecessor_stage = snapshot["old_properties"]["name_stage"]
                target_revived_stage = (
                    _fold_revival_stage(snapshot["target_properties"])
                    if snapshot["target_properties"].get("name_stage") == "superseded"
                    else None
                )
                # A tombstone carries the terminal catalog status as well as
                # the terminal stage; revival restores it to 'draft' so the
                # revived identity is visible to export again. Only a target
                # the snapshot read as status='superseded' is reset.
                target_revived_status = (
                    "draft"
                    if target_revived_stage is not None
                    and snapshot["target_properties"].get("status") == "superseded"
                    else None
                )
                target_paths = _fold_target_paths(
                    snapshot, old_sources, old_backings, into
                )
                change_id = f"sn-change:{uuid.uuid4()}"
                run_id = f"sn-fold:{uuid.uuid4()}"
                changed_at = DateTime.from_native(datetime.now(UTC)).iso_format()
                receipt_text, receipt = _fold_receipt(
                    snapshot,
                    old,
                    into,
                    predecessor_stage,
                    old_sources,
                    old_backings,
                    target_paths,
                    change_id=change_id,
                    run_id=run_id,
                    changed_at=changed_at,
                    target_revived_stage=target_revived_stage,
                    target_revived_status=target_revived_status,
                )
                would_strand = sum(
                    1
                    for source in old_sources
                    if all(
                        binding.get("target_id") == old
                        or binding.get("target_stage") not in _FOLD_LIVE_STAGES
                        for binding in source.get("bindings") or []
                    )
                )
                result = {
                    "ok": True,
                    "old_id": old,
                    "into_id": into,
                    "old_prior_stage": predecessor_stage,
                    "already_superseded": False,
                    "sources_carried": receipt["source_count"],
                    "sources_would_strand": would_strand,
                    "projections_carried": receipt["projection_count"],
                    "attachments_rejected": 0,
                    "attachments_detached": 0,
                    "run_id": run_id,
                    "dry_run": dry_run,
                }
                if dry_run:
                    result["mutation_plan"] = {
                        "predecessor_stage": predecessor_stage,
                        "source_ids": receipt["source_ids"],
                        "backing_ids": receipt["backing_ids"],
                        "target_paths": target_paths,
                        "lineage": {"from": into, "to": old},
                        "change_operation": "fold_identity",
                        "run_id": run_id,
                    }
                    transaction.rollback()
                    return result

                participants = _fold_participant_ids(snapshot)
                lock_rows = list(
                    transaction.run(_FOLD_LOCK_QUERY, element_ids=participants)
                )
                locked = int(dict(lock_rows[0]).get("locked") or 0) if lock_rows else 0
                if locked != len(participants):
                    raise RuntimeError("fold participant set changed before locking")
                locked_snapshot = _fold_snapshot(transaction, old, into)
                if locked_snapshot is None or locked_snapshot.get(
                    "_cas_signature"
                ) != snapshot.get("_cas_signature"):
                    raise RuntimeError(
                        "fold graph state changed after preflight snapshot"
                    )

                event_rows = list(
                    transaction.run(
                        _FOLD_EVENT_QUERY,
                        old_id=old,
                        into_id=into,
                        old_element_id=snapshot["old_element_id"],
                        target_element_id=snapshot["target_element_id"],
                        change_id=change_id,
                        run_id=run_id,
                        receipt=receipt_text,
                        changed_at=changed_at,
                    )
                )
                if not event_rows:
                    raise RuntimeError(
                        "fold identity pair changed before event creation"
                    )
                if len(event_rows) != 1:
                    raise RuntimeError("fold event cardinality was not exactly one")

                from iter_codex.standard_names.attachment_audit import (
                    guard_source_pairings,
                )

                guarded = guard_source_pairings(
                    _FoldTransactionQuery(transaction),
                    into,
                    [source["id"] for source in old_sources],
                )
                if guarded.rejected or set(guarded.accepted_source_ids) != {
                    source["id"] for source in old_sources
                }:
                    detail = "; ".join(item.reason for item in guarded.rejected)
                    raise RuntimeError(
                        "attachment authority changed after fold locks: "
                        + (detail or "source set was not admitted")
                    )

                source_rows = list(
                    transaction.run(
                        _FOLD_SOURCE_MUTATION_QUERY,
                        old_id=old,
                        into_id=into,
                        target_element_id=snapshot["target_element_id"],
                        sources=[
                            {
                                "id": source["id"],
                                "element_id": source["element_id"],
                                "remove_binding_element_ids": [
                                    binding["element_id"]
                                    for binding in source.get("bindings") or []
                                    if binding.get("target_id") in {old, into}
                                ],
                            }
                            for source in old_sources
                        ],
                        backings=[
                            {
                                "element_id": backing["element_id"],
                                "has_standard_name_id": "standard_name_id"
                                in backing["properties"],
                                "remove_projection_element_ids": [
                                    projection["element_id"]
                                    for projection in backing.get("projections") or []
                                    if projection.get("target_id") in {old, into}
                                ],
                            }
                            for backing in old_backings
                        ],
                    )
                )
                if len(source_rows) != 1:
                    raise RuntimeError("fold source migration returned no receipt")
                source_result = dict(source_rows[0])
                moved_sources = int(source_result.get("sources_moved") or 0)
                moved_projections = int(source_result.get("projections_moved") or 0)
                if moved_sources != receipt["source_count"]:
                    raise RuntimeError("fold source set changed during migration")
                if moved_projections != receipt["projection_count"]:
                    raise RuntimeError("fold projection set changed during migration")

                target_documentation, target_docs_stage = _fold_target_documentation(
                    snapshot["target_properties"], snapshot["old_properties"]
                )
                name_rows = list(
                    transaction.run(
                        _FOLD_NAME_MUTATION_QUERY,
                        old_id=old,
                        into_id=into,
                        old_element_id=snapshot["old_element_id"],
                        target_element_id=snapshot["target_element_id"],
                        predecessor_stage=predecessor_stage,
                        target_paths=target_paths,
                        target_documentation=target_documentation,
                        target_docs_stage=target_docs_stage,
                        target_revived_stage=target_revived_stage,
                        target_revived_status=target_revived_status,
                        changed_at=changed_at,
                    )
                )
                if len(name_rows) != 1:
                    raise RuntimeError("fold name state changed during mutation")

                post_snapshot = _fold_snapshot(
                    transaction, old, into, query=_FOLD_POSTFLIGHT_QUERY
                )
                if (
                    post_snapshot is None
                    or _fold_verification_state(post_snapshot, fold_change_id=change_id)
                    != receipt["expected_after"]
                ):
                    raise RuntimeError("fold postflight exact-state proof did not hold")
                transaction.commit()
                result["change_id"] = change_id
                result["receipt_counts"] = {
                    "sources": moved_sources,
                    "projections": moved_projections,
                    "lineage": 1,
                    "changes": 1,
                }
                return result
            except BaseException:
                with suppress(Exception):
                    transaction.rollback()
                raise


# ---------------------------------------------------------------------------
# Reversing a fold
# ---------------------------------------------------------------------------

#: The identity-bearing fields a fold reversal restores on the retired name,
#: read from the snapshot the fold itself recorded before it moved anything.
#: Every one is compared with both the recorded pre-fold value and the recorded
#: post-fold value, so a value that is neither is a change written since the
#: fold and refuses the reversal instead of being overwritten.
_REVERSE_FOLD_RESTORED_FIELDS = (
    "name_stage",
    "status",
    "validation_status",
    "description",
    "documentation",
    "docs_stage",
    "unit",
    "kind",
    "physics_domain",
    "source_paths",
    "edit_status",
)

#: Fields that record where a name stands in the documentation pipeline rather
#: than what it says. A sanctioned release of unproduced documentation attempts
#: rewrites them without touching any name, description or documentation text,
#: so a reversal treats them as bookkeeping: it keeps whatever each holds now
#: and never restores the pre-fold value. Restoring it would reopen a stage the
#: release deliberately reopened, and refusing would leave the retired name's
#: sources bound to a name their locus does not call for.
_REVERSE_FOLD_DOCS_LIFECYCLE_FIELDS = (
    "docs_stage",
    "edit_status",
    "docs_chain_length",
    "generate_docs_count",
    "review_docs_count",
    "refine_docs_count",
)

#: The recorded text a reversal restores and proves by digest. The
#: documentation lifecycle is deliberately absent: the reversal keeps its
#: current values, so a digest over it would measure a release rather than the
#: fold's own writing and could never equal the pre-fold value.
_REVERSE_FOLD_TEXT_FIELDS = tuple(
    name_field
    for name_field in _REVERSE_FOLD_RESTORED_FIELDS
    if name_field not in _REVERSE_FOLD_DOCS_LIFECYCLE_FIELDS
)

#: The fields a fold may have written on the surviving name, which its reversal
#: puts back. A field the fold never touched is left alone: rewriting it would
#: be a change nobody asked the reversal to make, and would silently undo work
#: done on the survivor since the fold.
_REVERSE_FOLD_TARGET_FIELDS = (
    "name_stage",
    "status",
    "documentation",
    "docs_stage",
    "source_paths",
)

#: Every key a fold receipt must carry for a reversal to be reconstructed from
#: it. A receipt missing any of these cannot say what the retired name held, so
#: the pair is listed for the lead rather than restored from a guess.
_REVERSE_FOLD_REQUIRED_RECEIPT_KEYS = frozenset(
    {
        "receipt_type",
        "schema_version",
        "mechanism",
        "run_id",
        "change_id",
        "old_id",
        "into_id",
        "predecessor_stage",
        "source_ids",
        "backing_ids",
        "source_count",
        "projection_count",
        "before",
        "expected_after",
    }
)

_REVERSE_FOLD_ACTIVE_WRITER_QUERY = """
// REVERSE_FOLD_ACTIVE_WRITERS
MATCH (n)
WHERE (n:StandardName OR n:StandardNameSource)
  AND n.id IS NOT NULL
  AND (n.claim_token IS NOT NULL OR n.claimed_at IS NOT NULL)
RETURN count(DISTINCT n) AS total,
       collect(DISTINCT n.id)[0..20] AS ids
"""

#: Who holds each source and backing the fold recorded, read independently of
#: the pair snapshot. A source the survivor has given up is no longer reachable
#: from the pair, so the snapshot cannot say who holds it now; this reads the
#: holders directly so a reversal can keep a binding another live name owns.
_REVERSE_FOLD_HOLDER_QUERY = """
// REVERSE_FOLD_HOLDERS
CALL {
  UNWIND $source_ids AS source_id
  OPTIONAL MATCH (source:StandardNameSource {id: source_id})
  OPTIONAL MATCH (source)-[binding:PRODUCED_NAME]->(bound:StandardName)
  OPTIONAL MATCH (scalar:StandardName {id: source.produced_sn_id})
  WITH source_id, source, scalar,
       collect(DISTINCT {
         element_id: elementId(binding),
         target_id: bound.id,
         target_stage: bound.name_stage
       }) AS bindings
  RETURN collect({
    source_id: source_id,
    element_id: elementId(source),
    bindings: [binding IN bindings WHERE binding.target_id IS NOT NULL],
    scalar: CASE WHEN scalar IS NULL THEN null ELSE {
      target_id: scalar.id,
      target_stage: scalar.name_stage
    } END
  }) AS sources
}
CALL {
  UNWIND $backing_ids AS backing_id
  OPTIONAL MATCH (backing:IMASNode|FacilitySignal {id: backing_id})
  OPTIONAL MATCH (backing)-[projection:HAS_STANDARD_NAME]->(projected:StandardName)
  OPTIONAL MATCH (scalar:StandardName {id: backing.standard_name_id})
  WITH backing_id, backing, scalar,
       collect(DISTINCT {
         element_id: elementId(projection),
         target_id: projected.id,
         target_stage: projected.name_stage
       }) AS projections
  RETURN collect({
    backing_id: backing_id,
    element_id: elementId(backing),
    projections: [projection IN projections WHERE projection.target_id IS NOT NULL],
    scalar: CASE WHEN scalar IS NULL THEN null ELSE {
      target_id: scalar.id,
      target_stage: scalar.name_stage
    } END
  }) AS backings
}
RETURN sources, backings
"""

_REVERSE_FOLD_MUTATE_RETIRED = """
// ATOMIC_FOLD_REVERSE_RETIRED
MATCH (old:StandardName {id: $old_id})
WHERE elementId(old) = $old_element_id
SET old.name_stage = $name_stage,
    old.status = $status,
    old.validation_status = $validation_status,
    old.description = $description,
    old.documentation = $documentation,
    old.docs_stage = $docs_stage,
    old.unit = $unit,
    old.kind = $kind,
    // The fold does not write a name's physics_domain, so drift has already
    // proved the retired name carries the value the receipt recorded. The
    // scalar stays out of this statement: it, its source_domains and its
    // HAS_PHYSICS_DOMAIN edges belong to one writer, and rewriting a value
    // that did not move would restamp the decision record and the edges.
    old.source_paths = $source_paths,
    old.edit_status = $edit_status,
    old.updated_at = datetime($changed_at)
REMOVE old.superseded_from_stage
RETURN old.name_stage AS name_stage
"""

_REVERSE_FOLD_MUTATE_SURVIVOR = """
// ATOMIC_FOLD_REVERSE_SURVIVOR
MATCH (target:StandardName {id: $into_id})
WHERE elementId(target) = $target_element_id
SET target.name_stage = $name_stage,
    target.status = $status,
    target.documentation = $documentation,
    target.docs_stage = $docs_stage,
    target.source_paths = $source_paths,
    target.updated_at = datetime($changed_at)
RETURN target.name_stage AS name_stage
"""

_REVERSE_FOLD_MOVE_SOURCES = """
// ATOMIC_FOLD_REVERSE_SOURCES
MATCH (old:StandardName {id: $old_id}),
      (target:StandardName {id: $into_id})
WHERE elementId(old) = $old_element_id
  AND elementId(target) = $target_element_id
CALL (old, target) {
  UNWIND $sources AS expected
  MATCH (source:StandardNameSource {id: expected.id})
  WHERE elementId(source) = expected.element_id
  OPTIONAL MATCH (source)-[binding:PRODUCED_NAME]->(bound:StandardName)
  WHERE elementId(binding) IN expected.remove_binding_element_ids
  WITH source, old, collect(binding) AS bindings
  FOREACH (binding IN bindings | DELETE binding)
  CREATE (source)-[:PRODUCED_NAME]->(old)
  SET source.produced_sn_id = old.id
  RETURN count(DISTINCT source) AS sources_restored
}
CALL (old, target) {
  UNWIND $backings AS expected
  MATCH (backing)
  WHERE elementId(backing) = expected.element_id
  OPTIONAL MATCH (backing)-[projection:HAS_STANDARD_NAME]->(bound:StandardName)
  WHERE elementId(projection) IN expected.remove_projection_element_ids
  WITH backing, old, expected, collect(projection) AS projections
  FOREACH (projection IN projections | DELETE projection)
  CREATE (backing)-[:HAS_STANDARD_NAME]->(old)
  SET backing.standard_name_id = CASE
    WHEN expected.has_standard_name_id THEN expected.prior_standard_name_id
    ELSE backing.standard_name_id
  END
  RETURN count(DISTINCT backing) AS backings_restored
}
RETURN sources_restored, backings_restored
"""

_REVERSE_FOLD_CLOSE_LINEAGE = """
// ATOMIC_FOLD_REVERSE_LINEAGE
MATCH (target:StandardName {id: $into_id})-[edge:REFINED_FROM]->(old:StandardName {id: $old_id})
WHERE elementId(target) = $target_element_id
  AND elementId(old) = $old_element_id
  AND edge.writer = $writer
  AND edge.created_at = datetime($created_at)
WITH edge
DELETE edge
RETURN 1 AS removed
"""

_REVERSE_FOLD_EVENT = """
// ATOMIC_FOLD_REVERSE_EVENT
MATCH (old:StandardName {id: $old_id}),
      (target:StandardName {id: $into_id})
WHERE elementId(old) = $old_element_id
  AND elementId(target) = $target_element_id
CREATE (change:StandardNameChange {
  id: $change_id,
  // The pair is written in the direction the reversal moves the meaning: the
  // survivor no longer carries the retired name's quantity, so the meaning
  // returns to the retired name. The fold's own row keeps the opposite order.
  from_name: $into_id,
  to_name: $old_id,
  operation: 'unfold_identity',
  reason: $receipt,
  origin: 'catalog_edit',
  run_id: $run_id,
  changed_at: datetime($changed_at),
  internal: true
})
MERGE (old)-[:HAS_INTERNAL_CHANGE]->(change)
MERGE (target)-[:HAS_INTERNAL_CHANGE]->(change)
RETURN change.id AS change_id
"""


def _reverse_fold_bound_sources(state: dict[str, Any], side: str) -> set[str]:
    """The producing sources a normalised fold state binds to one name."""
    name_id = state["names"][side].get("id")
    bound: set[str] = set()
    for source in state.get("sources") or []:
        if (source.get("scalar_target") or {}).get("target_id") == name_id:
            bound.add(source["id"])
        for binding in source.get("bindings") or []:
            if binding.get("target_id") == name_id:
                bound.add(source["id"])
    return bound


def _reverse_fold_bound_backings(state: dict[str, Any], side: str) -> set[str]:
    """The IMAS nodes whose standard-name projection points at one name."""
    name_id = state["names"][side].get("id")
    bound: set[str] = set()
    for backing in state.get("backings") or []:
        if backing.get("id"):
            for projection in backing.get("projections") or []:
                if projection.get("target_id") == name_id:
                    bound.add(backing["id"])
    return bound


def _reverse_fold_text_digest(properties: dict[str, Any]) -> str:
    """A digest of the recorded text a name stores, for round-trip proof.

    The documentation lifecycle is excluded, because the reversal keeps its
    current values by design and a release of unproduced attempts may have
    moved them after the fold.

    ``source_paths`` is sorted so the digest measures the set a name holds
    rather than the order a particular write happened to store it in.
    """
    payload: dict[str, Any] = {}
    for name_field in _REVERSE_FOLD_TEXT_FIELDS:
        value = properties.get(name_field)
        if name_field == "source_paths" and isinstance(value, list):
            value = sorted(value)
        payload[name_field] = value
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reverse_fold_receipt_problem(receipt: Any, old: str, into: str) -> str | None:
    """Why this recorded fold's receipt cannot reconstruct its pre-fold text."""
    if not isinstance(receipt, dict):
        return "the recorded fold change carries no parseable receipt"
    missing = sorted(_REVERSE_FOLD_REQUIRED_RECEIPT_KEYS - set(receipt))
    if missing:
        return "the recorded fold receipt carries no " + ", ".join(
            repr(key) for key in missing
        )
    if (
        receipt.get("receipt_type") != _FOLD_RECEIPT_TYPE
        or receipt.get("schema_version") != _FOLD_RECEIPT_SCHEMA
        or receipt.get("mechanism") != _FOLD_REASON
    ):
        return "the recorded fold receipt is not a fold receipt this code can read"
    if receipt.get("old_id") != old or receipt.get("into_id") != into:
        return "the recorded fold receipt names a different pair"
    before = receipt.get("before")
    if not isinstance(before, dict) or not isinstance(
        before.get("old_properties"), dict
    ):
        return (
            "the recorded fold receipt carries no 'before.old_properties' "
            "snapshot of the retired name"
        )
    if not isinstance(before.get("target_properties"), dict):
        return (
            "the recorded fold receipt carries no 'before.target_properties' snapshot"
        )
    if not isinstance(receipt.get("expected_after"), dict):
        return "the recorded fold receipt carries no expected post-fold state"
    source_ids = receipt.get("source_ids")
    backing_ids = receipt.get("backing_ids")
    if not isinstance(source_ids, list) or not isinstance(backing_ids, list):
        return "the recorded fold receipt carries no source or backing list"
    if len(source_ids) != receipt.get("source_count") or len(
        backing_ids
    ) != receipt.get("projection_count"):
        return (
            "the recorded fold receipt's source or backing cardinality is inconsistent"
        )
    return None


def _reverse_fold_read_holders(
    rows: list[Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Index the holder reading by source id and by backing id."""
    sources: dict[str, dict[str, Any]] = {}
    backings: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = dict(raw)
        for item in row.get("sources") or []:
            source_id = (item or {}).get("source_id")
            if source_id:
                sources[source_id] = item
        for item in row.get("backings") or []:
            backing_id = (item or {}).get("backing_id")
            if backing_id:
                backings[backing_id] = item
    return {"sources": sources, "backings": backings}


def _reverse_fold_holder_ids(
    receipt: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Every source and backing the survivor held when the fold landed.

    The receipt lists what the fold moved onto the survivor; the survivor also
    held sources of its own before the fold, and one of those can leave it the
    same way. Both sets are looked up so a binding the survivor gave up is read
    from the graph rather than reported as a vanished node.
    """
    after_state = receipt["expected_after"]
    source_ids = set(receipt["source_ids"]) | _reverse_fold_bound_sources(
        after_state, "target"
    )
    backing_ids = set(receipt["backing_ids"]) | _reverse_fold_bound_backings(
        after_state, "target"
    )
    return sorted(source_ids), sorted(backing_ids)


def _reverse_fold_live_holders(
    links: list[dict[str, Any]], scalar: Any = None
) -> list[str]:
    """The live names that hold a source or backing, from its links."""
    live: set[str] = set()
    for link in links or []:
        target_id = (link or {}).get("target_id")
        if target_id and link.get("target_stage") in _FOLD_LIVE_STAGES:
            live.add(target_id)
    if isinstance(scalar, dict):
        target_id = scalar.get("target_id")
        if target_id and scalar.get("target_stage") in _FOLD_LIVE_STAGES:
            live.add(target_id)
    return sorted(live)


def _reverse_fold_kept_moves(
    snapshot: dict[str, Any],
    receipt: dict[str, Any],
    holders: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Sources and backings the survivor gave up to another live name.

    A source or backing the fold moved onto the survivor, which the survivor no
    longer holds and which another live name holds now, was moved by sanctioned
    work after the fold. The reversal keeps that binding, leaves it out of what
    it restores, and reports it with the name that holds it. One that left the
    survivor and is held by no live name is not a move the reversal can leave
    alone, and one the survivor gained was never its to restore: both refuse.
    """
    after_state = receipt["expected_after"]
    current_state = _fold_verification_state(snapshot)
    into = receipt["into_id"]
    pair = {receipt["old_id"], into}
    kept_sources: list[dict[str, Any]] = []
    kept_backings: list[dict[str, Any]] = []
    refusals: list[str] = []

    for kind, bind_key, bound, holder_key, link_key in (
        (
            "producing source",
            _reverse_fold_bound_sources,
            "sources",
            "source",
            "bindings",
        ),
        (
            "data-dictionary backing",
            _reverse_fold_bound_backings,
            "backings",
            "backing",
            "projections",
        ),
    ):
        after_items = bind_key(after_state, "target")
        now_items = bind_key(current_state, "target")
        moved = set(receipt[f"{holder_key}_ids"])
        index = holders.get(bound) or {}
        for item_id in sorted(now_items - after_items):
            refusals.append(
                f"surviving name {into!r} gained {kind} {item_id!r} since the fold"
            )
        for item_id in sorted((now_items & after_items) & moved):
            info = index.get(item_id) or {}
            others = [
                name
                for name in _reverse_fold_live_holders(
                    info.get(link_key) or [], info.get("scalar")
                )
                if name not in pair
            ]
            if others:
                refusals.append(
                    f"surviving name {into!r} holds {kind} {item_id!r}, which "
                    f"{', '.join(others)} also holds"
                )
        for item_id in sorted(after_items - now_items):
            info = index.get(item_id) or {}
            if not info.get("element_id"):
                refusals.append(
                    f"surviving name {into!r} gave up {kind} {item_id!r}, which "
                    "no longer exists in the graph"
                )
                continue
            live = [
                name
                for name in _reverse_fold_live_holders(
                    info.get(link_key) or [], info.get("scalar")
                )
                if name not in pair
            ]
            if len(live) == 1:
                item = {holder_key: item_id, "held_by": live[0], "fold_left": into}
                if bound == "sources":
                    kept_sources.append(item)
                else:
                    kept_backings.append(item)
            elif not live:
                refusals.append(
                    f"surviving name {into!r} gave up {kind} {item_id!r} and no "
                    "live name holds it"
                )
            else:
                refusals.append(
                    f"surviving name {into!r} gave up {kind} {item_id!r} and "
                    f"several live names hold it: {', '.join(live)}"
                )
    return kept_sources, kept_backings, refusals


def _reverse_fold_kept_paths(
    kept_sources: list[dict[str, Any]], kept_backings: list[dict[str, Any]]
) -> set[str]:
    """The ``source_paths`` entries a kept source or backing still names."""
    paths = {item["source"] for item in kept_sources}
    for item in kept_backings:
        paths.add(item["backing"])
        paths.add(f"dd:{item['backing']}")
    return paths


def _reverse_fold_kept_lifecycle(
    snapshot: dict[str, Any], receipt: dict[str, Any]
) -> list[dict[str, Any]]:
    """Documentation-lifecycle values the reversal keeps instead of restoring.

    A lifecycle field still holding the value the fold left is bookkeeping the
    fold never touched, and the reversal writes that same value back. One that
    moved since the fold is a release of unproduced documentation attempts: it
    changed no recorded text, so the reversal keeps what it holds now and
    reports it here rather than restoring the older stage.
    """
    before_state = _fold_verification_state(receipt["before"])
    after_state = receipt["expected_after"]
    current_state = _fold_verification_state(snapshot)
    kept: list[dict[str, Any]] = []
    for side, label in (("old", "retired name"), ("target", "surviving name")):
        now_properties = current_state["names"].get(side) or {}
        was = before_state["names"].get(side) or {}
        after = after_state["names"].get(side) or {}
        for name_field in _REVERSE_FOLD_DOCS_LIFECYCLE_FIELDS:
            now = now_properties.get(name_field)
            if now != after.get(name_field) and now != was.get(name_field):
                kept.append(
                    {
                        "name": label,
                        "field": name_field,
                        "kept": now,
                        "fold_left": after.get(name_field),
                        "pre_fold": was.get(name_field),
                    }
                )
    return kept


def _reverse_fold_drift(
    snapshot: dict[str, Any],
    receipt: dict[str, Any],
    *,
    kept_sources: list[dict[str, Any]] | None = None,
    kept_backings: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Every recorded identity fact that changed after the fold would refuse it.

    Each restored field is compared with the fold's recorded pre-fold value and
    its recorded post-fold value. A field holding neither was written after the
    fold, so restoring it would overwrite work this class is not authorised to
    undo; the change is named so the operator can read what it is.

    The documentation lifecycle is one exception and is not compared here: a
    release of unproduced documentation attempts moves those fields while
    changing no recorded text, and the reversal keeps their current values
    rather than refusing or overwriting them. The other is a source or backing
    the survivor gave up to another live name, whose binding the reversal keeps;
    those are passed in as ``kept_sources`` and ``kept_backings`` so the
    survivor's recorded word lists are compared with what the reversal will
    actually leave, not with the fold's record alone.
    """
    kept_sources = kept_sources or []
    kept_backings = kept_backings or []
    kept_paths = _reverse_fold_kept_paths(kept_sources, kept_backings)
    before_state = _fold_verification_state(receipt["before"])
    after_state = receipt["expected_after"]
    current_state = _fold_verification_state(snapshot)
    changed: list[str] = []
    for side, label, fields in (
        ("old", "retired name", _REVERSE_FOLD_RESTORED_FIELDS),
        ("target", "surviving name", _REVERSE_FOLD_TARGET_FIELDS),
    ):
        now_properties = current_state["names"].get(side) or {}
        was = before_state["names"].get(side) or {}
        after = after_state["names"].get(side) or {}
        for name_field in fields:
            if name_field in _REVERSE_FOLD_DOCS_LIFECYCLE_FIELDS:
                continue
            if side == "target" and name_field == "source_paths":
                continue
            now = now_properties.get(name_field)
            if now != after.get(name_field) and now != was.get(name_field):
                changed.append(
                    f"{label} {name_field!r} changed since the fold: now {now!r}, "
                    f"the fold left {after.get(name_field)!r}, pre-fold was "
                    f"{was.get(name_field)!r}"
                )
    now_target_paths = list(current_state["names"]["target"].get("source_paths") or [])
    expected_target_paths = [
        path
        for path in after_state["names"]["target"].get("source_paths") or []
        if path not in kept_paths
    ]
    if sorted(now_target_paths) != sorted(expected_target_paths):
        changed.append(
            "surviving name 'source_paths' changed since the fold: now "
            f"{sorted(now_target_paths)}, the fold left "
            f"{sorted(after_state['names']['target'].get('source_paths') or [])} "
            "less the paths it gave up "
            f"{sorted(kept_paths)}"
        )
    for side, label in (("old", "retired name"), ("target", "surviving name")):
        now_sources = _reverse_fold_bound_sources(current_state, side)
        after_sources = _reverse_fold_bound_sources(after_state, side)
        added_sources = now_sources - after_sources
        if added_sources:
            changed.append(
                f"{label} producing sources changed since the fold: "
                f"added {sorted(added_sources)}"
            )
        now_backings = _reverse_fold_bound_backings(current_state, side)
        after_backings = _reverse_fold_bound_backings(after_state, side)
        added_backings = now_backings - after_backings
        if added_backings:
            changed.append(
                f"{label} data-dictionary backings changed since the fold: "
                f"added {sorted(added_backings)}"
            )
        if side == "old":
            removed_sources = after_sources - now_sources
            if removed_sources:
                changed.append(
                    f"{label} producing sources changed since the fold: "
                    f"removed {sorted(removed_sources)}"
                )
            removed_backings = after_backings - now_backings
            if removed_backings:
                changed.append(
                    f"{label} data-dictionary backings changed since the fold: "
                    f"removed {sorted(removed_backings)}"
                )
    now_lineage = [
        relationship
        for relationship in current_state.get("lineage") or []
        if relationship.get("start_id") == receipt["into_id"]
        and relationship.get("end_id") == receipt["old_id"]
    ]
    after_lineage = [
        relationship
        for relationship in after_state.get("lineage") or []
        if relationship.get("start_id") == receipt["into_id"]
        and relationship.get("end_id") == receipt["old_id"]
    ]
    if now_lineage != after_lineage:
        changed.append(
            f"the fold's lineage edge {receipt['into_id']!r} -[:REFINED_FROM]-> "
            f"{receipt['old_id']!r} changed since the fold: now {now_lineage}, "
            f"the fold left {after_lineage}"
        )
    return changed


def _reverse_fold_later_identity(
    snapshot: dict[str, Any], receipt: dict[str, Any]
) -> list[str]:
    """A fold or rename recorded after the fold being reversed.

    Reversing the selected fold would restore a name that has since been moved
    or given a successor spelling, so the later event is named rather than
    overwritten. Rows are ordered by the instant they carry, which is the order
    the graph wrote them.
    """
    changes = [
        change
        for change in snapshot.get("changes") or []
        if (change.get("properties") or {}).get("changed_at")
    ]
    changes.sort(
        key=lambda change: (
            str((change.get("properties") or {}).get("changed_at") or ""),
            str((change.get("properties") or {}).get("id") or ""),
        )
    )
    fold_change_id = receipt.get("change_id")
    position = next(
        (
            index
            for index, change in enumerate(changes)
            if (change.get("properties") or {}).get("id") == fold_change_id
        ),
        None,
    )
    if position is None:
        return [
            "the fold change this receipt belongs to is no longer readable in "
            "the pair's recorded history"
        ]
    names = {receipt["old_id"], receipt["into_id"]}
    later = []
    for change in changes[position + 1 :]:
        properties = change.get("properties") or {}
        operation = properties.get("operation")
        touched = {properties.get("from_name"), properties.get("to_name")} & names
        if not touched:
            continue
        if operation == "fold_identity":
            later.append(
                "a later fold (change "
                f"{properties.get('id')!r}) moved "
                f"{properties.get('from_name')!r} into "
                f"{properties.get('to_name')!r} at "
                f"{properties.get('changed_at')}, touching "
                + ", ".join(sorted(name for name in touched if name))
            )
        elif operation == "semantics_preserving_rename":
            later.append(
                f"{properties.get('from_name')!r} was renamed to "
                f"{properties.get('to_name')!r} after the fold (change "
                f"{properties.get('id')!r} at {properties.get('changed_at')})"
            )
    return later


def _reverse_fold_active_writers(transaction: Any) -> list[str]:
    """Names or sources another standard-name writer currently claims."""
    rows = list(transaction.run(_REVERSE_FOLD_ACTIVE_WRITER_QUERY))
    if not rows:
        return []
    total = int(dict(rows[0]).get("total") or 0)
    if not total:
        return []
    ids = [str(item) for item in (dict(rows[0]).get("ids") or [])]
    suffix = f" (first {len(ids)}: {', '.join(ids)})" if ids else ""
    return [f"{total} claimed standard-name name(s) or source(s){suffix}"]


def _reverse_fold_expected_properties(
    before: dict[str, Any],
    kept: list[dict[str, Any]],
    label: str,
    *,
    kept_paths: set[str] | None = None,
) -> dict[str, Any]:
    """Pre-fold properties, with each kept lifecycle field at its current value.

    ``source_paths`` loses the paths a kept source or backing still names: the
    name no longer holds them, so restoring the pre-fold list verbatim would
    claim paths it does not produce.
    """
    expected = dict(before)
    for item in kept:
        if item["name"] == label:
            expected[item["field"]] = item["kept"]
    if kept_paths and isinstance(expected.get("source_paths"), list):
        expected["source_paths"] = [
            path for path in expected["source_paths"] if path not in kept_paths
        ]
    return expected


def _reverse_fold_plan(
    receipt: dict[str, Any],
    before_state: dict[str, Any],
    *,
    old: str,
    into: str,
    reason: str,
    active_writers: list[str],
    snapshot: dict[str, Any],
    kept: list[dict[str, Any]],
    kept_sources: list[dict[str, Any]],
    kept_backings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Everything the reversal would write, in the order it would write it."""
    kept_paths = _reverse_fold_kept_paths(kept_sources, kept_backings)
    old_before = _reverse_fold_expected_properties(
        before_state["names"]["old"], kept, "retired name", kept_paths=kept_paths
    )
    target_before = _reverse_fold_expected_properties(
        before_state["names"]["target"],
        kept,
        "surviving name",
        kept_paths=kept_paths,
    )
    kept_source_ids = {item["source"] for item in kept_sources}
    kept_backing_ids = {item["backing"] for item in kept_backings}
    sources = []
    for source in snapshot.get("sources") or []:
        if source["id"] not in set(receipt["source_ids"]):
            continue
        if source["id"] in kept_source_ids:
            continue
        remove = [
            binding.get("element_id")
            for binding in source.get("bindings") or []
            if binding.get("target_id") in {old, into}
        ]
        sources.append(
            {
                "source": source["id"],
                "remove_bindings_to": sorted(
                    {
                        binding.get("target_id")
                        for binding in source.get("bindings") or []
                        if binding.get("target_id") in {old, into}
                    }
                ),
                "bind_to": old,
                "_remove_binding_element_ids": remove,
            }
        )
    backings = []
    for backing in snapshot.get("backings") or []:
        if backing["id"] not in set(receipt["backing_ids"]):
            continue
        if backing["id"] in kept_backing_ids:
            continue
        projections = [
            projection.get("target_id")
            for projection in backing.get("projections") or []
            if projection.get("target_id") in {old, into}
        ]
        backings.append(
            {
                "backing": backing["id"],
                "remove_projections_to": sorted(set(projections)),
                "bind_to": old,
            }
        )
    return {
        "retired_name": {
            "name": old,
            "set": {
                field: old_before.get(field)
                for field in _REVERSE_FOLD_RESTORED_FIELDS
                if (snapshot["old_properties"].get(field)) != old_before.get(field)
            },
            "remove": ["superseded_from_stage"],
        },
        "surviving_name": {
            "name": into,
            "set": {
                field: target_before.get(field)
                for field in _REVERSE_FOLD_TARGET_FIELDS
                if (snapshot["target_properties"].get(field))
                != target_before.get(field)
            },
        },
        "sources_to_retired": sources,
        "backings_to_retired": backings,
        "lineage_removed": {
            "type": "REFINED_FROM",
            "start": into,
            "end": old,
        },
        "change_row": {
            "operation": "unfold_identity",
            "from": into,
            "to": old,
            "reason": reason,
        },
        "documentation_lifecycle_kept": kept,
        "sources_kept": kept_sources,
        "backings_kept": kept_backings,
        "active_writers": active_writers,
    }


@retry_on_deadlock()
def reverse_fold(
    old: str,
    into: str,
    *,
    reason: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Restore a name a fold retired, from the snapshot the fold recorded.

    ``supersede_into`` writes a typed receipt on the ``StandardNameChange`` it
    creates, carrying the whole identity of both names as they stood before the
    fold. This reads that receipt back and writes the retired name, its Data
    Dictionary sources, its backings and its children's live parent into the
    state they held then, and closes the lineage edge the fold drew with a
    reversal row that names the reason. Nothing is recomposed: a field the
    receipt does not carry is refused, not reconstructed.

    A dry run prints every change it would make and checks the same structural
    refusals. It does not enforce the active-writer gate, because a dry run
    writes nothing and its reading is the reason an operator runs it while the
    catalog is busy; the write refuses while any other standard-name writer
    holds a claim.

    The documentation lifecycle — the documentation stage, the edit status and
    the documentation attempt counters — is not recorded text. A release of
    unproduced documentation attempts moves those fields while leaving every
    name, description and documentation byte in place, so the reversal keeps
    the value each holds now and reports it, and only a moved recorded field
    refuses.

    A source or backing the survivor has given up to another live name is
    likewise kept where it is: sanctioned work moved it after the fold, so the
    reversal leaves that binding, excludes it from what it restores, and
    reports it with the name that holds it. One the survivor gained since the
    fold, or one it gave up and no live name holds, refuses.
    """
    old = (old or "").strip()
    into = (into or "").strip()
    reason = (reason or "").strip()
    if not old or not into:
        return _fold_refusal(
            "both the retired name and the name it was folded into are required"
        )
    if old == into:
        return _fold_refusal(
            "the retired name and the name it was folded into are the same name"
        )
    if not reason:
        return _fold_refusal("reversing a fold requires a reason")

    with GraphClient() as graph:
        with graph.session() as session:
            transaction = session.begin_transaction()
            try:
                snapshot = _fold_snapshot(transaction, old, into)
                if snapshot is None:
                    transaction.rollback()
                    return _fold_refusal(f"name {old!r} or {into!r} was not found")
                events = sorted(
                    snapshot.get("fold_events") or [],
                    key=lambda event: str(
                        (event.get("properties") or {}).get("changed_at") or ""
                    ),
                )
                if not events:
                    transaction.rollback()
                    return _fold_refusal(
                        f"{old!r} was never folded into {into!r}: the graph holds "
                        "no fold_identity change for that pair"
                    )
                event = events[-1]
                event_properties = event.get("properties") or {}
                fold_change_id = event_properties.get("id")
                if not fold_change_id:
                    transaction.rollback()
                    return _fold_refusal(
                        "the recorded fold change carries no identifier"
                    )
                reversal_rows = [
                    change
                    for change in snapshot.get("changes") or []
                    if (change.get("properties") or {}).get("operation")
                    == "unfold_identity"
                    and _reverse_fold_event_closes(
                        (change.get("properties") or {}).get("reason") or "",
                        fold_change_id,
                    )
                ]
                current_stage = snapshot["old_properties"].get("name_stage")
                if current_stage != "superseded":
                    transaction.rollback()
                    if reversal_rows:
                        return _fold_refusal(
                            f"{old!r} is already live at name_stage="
                            f"{current_stage!r}; the fold of {old!r} into {into!r} "
                            "was already reversed by change "
                            f"{(reversal_rows[0].get('properties') or {}).get('id')}"
                        )
                    return _fold_refusal(
                        f"{old!r} is not superseded (name_stage="
                        f"{current_stage!r}), so there is no fold of it into "
                        f"{into!r} to reverse"
                    )
                try:
                    receipt = json.loads(event_properties.get("reason") or "")
                except (TypeError, ValueError):
                    receipt = None
                problem = _reverse_fold_receipt_problem(receipt, old, into)
                if problem is not None:
                    transaction.rollback()
                    return _fold_refusal(
                        f"the graph holds no recorded change carrying {old!r}'s "
                        f"prior text: {problem} (fold change {fold_change_id}); "
                        "nothing can be restored without guesswork"
                    )
                holder_source_ids, holder_backing_ids = _reverse_fold_holder_ids(
                    receipt
                )
                holders = _reverse_fold_read_holders(
                    list(
                        transaction.run(
                            _REVERSE_FOLD_HOLDER_QUERY,
                            source_ids=holder_source_ids,
                            backing_ids=holder_backing_ids,
                        )
                    )
                )
                kept_sources, kept_backings, kept_refusals = _reverse_fold_kept_moves(
                    snapshot, receipt, holders
                )
                drift = kept_refusals + _reverse_fold_drift(
                    snapshot,
                    receipt,
                    kept_sources=kept_sources,
                    kept_backings=kept_backings,
                )
                drift += _reverse_fold_later_identity(snapshot, receipt)
                if drift:
                    transaction.rollback()
                    return _fold_refusal(
                        f"{old!r} or {into!r} changed since the fold in a way the "
                        "reversal would overwrite: " + "; ".join(drift)
                    )
                before_state = _fold_verification_state(receipt["before"])
                kept = _reverse_fold_kept_lifecycle(snapshot, receipt)
                kept_paths = _reverse_fold_kept_paths(kept_sources, kept_backings)
                active_writers = _reverse_fold_active_writers(transaction)
                plan = _reverse_fold_plan(
                    receipt,
                    before_state,
                    old=old,
                    into=into,
                    reason=reason,
                    active_writers=active_writers,
                    snapshot=snapshot,
                    kept=kept,
                    kept_sources=kept_sources,
                    kept_backings=kept_backings,
                )
                if dry_run:
                    transaction.rollback()
                    return {
                        "ok": True,
                        "old_id": old,
                        "into_id": into,
                        "fold_change_id": fold_change_id,
                        "predecessor_stage": receipt["predecessor_stage"],
                        "dry_run": True,
                        "already_superseded": False,
                        "sources_restored": len(plan["sources_to_retired"]),
                        "backings_restored": len(plan["backings_to_retired"]),
                        "active_writers": active_writers,
                        "documentation_lifecycle_kept": kept,
                        "sources_kept": kept_sources,
                        "backings_kept": kept_backings,
                        "mutation_plan": plan,
                        "text_digest_before_fold": {
                            "retired": _reverse_fold_text_digest(
                                before_state["names"]["old"]
                            ),
                            "surviving": _reverse_fold_text_digest(
                                before_state["names"]["target"]
                            ),
                        },
                    }
                if active_writers:
                    transaction.rollback()
                    return _fold_refusal(
                        "another standard-name writer is active: "
                        + "; ".join(active_writers)
                    )

                participants = _fold_participant_ids(snapshot)
                lock_rows = list(
                    transaction.run(_FOLD_LOCK_QUERY, element_ids=participants)
                )
                locked = int(dict(lock_rows[0]).get("locked") or 0) if lock_rows else 0
                if locked != len(participants):
                    raise RuntimeError(
                        "fold reversal participant set changed before locking"
                    )
                locked_snapshot = _fold_snapshot(transaction, old, into)
                if locked_snapshot is None or locked_snapshot.get(
                    "_cas_signature"
                ) != snapshot.get("_cas_signature"):
                    raise RuntimeError(
                        "fold reversal graph state changed after preflight snapshot"
                    )
                locked_holders = _reverse_fold_read_holders(
                    list(
                        transaction.run(
                            _REVERSE_FOLD_HOLDER_QUERY,
                            source_ids=holder_source_ids,
                            backing_ids=holder_backing_ids,
                        )
                    )
                )
                (
                    locked_kept_sources,
                    locked_kept_backings,
                    locked_kept_refusals,
                ) = _reverse_fold_kept_moves(locked_snapshot, receipt, locked_holders)
                if (
                    locked_kept_sources != kept_sources
                    or locked_kept_backings != kept_backings
                ):
                    raise RuntimeError(
                        "fold reversal kept sources changed after the preflight "
                        "snapshot"
                    )
                locked_drift = locked_kept_refusals + _reverse_fold_drift(
                    locked_snapshot,
                    receipt,
                    kept_sources=locked_kept_sources,
                    kept_backings=locked_kept_backings,
                )
                locked_drift += _reverse_fold_later_identity(locked_snapshot, receipt)
                if locked_drift:
                    transaction.rollback()
                    return _fold_refusal(
                        f"{old!r} or {into!r} changed since the fold in a way the "
                        "reversal would overwrite: " + "; ".join(locked_drift)
                    )

                locked_kept = _reverse_fold_kept_lifecycle(locked_snapshot, receipt)
                if locked_kept != kept:
                    raise RuntimeError(
                        "fold reversal documentation lifecycle changed after the "
                        "preflight snapshot"
                    )

                change_id = f"sn-change:{uuid.uuid4()}"
                run_id = f"sn-unfold:{uuid.uuid4()}"
                changed_at = DateTime.from_native(datetime.now(UTC)).iso_format()
                old_before = _reverse_fold_expected_properties(
                    before_state["names"]["old"],
                    kept,
                    "retired name",
                    kept_paths=kept_paths,
                )
                target_before = _reverse_fold_expected_properties(
                    before_state["names"]["target"],
                    kept,
                    "surviving name",
                    kept_paths=kept_paths,
                )
                transaction.run(
                    _REVERSE_FOLD_MUTATE_RETIRED,
                    old_id=old,
                    old_element_id=locked_snapshot["old_element_id"],
                    name_stage=old_before["name_stage"],
                    status=old_before.get("status"),
                    validation_status=old_before.get("validation_status"),
                    description=old_before.get("description"),
                    documentation=old_before.get("documentation"),
                    docs_stage=old_before.get("docs_stage"),
                    unit=old_before.get("unit"),
                    kind=old_before.get("kind"),
                    source_paths=old_before.get("source_paths"),
                    edit_status=old_before.get("edit_status"),
                    changed_at=changed_at,
                ).consume()
                transaction.run(
                    _REVERSE_FOLD_MUTATE_SURVIVOR,
                    into_id=into,
                    target_element_id=locked_snapshot["target_element_id"],
                    name_stage=target_before["name_stage"],
                    status=target_before.get("status"),
                    documentation=target_before.get("documentation"),
                    docs_stage=target_before.get("docs_stage"),
                    source_paths=target_before.get("source_paths"),
                    changed_at=changed_at,
                ).consume()
                source_rows = list(
                    transaction.run(
                        _REVERSE_FOLD_MOVE_SOURCES,
                        old_id=old,
                        into_id=into,
                        old_element_id=locked_snapshot["old_element_id"],
                        target_element_id=locked_snapshot["target_element_id"],
                        sources=[
                            {
                                "id": item["source"],
                                "element_id": next(
                                    source["element_id"]
                                    for source in locked_snapshot.get("sources") or []
                                    if source["id"] == item["source"]
                                ),
                                "remove_binding_element_ids": item[
                                    "_remove_binding_element_ids"
                                ],
                            }
                            for item in plan["sources_to_retired"]
                        ],
                        backings=[
                            {
                                "element_id": next(
                                    backing["element_id"]
                                    for backing in locked_snapshot.get("backings") or []
                                    if backing["id"] == item["backing"]
                                ),
                                "remove_projection_element_ids": [
                                    projection["element_id"]
                                    for backing in locked_snapshot.get("backings") or []
                                    if backing["id"] == item["backing"]
                                    for projection in backing.get("projections") or []
                                    if projection.get("target_id") in {old, into}
                                ],
                                "has_standard_name_id": has_scalar,
                                "prior_standard_name_id": prior_scalar,
                            }
                            for item in plan["backings_to_retired"]
                            for has_scalar, prior_scalar in (
                                _reverse_fold_prior_standard_name_id(
                                    receipt["before"], item["backing"]
                                ),
                            )
                        ],
                    )
                )
                if len(source_rows) != 1:
                    raise RuntimeError(
                        "fold reversal source migration returned no receipt"
                    )
                moved = dict(source_rows[0])
                if int(moved.get("sources_restored") or 0) != len(
                    plan["sources_to_retired"]
                ):
                    raise RuntimeError(
                        "fold reversal source set changed during migration"
                    )
                if int(moved.get("backings_restored") or 0) != len(
                    plan["backings_to_retired"]
                ):
                    raise RuntimeError(
                        "fold reversal backing set changed during migration"
                    )
                lineage_written = [
                    relationship
                    for relationship in (receipt["expected_after"].get("lineage") or [])
                    if relationship.get("start_id") == into
                    and relationship.get("end_id") == old
                ]
                if len(lineage_written) != 1:
                    raise RuntimeError(
                        "the recorded fold did not write exactly one lineage edge"
                    )
                lineage_properties = lineage_written[0].get("properties") or {}
                close_rows = list(
                    transaction.run(
                        _REVERSE_FOLD_CLOSE_LINEAGE,
                        old_id=old,
                        into_id=into,
                        old_element_id=locked_snapshot["old_element_id"],
                        target_element_id=locked_snapshot["target_element_id"],
                        writer=lineage_properties.get("writer"),
                        created_at=lineage_properties.get("created_at"),
                    )
                )
                if len(close_rows) != 1:
                    raise RuntimeError(
                        "the fold's lineage edge could not be closed exactly once"
                    )
                reversal_receipt = json.dumps(
                    {
                        "receipt_type": "standard_name_identity_unfold",
                        "schema_version": _FOLD_RECEIPT_SCHEMA,
                        "closes_fold_change_id": fold_change_id,
                        "run_id": run_id,
                        "change_id": change_id,
                        "old_id": old,
                        "into_id": into,
                        "reason": reason,
                        "restored_stage": old_before["name_stage"],
                        "documentation_lifecycle_kept": kept,
                        "sources_restored": [
                            item["source"] for item in plan["sources_to_retired"]
                        ],
                        "backings_restored": [
                            item["backing"] for item in plan["backings_to_retired"]
                        ],
                        "sources_kept": kept_sources,
                        "backings_kept": kept_backings,
                        "lineage_closed": {
                            "type": "REFINED_FROM",
                            "start": into,
                            "end": old,
                            "properties": lineage_properties,
                        },
                        "changed_at": changed_at,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                event_rows = list(
                    transaction.run(
                        _REVERSE_FOLD_EVENT,
                        old_id=old,
                        into_id=into,
                        old_element_id=locked_snapshot["old_element_id"],
                        target_element_id=locked_snapshot["target_element_id"],
                        change_id=change_id,
                        run_id=run_id,
                        receipt=reversal_receipt,
                        changed_at=changed_at,
                    )
                )
                if len(event_rows) != 1:
                    raise RuntimeError(
                        "fold reversal event cardinality was not exactly one"
                    )

                post_snapshot = _fold_snapshot(transaction, old, into)
                if post_snapshot is None:
                    raise RuntimeError("fold reversal post-state could not be read")
                _reverse_fold_postflight(
                    post_snapshot,
                    {"names": {"old": old_before, "target": target_before}},
                    receipt,
                    fold_change_id=fold_change_id,
                    reversal_change_id=change_id,
                    expected_stage=old_before["name_stage"],
                    kept_sources=kept_sources,
                    kept_backings=kept_backings,
                )
                transaction.commit()
                return {
                    "ok": True,
                    "old_id": old,
                    "into_id": into,
                    "fold_change_id": fold_change_id,
                    "change_id": change_id,
                    "run_id": run_id,
                    "predecessor_stage": old_before["name_stage"],
                    "dry_run": False,
                    "already_superseded": False,
                    "sources_restored": len(plan["sources_to_retired"]),
                    "backings_restored": len(plan["backings_to_retired"]),
                    "active_writers": active_writers,
                    "documentation_lifecycle_kept": kept,
                    "sources_kept": kept_sources,
                    "backings_kept": kept_backings,
                    "text_digest_before_fold": {
                        "retired": _reverse_fold_text_digest(
                            before_state["names"]["old"]
                        ),
                        "surviving": _reverse_fold_text_digest(
                            before_state["names"]["target"]
                        ),
                    },
                    "mutation_plan": plan,
                }
            except BaseException:
                with suppress(Exception):
                    transaction.rollback()
                raise


def _reverse_fold_prior_standard_name_id(
    before_snapshot: dict[str, Any], backing_id: str
) -> tuple[bool, Any]:
    """The ``standard_name_id`` a backing carried before the fold.

    The fold rewrote the scalar only for a backing that carried one, so the
    reversal must know whether to write it back at all: writing null onto a
    backing that never held the scalar would invent a property.
    """
    for backing in before_snapshot.get("backings") or []:
        if backing.get("id") == backing_id:
            properties = backing.get("properties") or {}
            return (
                "standard_name_id" in properties,
                properties.get("standard_name_id"),
            )
    return (False, None)


def _reverse_fold_event_closes(reason: str, fold_change_id: str) -> bool:
    try:
        receipt = json.loads(reason)
    except (TypeError, ValueError):
        return False
    return (
        isinstance(receipt, dict)
        and receipt.get("receipt_type") == "standard_name_identity_unfold"
        and receipt.get("closes_fold_change_id") == fold_change_id
    )


def _reverse_fold_postflight(
    post_snapshot: dict[str, Any],
    before_state: dict[str, Any],
    receipt: dict[str, Any],
    *,
    fold_change_id: str,
    reversal_change_id: str,
    expected_stage: str,
    kept_sources: list[dict[str, Any]] | None = None,
    kept_backings: list[dict[str, Any]] | None = None,
) -> None:
    """Refuse to commit unless the read-back is the state the reversal promised."""
    post_state = _fold_verification_state(post_snapshot)
    old_name = post_state["names"]["old"]
    target_name = post_state["names"]["target"]
    before_old = before_state["names"]["old"]
    before_target = before_state["names"]["target"]
    if old_name.get("name_stage") != expected_stage:
        raise RuntimeError(
            "fold reversal postflight: retired name stage is "
            f"{old_name.get('name_stage')!r}, not {expected_stage!r}"
        )
    if "superseded_from_stage" in old_name:
        raise RuntimeError(
            "fold reversal postflight: retired name still carries superseded_from_stage"
        )
    for name_field in _REVERSE_FOLD_RESTORED_FIELDS:
        expected = before_old.get(name_field)
        if name_field == "source_paths":
            expected = sorted(expected or [])
            actual = sorted(old_name.get(name_field) or [])
        else:
            actual = old_name.get(name_field)
        if actual != expected:
            raise RuntimeError(
                f"fold reversal postflight: retired name {name_field!r} is {actual!r}, "
                f"the fold recorded {expected!r}"
            )
    for name_field in _REVERSE_FOLD_TARGET_FIELDS:
        expected = before_target.get(name_field)
        if name_field == "source_paths":
            expected = sorted(expected or [])
            actual = sorted(target_name.get(name_field) or [])
        else:
            actual = target_name.get(name_field)
        if actual != expected:
            raise RuntimeError(
                f"fold reversal postflight: surviving name {name_field!r} is {actual!r}, "
                f"the fold recorded {expected!r}"
            )
    kept_source_ids = {item["source"] for item in kept_sources or []}
    kept_backing_ids = {item["backing"] for item in kept_backings or []}
    recorded_before = _fold_verification_state(receipt["before"])
    expected_old_sources = set(receipt["source_ids"]) - kept_source_ids
    if _reverse_fold_bound_sources(post_state, "old") != expected_old_sources:
        raise RuntimeError(
            "fold reversal postflight: the retired name does not hold exactly the "
            "sources the fold moved and the reversal restored"
        )
    expected_target_sources = (
        _reverse_fold_bound_sources(recorded_before, "target") - kept_source_ids
    )
    if _reverse_fold_bound_sources(post_state, "target") != expected_target_sources:
        raise RuntimeError(
            "fold reversal postflight: the surviving name does not hold exactly "
            "the sources it held before the fold, less the ones it gave away"
        )
    expected_old_backings = set(receipt["backing_ids"]) - kept_backing_ids
    if _reverse_fold_bound_backings(post_state, "old") != expected_old_backings:
        raise RuntimeError(
            "fold reversal postflight: the retired name does not hold exactly the "
            "backings the fold moved and the reversal restored"
        )
    expected_target_backings = (
        _reverse_fold_bound_backings(recorded_before, "target") - kept_backing_ids
    )
    if _reverse_fold_bound_backings(post_state, "target") != expected_target_backings:
        raise RuntimeError(
            "fold reversal postflight: the surviving name does not hold exactly "
            "the backings it held before the fold, less the ones it gave away"
        )
    remaining = [
        relationship
        for relationship in post_state.get("lineage") or []
        if relationship.get("start_id") == receipt["into_id"]
        and relationship.get("end_id") == receipt["old_id"]
    ]
    if remaining:
        raise RuntimeError(
            "fold reversal postflight: the fold's lineage edge is still present"
        )
    if _reverse_fold_text_digest(old_name) != _reverse_fold_text_digest(before_old):
        raise RuntimeError(
            "fold reversal postflight: the retired name's text digest does not "
            "equal its pre-fold value"
        )
    if _reverse_fold_text_digest(target_name) != _reverse_fold_text_digest(
        before_target
    ):
        raise RuntimeError(
            "fold reversal postflight: the surviving name's text digest does not "
            "equal its pre-fold value"
        )
    events = [
        change
        for change in post_state.get("changes") or []
        if (change.get("properties") or {}).get("id")
        in {fold_change_id, reversal_change_id}
    ]
    if {((change.get("properties") or {}).get("id")) for change in events} != {
        fold_change_id,
        reversal_change_id,
    }:
        raise RuntimeError(
            "fold reversal postflight: the fold and its reversal are not both "
            "readable as history"
        )


# ---------------------------------------------------------------------------
# Rename mode
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Reclaiming a superseded spelling
# ---------------------------------------------------------------------------

_RECLAIM_TOMBSTONE_QUERY = """
// EDIT_RECLAIM_TOMBSTONE
MATCH (tomb:StandardName {id: $id})
WHERE tomb.name_stage = 'superseded'
RETURN properties(tomb) AS properties
"""

_RECLAIM_NAME_PATHS_QUERY = """
// EDIT_RECLAIM_NAME_PATHS
MATCH (sn:StandardName {id: $id})
RETURN sn.source_paths AS source_paths
"""

_RECLAIM_DESCENDANT_COUNT_QUERY = """
// EDIT_RECLAIM_DESCENDANTS
MATCH (sn:StandardName {id: $id})
OPTIONAL MATCH (descendant:StandardName)-[:REFINED_FROM*1..]->(sn)
RETURN count(DISTINCT descendant) AS descendants
"""

# The reclaim adds (tomb)-[:REFINED_FROM]->(old), so a cycle appears when a
# path from the retired name already reaches the tombstone. Read inside the
# write transaction, before anything is written.
_RECLAIM_CYCLE_QUERY = """
// EDIT_RECLAIM_WOULD_CYCLE
MATCH (old:StandardName {id: $old_id}), (tomb:StandardName {id: $new_id})
RETURN EXISTS { MATCH (old)-[:REFINED_FROM*1..]->(tomb) } AS would_cycle
"""


@dataclass
class _ReclaimCase:
    """Verdict on whether a rename may take a tombstoned spelling back."""

    case: str | None
    tombstone: dict[str, Any] = field(default_factory=dict)
    revived_stage: str | None = None
    # The live name a history-apart reclaim moves the tombstone's history to.
    holder: str | None = None
    # Every live successor that receives a link to the archived history. A
    # lead-ruled reclaim may archive beside more than one of them, or beside
    # none when its quantity has no live holder left.
    holders: tuple[str, ...] = ()
    detail: str = ""


def _dd_locus(source_paths: Iterable[Any]) -> str | None:
    """The data-dictionary container a set of source paths sits in.

    A locus is a path's parent container, so ``summary/local/separatrix/value``
    and ``summary/local/separatrix_average/value`` are two loci while two
    siblings under one container share one. A name whose paths span more than
    one container has no single locus and yields ``None``; a name with none
    has nothing to compare either.
    """
    containers = {
        path.rsplit("/", 1)[0]
        for path in source_paths or ()
        if isinstance(path, str) and "/" in path
    }
    return containers.pop() if len(containers) == 1 else None


def _dd_loci(source_paths: Iterable[Any]) -> set[str]:
    """Every data-dictionary container a set of source paths sits in.

    :func:`_dd_locus` answers with the one container a name occupies and
    ``None`` when it occupies several; a name whose sources span two
    containers has no single locus, but each of its loci is still a fact that
    a comparison needs.
    """
    return {
        path.rsplit("/", 1)[0]
        for path in source_paths or ()
        if isinstance(path, str) and "/" in path
    }


#: The two trailing tokens a plasma-boundary locus is spelled with. A rename
#: that changes only this token keeps the quantity and moves it onto the other
#: vocabulary.
_BOUNDARY_LOCATORS = ("at_plasma_boundary", "at_separatrix")


def _boundary_head(name_id: str) -> str | None:
    """The name with its trailing plasma-boundary locator removed.

    Two ids with the same head name one quantity under the two locator
    vocabularies, so a rename between them moves a spelling without moving a
    meaning. An id carrying neither locator yields ``None``.
    """
    for locator in _BOUNDARY_LOCATORS:
        suffix = f"_{locator}"
        if name_id.endswith(suffix):
            return name_id[: -len(suffix)]
    return None


def _reclaim_spelling_case(
    gc: GraphClient, *, target: str, new_name: str
) -> _ReclaimCase:
    """Decide whether ``target`` may rename onto the tombstone ``new_name``.

    Three cases are admitted. The first two retain the tombstone's recorded
    history and paid reviews; the third archives them beside their live holder:

    * ``closing_lineage`` — the tombstone's successor lineage ends on the
      renaming name itself. An earlier rename moved this identity off the
      spelling, so moving it back reverses that hop rather than reviving a
      stranger's id.
    * ``different_locus`` — the tombstone's current holder is a name for a
      different data-dictionary locus than the tombstone's own source path,
      so the spelling still names the quantity the tombstone recorded. The
      renaming name must itself sit at the tombstone's locus: a name from a
      third locus would move an unrelated quantity onto the spelling. A
      holder at the same locus also keeps the spelling load-bearing, and both
      of those shapes are refused.
    * ``history_apart`` — the tombstone's quantity is already held by a live
      successor sitting at the tombstone's own locus, and the renaming name
      comes from a different locus. The spelling is free to name the other
      quantity only because the history it carries still reads true somewhere
      else, so that history moves to an archived identity rather than
      travelling with the id. The reclaim then renames the live name onto the
      freed spelling exactly as an ordinary rename would, inheriting none of
      the archived quantity's rows.

    The lineage is read by :func:`_fold_lineage_walk`, the walk the fold
    writer uses, so a spelling is reclaimable on exactly the terms a
    tombstone is foldable: the edges decide, not a scalar summary.
    """
    rows = gc.query(_RECLAIM_TOMBSTONE_QUERY, id=new_name)
    if not rows:
        return _ReclaimCase(case=None, detail="no superseded tombstone")
    tombstone = dict(rows[0].get("properties") or {})
    with gc.session() as session:
        transaction = session.begin_transaction()
        try:
            snapshot = _fold_snapshot(transaction, target, new_name)
            lineage = (
                _fold_lineage_walk(transaction, snapshot, target, new_name)
                if snapshot is not None
                else None
            )
        finally:
            transaction.rollback()
    if lineage is None:
        return _ReclaimCase(
            case=None,
            tombstone=tombstone,
            detail="the tombstone and the renaming name cannot be read together",
        )
    if lineage.over_depth:
        return _ReclaimCase(
            case=None,
            tombstone=tombstone,
            detail="successor lineage is unreadable: the walk ran past its bound",
        )
    if lineage.closes_on_old:
        return _ReclaimCase(
            case="closing_lineage",
            tombstone=tombstone,
            revived_stage=_fold_revival_stage(tombstone),
            detail=f"successor lineage closes on {target!r}",
        )
    tips = lineage.successors
    tomb_locus = _dd_locus(tombstone.get("source_paths") or ())
    if len(tips) == 1 and tomb_locus is not None:
        holder = tips[0]
        holder_rows = gc.query(_RECLAIM_NAME_PATHS_QUERY, id=holder)
        holder_locus = (
            _dd_locus(holder_rows[0].get("source_paths") or ()) if holder_rows else None
        )
        target_rows = gc.query(_RECLAIM_NAME_PATHS_QUERY, id=target)
        target_locus = (
            _dd_locus(target_rows[0].get("source_paths") or ()) if target_rows else None
        )
        if (
            holder_locus is not None
            and holder_locus == tomb_locus
            and target_locus is not None
            and target_locus != tomb_locus
        ):
            return _ReclaimCase(
                case="history_apart",
                tombstone=tombstone,
                holder=holder,
                detail=(
                    f"holder {holder!r} already holds the tombstone's quantity "
                    f"at locus {tomb_locus!r}, and {target!r} sits at the "
                    f"different locus {target_locus!r}"
                ),
            )
        if (
            holder_locus is not None
            and holder_locus != tomb_locus
            and target_locus == tomb_locus
        ):
            return _ReclaimCase(
                case="different_locus",
                tombstone=tombstone,
                revived_stage=_fold_revival_stage(tombstone),
                detail=(
                    f"holder {holder!r} sits at locus {holder_locus!r}, the "
                    f"tombstone's own path at {tomb_locus!r} and {target!r} at "
                    "the same locus"
                ),
            )
    # ``lead_ruled_locator`` — the renaming name differs from the tombstone
    # only in the trailing plasma-boundary locator, so the two spellings name
    # one quantity under the two locator vocabularies.
    lead_ruled = _reclaim_locator_only_case(
        gc, target=target, new_name=new_name, tips=tips
    )
    if lead_ruled is not None:
        return lead_ruled
    return _ReclaimCase(
        case=None,
        tombstone=tombstone,
        detail="neither reclaim case holds",
    )


def _reclaim_locator_only_case(
    gc: GraphClient, *, target: str, new_name: str, tips: Sequence[str]
) -> _ReclaimCase | None:
    """Admit a locator-only rename when no live successor needs the spelling.

    A tombstone's spelling is handed over only when nothing live depends on
    the id. The other identity must therefore be a *different quantity*, and
    two shapes establish that:

    * the tombstone still has live successors, but every one of them sits at
      a data-dictionary container the renaming name's own sources do not
      occupy — an average beside a local value, say. Those successors keep
      their history through the archived identity and lose nothing they read;
    * the tombstone has no live successor at all, yet it was refined into at
      least one identity, so the lineage itself records where its quantity
      went. The archived identity is then the only holder of that record,
      which is what keeps the quantity readable after the spelling passes.

    A tombstone with neither a live successor nor any descendant is refused:
    nothing would remain that records its quantity, and the spelling would
    silently come to mean something else.

    Both shapes are additionally gated on the two ids sharing a head once
    their trailing plasma-boundary locator is removed, which is a rename
    across two locator vocabularies rather than a new meaning taking an old
    name.
    """
    head_old = _boundary_head(target)
    if head_old is None or head_old != _boundary_head(new_name):
        return None
    target_rows = gc.query(_RECLAIM_NAME_PATHS_QUERY, id=target)
    target_loci = (
        _dd_loci(target_rows[0].get("source_paths") or ()) if target_rows else set()
    )
    others = tuple(tip for tip in tips if tip != target)
    if others:
        other_loci: set[str] = set()
        for tip in others:
            rows = gc.query(_RECLAIM_NAME_PATHS_QUERY, id=tip)
            other_loci |= _dd_loci(rows[0].get("source_paths") or ()) if rows else set()
        if not other_loci & target_loci:
            return _ReclaimCase(
                case="lead_ruled_locator",
                holders=others,
                holder=others[0] if len(others) == 1 else None,
                detail=(
                    "the two spellings share the head "
                    f"{head_old!r} and differ only in the boundary locator; "
                    "every live successor "
                    f"({', '.join(repr(tip) for tip in others)}) sits at a "
                    "locus the renaming name does not occupy, so none of them "
                    "reads the freed id"
                ),
            )
        return None
    descendant_rows = gc.query(_RECLAIM_DESCENDANT_COUNT_QUERY, id=new_name)
    descendants = descendant_rows[0].get("descendants") if descendant_rows else 0
    if descendants:
        return _ReclaimCase(
            case="lead_ruled_locator",
            detail=(
                "the two spellings share the head "
                f"{head_old!r} and differ only in the boundary locator; the "
                "tombstone has no live successor but was refined into "
                f"{descendants} identity(ies), so the archive is the only "
                "holder of the quantity its spelling recorded"
            ),
        )
    return None


_RECLAIM_MUTATION_QUERY = (
    """
// ATOMIC_RECLAIM_SPELLING
MATCH (old:StandardName {id: $old_id}),
      (tomb:StandardName {id: $new_id})
WHERE old.name_stage = $old_stage
  AND tomb.name_stage = 'superseded'
WITH old, tomb, old.name_stage AS prior_stage
SET old.name_stage = 'superseded',
    // The prior stage is bound before the SET, so the tombstone records the
    // stage the name held rather than 'superseded' written by this same SET.
    old.superseded_from_stage = coalesce(old.superseded_from_stage, prior_stage),
    old.claim_token = null,
    old.claimed_at = null,
    old.source_paths = [],
    old.edit_status = CASE
      WHEN old.edit_status = 'open' AND old.edit_mode = 'rename'
      THEN 'applied' ELSE old.edit_status END,
    old.updated_at = datetime($changed_at),
    tomb.name_stage = $revived_stage,
    tomb.status = 'draft',
    tomb.description = CASE
      WHEN coalesce(tomb.description, '') = ''
      THEN $description ELSE tomb.description END,
    tomb.unit = coalesce(tomb.unit, $unit),
    tomb.edit_mode = 'rename',
    tomb.name_hint = $new_id,
    tomb.edit_reason = $reason,
    tomb.edit_origin = $origin,
    tomb.edit_scope = $scope,
    tomb.edit_status = 'applied',
    tomb.edit_requested_at = datetime($changed_at),
    tomb.run_id = $run_id,
    tomb.updated_at = datetime($changed_at)
FOREACH (_ IN CASE WHEN $link_lineage THEN [1] ELSE [] END |
  """
    + "FOREACH (lineage_write IN [1] | "
    + refined_from_cycle_guard_cypher("tomb", "old")
    + """
  MERGE (tomb)-[lineage_edge:REFINED_FROM]->(old)
  ON CREATE SET lineage_edge.writer = 'edit._apply_reclaim_rename',
                lineage_edge.created_at = datetime()))
CREATE (change:StandardNameChange {
  id: $change_id,
  from_name: $old_id,
  to_name: $new_id,
  operation: 'reclaim_spelling',
  reason: $receipt,
  origin: $origin,
  run_id: $run_id,
  changed_at: datetime($changed_at),
  internal: true
})
MERGE (old)-[:HAS_INTERNAL_CHANGE]->(change)
MERGE (tomb)-[:HAS_INTERNAL_CHANGE]->(change)
RETURN tomb.name_stage AS revived_stage,
       old.name_stage AS retired_stage
"""
)


def _apply_reclaim_rename(
    gc: GraphClient,
    *,
    target: str,
    target_row: dict[str, Any],
    new_name: str,
    reclaim: _ReclaimCase,
    reason: str,
    origin: str,
    scope: str,
    dry_run: bool,
    actions: list[str],
) -> EditPlan:
    """Move a live identity onto a tombstoned spelling, signed and receipted.

    The tombstone is revived with the stage its own reviews earned, keeps its
    documentation and ledger, and receives the renaming name's producing
    sources. The renaming name is retired onto it with a lineage edge, and a
    receipt naming which reclaim case admitted the write lands in the change
    ledger, so the decision is auditable without parsing prose. No other
    tombstone target reaches this path: :func:`_reclaim_spelling_case` admits
    only the two ruled cases.
    """
    revived_stage = reclaim.revived_stage or "drafted"
    producing_source_ids = _producing_source_ids(target_row)
    actions = list(actions)
    actions.append(f"reclaim case {reclaim.case}: {reclaim.detail}")
    if dry_run:
        actions.append(
            f"[dry-run] would revive tombstone {new_name!r} at "
            f"name_stage={revived_stage!r}, carry "
            f"{len(producing_source_ids)} producing source(s) from {target!r}, "
            f"and retire {target!r} onto it"
        )
        return EditPlan(
            target=target,
            mode="rename",
            axis="name",
            scope=scope,
            entry="review_name",
            successor=new_name,
            cascade_deferred=[],
            blocked=None,
            actions=actions,
            applied=False,
        )

    run_id = _new_run_id()
    change_id = f"sn-change:reclaim-spelling:{uuid.uuid4().hex}"
    # The stage the renaming name held, observed on the pre-write fetch. The
    # mutation binds the same value before its SET, so the retired name records
    # where it came from rather than the 'superseded' that SET writes.
    prior_stage = target_row.get("name_stage")
    receipt = json.dumps(
        {
            "case": reclaim.case,
            "detail": reclaim.detail,
            "from_name": target,
            "to_name": new_name,
            "revived_stage": revived_stage,
            "prior_stage": prior_stage,
            "sources": producing_source_ids,
        },
        sort_keys=False,
    )
    changed_at = _now_iso()
    link_lineage = reclaim.case != "closing_lineage"
    with gc.session() as session:
        transaction = session.begin_transaction()
        try:
            if link_lineage:
                # The edge this reclaim adds runs tombstone -> retired name, so
                # it closes a directed cycle whenever a lineage path already
                # runs from the retired name back to the tombstone. Read that
                # inside the transaction: a would-be cycle refuses the edit
                # with nothing written.
                guard = [
                    dict(row)
                    for row in transaction.run(
                        _RECLAIM_CYCLE_QUERY, old_id=target, new_id=new_name
                    )
                ]
                if guard and guard[0].get("would_cycle"):
                    transaction.rollback()
                    return _blocked(
                        target,
                        "rename",
                        "name",
                        scope,
                        f"reclaim of {new_name!r} would close a directed "
                        f"REFINED_FROM cycle: {target!r} already descends from "
                        "the tombstone, so its lineage would stop resolving",
                    )
            rows = [
                dict(row)
                for row in transaction.run(
                    _RECLAIM_MUTATION_QUERY,
                    old_id=target,
                    new_id=new_name,
                    old_stage=target_row.get("name_stage"),
                    revived_stage=revived_stage,
                    description=target_row.get("description") or "",
                    unit=target_row.get("unit"),
                    reason=reason,
                    origin=origin,
                    scope=scope,
                    run_id=run_id,
                    change_id=change_id,
                    receipt=receipt,
                    changed_at=changed_at,
                    # A closing lineage already descends from the tombstone, so
                    # an edge back to the renaming name would close a directed
                    # cycle. That case moves the identity and records it on the
                    # existing chain and the receipt, and writes no new edge.
                    link_lineage=link_lineage,
                )
            ]
            if not rows:
                raise RuntimeError(
                    f"reclaim of {new_name!r} from {target!r} was refused by "
                    "the graph: the tombstone or the renaming name changed "
                    "under the write"
                )
            transaction.commit()
        except BaseException:
            with suppress(Exception):
                transaction.rollback()
            raise

    carried = _carry_rename_sources(
        gc,
        old_name=target,
        new_name=new_name,
        expected_source_ids=producing_source_ids,
        reason=reason,
        origin=origin,
        run_id=run_id,
    )
    actions.append(carried)

    readback = gc.query(
        """
        // EDIT_RECLAIM_POSTFLIGHT
        MATCH (tomb:StandardName {id: $id})
        RETURN tomb.name_stage AS name_stage, tomb.status AS status,
               tomb.run_id AS run_id,
               EXISTS {
                 MATCH path = (tomb)-[:REFINED_FROM*2..]->(tomb)
                 RETURN path LIMIT 1
               } AS closes_cycle
        """,
        id=new_name,
    )
    if not readback or readback[0].get("name_stage") == "superseded":
        raise RuntimeError(
            f"reclaim postflight: {new_name!r} did not revive — it is missing "
            "or still a superseded tombstone"
        )
    if readback[0].get("closes_cycle"):
        raise RuntimeError(
            f"reclaim postflight: {new_name!r} now sits on a directed "
            "REFINED_FROM cycle, so its lineage no longer reads"
        )
    if readback[0].get("run_id") != run_id:
        raise RuntimeError(
            f"reclaim postflight: {new_name!r} carries run_id "
            f"{readback[0].get('run_id')!r}, not this reclaim's {run_id!r}"
        )
    actions.append(
        f"revived {new_name!r} at name_stage={revived_stage!r} with the "
        f"tombstone's documentation and ledger kept, and retired {target!r} "
        f"onto it (receipt {change_id})"
    )
    return EditPlan(
        target=target,
        mode="rename",
        axis="name",
        scope=scope,
        entry="review_name",
        successor=new_name,
        cascade_deferred=[],
        blocked=None,
        actions=actions,
        applied=True,
        run_id=run_id,
    )


_ARCHIVE_RECLAIM_HISTORY_QUERY = """
// ATOMIC_ARCHIVE_RECLAIM_HISTORY
MATCH (tomb:StandardName {id: $tomb_id})
WHERE tomb.name_stage = 'superseded'
OPTIONAL MATCH (holder:StandardName)
WHERE holder.id IN $holder_ids
  AND coalesce(holder.name_stage, '') <> 'superseded'
WITH tomb, [candidate IN collect(holder) WHERE candidate IS NOT NULL] AS holders
WHERE size(holders) = size($holder_ids)
SET tomb.id = $archive_id,
    tomb.archived_from = $tomb_id,
    tomb.archived_at = datetime($changed_at),
    tomb.archived_for = $reclaiming_name,
    tomb.name_stage = 'archived',
    tomb.status = 'archived',
    tomb.updated_at = datetime($changed_at)
REMOVE tomb:StandardName
SET tomb:ArchivedStandardName
FOREACH (holder IN holders |
  MERGE (holder)-[:HAS_ARCHIVED_HISTORY]->(tomb))
CREATE (change:StandardNameChange {
  id: $change_id,
  from_name: $tomb_id,
  to_name: $archive_id,
  operation: 'archive_reclaim_history',
  reason: $receipt,
  origin: $origin,
  run_id: $run_id,
  changed_at: datetime($changed_at),
  internal: true
})
FOREACH (holder IN holders |
  MERGE (holder)-[:HAS_INTERNAL_CHANGE]->(change))
MERGE (tomb)-[:HAS_INTERNAL_CHANGE]->(change)
RETURN tomb.id AS archive_id, size(holders) AS holder_count
"""

_RESTORE_ARCHIVE_RECLAIM_QUERY = """
// ATOMIC_RESTORE_ARCHIVE_RECLAIM
MATCH (archived:ArchivedStandardName {id: $archive_id})
WHERE archived.archived_from = $tomb_id
REMOVE archived:ArchivedStandardName
SET archived:StandardName,
    archived.id = $tomb_id,
    archived.name_stage = 'superseded',
    archived.status = 'superseded',
    archived.archived_from = null,
    archived.archived_at = null,
    archived.archived_for = null,
    archived.updated_at = datetime($changed_at)
WITH archived
OPTIONAL MATCH (holder)-[link:HAS_ARCHIVED_HISTORY]->(archived)
WITH archived, collect(link) AS links
FOREACH (link IN links | DELETE link)
WITH archived
OPTIONAL MATCH (archived)-[:HAS_INTERNAL_CHANGE]->(change:StandardNameChange {
  operation: 'archive_reclaim_history', to_name: $archive_id
})
DETACH DELETE change
"""


def _reclaim_holder_label(reclaim: _ReclaimCase) -> str:
    """The live identities an archived history is linked to, for a message."""
    holders = list(reclaim.holders) or ([reclaim.holder] if reclaim.holder else [])
    return ", ".join(repr(holder) for holder in holders) or "no live holder"


def _archive_history_for_reclaim(
    gc: GraphClient,
    *,
    reclaim: _ReclaimCase,
    target: str,
    tombstone_id: str,
    reason: str,
    origin: str,
    run_id: str,
) -> tuple[str, str]:
    """Move a tombstone's history onto an archived identity beside its holder.

    The tombstone's quantity is already held by a live successor, so the
    spelling may pass to a name for a different quantity — but the history,
    reviews and lineage recorded under it describe the successor's quantity
    and must stay with it. The tombstone node is re-keyed to an archive id,
    leaves the ``StandardName`` label (so no live query reads it as a name),
    and is linked to that successor. Its incident edges, including the
    ``REFINED_FROM`` lineage and every paid review, travel with it.

    Returns ``(archive_id, change_id)``. A fresh archive id is minted per
    reclaim so no archived identity stands in for another.
    """
    holders = list(reclaim.holders) or ([reclaim.holder] if reclaim.holder else [])
    archive_id = f"archived:{tombstone_id}:{uuid.uuid4().hex[:12]}"
    change_id = f"sn-change:archive-reclaim-history:{uuid.uuid4().hex}"
    tomb_locus = _dd_locus(reclaim.tombstone.get("source_paths") or ())
    receipt = json.dumps(
        {
            "case": reclaim.case,
            "detail": reclaim.detail,
            "tombstone": tombstone_id,
            "archive": archive_id,
            "holder": holders[0] if len(holders) == 1 else None,
            "holders": holders,
            "reclaiming_name": target,
            "tombstone_locus": tomb_locus,
            "reason": reason,
        },
        sort_keys=False,
    )
    changed_at = _now_iso()
    with gc.session() as session:
        transaction = session.begin_transaction()
        try:
            rows = [
                dict(row)
                for row in transaction.run(
                    _ARCHIVE_RECLAIM_HISTORY_QUERY,
                    tomb_id=tombstone_id,
                    holder_ids=holders,
                    archive_id=archive_id,
                    reclaiming_name=target,
                    change_id=change_id,
                    receipt=receipt,
                    origin=origin,
                    run_id=run_id,
                    changed_at=changed_at,
                )
            ]
            if not rows:
                raise RuntimeError(
                    f"cannot archive {tombstone_id!r}: it is no longer a "
                    "superseded tombstone, or its holder is not live"
                )
            transaction.commit()
        except BaseException:
            with suppress(Exception):
                transaction.rollback()
            raise
    return archive_id, change_id


def _restore_archived_history(
    gc: GraphClient, *, archive_id: str, tombstone_id: str
) -> None:
    """Undo :func:`_archive_history_for_reclaim.

    The archive runs before the rename that frees and claims the spelling, so
    a rename that then fails leaves the spelling unclaimed and the history
    parked beside its holder. Restoring puts the tombstone back exactly as it
    was, so a refused reclaim writes nothing either side.
    """
    with gc.session() as session:
        transaction = session.begin_transaction()
        try:
            list(
                transaction.run(
                    _RESTORE_ARCHIVE_RECLAIM_QUERY,
                    archive_id=archive_id,
                    tomb_id=tombstone_id,
                    changed_at=_now_iso(),
                )
            )
            transaction.commit()
        except BaseException:
            with suppress(Exception):
                transaction.rollback()
            raise


def _apply_rename(
    gc: GraphClient,
    *,
    target: str,
    target_row: dict[str, Any],
    new_name: str | None,
    reason: str,
    origin: str,
    scope: str,
    is_parent: bool,
    override_edits: bool,
    include_accepted: bool,
    dry_run: bool,
) -> EditPlan:
    if not new_name:
        raise ValueError("rename mode requires a non-empty `rename` value")

    # 1. ISN round-trip guard on the literal requested name.
    rt_ok, rt_reason = _isn_round_trip_ok(new_name)
    if not rt_ok:
        return _blocked(
            target,
            "rename",
            "name",
            scope,
            f"new name fails ISN grammar round-trip: {rt_reason}",
        )

    # 2. Collision check on the literal requested id — it will eventually
    #    become a live StandardName id whether created directly (only_self)
    #    or via cascade (family-mapped). The occupant's stage decides the
    #    occupant's own route: a successor-less superseded tombstone owns the
    #    spelling as history, so the refusal names the two ways to reach it
    #    rather than restating bare id uniqueness.
    #: Set when the requested id is a tombstone whose recorded quantity a
    #: live successor already holds; its history is archived and the ordinary
    #: rename below takes the freed spelling.
    history_apart: _ReclaimCase | None = None
    coll = gc.query(
        """
        // EDIT_CHECK_COLLISION
        MATCH (sn:StandardName {id: $id})
        RETURN count(sn) AS n,
               head(collect(sn.name_stage)) AS occupant_stage,
               head(collect(
                 EXISTS { (succ:StandardName)-[:REFINED_FROM]->(sn) }
               )) AS occupant_has_successor
        """,
        id=new_name,
    )
    if coll and coll[0].get("n"):
        if coll[0].get("occupant_stage") == "superseded":
            # A tombstoned spelling has three reclaimable shapes: two retain
            # its history, while the other archives that history beside the
            # holder before the freed spelling is claimed.
            reclaim = _reclaim_spelling_case(gc, target=target, new_name=new_name)
            if reclaim.case in ("history_apart", "lead_ruled_locator"):
                # The tombstone's history moves beside its holder before the
                # spelling is freed, so the rename below mints the live name
                # on an id that no longer carries that history.
                history_apart = reclaim
            elif reclaim.case is not None:
                return _apply_reclaim_rename(
                    gc,
                    target=target,
                    target_row=target_row,
                    new_name=new_name,
                    reclaim=reclaim,
                    reason=reason,
                    origin=origin,
                    scope=scope,
                    dry_run=dry_run,
                    actions=[],
                )
            if not coll[0].get("occupant_has_successor"):
                return _blocked(
                    target,
                    "rename",
                    "name",
                    scope,
                    f"a StandardName {new_name!r} already exists as a "
                    "successor-less superseded tombstone — renaming onto it is "
                    "refused (the id and the tombstone's recorded history are "
                    "protected). The reclaim route does not apply: "
                    f"{reclaim.detail}. Two routes remain: (1) bring the "
                    "tombstone back by renaming it to a free spelling "
                    f"(sn edit {new_name!r} --rename <free spelling>); or "
                    "(2) return it to draft with a signed transition in "
                    "iter_codex/standard_names/signed_manifest.py, then fold "
                    "this name into it with sn supersede",
                )
        if history_apart is None:
            return _blocked(
                target,
                "rename",
                "name",
                scope,
                f"a StandardName {new_name!r} already exists",
            )

    # 3. Shared-base guard (leaf targets only — a
    #    parent target's own siblings are unaffected by renaming it, since
    #    the subtree cascade only touches ITS descendants).
    #
    #    Gate on the ISN grammar's physical base token, not on template
    #    string-matching: changing only the qualifier/operator token (e.g.
    #    electron_temperature → upper_temperature) leaves the base
    #    ("temperature") untouched and is always safe in place, even with
    #    siblings present — the base is what siblings actually share.
    refine_root_old = target
    refine_root_new = new_name
    actions: list[str] = []

    base_changed = _base_token(target) != _base_token(new_name)

    if not is_parent and base_changed:
        edges = gc.query(
            """
            // EDIT_FETCH_PARENT_EDGES
            MATCH (child:StandardName {id: $id})-[r:HAS_PARENT]->(parent:StandardName)
            RETURN parent.id AS parent_id, r.operator AS operator,
                   r.operator_kind AS operator_kind, r.role AS role,
                   r.separator AS separator
            """,
            id=target,
        )
        for edge in edges:
            other_arg = None
            if edge.get("operator_kind") == "binary":
                other_role = "b" if edge.get("role") == "a" else "a"
                other_arg = next(
                    (
                        e.get("parent_id")
                        for e in edges
                        if e.get("operator_kind") == "binary"
                        and e.get("operator") == edge.get("operator")
                        and e.get("role") == other_role
                    ),
                    None,
                )
            old_part = parent_segment_of_child(edge, target, other_arg)
            if old_part is None:
                continue
            new_part = parent_segment_of_child(edge, new_name, other_arg)
            if new_part == old_part:
                continue  # only the operator/qualifier token changed — safe

            parent_id = edge.get("parent_id")
            sib_rows = gc.query(
                """
                // EDIT_FETCH_SIBLINGS
                MATCH (sib:StandardName)-[:HAS_PARENT]->(parent:StandardName {id: $parent_id})
                WHERE sib.id <> $target_id AND sib.id CONTAINS $substring
                RETURN count(sib) AS n
                """,
                parent_id=parent_id,
                target_id=target,
                substring=old_part,
            )
            sib_count = sib_rows[0].get("n", 0) if sib_rows else 0
            if not sib_count:
                continue  # no siblings to desync — safe to rename this leaf in place

            if scope == EditScope.family.value:
                return _blocked(
                    target,
                    "rename",
                    "name",
                    scope,
                    f"renaming the shared segment {old_part!r} reaches "
                    f"{sib_count} sibling(s) under parent {parent_id!r}; a leaf "
                    "edit cannot be promoted to its parent automatically — target "
                    "the parent explicitly with a semantics-preserving cohort",
                )
            actions.append(
                f"keeping the base change local to leaf {target!r}; "
                f"{sib_count} sibling(s) under {parent_id!r} remain untouched"
            )

    # 4. Eligible-stage check — applies to whichever node is actually being
    #    refined (the mapped parent, or the target itself).
    root_row = target_row

    root_stage = root_row.get("name_stage")
    root_has_successor = bool(root_row.get("has_successor"))
    if root_stage == "superseded":
        if root_has_successor:
            return _blocked(
                target,
                "rename",
                "name",
                scope,
                f"{refine_root_old!r} is superseded and has a successor — "
                "edit the successor instead",
                extra_actions=actions,
            )
    elif root_stage not in _RENAME_ELIGIBLE_STAGES:
        refusal = _stranded_rename_refusal(refine_root_old, root_stage, root_row)
        if refusal is not None:
            return _blocked(
                target,
                "rename",
                "name",
                scope,
                refusal,
                extra_actions=actions,
            )
        actions.append(
            f"{refine_root_old!r} is stranded at name_stage={root_stage!r} with "
            "live sources — admitting the rename as its only repair vehicle"
        )

    # 5. Plan the descendant cascade now (dry-run) — conflicts refuse the
    #    whole edit, all-or-nothing. Even a childless root plans cleanly
    #    (no descendants to resolve).
    cascade_deferred: list[dict[str, str]] = []
    # Live identities the planned cascade already carries the family's target
    # spelling for.  They need no rename, and their lineage must not refuse the
    # root's own rename: a family that is already partly spelled the new way
    # would otherwise never move.
    cascade_covered_live: list[str] = []
    if scope in (EditScope.family.value, EditScope.subtree.value):
        plan_result = rename_cascade(
            gc,
            old_name=refine_root_old,
            new_name=refine_root_new,
            dry_run=True,
            override_edits=override_edits,
            include_accepted=include_accepted,
        )
        if plan_result.conflicts:
            return _blocked(
                target,
                "rename",
                "name",
                scope,
                "cascade plan conflict: " + "; ".join(plan_result.conflicts),
                extra_actions=actions,
            )
        cascade_deferred = [
            r for r in plan_result.renamed if r["from"] != refine_root_old
        ]
        cascade_covered_live = list(plan_result.covered_live)

    successor_unit = _derive_rename_unit(gc, refine_root_old, root_row.get("unit"))

    # The cohort comes from the target fetch, taken before any write: the
    # rename empties the predecessor's side, so that fetch is the only
    # observation from which the expectation can be established.
    producing_source_ids = _producing_source_ids(root_row)

    from iter_codex.standard_names.source_invariant import require_producing_sources

    require_producing_sources(gc, [refine_root_old], retired_is_exempt=False)

    if dry_run:
        if history_apart is not None:
            actions.append(
                f"[dry-run] would archive tombstone {refine_root_new!r} beside "
                f"its live holder(s) {_reclaim_holder_label(history_apart)}, "
                "carrying its history, reviews and lineage off the spelling "
                "before the rename takes the freed id"
            )
        actions.append(
            f"[dry-run] would carry {len(producing_source_ids)} producing "
            f"source(s) to {refine_root_new!r}"
        )
        actions.append(
            f"[dry-run] would rename {refine_root_old!r} → {refine_root_new!r}"
            f" ({len(cascade_deferred)} descendant(s) would then await "
            f"{refine_root_new!r} reaching accepted)"
            if cascade_deferred
            else f"[dry-run] would rename {refine_root_old!r} → {refine_root_new!r}"
        )
        return EditPlan(
            target=target,
            mode="rename",
            axis="name",
            scope=scope,
            entry="review_name",
            successor=None,
            cascade_deferred=cascade_deferred,
            blocked=None,
            actions=actions,
            applied=False,
        )

    # 6. Apply: enter REVIEW_NAME by creating the refined successor node.
    run_id = _new_run_id()
    archived: tuple[str, str] | None = None
    if history_apart is not None:
        archived = _archive_history_for_reclaim(
            gc,
            reclaim=history_apart,
            target=refine_root_old,
            tombstone_id=refine_root_new,
            reason=reason,
            origin=origin,
            run_id=run_id,
        )
        actions.append(
            f"archived the history of tombstone {refine_root_new!r} as "
            f"{archived[0]!r}, linked to its live holder(s) "
            f"{_reclaim_holder_label(history_apart)} (receipt {archived[1]})"
        )
    try:
        result = persist_refined_name(
            old_name=refine_root_old,
            new_name=refine_root_new,
            description=root_row.get("description") or "",
            kind=derive_kind(refine_root_new),
            unit=successor_unit,
            physics_domain=root_row.get("physics_domain"),
            tags=root_row.get("tags") or [],
            old_chain_length=root_row.get("chain_length") or 0,
            model="sn-edit",
            reason=reason,
            run_id=run_id,
            edit_mode=EditMode.rename.value,
            name_hint=refine_root_new,
            edit_reason=reason,
            edit_origin=origin,
            edit_scope=scope,
            edit_status=EditStatus.open.value,
            edit_requested_at=_now_iso(),
            edit_override_edits=override_edits,
            edit_include_accepted=include_accepted,
            covered_live_descendants=cascade_covered_live,
            expected_old_stage=root_stage,
        )
    except BaseException:
        # The archive is the only write that precedes the rename's own
        # transaction, so a refused rename hands the tombstone back instead of
        # leaving its history parked beside the holder and the spelling
        # unclaimed.
        if archived is not None:
            _restore_archived_history(
                gc, archive_id=archived[0], tombstone_id=refine_root_new
            )
        raise
    successor = result["new_name"]

    # Stamp the parsed ISN segment decomposition on the successor so the
    # review gate sees the verified grammar fields instead of guessing at
    # the registered vocabulary.
    seg_props = _grammar_segment_props(successor)
    if seg_props:
        gc.query(
            "MATCH (sn:StandardName {id: $id}) SET sn += $props",
            id=successor,
            props=seg_props,
        )

    # Gate parity: a rename mints a brand-new name string that never rode the
    # generate pool's admission gate.  persist_refined_name stamps a
    # provisional validation_status='valid' (its default for a refine
    # rotation); run the SAME gate a pipeline-generated candidate passes so a
    # grammar-valid-but-semantically/structurally-invalid replacement is
    # quarantined here and can never reach 'accepted' (the review worker
    # persists a 0.0 review for quarantined names). No privileged path.
    successor_row = {**root_row, "unit": successor_unit}
    _stamp_successor_validation(gc, successor, successor_row)

    actions.append(
        _carry_rename_sources(
            gc,
            old_name=refine_root_old,
            new_name=successor,
            expected_source_ids=producing_source_ids,
            reason=reason,
            origin=origin,
            run_id=run_id,
        )
    )

    actions.append(
        f"renamed {refine_root_old!r} → {successor!r}, entering name review "
        f"(edit_status=open, run_id={run_id})"
    )
    if cascade_deferred:
        actions.append(
            f"{len(cascade_deferred)} descendant(s) unchanged and deferred — "
            f"they are renamed only once {successor!r} reaches accepted; if it "
            "is withheld or exhausted they keep their current ids"
        )
    return EditPlan(
        target=target,
        mode="rename",
        axis="name",
        scope=scope,
        entry="review_name",
        successor=successor,
        cascade_deferred=cascade_deferred,
        blocked=None,
        actions=actions,
        applied=True,
        run_id=run_id,
    )


# ---------------------------------------------------------------------------
# Docs mode
# ---------------------------------------------------------------------------


def _apply_docs(
    gc: GraphClient,
    *,
    target: str,
    target_row: dict[str, Any],
    new_docs: str | None,
    reason: str,
    origin: str,
    scope: str,
    override_edits: bool,
    dry_run: bool,
) -> EditPlan:
    if not new_docs:
        raise ValueError("docs mode requires a non-empty `docs` value")

    name_stage = target_row.get("name_stage")
    has_successor = bool(target_row.get("has_successor"))
    if name_stage == "superseded" and has_successor:
        return _blocked(
            target,
            "docs",
            "docs",
            scope,
            f"{target!r} is superseded and has a successor — edit the "
            "successor instead",
        )
    if name_stage != "accepted":
        return _blocked(
            target,
            "docs",
            "docs",
            scope,
            f"target name_stage={name_stage!r} — docs edits require an "
            "accepted name (name_stage='accepted')",
        )

    # Docs-edit claim precondition: the write below is the protection, not
    # this test — it moves docs_stage to 'refining' under a fresh
    # claim_token, the compare-and-set that excludes every docs-pool writer.
    # Drafted and refining documents belong to a worker. Reviewed documents
    # may be repaired by an operator; the write also compares ownership so a
    # concurrently claimed revision cannot be overwritten.
    docs_stage = target_row.get("docs_stage")
    if docs_stage not in ("pending", "reviewed", "accepted", "exhausted"):
        return _blocked(
            target,
            "docs",
            "docs",
            scope,
            f"target docs_stage={docs_stage!r} — docs edits require the docs "
            "axis to be un-started or settled (docs_stage in "
            "pending/reviewed/accepted/exhausted)",
        )

    # Catalog-edit protection: `documentation` is a catalog-authoritative
    # field (see protection.PROTECTED_FIELDS). Editing the documentation of a
    # name curated via a catalog PR (origin='catalog_edit') runs the SAME
    # filter the pipeline writers run — it strips the write unless the
    # operator explicitly overrides. Route through filter_protected so there
    # is one protection decision, not a parallel one.
    from iter_codex.standard_names.protection import filter_protected

    is_catalog_edit = target_row.get("origin") == "catalog_edit"
    _filtered, _skipped = filter_protected(
        [{"id": target, "documentation": new_docs}],
        override=override_edits,
        protected_names={target} if is_catalog_edit else set(),
    )
    if _skipped:
        return _blocked(
            target,
            "docs",
            "docs",
            scope,
            f"{target!r} is catalog-edited (origin='catalog_edit') — its "
            "documentation is catalog-authoritative; pass --override-edits to "
            "steer it anyway",
        )

    actions = [f"docs replacement queued for {target!r}"]
    if dry_run:
        actions.append("[dry-run] no writes performed")
        return EditPlan(
            target=target,
            mode="docs",
            axis="docs",
            scope=scope,
            entry="review_docs",
            successor=None,
            cascade_deferred=[],
            blocked=None,
            actions=actions,
            applied=False,
        )

    token = str(uuid.uuid4())
    gc.query(
        """
        // EDIT_CLAIM_FOR_DOCS_REFINE
        MATCH (sn:StandardName {id: $id})
        WHERE sn.name_stage = 'accepted'
          AND sn.claim_token IS NULL AND sn.claimed_at IS NULL
          AND sn.docs_stage IN ['pending', 'reviewed', 'accepted', 'exhausted']
        SET sn.docs_stage = 'refining', sn.claim_token = $token,
            sn.claimed_at = datetime(),
            sn.updated_at = datetime()
        """,
        id=target,
        token=token,
    )
    run_id = _new_run_id()
    result = persist_refined_docs(
        sn_id=target,
        claim_token=token,
        description=target_row.get("description") or "",
        documentation=new_docs,
        model="sn-edit",
        current_description=target_row.get("description") or "",
        current_documentation=target_row.get("documentation") or "",
        current_model=target_row.get("docs_model"),
        current_generated_at=target_row.get("docs_generated_at"),
        run_id=run_id,
    )
    if result.get("docs_chain_length", -1) < 0:
        return _blocked(
            target,
            "docs",
            "docs",
            scope,
            "docs claim raced — target left docs_stage='refining'; retry the edit",
            extra_actions=actions,
        )

    _stamp_edit_fields(
        gc,
        target,
        edit_mode=EditMode.docs.value,
        name_hint=None,
        docs_hint=new_docs,
        edit_reason=reason,
        edit_origin=origin,
        edit_scope=scope,
        edit_status=EditStatus.open.value,
        run_id=run_id,
    )
    actions.append(
        f"docs refined in place (revision={result.get('revision_id')}), "
        f"entering docs review (edit_status=open, run_id={run_id})"
    )
    return EditPlan(
        target=target,
        mode="docs",
        axis="docs",
        scope=scope,
        entry="review_docs",
        successor=None,
        cascade_deferred=[],
        blocked=None,
        actions=actions,
        applied=True,
        run_id=run_id,
    )


# ---------------------------------------------------------------------------
# Hint mode
# ---------------------------------------------------------------------------


def _apply_hint(
    gc: GraphClient,
    *,
    target: str,
    target_row: dict[str, Any],
    hint: str | None,
    axis: str,
    reason: str,
    origin: str,
    scope: str,
    dry_run: bool,
) -> EditPlan:
    if not hint:
        raise ValueError("hint mode requires a non-empty `hint` value")

    name_stage = target_row.get("name_stage")
    has_successor = bool(target_row.get("has_successor"))
    if name_stage == "superseded" and has_successor:
        return _blocked(
            target,
            "hint",
            axis,
            scope,
            f"{target!r} is superseded and has a successor — edit the "
            "successor instead",
        )

    if axis in ("name", "both") and name_stage in ("accepted", "exhausted"):
        return _blocked(
            target,
            "hint",
            axis,
            scope,
            f"{target!r} is name_stage={name_stage!r} and cannot re-enter name "
            "generation from a hint. Use `--rename` to propose the complete "
            "replacement name. For an exhausted but otherwise sound name, use "
            "`sn rescore` to request a fresh review of the same name.",
        )

    # A name-axis hint steers regeneration, which is driven by the target's
    # producing StandardNameSource(s). A derived/structural name has none —
    # resetting zero sources is a silent no-op that leaves edit_status stuck
    # 'open' forever. Block with an actionable alternative instead.
    if axis in ("name", "both"):
        src_count = gc.query(
            """
            // EDIT_COUNT_PRODUCING_SOURCES
            MATCH (src:StandardNameSource)-[:PRODUCED_NAME]->(sn:StandardName {id: $id})
            RETURN count(src) AS n
            """,
            id=target,
        )
        if not (src_count and src_count[0].get("n")):
            return _blocked(
                target,
                "hint",
                axis,
                scope,
                f"{target!r} has no producing StandardNameSource (it is a "
                "derived/structural name) — a name-axis hint cannot regenerate "
                "it. Use `--rename` to propose a replacement name, or "
                "`--axis docs` to steer only its documentation.",
            )

    actions = [f"hint attached to {target!r} (axis={axis})"]
    if dry_run:
        actions.append("[dry-run] no writes performed")
        return EditPlan(
            target=target,
            mode="hint",
            axis=axis,
            scope=scope,
            entry="generate",
            successor=None,
            cascade_deferred=[],
            blocked=None,
            actions=actions,
            applied=False,
        )

    run_id = _new_run_id()
    name_hint_value = hint if axis in ("name", "both") else None
    docs_hint_value = hint if axis in ("docs", "both") else None
    _stamp_edit_fields(
        gc,
        target,
        edit_mode=EditMode.hint.value,
        name_hint=name_hint_value,
        docs_hint=docs_hint_value,
        edit_reason=reason,
        edit_origin=origin,
        edit_scope=scope,
        edit_status=EditStatus.open.value,
        run_id=run_id,
    )

    if axis in ("name", "both"):
        # Stamp the reset sources with the edit's run_id so an inline review
        # scoped to this run (run_inline_review → scope_run_id) claims exactly
        # the regenerated candidate — a scope filter on StandardNameSource.run_id
        # only matches when the source carries the stamp.
        src_rows = gc.query(
            """
            // EDIT_RESET_SOURCES
            MATCH (src:StandardNameSource)-[:PRODUCED_NAME]->(sn:StandardName {id: $id})
            SET src.status = 'extracted', src.claimed_at = null,
                src.claim_token = null, src.attempt_count = 0,
                src.run_id = $run_id
            RETURN src.id AS id
            """,
            id=target,
            run_id=run_id,
        )
        actions.append(
            f"reset {len(src_rows)} producing source(s) to status='extracted' "
            "for regeneration"
        )

    if axis in ("docs", "both"):
        docs_result = reset_standard_name_docs(sn_ids=[target], run_id=run_id)
        actions.append(
            f"docs reset for regeneration (eligible={docs_result['eligible']}, "
            f"reset={docs_result['reset']})"
        )

    actions.append(f"scope stamp run_id={run_id}")
    return EditPlan(
        target=target,
        mode="hint",
        axis=axis,
        scope=scope,
        entry="generate",
        successor=None,
        cascade_deferred=[],
        blocked=None,
        actions=actions,
        applied=True,
        run_id=run_id,
    )


# ---------------------------------------------------------------------------
# Inline review — land a staged edit in one command
# ---------------------------------------------------------------------------


def _inline_review_ids(plan: EditPlan, gc: GraphClient) -> list[str]:
    """The StandardName ids an inline review over *plan* should report on.

    Include actual scoped descendants, including any successors made during
    refinement. Deferred cascade proposals that never applied own no work.
    """
    root = plan.successor if plan.mode == "rename" and plan.successor else plan.target
    rows = gc.query(
        "// EDIT_INLINE_SCOPE_IDS\nMATCH (sn:StandardName {run_id:$run_id}) RETURN sn.id AS id",
        run_id=plan.run_id,
    )
    ids = {row["id"] for row in rows}
    if root not in ids:
        raise ValueError(
            f"Inline review refused: {root!r} no longer belongs to its edit scope"
        )
    return [root, *sorted(ids - {root})]


def _collect_inline_outcomes(
    gc: GraphClient, ids: list[str], *, axis: str, terminal_axes: tuple[str, ...] = ()
) -> list[InlineReviewResult]:
    """Read the post-review state of *ids* and classify each as accepted or not.

    Acceptance is judged on the axis the edit steered: a rename/hint-name edit
    accepts when ``name_stage='accepted'``; a docs edit accepts when
    ``docs_stage='accepted'``.  No score comparison here — the review pool has
    already applied the gate and written the stage; this only surfaces it.
    """
    rows = gc.query(
        """
        // EDIT_INLINE_COLLECT_OUTCOMES
        MATCH (sn:StandardName)
        WHERE sn.id IN $ids
        RETURN sn.id AS id,
               sn.name_stage AS name_stage,
               sn.docs_stage AS docs_stage,
               sn.edit_status AS edit_status,
               sn.claim_token AS claim_token, sn.claimed_at AS claimed_at,
               sn.reviewer_comments_name AS reviewer_comments_name,
               sn.reviewer_comments_docs AS reviewer_comments_docs,
               sn.reviewer_score_name AS reviewer_score_name,
               sn.reviewer_score_docs AS reviewer_score_docs
        """,
        ids=ids,
    )
    by_id = {r["id"]: r for r in rows}
    results: list[InlineReviewResult] = []
    for _id in ids:
        r = by_id.get(_id, {})
        if terminal_axes:
            if r.get("claim_token") is not None or r.get("claimed_at") is not None:
                raise ValueError(
                    f"Inline review refused: {_id!r} retains an active claim"
                )
            for terminal_axis in terminal_axes:
                terminal = (
                    {"accepted", "exhausted"}
                    if terminal_axis == "docs"
                    else {
                        "accepted",
                        "exhausted",
                        "superseded",
                        "archived",
                        "approved",
                        "contested",
                    }
                )
                stage = r.get(f"{terminal_axis}_stage")
                if stage not in terminal or (
                    stage == "exhausted"
                    and not r.get(f"reviewer_comments_{terminal_axis}")
                ):
                    raise ValueError(
                        f"Inline review refused: {_id!r} has unsettled {terminal_axis} stage {stage!r} or no exhaustion reason"
                    )
        name_stage = r.get("name_stage")
        docs_stage = r.get("docs_stage")
        accepted = (
            docs_stage == "accepted" if axis == "docs" else name_stage == "accepted"
        )
        results.append(
            InlineReviewResult(
                id=_id,
                name_stage=name_stage,
                docs_stage=docs_stage,
                edit_status=r.get("edit_status"),
                reviewer_score_name=r.get("reviewer_score_name"),
                reviewer_score_docs=r.get("reviewer_score_docs"),
                accepted=accepted,
            )
        )
    return results


def _run_scoped_pipeline(
    *,
    run_id: str,
    skip_generate: bool,
    cost_limit: float,
    min_score: float | None,
    rotation_cap: int | None,
    pending_fn: Any | None,
) -> Any:
    """Drive :func:`run_sn_pools` scoped to a single edit's ``run_id``.

    Runs the SAME six-pool orchestrator a normal ``sn run`` uses, so the
    inline review clears exactly the pool's gates — there is no
    edit-privileged accept path.  ``scope_run_id`` restricts every pool claim
    to the SN(s) this edit stamped, so the review never touches the backlog.

    ``skip_generate`` is ``True`` for rename/docs edits (their candidate is
    already composed — this is ``--only review`` semantics: review + refine
    pools run, generation does not) and ``False`` for hint edits (which reset
    the producing sources for regeneration and therefore need the generate
    pool too).  The clear-gate footgun does not apply: it is a CLI-level guard
    on the ``sn run`` command, not part of ``run_sn_pools``, so an inline
    review — which calls ``run_sn_pools`` directly — never trips it.

    The launch also bypasses graph-wide maintenance.  A call to this function
    is scoped to one ``run_id`` by construction (``run_id`` is required and is
    always forwarded as ``scope_run_id``), so the global reconcile writers —
    sourceless names, attachment consistency, the derived-parent lifecycle —
    would rewrite identities outside the fence the caller asked for.  This
    mirrors the ``drain_scope_id`` auto-imply in :func:`run_sn_pools`, which
    silences the same writers for a bounded drain; the scope guard that pairing
    requires is already satisfied here by ``scope_run_id``.
    """
    import asyncio
    import math

    from iter_codex.standard_names.defaults import (
        DEFAULT_MIN_SCORE,
        DEFAULT_REFINE_ROTATIONS,
    )
    from iter_codex.standard_names.loop import run_sn_pools
    from iter_codex.standard_names.pool_limits import scoped_pending_counts

    if pending_fn is None:

        def pending_fn():
            return scoped_pending_counts(
                run_id,
                rotation_cap=rotation_cap or DEFAULT_REFINE_ROTATIONS,
                min_score=min_score if min_score is not None else DEFAULT_MIN_SCORE,
            )

    async def _main() -> Any:
        return await run_sn_pools(
            cost_limit=cost_limit
            if math.isfinite(cost_limit) and cost_limit > 0
            else 1.0,
            time_limit_s=600,
            min_score=min_score,
            rotation_cap=rotation_cap,
            scope_run_id=run_id,
            skip_generate=skip_generate,
            skip_global_maintenance=True,
            pending_fn=pending_fn,
        )

    return asyncio.run(_main())


def run_inline_review(
    plan: EditPlan,
    *,
    cost_limit: float,
    min_score: float | None = None,
    rotation_cap: int | None = None,
    pending_fn: Any | None = None,
    gc: GraphClient | None = None,
) -> InlineReviewOutcome:
    """Review a just-staged ``sn edit`` inline, scoped to its ``run_id``.

    After :func:`apply_edit` stages a successor, this runs the review pipeline
    over exactly that edit's scope and reports whether it landed — so a single
    ``sn edit`` invocation stages *and* reviews, with no follow-up ``sn run``.

    The gate is honoured with no exception: the scoped pool scores the
    successor and writes ``name_stage``/``docs_stage`` itself; a below-threshold
    or refine-exhausted successor stays un-accepted and is reported as such
    (``accepted=False`` with its score).  A failed review is a result, not an
    error to paper over — the caller decides how to signal it.

    Returns an :class:`InlineReviewOutcome`.  When *plan* did not apply (dry-run,
    blocked, or no ``run_id``), returns ``ran=False`` with no results — nothing
    was staged to review.
    """
    if not (plan.applied and plan.run_id and plan.blocked is None):
        return InlineReviewOutcome(
            ran=False, run_id=plan.run_id, cost=0.0, stop_reason=None, results=[]
        )

    # rename/docs edits ride --only review (the candidate is composed); a hint
    # edit reset its sources and must regenerate, so keep the generate pool.
    skip_generate = plan.entry in ("review_name", "review_docs")

    summary = None
    stop_reason = "pipeline failed"
    try:
        summary = _run_scoped_pipeline(
            run_id=plan.run_id,
            skip_generate=skip_generate,
            cost_limit=cost_limit,
            min_score=min_score,
            rotation_cap=rotation_cap,
            pending_fn=pending_fn,
        )
        stop_reason = str(getattr(summary, "stop_reason", "completed"))
    except Exception as exc:
        stop_reason = "pipeline error: " + str(exc)
        raise
    finally:
        owns_gc = gc is None
        if gc is None:
            gc = GraphClient()
        try:
            from iter_codex.standard_names.graph_store.graph_claim_release import (
                exhaust_inline_docs,
                exhaust_inline_names,
            )

            ids = _inline_review_ids(plan, gc)
            reason = "Inline review stopped: " + stop_reason
            terminal_axes = []
            if plan.axis in ("name", "both"):
                exhaust_inline_names(gc, run_id=plan.run_id, ids=ids, reason=reason)
                terminal_axes.append("name")
            if plan.mode == "rename" or plan.axis in ("docs", "both"):
                exhaust_inline_docs(gc, run_id=plan.run_id, ids=ids, reason=reason)
                terminal_axes.append("docs")
            results = _collect_inline_outcomes(
                gc, ids, axis=plan.axis, terminal_axes=tuple(terminal_axes)
            )
        finally:
            if owns_gc:
                gc.close()

    return InlineReviewOutcome(
        ran=True,
        run_id=plan.run_id,
        cost=float(getattr(summary, "cost_spent", 0.0) or 0.0),
        stop_reason=getattr(summary, "stop_reason", None),
        results=results,
    )


def rescore_name(
    sn_id: str,
    *,
    cost_limit: float = 1.0,
    stage_only: bool = False,
    min_score: float | None = None,
    rotation_cap: int | None = None,
    pending_fn: Any | None = None,
    dry_run: bool = False,
    gc: GraphClient | None = None,
) -> dict[str, Any]:
    """Recover a stranded name and re-score it with a fresh review quorum.

    Reverts an ``exhausted`` / ``reviewed`` name to ``'drafted'`` (stamped with
    a fresh scope run_id) and then — unless *stage_only* — runs the review
    pipeline scoped to exactly that name, so the operator gets a fresh
    score/outcome back rather than a queue state. This is the ``sn rescore``
    backend and mirrors :func:`run_inline_review`'s scoped pattern.

    ``stage_only=True`` performs only the drafted transition (no review) — the
    escape hatch for when the embedding service is down; a later ``sn run``
    picks the drafted name up. ``dry_run=True`` reports the intended transition
    without writing.

    Returns a dict with ``ok`` (bool) and, on success, ``prior_stage``,
    ``run_id``, ``reviewed`` (bool), and ``outcome`` (an
    :class:`InlineReviewOutcome` or ``None`` when not reviewed). On refusal,
    ``ok`` is ``False`` with a ``reason``.
    """
    from iter_codex.standard_names.graph_store.graph_claim_release import (
        stage_name_for_rescore,
    )

    run_id = f"sn-rescore-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    staged = stage_name_for_rescore(sn_id, run_id=run_id, dry_run=dry_run)
    if not staged.get("ok"):
        return staged

    reviewed = not (stage_only or dry_run)
    result: dict[str, Any] = {
        "ok": True,
        "sn_id": sn_id,
        "prior_stage": staged.get("prior_stage"),
        "run_id": run_id,
        "reviewed": reviewed,
        "outcome": None,
    }
    if dry_run:
        return result

    validation = _run_rescore_validation(sn_id)
    result["validation"] = validation
    requarantined = set(validation.get("requarantined_ids") or ())
    if sn_id in requarantined or int(validation.get("quarantined", 0) or 0) > 0:
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            restore_name_after_failed_rescore,
        )

        restored = restore_name_after_failed_rescore(
            sn_id,
            run_id=run_id,
            prior_stage=str(staged.get("prior_stage")),
        )
        result.update(
            {
                "ok": False,
                "reviewed": False,
                "restored": restored,
                "reason": (
                    f"{sn_id!r} failed deterministic revalidation and was "
                    "re-quarantined before review; its prior terminal state "
                    f"was {'restored' if restored else 'not restored'}"
                ),
            }
        )
        return result

    if not reviewed:
        return result

    # skip_generate: the name already exists (it is being re-scored, not
    # regenerated) — run the review (+refine) pools scoped to this run_id only.
    summary = _run_scoped_pipeline(
        run_id=run_id,
        skip_generate=True,
        cost_limit=cost_limit,
        min_score=min_score,
        rotation_cap=rotation_cap,
        pending_fn=pending_fn,
    )

    owns_gc = gc is None
    if gc is None:
        gc = GraphClient()
    try:
        results = _collect_inline_outcomes(gc, [sn_id], axis="name")
    finally:
        if owns_gc:
            gc.close()

    result["outcome"] = InlineReviewOutcome(
        ran=True,
        run_id=run_id,
        cost=float(getattr(summary, "cost_spent", 0.0) or 0.0),
        stop_reason=getattr(summary, "stop_reason", None),
        results=results,
    )
    return result


_ACCEPTED_REVIEW_RESTAGE_SNAPSHOT_QUERY = """
// ACCEPTED_REVIEW_RESTAGE_SNAPSHOT
UNWIND $name_ids AS requested_id
OPTIONAL MATCH (sn:StandardName {id: requested_id})
WITH requested_id, collect(sn) AS matches
RETURN requested_id,
       [sn IN matches | {
           element_id: elementId(sn),
           properties: properties(sn),
           outgoing: [(sn)-[relationship]->(other) | {
               element_id: elementId(relationship),
               relationship_type: type(relationship),
               properties: properties(relationship),
               other_element_id: elementId(other),
               other_id: other.id,
               other_labels: labels(other)
           }],
           incoming: [(other)-[relationship]->(sn) | {
               element_id: elementId(relationship),
               relationship_type: type(relationship),
               properties: properties(relationship),
               other_element_id: elementId(other),
               other_id: other.id,
               other_labels: labels(other)
           }]
       }] AS matches
ORDER BY requested_id
"""

_ACCEPTED_REVIEW_RESTAGE_LOCK_QUERY = """
// ACCEPTED_REVIEW_RESTAGE_LOCK
UNWIND $targets AS target
MATCH (sn:StandardName)
WHERE elementId(sn) = target.element_id AND sn.id = target.id
SET sn.id = sn.id
RETURN collect(sn.id) AS locked_ids
"""

_ACCEPTED_REVIEW_RESTAGE_MUTATION_QUERY = """
// ACCEPTED_REVIEW_RESTAGE_MUTATION
UNWIND $targets AS target
MATCH (sn:StandardName)
WHERE elementId(sn) = target.element_id
  AND sn.id = target.id
  AND sn.name_stage = 'accepted'
  AND sn.validation_status = 'valid'
  AND sn.reviewer_score_name IS NULL
  AND sn.claim_token IS NULL
  AND sn.claimed_at IS NULL
  AND sn.drain_scope_id IS NULL
  AND sn.drain_scope_claimed_at IS NULL
  AND sn.drain_claim_scope_id IS NULL
SET sn.name_stage = 'drafted', sn.run_id = $run_id,
    sn.updated_at = datetime()
RETURN collect(sn.id) AS staged_ids
"""

_ACCEPTED_REVIEW_BINDING_TYPES = (
    "HAS_STANDARD_NAME",
    "HAS_UNIT",
    "HAS_COCOS",
)
_ACCEPTED_REVIEW_UPDATED_AT_SENTINEL = "__accepted_review_updated_at__"


def _accepted_review_run_id(name_ids: list[str]) -> str:
    encoded = json.dumps(name_ids, separators=(",", ":")).encode()
    return f"sn-review-restage-{hashlib.sha256(encoded).hexdigest()[:20]}"


def _accepted_review_refusal(
    name_ids: list[str],
    reason: str,
    *,
    run_id: str | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    return {
        "schema": "iter-codex.accepted-review-restage-receipt",
        "schema_version": 1,
        "outcome": "refused",
        "dry_run": dry_run,
        "run_id": run_id,
        "requested": len(name_ids),
        "would_stage": 0,
        "staged": 0,
        "rows": [],
        "reason": reason,
    }


def _accepted_review_snapshot(
    transaction: Any, name_ids: list[str]
) -> dict[str, dict[str, Any]]:
    rows = list(
        transaction.run(
            _ACCEPTED_REVIEW_RESTAGE_SNAPSHOT_QUERY,
            name_ids=name_ids,
        )
    )
    snapshots: dict[str, dict[str, Any]] = {}
    for raw_row in rows:
        row = dict(raw_row)
        requested_id = str(row["requested_id"])
        snapshots[requested_id] = {
            "requested_id": requested_id,
            "matches": _fold_normalize(row.get("matches") or []),
        }
    return snapshots


def _accepted_review_relationship_state(
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name_id, snapshot in snapshots.items():
        matches = snapshot.get("matches") or []
        if len(matches) != 1:
            continue
        match = matches[0]
        state[name_id] = {
            "outgoing": match.get("outgoing") or [],
            "incoming": match.get("incoming") or [],
        }
    return _fold_normalize(state)


def _accepted_review_relationship_counts(
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, int]:
    counts = dict.fromkeys(_ACCEPTED_REVIEW_BINDING_TYPES, 0)
    for relationship_state in _accepted_review_relationship_state(snapshots).values():
        for direction in ("outgoing", "incoming"):
            for relationship in relationship_state[direction]:
                relationship_type = relationship.get("relationship_type")
                if relationship_type in counts:
                    counts[relationship_type] += 1
    return counts


def _accepted_review_expected_post(
    snapshots: dict[str, dict[str, Any]],
    staged_ids: set[str],
    run_id: str,
) -> dict[str, dict[str, Any]]:
    expected = deepcopy(snapshots)
    for name_id in staged_ids:
        properties = expected[name_id]["matches"][0]["properties"]
        properties["name_stage"] = "drafted"
        properties["run_id"] = run_id
        properties["updated_at"] = _ACCEPTED_REVIEW_UPDATED_AT_SENTINEL
    return _fold_normalize(expected)


def _accepted_review_post_state_matches(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    expected_after: dict[str, dict[str, Any]],
    staged_ids: set[str],
) -> bool:
    """Compare a restage result while proving its server timestamp advanced."""
    normalized_after = _fold_normalize(deepcopy(after))
    for name_id in staged_ids:
        before_properties = before[name_id]["matches"][0]["properties"]
        after_properties = normalized_after[name_id]["matches"][0]["properties"]
        expected_properties = expected_after[name_id]["matches"][0]["properties"]
        if after_properties.get("updated_at") is None or after_properties.get(
            "updated_at"
        ) == _fold_normalize(before_properties.get("updated_at")):
            return False
        after_properties["updated_at"] = expected_properties["updated_at"]
    return normalized_after == expected_after


@retry_on_deadlock()
def restage_accepted_names_for_review(
    name_ids: Iterable[str],
    *,
    include_accepted: bool = False,
    dry_run: bool = True,
    run_id: str | None = None,
    gc: GraphClient | None = None,
) -> dict[str, Any]:
    """Atomically move an exact accepted-unscored cohort to name review.

    Every requested identity must be accepted, valid, name-unscored, and free
    of worker and drain claims. The only applied property changes are
    ``name_stage='drafted'`` and one deterministic cohort ``run_id``; the
    spelling, review fields, DD authority, and every relationship are preserved.
    The ordinary ``REVIEW_NAME`` pool then decides whether each unchanged
    identity earns acceptance again.

    ``include_accepted=True`` is mandatory because applying this transition
    temporarily removes the names from export eligibility until the quorum
    accepts them again. The default is a zero-write dry run. Replaying the same
    exact cohort after a successful apply is idempotent and stages nothing.
    """
    normalized_ids = sorted(str(name_id).strip() for name_id in name_ids)
    if not normalized_ids or any(not name_id for name_id in normalized_ids):
        return _accepted_review_refusal(
            normalized_ids,
            "at least one non-empty StandardName identity is required",
            dry_run=dry_run,
        )
    if len(set(normalized_ids)) != len(normalized_ids):
        return _accepted_review_refusal(
            normalized_ids,
            "duplicate StandardName identities are not permitted",
            dry_run=dry_run,
        )
    resolved_run_id = (run_id or "").strip() or _accepted_review_run_id(normalized_ids)
    if not include_accepted:
        return _accepted_review_refusal(
            normalized_ids,
            "accepted-name restaging requires --include-accepted",
            run_id=resolved_run_id,
            dry_run=dry_run,
        )

    owns_gc = gc is None
    graph = gc or GraphClient()
    try:
        with graph.session() as session:
            transaction = session.begin_transaction()
            try:
                before = _accepted_review_snapshot(transaction, normalized_ids)
                if set(before) != set(normalized_ids):
                    transaction.rollback()
                    missing = sorted(set(normalized_ids).difference(before))
                    return _accepted_review_refusal(
                        normalized_ids,
                        "snapshot omitted requested identities: " + ", ".join(missing),
                        run_id=resolved_run_id,
                        dry_run=dry_run,
                    )

                eligible_ids: set[str] = set()
                idempotent_ids: set[str] = set()
                refusals: list[dict[str, str]] = []
                targets: list[dict[str, str]] = []
                for name_id in normalized_ids:
                    matches = before[name_id]["matches"]
                    if len(matches) != 1:
                        reason = (
                            "missing StandardName"
                            if not matches
                            else "ambiguous StandardName identity"
                        )
                        refusals.append({"id": name_id, "reason": reason})
                        continue
                    match = matches[0]
                    properties = match["properties"]
                    is_claim_free = all(
                        properties.get(field) is None
                        for field in (
                            "claim_token",
                            "claimed_at",
                            "drain_scope_id",
                            "drain_scope_claimed_at",
                            "drain_claim_scope_id",
                        )
                    )
                    is_eligible = (
                        properties.get("name_stage") == "accepted"
                        and properties.get("validation_status") == "valid"
                        and properties.get("reviewer_score_name") is None
                        and is_claim_free
                    )
                    is_idempotent = (
                        properties.get("name_stage") == "drafted"
                        and properties.get("validation_status") == "valid"
                        and properties.get("reviewer_score_name") is None
                        and properties.get("run_id") == resolved_run_id
                        and is_claim_free
                    )
                    if is_eligible:
                        eligible_ids.add(name_id)
                        targets.append(
                            {"id": name_id, "element_id": match["element_id"]}
                        )
                    elif is_idempotent:
                        idempotent_ids.add(name_id)
                    else:
                        refusals.append(
                            {
                                "id": name_id,
                                "reason": (
                                    "row is not accepted-valid-null-score and "
                                    "claim-free"
                                ),
                            }
                        )

                if refusals:
                    transaction.rollback()
                    receipt = _accepted_review_refusal(
                        normalized_ids,
                        "one or more rows failed the exact restage precondition",
                        run_id=resolved_run_id,
                        dry_run=dry_run,
                    )
                    receipt["refused_rows"] = refusals
                    return receipt

                relationship_state_before = _accepted_review_relationship_state(before)
                binding_counts_before = _accepted_review_relationship_counts(before)
                rows = [
                    {
                        "id": name_id,
                        "before_stage": before[name_id]["matches"][0]["properties"].get(
                            "name_stage"
                        ),
                        "after_stage": "drafted",
                        "changed": name_id in eligible_ids,
                    }
                    for name_id in normalized_ids
                ]
                base_receipt: dict[str, Any] = {
                    "schema": "iter-codex.accepted-review-restage-receipt",
                    "schema_version": 1,
                    "dry_run": dry_run,
                    "run_id": resolved_run_id,
                    "requested": len(normalized_ids),
                    "would_stage": len(eligible_ids),
                    "staged": 0,
                    "idempotent": len(idempotent_ids),
                    "rows": rows,
                    "binding_counts_before": binding_counts_before,
                    "binding_counts_after": binding_counts_before,
                    "relationship_count_before": sum(
                        len(state[direction])
                        for state in relationship_state_before.values()
                        for direction in ("outgoing", "incoming")
                    ),
                    "relationship_count_after": sum(
                        len(state[direction])
                        for state in relationship_state_before.values()
                        for direction in ("outgoing", "incoming")
                    ),
                    "relationship_signature_before": _fold_cas_signature(
                        relationship_state_before
                    ),
                    "relationship_signature_after": _fold_cas_signature(
                        relationship_state_before
                    ),
                    "reviewer_scores_written": 0,
                }
                if dry_run:
                    transaction.rollback()
                    base_receipt["outcome"] = (
                        "idempotent" if not eligible_ids else "would_apply"
                    )
                    return base_receipt
                if not eligible_ids:
                    transaction.rollback()
                    base_receipt["outcome"] = "idempotent"
                    return base_receipt

                lock_rows = list(
                    transaction.run(
                        _ACCEPTED_REVIEW_RESTAGE_LOCK_QUERY,
                        targets=targets,
                    )
                )
                locked_ids = (
                    sorted(dict(lock_rows[0]).get("locked_ids") or [])
                    if len(lock_rows) == 1
                    else []
                )
                if locked_ids != sorted(eligible_ids):
                    raise RuntimeError("accepted restage lock cardinality changed")
                locked = _accepted_review_snapshot(transaction, normalized_ids)
                if _fold_cas_signature(locked) != _fold_cas_signature(before):
                    raise RuntimeError("accepted restage cohort drifted after locking")

                mutation_rows = list(
                    transaction.run(
                        _ACCEPTED_REVIEW_RESTAGE_MUTATION_QUERY,
                        targets=targets,
                        run_id=resolved_run_id,
                    )
                )
                staged_ids = (
                    sorted(dict(mutation_rows[0]).get("staged_ids") or [])
                    if len(mutation_rows) == 1
                    else []
                )
                if staged_ids != sorted(eligible_ids):
                    raise RuntimeError("accepted restage compare-and-set refused a row")

                after = _accepted_review_snapshot(transaction, normalized_ids)
                expected_after = _accepted_review_expected_post(
                    before, eligible_ids, resolved_run_id
                )
                if not _accepted_review_post_state_matches(
                    before, after, expected_after, eligible_ids
                ):
                    raise RuntimeError("accepted restage post-state proof failed")
                relationship_state_after = _accepted_review_relationship_state(after)
                binding_counts_after = _accepted_review_relationship_counts(after)
                if relationship_state_after != relationship_state_before:
                    raise RuntimeError(
                        "accepted restage changed an identity relationship"
                    )
                if binding_counts_after != binding_counts_before:
                    raise RuntimeError(
                        "accepted restage changed authority binding counts"
                    )

                transaction.commit()
                base_receipt.update(
                    {
                        "outcome": "applied",
                        "staged": len(staged_ids),
                        "binding_counts_after": binding_counts_after,
                        "relationship_signature_after": _fold_cas_signature(
                            relationship_state_after
                        ),
                    }
                )
                return base_receipt
            except BaseException:
                with suppress(Exception):
                    transaction.rollback()
                raise
    finally:
        if owns_gc:
            graph.close()


def _run_rescore_validation(sn_id: str) -> dict[str, Any]:
    """Run the LLM-free admission gate for one freshly staged rescore."""
    from iter_codex.cli.utils import run_async
    from iter_codex.standard_names.worker_tasks.worker_compose_and_validate import (
        drain_validation_for_ids,
    )

    return run_async(drain_validation_for_ids([sn_id]))
