"""Every cap a name or source reaches carries a reason a reader can act on.

A cap is a fact about a budget. What a reader needs to triage the identity is
what the attempt that spent the last of the budget returned, so each terminal
reason names the cap and the last attempt together.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
    _MAX_COMPOSE_CLAIM_ATTEMPTS,
)
from iter_codex.standard_names.graph_store.graph_docs_persistence import (
    claim_generate_docs_batch,
)
from iter_codex.standard_names.orphan_sweep import _orphan_sweep_tick
from iter_codex.standard_names.pool_limits import (
    PROVIDER_REFUSAL,
    admission_limit,
)
from iter_codex.standard_names.pools import (
    classify_identity_state_groups,
    identity_state_groups,
    standard_name_pool_predicates,
)

pytestmark = [pytest.mark.graph, pytest.mark.timeout(180)]

SN = "ion_temperature"
TEXT = ("Ion temperature.", "Temperature of the ions.")
RUN = "terminal-reason-test"
SOURCE = "source:ion_temperature"


def _plant(graph, *, validation_status: str = "valid", **extra):
    properties = {
        "id": SN,
        "name": SN,
        "description": TEXT[0],
        "documentation": TEXT[1],
        "validation_status": validation_status,
        "name_stage": "accepted",
        "docs_stage": "pending",
        "status": "draft",
        "reviewer_score_name": 0.95,
        "reviewer_score_docs": 0.4,
        "docs_chain_length": 0,
        "generate_docs_count": 0,
        "refine_docs_count": 0,
        "run_id": RUN,
    }
    properties.update(extra)
    graph.query(
        "CREATE (sn:StandardName) SET sn = $properties RETURN sn.id AS id",
        properties=properties,
    )


def _fingerprint() -> str:
    """The content fingerprint a claim charges against, over the planted text."""
    return hashlib.sha256(
        json.dumps([SN, TEXT[0], TEXT[1]], ensure_ascii=False).encode()
    ).hexdigest()


def _release(graph, *, docs_stage: str = "pending") -> None:
    graph.query(
        "MATCH (sn:StandardName {id: $id}) SET sn.claim_token = null, "
        "sn.claimed_at = null, sn.docs_stage = $docs_stage",
        id=SN,
        docs_stage=docs_stage,
    )


def _state(graph) -> dict[str, object]:
    rows = graph.query(
        "MATCH (sn:StandardName {id: $id}) RETURN sn.docs_stage AS docs_stage, "
        "sn.reviewer_comments_docs AS reviewer_comments_docs, "
        "sn.validation_status AS validation_status",
        id=SN,
    )
    assert rows
    return dict(rows[0])


# ── An accepted name at a pending docs stage is documentation work ────


def test_an_accepted_docs_pending_name_is_claimed_by_documentation_generation(
    disposable_neo4j_empty,
):
    """A name-axis quarantine is about the name, not its documentation."""
    with GraphClient() as graph:
        _plant(graph, validation_status="quarantined")
        claimed = claim_generate_docs_batch(batch_size=1, scope_run_id=RUN)
        assert [item["id"] for item in claimed] == [SN], (
            "an accepted name at a pending docs stage was not offered to "
            "documentation generation"
        )


def test_a_name_the_run_closed_is_still_not_documentation_work(
    disposable_neo4j_empty,
):
    """Only the name-axis quarantine is unlocked; a closed name stays closed."""
    with GraphClient() as graph:
        _plant(graph, name_stage="exhausted", validation_status="quarantined")
        assert claim_generate_docs_batch(batch_size=1, scope_run_id=RUN) == []


# ── A name at an attempt cap states the last attempt's return ─────────


def test_a_name_at_the_attempt_cap_states_the_last_return(
    disposable_neo4j_empty,
):
    """A ceiling reached without a verdict says what came back instead."""
    with GraphClient() as graph:
        _plant(graph)
        graph.query(
            "MATCH (sn:StandardName {id: $id}) "
            "UNWIND $events AS event "
            "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
            "  id: event.id, operation: event.operation,"
            "  from_name: event.from_name, to_name: $id, origin: 'generate_docs',"
            "  reason: event.reason, run_id: $run_id, internal: true,"
            "  changed_at: datetime() + duration({milliseconds: event.at})})",
            id=SN,
            run_id=RUN,
            events=[
                {
                    "id": f"pool-admission:{SN}:{seq}",
                    "operation": "pool_admission",
                    "from_name": _fingerprint(),
                    "reason": "generate_docs admission limit",
                    "at": seq,
                }
                for seq in (1, 2, 3)
            ]
            + [
                {
                    "id": f"pool-admission-returned:{SN}:0",
                    "operation": "pool_admission_returned",
                    "from_name": _fingerprint(),
                    "reason": (
                        "generate_docs attempt returned: provider_refusal: the "
                        "provider named a $1.00 budget"
                    ),
                    "at": 1000,
                }
            ],
        )

        assert claim_generate_docs_batch(batch_size=1, scope_run_id=RUN) == []
        state = _state(graph)
        assert state["docs_stage"] == "exhausted"
        reason = str(state["reviewer_comments_docs"])
        assert f"unchanged text {admission_limit()}/{admission_limit()}" in reason
        assert "last attempt returned nothing" in reason
        assert PROVIDER_REFUSAL in reason


def test_a_name_at_the_attempt_cap_states_the_last_score(
    disposable_neo4j_empty,
):
    """Attempts that produced verdicts state the last one's score."""
    with GraphClient() as graph:
        _plant(graph)
        for _ in range(admission_limit()):
            assert claim_generate_docs_batch(batch_size=1, scope_run_id=RUN)
            _release(graph)
        assert claim_generate_docs_batch(batch_size=1, scope_run_id=RUN) == []
        reason = str(_state(graph)["reviewer_comments_docs"])
        assert "last attempt produced reviewer score 0.4" in reason


# ── A source parked at the compose cap states its last receipt ────────


def test_a_source_at_the_compose_cap_states_its_last_receipt(
    disposable_neo4j_empty,
):
    with GraphClient() as graph:
        graph.query(
            "CREATE (s:StandardNameSource) SET s = $properties",
            properties={
                "id": SOURCE,
                "source_path": "core_profiles/ion/temperature",
                "status": "extracted",
                "attempt_count": _MAX_COMPOSE_CLAIM_ATTEMPTS,
                "run_id": RUN,
            },
        )
        graph.query(
            "MATCH (s:StandardNameSource {id: $id}) "
            "CREATE (s)-[:HAS_CLAIM_ATTEMPT]->(:StandardNameSourceClaimAttempt {"
            "  id: 'claim-attempt:planted', source_id: $id, attempt: 5,"
            "  outcome: 'refused',"
            "  reason: 'generate_name attempt returned: provider_refusal: "
            "the provider named a $1.00 budget',"
            "  run_id: $run_id, recorded_at: datetime()})",
            id=SOURCE,
            run_id=RUN,
        )
        counts = _orphan_sweep_tick(timeout_s=3600)
        assert counts["compose_attempt_cap"] == 1
        rows = graph.query(
            "MATCH (s:StandardNameSource {id: $id}) "
            "RETURN s.status AS status, s.last_error AS last_error",
            id=SOURCE,
        )
        assert rows[0]["status"] == "failed"
        reason = str(rows[0]["last_error"])
        assert "compose claim-attempt cap reached" in reason
        assert "last attempt refused" in reason
        assert "the provider named a $1.00 budget" in reason


def test_a_source_with_no_receipt_says_so(disposable_neo4j_empty):
    with GraphClient() as graph:
        graph.query(
            "CREATE (s:StandardNameSource) SET s = $properties",
            properties={
                "id": SOURCE,
                "source_path": "core_profiles/ion/temperature",
                "status": "extracted",
                "attempt_count": _MAX_COMPOSE_CLAIM_ATTEMPTS,
                "run_id": RUN,
            },
        )
        _orphan_sweep_tick(timeout_s=3600)
        rows = graph.query(
            "MATCH (s:StandardNameSource {id: $id}) RETURN s.last_error AS last_error",
            id=SOURCE,
        )
        assert "recorded no receipt" in str(rows[0]["last_error"])


# ── An open edit hold is reported with the age of the hold ────────────


def test_the_census_reports_an_open_edit_hold_with_its_age(
    disposable_neo4j_empty,
):
    with GraphClient() as graph:
        _plant(
            graph,
            edit_status="open",
            edit_requested_at=None,
        )
        graph.query(
            "MATCH (sn:StandardName {id: $id}) SET sn.edit_requested_at = "
            "datetime() - duration({days: 5})",
            id=SN,
        )
        groups = identity_state_groups(gc=graph)
        result = classify_identity_state_groups(groups, standard_name_pool_predicates())
        holds = {hold["id"]: hold["age_seconds"] for hold in result["open_edit_holds"]}
        assert SN in holds, "an open edit hold was not reported by the census"
        assert holds[SN] >= 4 * 24 * 3600
