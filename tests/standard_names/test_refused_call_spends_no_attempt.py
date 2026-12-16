"""A refused call spends no attempt, in every pool that claims work.

A pool charges an attempt when it claims an identity, before any provider call
runs. A call the provider ceiling refuses returns nothing to review, review or
enrich, so charging it spends the identity's ceiling on a call that was never
made. These tests plant the three refusals on one identity per pool and read
the counter that decides exhaustion.
"""

from __future__ import annotations

import pytest

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.pool_limits import (
    IDENTITY_POOLS,
    PROVIDER_REFUSAL,
    return_unproduced_admission,
)

pytestmark = [pytest.mark.graph, pytest.mark.timeout(180)]

SN = "ion_temperature"
SOURCE = "source:ion_temperature"
RUN = "refused-call-test"

#: Every attempt counter the run's stopping decisions read, counted the way
#: ``admit_claimed_names`` counts them: charged admissions less the ones a
#: return discounted. Spelled here so the test holds the reader to the same
#: arithmetic the claim path uses.
CHARGED_ADMISSIONS = """
MATCH (sn:StandardName {id: $id})-[:HAS_INTERNAL_CHANGE]->(e:StandardNameChange)
WHERE e.operation IN ['pool_admission', 'pool_admission_returned']
WITH [x IN collect(e) WHERE x.operation = 'pool_admission'] AS charged,
     [x IN collect(e) WHERE x.operation = 'pool_admission_returned'] AS returned
RETURN size([c IN charged
             WHERE NOT any(r IN returned
                           WHERE last(split(r.id, ':'))
                                 = last(split(c.id, ':')))]) AS charged
"""


def _plant_claimed(graph, *, claim_seq: int = 0) -> None:
    graph.query(
        "CREATE (sn:StandardName) SET sn = $properties",
        properties={
            "id": SN,
            "name": SN,
            "description": "Ion temperature.",
            "documentation": "Temperature of the ions.",
            "validation_status": "valid",
            "name_stage": "drafted",
            "docs_stage": "pending",
            "status": "draft",
            "reviewer_score_name": 0.5,
            "run_id": RUN,
            "claim_token": "claimed",
            "claim_seq": claim_seq,
        },
    )


def _set_claim_seq(graph, seq: int) -> None:
    graph.query(
        "MATCH (sn:StandardName {id: $id}) SET sn.claim_seq = $seq",
        id=SN,
        seq=seq,
    )


def _plant_admission(graph, *, seq: int, pool: str) -> None:
    graph.query(
        "MATCH (sn:StandardName {id: $id}) "
        "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
        "  id: $event_id, operation: 'pool_admission', from_name: 'fp',"
        "  to_name: $id, origin: $pool, reason: $reason, run_id: $run_id,"
        "  changed_at: datetime(), internal: true})",
        id=SN,
        event_id=f"pool-admission:{SN}:{seq}",
        pool=pool,
        reason=f"planted {pool} admission",
        run_id=RUN,
    )


def _charged(graph, *, pool: str) -> int:
    rows = graph.query(CHARGED_ADMISSIONS, id=SN)
    assert rows, f"no admission events for {pool}"
    return int(rows[0]["charged"])


def _returned_reason(graph, *, pool: str) -> str:
    rows = graph.query(
        "MATCH (sn:StandardName {id: $id}) "
        "MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(e:StandardNameChange) "
        "WHERE e.operation = 'pool_admission_returned' AND e.origin = $pool "
        "RETURN e.reason AS reason ORDER BY e.changed_at DESC LIMIT 1",
        id=SN,
        pool=pool,
    )
    assert rows, f"no return event recorded for {pool}"
    return str(rows[0]["reason"])


@pytest.mark.parametrize("pool", sorted(IDENTITY_POOLS))
def test_three_refusals_leave_the_attempt_counter_unchanged(
    disposable_neo4j_empty, pool
):
    """Three refused calls, and the identity is where it started."""
    with GraphClient() as graph:
        _plant_claimed(graph)
        for seq in (1, 2, 3):
            _set_claim_seq(graph, seq)
            _plant_admission(graph, seq=seq, pool=pool)
            assert _charged(graph, pool=pool) == 1
            assert return_unproduced_admission(
                sn_id=SN, pool=pool, ending=PROVIDER_REFUSAL, graph=graph
            ), f"{pool} did not give back the refused attempt"
            assert _charged(graph, pool=pool) == 0, (
                f"{pool} charged an attempt for a call that returned nothing"
            )
        reason = _returned_reason(graph, pool=pool)
        assert pool in reason
        assert PROVIDER_REFUSAL in reason


def test_a_call_that_answered_keeps_its_attempt_charged(disposable_neo4j_empty):
    """A provider error after the request was answered is not an unproduced call."""
    from iter_codex.discovery.base.llm import LLMStructuredCallError
    from iter_codex.standard_names.pool_limits import return_unproduced_attempt

    with GraphClient() as graph:
        _plant_claimed(graph, claim_seq=1)
        _plant_admission(graph, seq=1, pool="generate_docs")
        answered = LLMStructuredCallError(
            "the answer did not match the schema",
            cost=0.1,
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            response_count=1,
        )
        assert (
            return_unproduced_attempt(
                sn_id=SN, pool="generate_docs", exc=answered, graph=graph
            )
            is None
        )
        assert _charged(graph, pool="generate_docs") == 1


def test_every_identity_pool_charges_and_the_set_is_not_silently_narrowed():
    """A pool that claims work charges an attempt, so it must be able to return one."""
    from iter_codex.standard_names.pool_limits import ATTEMPT_CHARGING_POOLS

    assert ATTEMPT_CHARGING_POOLS == frozenset(IDENTITY_POOLS)
    for pool in IDENTITY_POOLS:
        assert pool in ATTEMPT_CHARGING_POOLS


def test_a_pool_that_claims_nothing_cannot_return_an_attempt():
    with pytest.raises(ValueError, match="charges no attempt"):
        return_unproduced_admission(
            sn_id=SN, pool="compose_batch", ending=PROVIDER_REFUSAL
        )


# ── The compose path charges a scalar, not an admission event ─────────


def _plant_source(graph, *, attempt_count: int) -> None:
    graph.query(
        "CREATE (s:StandardNameSource) SET s = $properties",
        properties={
            "id": SOURCE,
            "source_path": "core_profiles/ion/temperature",
            "status": "extracted",
            "attempt_count": attempt_count,
            "claim_token": "claimed",
            "claim_seq": 3,
            "batch_key": "batch-1",
            "run_id": RUN,
        },
    )


def _source_state(graph) -> dict[str, object]:
    rows = graph.query(
        "MATCH (s:StandardNameSource {id: $id}) "
        "RETURN s.attempt_count AS attempt_count, s.status AS status",
        id=SOURCE,
    )
    assert rows
    return dict(rows[0])


def test_compose_refusal_returns_the_attempt_the_claim_charged(
    disposable_neo4j_empty,
):
    """The scalar a compose claim charges is given back, with a receipt."""
    from iter_codex.standard_names.pool_limits import (
        return_unproduced_source_attempts,
    )

    with GraphClient() as graph:
        _plant_source(graph, attempt_count=3)
        item = {
            "id": SOURCE,
            "claim_token": "claimed",
            "claim_seq": 3,
            "batch_key": "batch-1",
            "run_id": RUN,
        }
        returned = return_unproduced_source_attempts(
            [item],
            pool="generate_name",
            ending=PROVIDER_REFUSAL,
            detail="provider named a $1.00 budget against a $0.69 projection",
            graph=graph,
        )
        assert returned == [SOURCE]
        state = _source_state(graph)
        assert state["attempt_count"] == 2
        assert state["status"] == "extracted"
        receipts = graph.query(
            "MATCH (s:StandardNameSource {id: $id})"
            "-[:HAS_CLAIM_ATTEMPT]->(r:StandardNameSourceClaimAttempt) "
            "RETURN r.outcome AS outcome, r.reason AS reason",
            id=SOURCE,
        )
        assert receipts
        assert receipts[0]["outcome"] == "refused"
        assert "generate_name" in receipts[0]["reason"]
        assert "1.00" in receipts[0]["reason"]


def test_a_compose_return_is_idempotent_for_one_claim(disposable_neo4j_empty):
    """A second return for the same claim decrements nothing."""
    from iter_codex.standard_names.pool_limits import (
        return_unproduced_source_attempts,
    )

    with GraphClient() as graph:
        _plant_source(graph, attempt_count=1)
        item = {
            "id": SOURCE,
            "claim_token": "claimed",
            "claim_seq": 3,
            "batch_key": "batch-1",
            "run_id": RUN,
        }
        assert return_unproduced_source_attempts(
            [item], pool="generate_name", ending=PROVIDER_REFUSAL, graph=graph
        ) == [SOURCE]
        assert (
            return_unproduced_source_attempts(
                [item], pool="generate_name", ending=PROVIDER_REFUSAL, graph=graph
            )
            == []
        )
        assert _source_state(graph)["attempt_count"] == 0


def test_a_compose_return_on_a_stale_claim_does_nothing(disposable_neo4j_empty):
    """The return is fenced on the claim the attempt was charged under."""
    from iter_codex.standard_names.pool_limits import (
        return_unproduced_source_attempts,
    )

    with GraphClient() as graph:
        _plant_source(graph, attempt_count=2)
        stale = {
            "id": SOURCE,
            "claim_token": "released",
            "claim_seq": 3,
            "batch_key": "batch-1",
            "run_id": RUN,
        }
        assert (
            return_unproduced_source_attempts(
                [stale], pool="generate_name", ending=PROVIDER_REFUSAL, graph=graph
            )
            == []
        )
        assert _source_state(graph)["attempt_count"] == 2
