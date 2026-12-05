"""An inline exit reads back terminal states and respects foreign ownership."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.edit import run_inline_review
from tests.standard_names.test_inline_docs_settlement import _plan

pytestmark = [pytest.mark.graph, pytest.mark.timeout(180)]


def _plant(graph, *, token=None):
    graph.query(
        "CREATE (sn:StandardName {id:'beryllium_ion_velocity',run_id:'rename-review',name_stage:'reviewed',docs_stage:'pending',edit_status:'open'}) SET sn.claim_token=$token RETURN sn.id AS id",
        token=token,
    )


@pytest.mark.parametrize(
    "reason", ["budget_saturated", "time_limit", "provider_exhausted"]
)
def test_stopped_inline_axes_have_terminal_reasons(disposable_neo4j_empty, reason):
    with GraphClient() as graph:
        _plant(graph)
        summary = AsyncMock(
            return_value=SimpleNamespace(cost_spent=0, stop_reason=reason)
        )
        with patch("iter_codex.standard_names.loop.run_sn_pools", summary):
            outcome = run_inline_review(_plan(), cost_limit=0.5, gc=graph)
        assert outcome.results[0].name_stage == "exhausted"
        assert outcome.results[0].docs_stage == "exhausted"
        row = graph.query(
            "MATCH (sn:StandardName {id:'beryllium_ion_velocity'})-[:HAS_INTERNAL_CHANGE]->(event:StandardNameChange) RETURN sn.reviewer_comments_name AS name_reason,sn.reviewer_comments_docs AS docs_reason,count(event) AS events"
        )[0]
        assert reason in row["name_reason"] and reason in row["docs_reason"]
        assert row["events"] == 2


def test_foreign_claim_is_an_explicit_refusal_without_writes(disposable_neo4j_empty):
    with GraphClient() as graph:
        _plant(graph, token="foreign-worker")
        summary = AsyncMock(
            return_value=SimpleNamespace(cost_spent=0, stop_reason="no_eligible_work")
        )
        with (
            patch("iter_codex.standard_names.loop.run_sn_pools", summary),
            pytest.raises(ValueError, match="active claim"),
        ):
            run_inline_review(_plan(), cost_limit=0.5, gc=graph)
        assert graph.query(
            "MATCH (sn:StandardName {id:'beryllium_ion_velocity'}) RETURN sn.name_stage AS name,sn.docs_stage AS docs,sn.claim_token AS token"
        ) == [{"name": "reviewed", "docs": "pending", "token": "foreign-worker"}]


def test_refined_successor_is_settled_within_the_edit_scope(disposable_neo4j_empty):
    with GraphClient() as graph:
        _plant(graph)
        graph.query(
            "MATCH (sn:StandardName {id:'beryllium_ion_velocity'}) SET sn.name_stage='superseded',sn.docs_stage='accepted' CREATE (:StandardName {id:'beryllium_ion_flow_velocity',run_id:'rename-review',name_stage:'accepted',docs_stage:'pending'}) CREATE (:StandardName {id:'electron_temperature',run_id:'unrelated',name_stage:'accepted',docs_stage:'pending'})"
        )
        summary = AsyncMock(
            return_value=SimpleNamespace(cost_spent=0, stop_reason="time_limit")
        )
        with patch("iter_codex.standard_names.loop.run_sn_pools", summary):
            outcome = run_inline_review(_plan(), cost_limit=0.5, gc=graph)
        assert {row.id: row.docs_stage for row in outcome.results} == {
            "beryllium_ion_velocity": "accepted",
            "beryllium_ion_flow_velocity": "exhausted",
        }
        assert graph.query(
            "MATCH (sn:StandardName {id:'electron_temperature'}) RETURN sn.docs_stage AS stage"
        ) == [{"stage": "pending"}]


def test_pipeline_exception_still_settles_before_propagating(disposable_neo4j_empty):
    with GraphClient() as graph:
        _plant(graph)
        with (
            patch(
                "iter_codex.standard_names.loop.run_sn_pools",
                AsyncMock(side_effect=ValueError("transport failed")),
            ),
            pytest.raises(ValueError, match="transport failed"),
        ):
            run_inline_review(_plan(), cost_limit=0.5, gc=graph)
        row = graph.query(
            "MATCH (sn:StandardName {id:'beryllium_ion_velocity'}) RETURN sn.name_stage AS name,sn.docs_stage AS docs,sn.reviewer_comments_name AS reason"
        )[0]
        assert row["name"] == row["docs"] == "exhausted"
        assert "transport failed" in row["reason"]
