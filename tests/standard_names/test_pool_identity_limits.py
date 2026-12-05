"""Repeated admissions spend a durable budget even without a winning review."""

from __future__ import annotations

import pytest

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.graph_store.graph_claim_release import (
    release_refine_name_claims,
)
from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
    claim_review_name_batch,
)
from iter_codex.standard_names.graph_store.graph_docs_persistence import (
    claim_generate_docs_batch,
    claim_refine_docs_batch,
)
from iter_codex.standard_names.graph_store.graph_parent_lifecycle import (
    claim_enrich_parents_batch,
)
from iter_codex.standard_names.graph_store.graph_refinement import (
    claim_refine_name_batch,
)
from iter_codex.standard_names.graph_store.graph_review_persistence import (
    claim_review_docs_batch,
)
from iter_codex.standard_names.pool_limits import IDENTITY_POOLS, admission_limit
from iter_codex.standard_names.review.holds import raise_hold

pytestmark = [pytest.mark.graph, pytest.mark.timeout(180)]

CLAIMERS = {
    "review_name": claim_review_name_batch,
    "refine_name": claim_refine_name_batch,
    "generate_docs": claim_generate_docs_batch,
    "review_docs": claim_review_docs_batch,
    "refine_docs": claim_refine_docs_batch,
    "enrich_parents": claim_enrich_parents_batch,
}


def _plant(graph, pool):
    properties = {
        "id": "ion_temperature",
        "description": "Ion temperature.",
        "documentation": "Temperature of the ions.",
        "validation_status": "valid",
        "name_stage": "accepted",
        "docs_stage": "drafted",
        "status": "draft",
        "reviewer_score_name": 0.95,
        "reviewer_score_docs": 0.5,
        "docs_chain_length": 0,
        "refine_attempts": 0,
        "run_id": "bounded-test",
    }
    if pool == "review_name":
        properties["name_stage"] = "drafted"
    elif pool == "refine_name":
        properties.update(name_stage="reviewed", reviewer_score_name=0.5)
    elif pool == "generate_docs":
        properties["docs_stage"] = "pending"
    elif pool == "refine_docs":
        properties["docs_stage"] = "reviewed"
    elif pool == "enrich_parents":
        properties.update(description=None, origin="derived", name_stage="pending")
    graph.query(
        "CREATE (sn:StandardName) SET sn = $properties "
        "CREATE (sn)-[:HAS_REVIEW]->(:StandardNameReview {id:'route', "
        "review_axis:'docs', review_group_id:'route', resolution_method:'cascade_route', "
        "reviewed_at:datetime()}) RETURN sn.id AS id",
        properties=properties,
    )
    if pool == "enrich_parents":
        graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) "
            "CREATE (:StandardName {id:'central_ion_temperature', name_stage:'accepted'})-[:HAS_PARENT]->(sn)"
        )
    if pool == "refine_docs":
        raise_hold(
            "ion_temperature",
            "docs",
            "docs_lint_error",
            "The definition lacks the ion population.",
            "A planted check.",
            "test",
            graph=graph,
        )
    return properties


@pytest.mark.parametrize("pool", IDENTITY_POOLS)
def test_unchanged_identity_cannot_reenter_pool_forever(disposable_neo4j_empty, pool):
    with GraphClient() as graph:
        initial = _plant(graph, pool)
        admissions = 0
        for _ in range(admission_limit() + 2):
            items = CLAIMERS[pool](batch_size=1, scope_run_id="bounded-test")
            admissions += len(items)
            if not items:
                break
            if pool == "refine_name":
                release_refine_name_claims(
                    sn_ids=["ion_temperature"], claim_token=items[0]["claim_token"]
                )
                continue
            # A failed processor releases ownership without changing text.
            # Refine attempts remain charged, just as a real release leaves them.
            graph.query(
                "MATCH (sn:StandardName {id:'ion_temperature'}) "
                "SET sn.claim_token=null, sn.claimed_at=null, "
                "sn.name_stage=$name_stage, sn.docs_stage=$docs_stage",
                name_stage=initial["name_stage"],
                docs_stage=initial["docs_stage"],
            )
        assert admissions > 0, f"{pool} never admitted its positive control"
        assert admissions <= admission_limit(), (pool, admissions)
        stage = (
            "docs"
            if pool in {"generate_docs", "review_docs", "refine_docs"}
            else "name"
        )
        result = graph.query(
            f"MATCH (sn:StandardName {{id:'ion_temperature'}}) "
            f"RETURN sn.{stage}_stage AS stage, sn.reviewer_comments_{stage} AS reason"
        )[0]
        assert result["stage"] == "exhausted"
        assert result["reason"]


def test_held_cascade_document_reaches_revision(disposable_neo4j_empty):
    with GraphClient() as graph:
        _plant(graph, "refine_docs")
        assert claim_review_docs_batch(batch_size=1) == []
        assert [row["id"] for row in claim_refine_docs_batch(batch_size=1)] == [
            "ion_temperature"
        ]


def test_new_scope_does_not_refund_unchanged_review_budget(disposable_neo4j_empty):
    with GraphClient() as graph:
        _plant(graph, "review_docs")
        for _ in range(admission_limit()):
            assert claim_review_docs_batch(batch_size=1)
            graph.query(
                "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.claim_token=null, sn.claimed_at=null"
            )
        graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.run_id='explicit-rescore'"
        )
        assert claim_review_docs_batch(batch_size=1) == []
        assert (
            graph.query(
                "MATCH (sn:StandardName {id:'ion_temperature'}) RETURN sn.docs_stage AS stage"
            )[0]["stage"]
            == "exhausted"
        )


def test_changed_text_has_a_fresh_pool_budget(disposable_neo4j_empty):
    with GraphClient() as graph:
        _plant(graph, "review_docs")
        for _ in range(admission_limit()):
            assert claim_review_docs_batch(batch_size=1)
            graph.query(
                "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.claim_token=null, sn.claimed_at=null"
            )
        graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.description='Thermal energy per ion expressed as temperature.'"
        )
        assert claim_review_docs_batch(batch_size=1)


def test_operator_can_revise_reviewed_docs(disposable_neo4j_empty):
    from iter_codex.standard_names.edit import apply_edit

    with GraphClient() as graph:
        _plant(graph, "refine_docs")
        plan = apply_edit(
            target="ion_temperature",
            docs="Temperature of the ion population.",
            reason="State the population explicitly.",
            gc=graph,
        )
        assert plan.applied, plan.blocked
        row = graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) RETURN sn.docs_stage AS stage, sn.documentation AS documentation"
        )[0]
        assert row["stage"] == "drafted"
        assert row["documentation"] == "Temperature of the ion population."


def test_operator_docs_edit_cannot_steal_a_reviewed_claim(disposable_neo4j_empty):
    from iter_codex.standard_names.edit import apply_edit

    with GraphClient() as graph:
        _plant(graph, "refine_docs")
        graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.claim_token='foreign', sn.claimed_at=datetime()"
        )
        plan = apply_edit(
            target="ion_temperature",
            docs="A replacement.",
            reason="State the population explicitly.",
            gc=graph,
        )
        assert not plan.applied
        row = graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) RETURN sn.claim_token AS token, sn.docs_stage AS stage"
        )[0]
        assert row == {"token": "foreign", "stage": "reviewed"}
