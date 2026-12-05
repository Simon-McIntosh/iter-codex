"""Typed provenance for deterministic embedding-similarity verdicts."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from iter_codex.standard_names import graph_ops
from iter_codex.standard_names.graph_store import (
    graph_catalog as _owning_graph_catalog,
    graph_cost_and_claims as _owning_graph_cost_and_claims,
    graph_refinement as _owning_graph_refinement,
    graph_review_persistence as _owning_graph_review_persistence,
)

_METHOD = "semantic_similarity_gate"
_MODEL_IDENTITY = "(semantic_similarity_gate)"
_WINNING_METHODS = frozenset(
    {
        "quorum_consensus",
        "authoritative_escalation",
        "single_review",
        "jev_cascade_accept",
        "jev_cascade_refine",
        "jev_cascade_chat_review",
        "jev_cascade_chat_below_reject",
    }
)


class _SimilarityGraph:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def query(self, _cypher: str, **_params):
        return []


class _BackfillGraph:
    def __init__(self, eligible: int = 36) -> None:
        self.eligible = eligible
        self.calls: list[tuple[str, dict]] = []

    def query(self, cypher: str, **params):
        self.calls.append((cypher, params))
        updated = self.eligible
        self.eligible = 0
        return [{"updated": updated}]


def test_similarity_method_is_declared_without_expanding_winning_authority() -> None:
    schema_path = (
        Path(__file__).parents[2] / "iter_codex" / "schemas" / "standard_name.yaml"
    )
    _owning_graph_catalog._winning_review_resolution_methods.cache_clear()

    assert (
        _owning_graph_catalog._winning_review_resolution_methods(schema_path)
        == _WINNING_METHODS
    )
    assert _METHOD in _owning_graph_catalog._non_winning_review_resolution_methods()


def test_similarity_method_keeps_acceptance_and_refine_claims_closed() -> None:
    shortfall = _owning_graph_review_persistence._quorum_admits_acceptance(
        _METHOD, reviewer_chain_size=None
    )

    assert shortfall is not None
    assert _METHOD in shortfall
    assert _METHOD not in _owning_graph_cost_and_claims.QUORATE_RESOLUTION_METHODS
    assert (
        "sn.review_quorum_shortfall IS NULL"
        in _owning_graph_refinement.REFINE_NAME_ELIGIBILITY_WHERE
    )


def test_similarity_gate_persists_only_the_measured_dimension() -> None:
    from iter_codex.standard_names.worker_tasks.worker_review_names import (
        process_review_name_batch,
    )

    persist = MagicMock(return_value="reviewed")
    with (
        patch(
            "iter_codex.settings.get_sn_review_names_models",
            return_value=["unused-reviewer"],
        ),
        patch(
            "iter_codex.standard_names.worker_tasks.worker_review_names._enrich_name_review_items",
        ),
        patch(
            "iter_codex.standard_names.audits.semantic_similarity_check",
            return_value=(0.20, []),
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_review_persistence.persist_reviewed_name",
            persist,
        ),
        patch(
            "iter_codex.graph.client.GraphClient",
            return_value=_SimilarityGraph(),
        ),
    ):
        processed = asyncio.run(
            process_review_name_batch(
                [
                    {
                        "id": "ambiguous_density",
                        "description": "A quantity whose carrier is not stated.",
                        "claim_token": "claim-token",
                        "validation_status": "valid",
                    }
                ],
                SimpleNamespace(run_id="run-id"),
                asyncio.Event(),
            )
        )

    assert processed == 1
    persisted = persist.call_args.kwargs
    assert persisted["resolution_method"] == _METHOD
    assert persisted["model"] == _MODEL_IDENTITY
    assert persisted["scores"] == {"semantic": 0.20}


def test_similarity_gate_backfill_uses_model_identity_and_is_idempotent() -> None:
    from iter_codex.standard_names.worker_tasks.worker_common import (
        backfill_semantic_similarity_gate_resolution_method,
    )

    graph = _BackfillGraph()

    assert backfill_semantic_similarity_gate_resolution_method(graph) == 36
    assert backfill_semantic_similarity_gate_resolution_method(graph) == 0

    cypher, params = graph.calls[0]
    assert "review.model = $model_identity" in cypher
    assert "review.reviewer_model = $model_identity" in cypher
    assert "review.score" not in cypher
    assert params == {
        "model_identity": _MODEL_IDENTITY,
        "resolution_method": _METHOD,
    }
