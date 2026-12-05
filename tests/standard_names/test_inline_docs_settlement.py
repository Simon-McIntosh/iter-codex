"""Inline rename completion includes a settled description axis."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iter_codex.standard_names.edit import EditPlan, run_inline_review


def _plan():
    return EditPlan(
        target="beryllium_velocity",
        mode="rename",
        axis="name",
        scope="only_self",
        entry="review_name",
        successor="beryllium_ion_velocity",
        cascade_deferred=[],
        blocked=None,
        actions=[],
        applied=True,
        run_id="rename-review",
    )


def test_inline_observes_docs_after_name_acceptance():
    graph = MagicMock()
    graph.query.return_value = [
        {
            "id": "beryllium_ion_velocity",
            "name_stage": "accepted",
            "docs_stage": "accepted",
        }
    ]
    pipeline = AsyncMock(
        return_value=SimpleNamespace(cost_spent=0.1, stop_reason="no_eligible_work")
    )
    with patch("iter_codex.standard_names.loop.run_sn_pools", pipeline):
        run_inline_review(_plan(), cost_limit=0.5, gc=graph)
    kwargs = pipeline.await_args.kwargs
    assert callable(kwargs["pending_fn"])
    assert 0 < kwargs["time_limit_s"] <= 600
    assert 0 < kwargs["cost_limit"] <= 0.5


def test_stopped_rename_cannot_return_a_pending_description():
    row = {
        "id": "beryllium_ion_velocity",
        "name_stage": "accepted",
        "docs_stage": "pending",
    }
    graph = MagicMock()

    def query(statement, **parameters):
        if "inline-docs-stop:" in statement:
            assert parameters["run_id"] == "rename-review"
            assert parameters["reason"]
            row["docs_stage"] = "exhausted"
            row["reviewer_comments_docs"] = parameters["reason"]
        return [dict(row)]

    graph.query.side_effect = query
    pipeline = AsyncMock(
        return_value=SimpleNamespace(cost_spent=0.1, stop_reason="budget_saturated")
    )
    with patch("iter_codex.standard_names.loop.run_sn_pools", pipeline):
        result = run_inline_review(_plan(), cost_limit=0.5, gc=graph)
    assert result.results[0].docs_stage == "exhausted"


def test_zero_inline_budget_is_replaced_by_a_finite_ceiling():
    graph = MagicMock()
    graph.query.return_value = [
        {
            "id": "beryllium_ion_velocity",
            "name_stage": "accepted",
            "docs_stage": "accepted",
        }
    ]
    pipeline = AsyncMock(
        return_value=SimpleNamespace(cost_spent=0, stop_reason="no_eligible_work")
    )
    with patch("iter_codex.standard_names.loop.run_sn_pools", pipeline):
        run_inline_review(_plan(), cost_limit=0, gc=graph)
    assert 0 < pipeline.await_args.kwargs["cost_limit"] <= 1


def test_stopped_name_axis_is_terminal_with_its_pending_document():
    row = {
        "id": "beryllium_ion_velocity",
        "name_stage": "reviewed",
        "docs_stage": "pending",
    }
    graph = MagicMock()

    def query(statement, **parameters):
        if "inline-name-stop:" in statement:
            assert "budget_saturated" in parameters["reason"]
            row["name_stage"] = "exhausted"
            row["reviewer_comments_name"] = parameters["reason"]
        if "inline-docs-stop:" in statement:
            row["docs_stage"] = "exhausted"
            row["reviewer_comments_docs"] = parameters["reason"]
        return [dict(row)]

    graph.query.side_effect = query
    pipeline = AsyncMock(
        return_value=SimpleNamespace(cost_spent=0, stop_reason="budget_saturated")
    )
    with patch("iter_codex.standard_names.loop.run_sn_pools", pipeline):
        outcome = run_inline_review(_plan(), cost_limit=0.5, gc=graph)
    assert outcome.results[0].name_stage == "exhausted"
    assert outcome.results[0].docs_stage == "exhausted"


def test_foreign_claim_refuses_inline_completion():
    graph = MagicMock()
    graph.query.return_value = [
        {
            "id": "beryllium_ion_velocity",
            "name_stage": "accepted",
            "docs_stage": "reviewed",
            "claim_token": "foreign-worker",
            "claimed_at": "live",
        }
    ]
    pipeline = AsyncMock(
        return_value=SimpleNamespace(cost_spent=0, stop_reason="no_eligible_work")
    )
    with (
        patch("iter_codex.standard_names.loop.run_sn_pools", pipeline),
        pytest.raises(ValueError, match="active claim"),
    ):
        run_inline_review(_plan(), cost_limit=0.5, gc=graph)
