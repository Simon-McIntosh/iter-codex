"""A derived label alone does not take a reviewable name out of review."""

from __future__ import annotations

from typing import Any

import pytest

from iter_codex.standard_names.pools import (
    pool_admission_where,
    standard_name_pool_predicates,
)


def _state(**overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "name_stage": "drafted",
        "docs_stage": "pending",
        "validation_status": "valid",
        "status": "draft",
        "origin": "derived",
        "description_state": "substantive",
        "name_score_state": "missing",
        "docs_score_state": "missing",
        "name_attempts_under_cap": True,
        "docs_attempts_under_cap": True,
        "edit_mode": None,
        "rename_resubmit_capped": False,
        "review_quorum_shortfall": False,
        "docs_review_quorum_shortfall": False,
        "has_live_child": True,
        "has_generation_source": False,
        "has_winning_docs_review": False,
        "has_open_docs_hold": False,
        "claim_active": False,
    }
    state.update(overrides)
    return state


def _admits(state: dict[str, Any]) -> list[str]:
    return [p.pool for p in standard_name_pool_predicates() if p.admits(state)]


def test_a_generation_backed_derived_name_is_name_reviewed():
    assert _admits(_state(has_generation_source=True)) == ["review_name"]


def test_a_scaffold_derived_name_is_not_name_reviewed():
    assert "review_name" not in _admits(_state(has_generation_source=False))


def test_an_accepted_derived_name_is_not_restaged_by_the_missing_score_rule():
    # Accepted is the record of a decision. Re-claiming a documented identity
    # for name review would reopen a settled verdict, however the name entered.
    pools = _admits(
        _state(
            name_stage="accepted",
            has_generation_source=True,
        )
    )
    assert "review_name" not in pools


def test_a_generation_backed_derived_name_below_the_bar_is_refined():
    state = _state(
        name_stage="reviewed",
        name_score_state="below",
        has_generation_source=True,
    )
    assert "refine_name" in _admits(state)


def test_a_scaffold_derived_name_below_the_bar_is_not_refined():
    state = _state(
        name_stage="reviewed",
        name_score_state="below",
        has_generation_source=False,
    )
    assert "refine_name" not in _admits(state)


def test_the_graph_rule_carries_the_generation_source_test():
    rendered = pool_admission_where("review_name")
    assert "PRODUCED_NAME" in rendered
    assert "'dd'" in rendered and "'signals'" in rendered


# --- the review item's peel note -------------------------------------------


def test_a_generation_backed_item_is_not_given_the_scaffold_note(monkeypatch):
    import iter_codex.standard_names.review.pipeline as pipeline

    fetched: list[str] = []

    def _children(parent_ids, **_kwargs):
        fetched.extend(parent_ids)
        return {name: [{"name": f"{name}_child"}] for name in parent_ids}

    monkeypatch.setattr(
        "iter_codex.standard_names.graph_store.graph_parent_lifecycle."
        "fetch_derived_parent_children",
        _children,
    )
    scaffold = {
        "id": "ion_pressure_density",
        "origin": "derived",
        "source_bindings": [{"source_type": "derived", "status": "composed"}],
    }
    generation_backed = {
        "id": "ion_pressure",
        "origin": "derived",
        "source_bindings": [{"source_type": "dd", "status": "drafted"}],
    }
    names = [scaffold, generation_backed]

    pipeline._fetch_review_derived_children(names)

    assert fetched == ["ion_pressure_density"]
    assert "derived_parent_note" in scaffold
    assert "derived_parent_note" not in generation_backed


def test_a_stale_generation_source_is_not_evidence(monkeypatch):
    import iter_codex.standard_names.review.pipeline as pipeline

    monkeypatch.setattr(
        "iter_codex.standard_names.graph_store.graph_parent_lifecycle."
        "fetch_derived_parent_children",
        lambda parent_ids, **_kwargs: {
            name: [{"name": "child_x"}] for name in parent_ids
        },
    )
    item = {
        "id": "ion_pressure_density",
        "origin": "derived",
        "source_bindings": [{"source_type": "dd", "status": "stale"}],
    }

    pipeline._fetch_review_derived_children([item])

    assert "derived_parent_note" in item


def test_a_scaffold_without_any_recorded_source_keeps_the_note(monkeypatch):
    import iter_codex.standard_names.review.pipeline as pipeline

    monkeypatch.setattr(
        "iter_codex.standard_names.graph_store.graph_parent_lifecycle."
        "fetch_derived_parent_children",
        lambda parent_ids, **_kwargs: {
            name: [{"name": "child_x"}] for name in parent_ids
        },
    )
    item = {"id": "ion_pressure_density", "origin": "derived", "source_bindings": []}

    pipeline._fetch_review_derived_children([item])

    assert "derived_parent_note" in item


@pytest.mark.parametrize("origin", [None, "pipeline", "catalog_edit"])
def test_a_non_derived_item_never_carries_the_scaffold_note(origin):
    import iter_codex.standard_names.review.pipeline as pipeline

    assert pipeline._is_structural_scaffold({"origin": origin}) is False
