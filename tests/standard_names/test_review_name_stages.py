"""Tests for the review_name pipeline stage transitions.

Covers:
- Claim eligibility: only name_stage='drafted' nodes are claimed
- persist_reviewed_name three-way stage decision
  (accepted / reviewed / exhausted)
- Token-mismatch no-op
- Reviewer fields are written to graph
- Failed release reverts claim on LLM error
- Worker uses canonical primary model from settings
- Worker streams per-item progress
- Min-score boundary cases
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from iter_codex.standard_names.graph_store import (
    graph_audits as _owning_graph_audits,
    graph_catalog as _owning_graph_catalog,
    graph_cost_and_claims as _owning_graph_cost_and_claims,
    graph_refinement as _owning_graph_refinement,
)
from tests.standard_names.graph_transaction_doubles import transaction_double

# =============================================================================
# Shared helpers / paths
# =============================================================================

_GC_PATH = "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"


@pytest.fixture(autouse=True)
def _stub_measured_reader():
    """Keep the worker hermetic: the configured score source is the reader."""
    from iter_codex.standard_names.name_reading import WHOLE_RULE_SEAT

    with patch(
        "iter_codex.standard_names.review.cascade.whole_rule_semantic",
        return_value=(
            0.05,
            0.001,
            {
                "seat": WHOLE_RULE_SEAT.model,
                "rules_version": WHOLE_RULE_SEAT.rules_version,
                "threshold": WHOLE_RULE_SEAT.threshold,
                "min_score": WHOLE_RULE_SEAT.min_score,
            },
        ),
    ):
        yield


def _mock_gc_query(return_values: list[list[dict]] | None = None):
    """Return the shared transaction-shaped GraphClient double."""
    return transaction_double(return_values)


_READBACK_STATEMENT = "RETURN coalesce(sn.docs_chain_length"
_WRITE_STATEMENT = "sn.reviewer_score_docs = $score"


def _persist_gc(readback: list[dict], write: list[dict] | None) -> Any:
    """Double answering ``persist_reviewed_docs``'s CAS statements by shape."""
    return transaction_double(
        by_statement={
            _READBACK_STATEMENT: readback,
            _WRITE_STATEMENT: [] if write is None else write,
        }
    )


@contextmanager
def _patch_gc(gc):
    with patch(_GC_PATH, return_value=gc):
        yield


def _make_reviewed_item(
    sn_id: str = "electron_temperature",
    name_stage: str = "drafted",
    chain_length: int = 0,
    claim_token: str = "tok-review-123",
    **overrides: Any,
) -> dict[str, Any]:
    """Build a claimed-item dict as returned by claim_review_name_batch."""
    item: dict[str, Any] = {
        "id": sn_id,
        "name": sn_id,
        "description": "Electron temperature profile",
        "documentation": "The electron temperature $T_e$.",
        "kind": "scalar",
        "unit": "eV",
        "cluster_id": None,
        "physics_domain": ["core_profiles"],
        "validation_status": "valid",
        "name_stage": name_stage,
        "chain_length": chain_length,
        "claim_token": claim_token,
    }
    item.update(overrides)
    return item


def _mock_budget_manager() -> MagicMock:
    from types import SimpleNamespace

    mgr = MagicMock()
    lease = MagicMock()
    lease.charge_event = MagicMock(return_value=SimpleNamespace(overspend=0.0))
    lease.release_unused = MagicMock(return_value=0.0)
    mgr.reserve = MagicMock(return_value=lease)
    return mgr


# =============================================================================
# 1. Claim eligibility
# =============================================================================


class TestClaimOnlyDrafted:
    """claim_review_name_batch uses name_stage='drafted' as gate."""

    def test_claim_only_drafted(self):
        """The claim WHERE clause gates on name_stage='drafted'."""
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            _claim_sn_atomic,
        )

        captured: list[str] = []

        def _fake_claim_sn_atomic(
            *,
            eligibility_where: str,
            **kwargs: Any,
        ) -> list[dict]:
            captured.append(eligibility_where)
            return []

        with patch(
            "iter_codex.standard_names.graph_store.graph_cost_and_claims._claim_sn_atomic",
            side_effect=_fake_claim_sn_atomic,
        ):
            from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
                claim_review_name_batch,
            )

            claim_review_name_batch(batch_size=5)

        assert len(captured) == 1
        where = captured[0]
        assert "name_stage" in where
        assert "'drafted'" in where

    def test_claim_gates_on_description_present(self):
        """The claim WHERE clause requires description IS NOT NULL."""
        captured: list[str] = []

        def _fake_claim_sn_atomic(
            *,
            eligibility_where: str,
            **kwargs: Any,
        ) -> list[dict]:
            captured.append(eligibility_where)
            return []

        with patch(
            "iter_codex.standard_names.graph_store.graph_cost_and_claims._claim_sn_atomic",
            side_effect=_fake_claim_sn_atomic,
        ):
            from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
                claim_review_name_batch,
            )

            claim_review_name_batch(batch_size=5)

        assert len(captured) == 1
        where = captured[0]
        assert "sn.description IS NOT NULL" in where

    def test_claim_requires_current_valid_status(self):
        """Pending or quarantined candidates never enter paid name review."""
        captured: list[str] = []

        def _fake_claim_sn_atomic(
            *,
            eligibility_where: str,
            **_kwargs: Any,
        ) -> list[dict]:
            captured.append(eligibility_where)
            return []

        with patch(
            "iter_codex.standard_names.graph_store.graph_cost_and_claims._claim_sn_atomic",
            side_effect=_fake_claim_sn_atomic,
        ):
            from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
                claim_review_name_batch,
            )

            claim_review_name_batch(batch_size=5)

        assert len(captured) == 1
        assert "sn.validation_status = 'valid'" in captured[0]

    def test_claim_does_not_transition_stage(self):
        """Stage is NOT transitioned at claim time (stage_field is None/not set)."""
        kwargs_captured: list[dict] = []

        def _fake_claim_sn_atomic(**kwargs: Any) -> list[dict]:
            kwargs_captured.append(kwargs)
            return []

        with patch(
            "iter_codex.standard_names.graph_store.graph_cost_and_claims._claim_sn_atomic",
            side_effect=_fake_claim_sn_atomic,
        ):
            from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
                claim_review_name_batch,
            )

            claim_review_name_batch(batch_size=5)

        assert kwargs_captured
        kw = kwargs_captured[0]
        # No stage transition should be set (stage_field absent or None)
        assert kw.get("stage_field") is None or kw.get("to_stage") is None


# =============================================================================
# 2. persist_reviewed_name — three-way stage decision
# =============================================================================


class TestPersistToAccepted:
    def test_persist_to_accepted(self):
        """verdict='accept' + score >= min_score → name_stage='accepted'."""
        # First call returns chain_length row, second is the SET call
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 0}],  # readback
                [{"id": "electron_temperature"}],  # SET write committed (one row)
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok-123",
                score=0.9,
                scores={"grammar": 18},
                comments="Excellent.",
                comments_per_dim={"grammar": "Great"},
                model="test/model",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert result == "accepted"

    def test_persist_to_accepted_writes_stage(self):
        """The Cypher SET includes name_stage='accepted'."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 0}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok-123",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        # Second call is the SET query
        set_call_kwargs = gc.query.call_args_list[1]
        assert "accepted" in str(set_call_kwargs)


class TestPersistToReviewed:
    def test_persist_to_reviewed_low_score(self):
        """score=0.5, chain_length=0, rotation_cap=3 → 'reviewed'."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 0}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="test_name",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == "reviewed"

    def test_persist_to_reviewed_below_cap(self):
        """score=0.5, chain_length=1, rotation_cap=3 → 'reviewed' (not yet at cap)."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 1}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="test_name",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == "reviewed"


class TestPersistToExhausted:
    def test_persist_to_reviewed_at_escalator_attempt(self):
        """score=0.5, chain_length=2, rotation_cap=3 → 'reviewed'.

        Returning 'exhausted' here pre-empts the escalated attempt in
        process_refine_name_batch, which fires at
        chain_length == rotation_cap-1.  The SN must stay 'reviewed' so that
        final escalated refine can run.
        """
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 2}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="test_name",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == "reviewed"

    def test_persist_to_exhausted_post_escalator(self):
        """score=0.5, chain_length=3, rotation_cap=3 → 'exhausted'.

        After the escalated final refine has produced a chain_length=3
        SN, the next review step must mark it exhausted (no further
        refines).
        """
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 3}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="test_name",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == "exhausted"

    def test_accept_overrides_chain_length(self):
        """verdict='accept' with chain_length=3, rotation_cap=3 → 'accepted' (acceptance wins)."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 3}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="test_name",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert result == "accepted"


class TestScoreCanonicalPolicy:
    """Score is authoritative; verdict is informational only.

    Regression: 14 SNs were stuck in 'reviewed' with rsn>=0.75 because the
    reviewer LLM returned verdict='revise' even at high scores. The old
    AND-gate (verdict=='accept' AND score>=min_score) stranded them above
    refine threshold but below promotion gate.
    """

    def test_revise_with_high_score_promotes_to_accepted(self):
        """score=0.9 → 'accepted' (score wins)."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])
        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="time",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )
        assert result == "accepted"

    def test_reject_with_high_score_promotes_to_accepted(self):
        """verdict='reject' with score>=min_score still promotes (rubric is canonical)."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])
        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok",
                score=0.8,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )
        assert result == "accepted"

    def test_high_score_at_cap_still_accepts(self):
        """score>=min_score at chain_length>=cap-1 → accepted (not exhausted)."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 2}], [{"id": "x"}]])
        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.85,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )
        assert result == "accepted"


class TestPersistTokenMismatch:
    def test_persist_token_mismatch_no_op(self):
        """Wrong claim_token → returns '' and no SET is executed."""
        # Token mismatch: first query returns empty rows
        gc = _mock_gc_query(return_values=[[]])

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="test_name",
                claim_token="wrong-token",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == ""
        # Only one query (the readback) should have been called
        assert gc.query.call_count == 1


class TestVerifyNameClaimWinners:
    """_verify_name_claim_winners drops claim-race losers before LLM spend.

    Root cause of the name-cost amplification: concurrent pool replicas each
    bind the same eligible StandardName at MATCH time; the lock-serialised SET
    lets the LAST claim_token win, but every replica still fires its (paid) LLM
    call. The verifier re-reads committed state and keeps only nodes that still
    hold OUR token, so a losing replica spends zero LLM calls. Live evidence:
    review_name ran 339 reviewer calls for 64 distinct names (~5×).
    """

    def test_drops_items_whose_token_lost(self):
        """Only nodes still holding our token survive verification."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_name_claim_winners,
        )

        items = [
            {"id": "won_a", "claim_token": "tok-1"},
            {"id": "lost_b", "claim_token": "tok-1"},  # token overwritten by racer
            {"id": "won_c", "claim_token": "tok-1"},
        ]
        # Graph reports only won_a + won_c still carry tok-1 at the eligible stage.
        gc = _mock_gc_query(return_values=[[{"id": "won_a"}, {"id": "won_c"}]])

        with _patch_gc(gc):
            survivors = _verify_name_claim_winners(items, eligible_stage="drafted")

        assert [it["id"] for it in survivors] == ["won_a", "won_c"]
        # The verification query gates on token + eligible name_stage.
        cypher = gc.query.call_args_list[0][0][0]
        assert "sn.claim_token = $token" in cypher
        assert "sn.name_stage = $eligible_stage" in cypher
        assert "sn.validation_status = 'valid'" in cypher
        kwargs = gc.query.call_args_list[0][1]
        assert kwargs["token"] == "tok-1"
        assert kwargs["eligible_stage"] == "drafted"

    def test_no_query_when_all_survive_is_still_correct(self):
        """When every claimed node wins, all items are returned unchanged."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_name_claim_winners,
        )

        items = [
            {"id": "a", "claim_token": "tok-2"},
            {"id": "b", "claim_token": "tok-2"},
        ]
        gc = _mock_gc_query(return_values=[[{"id": "a"}, {"id": "b"}]])

        with _patch_gc(gc):
            survivors = _verify_name_claim_winners(items, eligible_stage="refining")

        assert [it["id"] for it in survivors] == ["a", "b"]

    def test_empty_items_short_circuit(self):
        """Empty claim list returns immediately without a graph round-trip."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_name_claim_winners,
        )

        gc = _mock_gc_query(return_values=[])
        with _patch_gc(gc):
            assert _verify_name_claim_winners([], eligible_stage="drafted") == []
        gc.query.assert_not_called()


class TestVerifySourceClaimWinners:
    """_verify_source_claim_winners drops generate_name claim-race losers.

    The generate_name pool claims StandardNameSource nodes (gate
    status='extracted'), not StandardName nodes, so it has its own verifier
    with the same re-read-committed-token semantics.
    """

    def test_drops_sources_whose_token_lost(self):
        """Only sources still holding our token at status='extracted' survive."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_source_claim_winners,
        )

        items = [
            {"id": "dd:a/path", "claim_token": "tok-9", "claim_seq": 1},
            {"id": "dd:b/path", "claim_token": "tok-9", "claim_seq": 1},
            {"id": "dd:c/path", "claim_token": "tok-9", "claim_seq": 1},
        ]
        gc = _mock_gc_query(
            return_values=[
                [
                    {"id": "dd:a/path", "claim_seq": 1},
                    {"id": "dd:c/path", "claim_seq": 1},
                ]
            ]
        )

        with _patch_gc(gc):
            survivors = _verify_source_claim_winners(items, settle_seconds=0)

        assert [it["id"] for it in survivors] == ["dd:a/path", "dd:c/path"]
        # The verification query gates on token + StandardNameSource status.
        cypher = gc.query.call_args_list[0][0][0]
        assert "StandardNameSource" in cypher
        assert "sns.claim_token = $token" in cypher
        assert "sns.status = 'extracted'" in cypher
        assert gc.query.call_args_list[0][1]["token"] == "tok-9"

    def test_all_survive_unchanged(self):
        """When every claimed source wins, all items return unchanged."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_source_claim_winners,
        )

        items = [
            {"id": "dd:a", "claim_token": "tok-x", "claim_seq": 2},
            {"id": "dd:b", "claim_token": "tok-x", "claim_seq": 2},
        ]
        gc = _mock_gc_query(
            return_values=[
                [
                    {"id": "dd:a", "claim_seq": 2},
                    {"id": "dd:b", "claim_seq": 2},
                ]
            ]
        )

        with _patch_gc(gc):
            survivors = _verify_source_claim_winners(items, settle_seconds=0)

        assert [it["id"] for it in survivors] == ["dd:a", "dd:b"]

    def test_exact_sequence_fences_delayed_duplicate(self):
        """A token match is insufficient when a newer claim sequence won."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_source_claim_winners,
        )

        items = [
            {"id": "dd:a", "claim_token": "tok-x", "claim_seq": 4},
            {"id": "dd:b", "claim_token": "tok-x", "claim_seq": 7},
        ]
        gc = _mock_gc_query(
            return_values=[
                [
                    {"id": "dd:a", "claim_seq": 5},
                    {"id": "dd:b", "claim_seq": 7},
                ]
            ]
        )

        with _patch_gc(gc):
            survivors = _verify_source_claim_winners(items, settle_seconds=0)

        assert [it["id"] for it in survivors] == ["dd:b"]

    def test_missing_sequence_is_not_authorized(self):
        """A source with no exact sequence cannot authorize paid work."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_source_claim_winners,
        )

        items = [{"id": "dd:a", "claim_token": "tok-x", "claim_seq": None}]
        gc = _mock_gc_query(return_values=[])

        with _patch_gc(gc):
            survivors = _verify_source_claim_winners(items, settle_seconds=0)

        assert survivors == []
        gc.query.assert_not_called()

    def test_missing_token_is_not_authorized(self):
        """A sequence without its exact token cannot authorize paid work."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_source_claim_winners,
        )

        items = [{"id": "dd:a", "claim_token": None, "claim_seq": 3}]
        gc = _mock_gc_query(return_values=[])

        with _patch_gc(gc):
            survivors = _verify_source_claim_winners(items, settle_seconds=0)

        assert survivors == []
        gc.query.assert_not_called()

    def test_empty_items_short_circuit(self):
        """Empty claim list returns immediately without a graph round-trip."""
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            _verify_source_claim_winners,
        )

        gc = _mock_gc_query(return_values=[])
        with _patch_gc(gc):
            assert _verify_source_claim_winners([]) == []
        gc.query.assert_not_called()


class TestPersistReviewedNameConcurrentWinNoOp:
    """persist_reviewed_name is a no-op when a racer already left 'drafted'."""

    def test_concurrent_transition_is_noop(self):
        """SET RETURNs no row (node no longer 'drafted') → returns ''."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 0}],  # readback still sees 'drafted'
                [],  # SET matched nothing — concurrent reviewer won the race
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok",
                score=0.95,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == ""
        # The SET must re-assert name_stage='drafted' as the CAS guard and
        # RETURN the written id so the empty result signals the race-loss.
        set_cypher = gc.query.call_args_list[1][0][0]
        assert "sn.name_stage = 'drafted'" in set_cypher
        assert "RETURN sn.id AS id" in set_cypher

    def test_concurrent_win_skips_write_reviews(self):
        """A no-op persist must not write a Review node or bump counters."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 0}],  # readback
                [],  # SET race-loss
            ]
        )
        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews"
            ) as mock_write_reviews,
        ):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok",
                score=0.95,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == ""
        assert not mock_write_reviews.called


class TestPersistWritesReviewerFields:
    def test_persist_writes_reviewer_fields(self):
        """score, scores (JSON), comments, comments_per_dim (JSON), verdict, model, reviewed_at populated."""
        gc = _mock_gc_query(
            return_values=[
                [{"chain_length": 0}],
                [{"id": "x"}],  # SET write committed
            ]
        )

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok",
                score=0.8,
                scores={"grammar": 16, "semantic": 18},
                comments="Good name.",
                comments_per_dim={"grammar": "OK", "semantic": "Great"},
                model="openrouter/test/model",
                min_score=0.75,
                rotation_cap=3,
            )

        # Check the SET query kwargs
        set_call = gc.query.call_args_list[1]
        # The second positional/keyword argument set should contain reviewer fields
        call_kwargs = set_call[1]  # keyword args dict

        assert call_kwargs.get("score") == 0.8
        assert call_kwargs.get("model") == "openrouter/test/model"
        assert call_kwargs.get("comments") == "Good name."

        # Scores and comments_per_dim should be JSON strings
        scores_json = call_kwargs.get("scores_json")
        assert scores_json is not None
        scores_parsed = json.loads(scores_json)
        assert scores_parsed.get("grammar") == 16

        cpd_json = call_kwargs.get("comments_per_dim_json")
        assert cpd_json is not None
        cpd_parsed = json.loads(cpd_json)
        assert cpd_parsed.get("grammar") == "OK"

        # Cypher should include reviewed_name_at and name_stage
        cypher = set_call[0][0]  # first positional arg is the cypher string
        assert "reviewed_name_at" in cypher
        assert "name_stage" in cypher
        assert "reviewer_score_name" in cypher


# =============================================================================
# 3. Min-score boundary cases
# =============================================================================


class TestMinScoreThreshold:
    def test_score_equals_min_score_with_accept_verdict(self):
        """score == min_score with verdict='accept' → 'accepted'."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])
        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="t",
                score=0.75,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )
        assert result == "accepted"

    def test_score_just_below_min_score(self):
        """score < min_score with verdict='accept' → stage depends on chain_length."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])
        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="t",
                score=0.74,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )
        # score < min_score so accept condition fails → reviewed (chain_length=0 < cap-1=2)
        assert result == "reviewed"

    def test_score_below_min_at_rotation_cap(self):
        """score < min_score at chain_length=rotation_cap → 'exhausted'."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 3}], [{"id": "x"}], []])
        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="t",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )
        assert result == "exhausted"


# =============================================================================
# 4. Worker tests
# =============================================================================


class TestWorkerUsesCanonicalModel:
    def test_worker_uses_canonical_model(self, mock_llm):
        """process_review_name_batch uses primary-model from settings."""
        from iter_codex.standard_names.models import (
            StandardNameQualityReviewNameOnly,
            StandardNameQualityScoreNameOnly,
        )

        review_response = StandardNameQualityReviewNameOnly(
            source_id="electron_temperature",
            standard_name="electron_temperature",
            scores=StandardNameQualityScoreNameOnly(
                grammar=16, semantic=18, convention=17, completeness=16
            ),
            reasoning="Good name.",
        )
        mock_llm.add_response("review_name", response=review_response, model=None)

        # Patch persist and write_reviews to avoid graph calls
        with (
            patch(
                "iter_codex.settings.get_sn_review_names_models",
                return_value=["openrouter/test/review-model"],
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_review_persistence.persist_reviewed_name",
                return_value="accepted",
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="Review this name.",
            ),
        ):
            from iter_codex.standard_names.worker_tasks.worker_review_names import (
                process_review_name_batch,
            )

            items = [_make_reviewed_item()]
            mgr = _mock_budget_manager()

            result = asyncio.run(process_review_name_batch(items, mgr, asyncio.Event()))

        assert result == 1
        # Check that the LLM call used the canonical model
        assert mock_llm.calls_for("review_name") == 1
        lm_call = mock_llm.calls[0]
        assert lm_call["model"] == "openrouter/test/review-model"

    def test_worker_streams_per_item(self, mock_llm):
        """process_review_name_batch returns one processed item per SN."""
        from iter_codex.standard_names.models import (
            StandardNameQualityReviewNameOnly,
            StandardNameQualityScoreNameOnly,
        )

        for i in range(3):
            mock_llm.add_response(
                "review_name",
                response=StandardNameQualityReviewNameOnly(
                    source_id=f"sn_{i}",
                    standard_name=f"sn_{i}",
                    scores=StandardNameQualityScoreNameOnly(
                        grammar=16, semantic=18, convention=17, completeness=16
                    ),
                    reasoning=f"Good {i}.",
                ),
            )

        items = [
            _make_reviewed_item(sn_id=f"sn_{i}", claim_token=f"tok-{i}")
            for i in range(3)
        ]

        with (
            patch(
                "iter_codex.settings.get_sn_review_names_models",
                return_value=["openrouter/test/model"],
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_review_persistence.persist_reviewed_name",
                return_value="accepted",
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="Review.",
            ),
        ):
            from iter_codex.standard_names.worker_tasks.worker_review_names import (
                process_review_name_batch,
            )

            result = asyncio.run(
                process_review_name_batch(
                    items, _mock_budget_manager(), asyncio.Event()
                )
            )

        assert result == 3


class TestFailedReleaseRevertsTo:
    def test_failed_release_reverts_drafted(self, mock_llm):
        """LLM error path calls release_review_names_failed_claims with from_stage/to_stage='drafted'."""
        _ = mock_llm  # consume fixture — will raise RuntimeError for missing response

        release_calls: list[dict] = []

        def _fake_release(**kwargs):
            release_calls.append(kwargs)
            return 1

        with (
            patch(
                "iter_codex.settings.get_sn_review_names_models",
                return_value=["openrouter/test/model"],
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="Review.",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.release_review_names_failed_claims",
                side_effect=_fake_release,
            ),
        ):
            from iter_codex.standard_names.worker_tasks.worker_review_names import (
                process_review_name_batch,
            )

            items = [_make_reviewed_item(claim_token="tok-failed")]
            mgr = _mock_budget_manager()

            # MockLLM will raise RuntimeError (no scripted response)
            result = asyncio.run(process_review_name_batch(items, mgr, asyncio.Event()))

        assert result == 0  # nothing processed on error
        assert len(release_calls) == 1
        rc = release_calls[0]
        assert rc.get("from_stage") == "drafted"
        assert rc.get("to_stage") == "drafted"
        assert "tok-failed" in str(rc.get("claim_token", ""))


# =============================================================================
# 5. Quarantined-skip optimization
# =============================================================================


class TestQuarantinedSkipsLLM:
    def test_quarantined_skips_llm_and_persists_zero_score(self, mock_llm):
        """Quarantined names skip the reviewer LLM and persist score=0 directly."""
        persist_calls: list[dict[str, Any]] = []

        def _fake_persist(**kwargs):
            persist_calls.append(kwargs)
            return "exhausted"

        with (
            patch(
                "iter_codex.settings.get_sn_review_names_models",
                return_value=["openrouter/test/review-model"],
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_review_persistence.persist_reviewed_name",
                side_effect=_fake_persist,
            ),
        ):
            from iter_codex.standard_names.worker_tasks.worker_review_names import (
                process_review_name_batch,
            )

            items = [
                _make_reviewed_item(
                    sn_id="bad_name",
                    validation_status="quarantined",
                    claim_token="tok-q",
                )
            ]
            mgr = _mock_budget_manager()

            result = asyncio.run(process_review_name_batch(items, mgr, asyncio.Event()))

        # Persisted once, with score 0 and skip-marker model name
        assert result == 1
        assert len(persist_calls) == 1
        kw = persist_calls[0]
        assert kw["sn_id"] == "bad_name"
        assert kw["claim_token"] == "tok-q"
        assert kw["score"] == 0.0
        assert kw["model"].startswith("(skipped")
        # No LLM call was issued for the quarantined item
        assert mock_llm.calls_for("review_name") == 0

    def test_valid_status_still_calls_llm(self, mock_llm):
        """Names with validation_status='valid' must NOT be skipped."""
        from iter_codex.standard_names.models import (
            StandardNameQualityReviewNameOnly,
            StandardNameQualityScoreNameOnly,
        )

        review_response = StandardNameQualityReviewNameOnly(
            source_id="electron_temperature",
            standard_name="electron_temperature",
            scores=StandardNameQualityScoreNameOnly(
                grammar=16, semantic=18, convention=17, completeness=16
            ),
            reasoning="ok",
        )
        mock_llm.add_response("review_name", response=review_response, model=None)

        with (
            patch(
                "iter_codex.settings.get_sn_review_names_models",
                return_value=["openrouter/test/review-model"],
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_review_persistence.persist_reviewed_name",
                return_value="accepted",
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="Review this name.",
            ),
        ):
            from iter_codex.standard_names.worker_tasks.worker_review_names import (
                process_review_name_batch,
            )

            items = [_make_reviewed_item(validation_status="valid")]
            mgr = _mock_budget_manager()

            result = asyncio.run(process_review_name_batch(items, mgr, asyncio.Event()))

        assert result == 1
        assert mock_llm.calls_for("review_name") == 1


# =============================================================================
# StandardNameReview node persistence (Finding 1 — was missing entirely)
# =============================================================================


class TestPersistWritesReviewNode:
    def test_persist_reviewed_name_calls_write_reviews(self):
        """persist_reviewed_name must MERGE a :StandardNameReview node via write_reviews."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])

        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews"
            ) as mock_write_reviews,
        ):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok",
                score=0.82,
                scores={"grammar": 16, "semantic": 17},
                comments="Solid name.",
                comments_per_dim={"grammar": "ok"},
                model="openrouter/anthropic/claude-opus-4.6",
                min_score=0.75,
                rotation_cap=3,
                llm_cost=0.025,
                llm_tokens_in=1234,
                llm_tokens_out=200,
                llm_tokens_cached_read=900,
                llm_tokens_cached_write=300,
                llm_service="standard-names",
            )

        assert mock_write_reviews.called, (
            "persist_reviewed_name must call write_reviews to create StandardNameReview"
        )
        records = mock_write_reviews.call_args[0][0]
        assert len(records) == 1
        rec = records[0]
        assert rec["standard_name_id"] == "electron_temperature"
        assert rec["review_axis"] == "name"
        assert rec["cycle_index"] == 0
        assert rec["resolution_role"] == "primary"
        assert rec["is_canonical"] is True
        assert rec["score"] == 0.82
        assert rec["tier"] == "good"  # 0.82 ∈ [0.6, 0.85)
        assert rec["llm_cost"] == 0.025
        assert rec["llm_tokens_in"] == 1234
        assert rec["llm_tokens_out"] == 200
        assert rec["llm_tokens_cached_read"] == 900
        assert rec["llm_tokens_cached_write"] == 300
        # Composite id format
        assert rec["id"].startswith("electron_temperature:name:")
        assert rec["id"].endswith(":0")

    def test_persist_reviewed_docs_calls_write_reviews(self):
        """persist_reviewed_docs must MERGE a :StandardNameReview node with axis='docs'."""
        gc = _persist_gc([{"docs_chain_length": 0}], [{"id": "electron_temperature"}])

        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews"
            ) as mock_write_reviews,
        ):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_docs,
            )

            persist_reviewed_docs(
                sn_id="electron_temperature",
                claim_token="tok",
                score=0.91,
                scores={"description_quality": 19},
                comments="Outstanding docs.",
                comments_per_dim=None,
                model="openrouter/anthropic/claude-opus-4.6",
                llm_cost=0.04,
                llm_tokens_in=2000,
                llm_tokens_out=300,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert mock_write_reviews.called
        rec = mock_write_reviews.call_args[0][0][0]
        assert rec["review_axis"] == "docs"
        assert rec["tier"] == "outstanding"  # 0.91 >= 0.85
        assert rec["id"].startswith("electron_temperature:docs:")
        assert rec["llm_cost"] == 0.04

    def test_persist_does_not_fail_when_write_reviews_raises(self):
        """A failure inside write_reviews must NOT block the stage transition."""
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])

        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_catalog.write_reviews",
                side_effect=RuntimeError("graph down"),
            ),
        ):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            new_stage = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        # Stage transition must still succeed even if review-node write fails
        assert new_stage == "accepted"


class TestQuorumGatedAcceptance:
    """A score is only as authoritative as the seats that produced it.

    When a reviewer chain loses seats mid-run the surviving seat still returns
    a score, and it reaches the stage decision looking exactly like a quorate
    one.  A provider outage would otherwise publish names on a single opinion.
    """

    @staticmethod
    def _accepting_gc():
        return _mock_gc_query(
            return_values=[[{"chain_length": 0}], [{"id": "x"}]],
        )

    def test_outage_shape_at_the_threshold_does_not_accept(self):
        """One seat scores exactly at threshold on a chain that lost its others.

        This is the shape a reviewer outage leaves behind on the names axis: a
        three-seat chain whose blind pair never reconciled and whose escalator
        never answered, resolving to ``max_cycles_reached`` while the surviving
        seat's score lands precisely on the acceptance threshold.
        """
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.85,
                model="openrouter/x-ai/grok-4.5",
                min_score=0.85,
                rotation_cap=3,
                resolution_method="max_cycles_reached",
                reviewer_chain_size=3,
            )

        assert result == "reviewed"

    def test_sub_quorum_seat_count_does_not_accept(self):
        """A score from fewer seats than the chain defines cannot publish a name."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.95,
                model="m",
                min_score=0.85,
                rotation_cap=3,
                resolution_method="single_review",
                reviewer_chain_size=3,
            )

        assert result == "reviewed"

    def test_shortfall_reason_is_recorded_on_the_node(self):
        """The refusal must be visible, not merely a stage that looks ordinary."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="single_review",
                reviewer_chain_size=3,
            )

        write_kwargs = gc.query.call_args_list[1].kwargs
        assert write_kwargs["quorum_shortfall"]
        assert "fewer reviewer seats" in write_kwargs["quorum_shortfall"]
        assert write_kwargs["resolution_method"] == "single_review"
        assert write_kwargs["target_stage"] == "reviewed"

    def test_quorate_review_records_no_shortfall(self):
        """A healthy chain accepts and leaves the marker clear."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert result == "accepted"
        assert gc.query.call_args_list[1].kwargs["quorum_shortfall"] is None

    def test_escalated_dispute_accepts(self):
        """The escalator resolving a dispute is the designed three-seat verdict."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="authoritative_escalation",
                reviewer_chain_size=3,
            )

        assert result == "accepted"

    def test_unresolved_dispute_on_an_escalator_chain_does_not_accept(self):
        """A chain that defines an escalator must hear from it."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="max_cycles_reached",
                reviewer_chain_size=3,
            )

        assert result == "reviewed"

    def test_unresolved_dispute_on_a_two_seat_chain_accepts(self):
        """Without an escalator seat, a merged disagreement is the terminal verdict."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="max_cycles_reached",
                reviewer_chain_size=2,
            )

        assert result == "accepted"

    def test_missing_resolution_method_does_not_accept(self):
        """Fail closed: a caller that never states how the score was reached."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="m",
                min_score=0.75,
                rotation_cap=3,
            )

        assert result == "reviewed"

    def test_exempt_accept_bypasses_the_gate(self):
        """A merged catalog PR carries a human verdict, not a chain score."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.9,
                model="sn-approve",
                min_score=0.75,
                rotation_cap=3,
                quorum_exempt=True,
            )

        assert result == "accepted"

    def test_a_low_score_is_marked_too(self):
        """A below-threshold score is no more trustworthy for being low.

        It decides the opposite thing — that the name needs rewriting — and
        acting on it spends a paid refine rotation, so the marker is recorded
        for every non-quorate review, not only for a would-be acceptance.
        """
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="single_review",
                reviewer_chain_size=3,
            )

        assert result == "reviewed"
        assert gc.query.call_args_list[1].kwargs["quorum_shortfall"]

    def test_a_quorate_low_score_still_routes_to_refine(self):
        """A chain that agreed the name is weak leaves refine free to act."""
        gc = self._accepting_gc()

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.75,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert result == "reviewed"
        assert gc.query.call_args_list[1].kwargs["quorum_shortfall"] is None


class TestQuorumGatedRefineRouting:
    """A score its seats never agreed on must not buy a paid refine rotation.

    A refine rotation rewrites the name.  When the rewrite fails deterministic
    grammar the pipeline terminates the identity by design, rather than
    re-charging a paid model forever — so a rotation spent on an untrustworthy
    score can cost a sound name outright.  Refine therefore acts only on a
    verdict the chain actually reached.
    """

    def test_disagreeing_seats_below_threshold_do_not_reach_refine(self):
        """The observed shape: two blind seats far apart, no escalator verdict.

        Cycle 0 scored 0.6375 and cycle 1 scored 0.9875 — a 0.35 spread against
        a 0.20 disagreement threshold — the escalator never answered, and the
        stored score is their 0.8125 mean, which falls under the 0.85
        threshold and would ordinarily route to refine.
        """
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            result = persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=(0.6375 + 0.9875) / 2,
                model="openrouter/x-ai/grok-4.5",
                min_score=0.85,
                rotation_cap=3,
                resolution_method="max_cycles_reached",
                reviewer_chain_size=3,
            )

        assert result == "reviewed"
        write_kwargs = gc.query.call_args_list[1].kwargs
        # The marker is what keeps refine off it — see the eligibility test below.
        assert write_kwargs["quorum_shortfall"]
        assert "escalator" in write_kwargs["quorum_shortfall"]
        assert write_kwargs["resolution_method"] == "max_cycles_reached"

    def test_refine_claim_skips_a_recorded_quorum_shortfall(self, monkeypatch):
        """The canonical eligibility predicate excludes a marked name."""
        from iter_codex.standard_names import graph_ops

        predicate = _owning_graph_refinement.REFINE_NAME_ELIGIBILITY_WHERE
        assert "sn.review_quorum_shortfall IS NULL" in predicate

        captured: dict = {}

        def _capture_claim(**kwargs):
            captured.update(kwargs)
            return []

        monkeypatch.setattr(
            _owning_graph_cost_and_claims, "_claim_sn_atomic", _capture_claim
        )

        assert _owning_graph_refinement.claim_refine_name_batch() == []
        assert captured["eligibility_where"] == predicate

    def test_rescore_is_the_recovery_path(self):
        """A re-review that reaches a verdict clears the marker by writing null.

        ``sn rescore`` returns the name to 'drafted' and reviews it again; a
        quorate result writes a null shortfall here, which restores refine
        eligibility without any separate repair step.
        """
        gc = _mock_gc_query(return_values=[[{"chain_length": 0}], [{"id": "x"}]])

        with _patch_gc(gc):
            from iter_codex.standard_names.graph_store.graph_review_persistence import (
                persist_reviewed_name,
            )

            persist_reviewed_name(
                sn_id="x",
                claim_token="tok",
                score=0.5,
                model="m",
                min_score=0.85,
                rotation_cap=3,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert gc.query.call_args_list[1].kwargs["quorum_shortfall"] is None


class TestReviewerNoiseBand:
    """A score the reviewer cannot resolve does not ground a terminal verdict.

    Two reviews of identical text disagree across a band about 0.125 wide, so a
    score inside that band below the acceptance bar cannot be told apart from a
    passing one. Exhaustion is terminal, so it must rest only on a score the
    instrument resolves as a rejection.
    """

    _READ_ROW = {
        "chain_length": 3,
        "refine_attempts": 3,
        "validation_status": "valid",
        "edit_status": None,
        "edit_scope": None,
        "edit_override_edits": False,
        "edit_include_accepted": False,
    }

    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            (0.70, "exhausted"),
            (0.7249, "exhausted"),
            (0.725, "reviewed"),
            (0.80, "reviewed"),
            (0.8499, "reviewed"),
            (0.85, "accepted"),
        ],
    )
    def test_name_axis(self, score: float, expected: str) -> None:
        from iter_codex.standard_names.graph_store.graph_review_persistence import (
            persist_reviewed_name,
        )

        gc = _mock_gc_query(
            return_values=[
                [dict(self._READ_ROW) for _ in range(4)],
                [{"id": "x"}],
            ]
        )
        with _patch_gc(gc):
            result = persist_reviewed_name(
                sn_id="electron_temperature",
                claim_token="tok",
                score=score,
                model="m",
                min_score=0.85,
                rotation_cap=3,
                skip_review_node=True,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert result == expected

    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            (0.70, "exhausted"),
            (0.725, "reviewed"),
            (0.80, "reviewed"),
            (0.8499, "reviewed"),
        ],
    )
    def test_docs_axis(self, score: float, expected: str) -> None:
        from iter_codex.standard_names.graph_store.graph_review_persistence import (
            persist_reviewed_docs,
        )

        gc = _persist_gc(
            [{"docs_chain_length": 3, "documentation": "doc", "edit_status": None}],
            [{"id": "x"}],
        )
        with (
            _patch_gc(gc),
            patch.object(_owning_graph_catalog, "write_reviews"),
            patch.object(_owning_graph_audits, "bump_sn_run_counter"),
        ):
            result = persist_reviewed_docs(
                sn_id="x",
                claim_token="tok",
                score=score,
                model="m",
                min_score=0.85,
                rotation_cap=3,
                skip_review_node=True,
                resolution_method="quorum_consensus",
                reviewer_chain_size=3,
            )

        assert result == expected
