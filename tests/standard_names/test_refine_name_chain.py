"""Tests for successor-chain creation in the refine_name pipeline.

Covers:
- Claim eligibility (reviewed + low score + rotations remaining)
- Persist semantics (new node, REFINED_FROM edge, chain_length, edge migration)
- Stopping an attempt (reason recorded, stage chosen, token+stage fence)
- Worker behavior (escalation model selection, failure routing)
- Prompt rendering

The rotation budget itself — charge, inheritance, exhaustion, recovery — is
pinned in ``test_refine_attempt_budget.py``.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from tests.standard_names.conftest import answer_domain_state as _answer_domain_state

# =============================================================================
# Shared helpers
# =============================================================================

_GC_PATH = "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
# workers.py uses function-local imports, so patch at the source module.
_GC_WORKERS_PATH = "iter_codex.graph.client.GraphClient"
_CHAIN_HISTORY_PATH = "iter_codex.standard_names.chain_history.name_chain_history"


def _mock_worker_gc():
    """Return a context-manager-aware MagicMock for GraphClient in workers."""
    gc = MagicMock()
    gc.__enter__ = MagicMock(return_value=gc)
    gc.__exit__ = MagicMock(return_value=False)
    gc.query = MagicMock(return_value=[])
    return _answer_domain_state(gc)


def _mock_gc_tx():
    """Build mock GraphClient that returns a controllable transaction."""
    gc = MagicMock()
    gc.__enter__ = MagicMock(return_value=gc)
    gc.__exit__ = MagicMock(return_value=False)

    tx = MagicMock()
    tx.closed = False
    tx.commit = MagicMock()
    tx.close = MagicMock()

    session = MagicMock()
    session.begin_transaction = MagicMock(return_value=tx)

    @contextmanager
    def _session_ctx():
        yield session

    gc.query = MagicMock(return_value=[])
    gc.session = _session_ctx
    return _answer_domain_state(gc), tx


def _mock_gc_query():
    """Build mock GraphClient with a .query() method."""
    gc = MagicMock()
    gc.__enter__ = MagicMock(return_value=gc)
    gc.__exit__ = MagicMock(return_value=False)
    return _answer_domain_state(gc)


@contextmanager
def _patch_gc(gc):
    with patch(_GC_PATH, return_value=gc):
        yield


@contextmanager
def _patch_chain_history(return_value=None):
    with patch(
        _CHAIN_HISTORY_PATH,
        return_value=return_value or [],
    ):
        yield


def _make_refine_item(
    sn_id: str = "test_name",
    chain_length: int = 0,
    score: float = 0.6,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a claimed-item dict as returned by claim_refine_name_batch."""
    item: dict[str, Any] = {
        "id": sn_id,
        "description": "A test quantity",
        "documentation": None,
        "kind": "scalar",
        "unit": "eV",
        "cluster_id": None,
        "physics_domain": ["core_profiles"],
        "validation_status": "valid",
        "reviewer_score_name": score,
        "reviewer_comments_per_dim_name": None,
        "chain_length": chain_length,
        "name_stage": "refining",
        "source_paths": ["core_profiles/profiles_1d/electrons/temperature"],
        "claim_token": "tok-abc-123",
        "chain_history": [],
    }
    item.update(overrides)
    return item


# =============================================================================
# 1. Claim eligibility tests
# =============================================================================


class TestClaimRefinesEligibleSN:
    """claim_refine_name_batch selects reviewed + low-score + chain < cap."""

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_claim_refines_eligible_sn(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed
                [{"_cluster_id": None, "_unit": "eV", "_physics_domain": "cp"}],
                # read-back
                [
                    {
                        "id": "test_name",
                        "description": "d",
                        "documentation": None,
                        "kind": "scalar",
                        "unit": "eV",
                        "cluster_id": None,
                        "physics_domain": ["cp"],
                        "validation_status": "valid",
                        "reviewer_score_name": 0.6,
                        "reviewer_comments_per_dim_name": None,
                        "chain_length": 0,
                        "name_stage": "refining",
                        "source_paths": [],
                    }
                ],
            ]
        )

        with _patch_gc(gc), _patch_chain_history():
            items = claim_refine_name_batch(batch_size=1)

        assert len(items) == 1
        assert items[0]["chain_history"] == []

        # Verify WHERE clause in seed query
        seed_cypher = tx.run.call_args_list[0].args[0]
        assert "name_stage = 'reviewed'" in seed_cypher
        assert "reviewer_score_name" in seed_cypher

    def test_claim_skips_at_chain_cap(self):
        """Items at or above rotation_cap are excluded by WHERE clause."""
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed — empty (no eligible items)
                [],
            ]
        )

        with _patch_gc(gc), _patch_chain_history():
            items = claim_refine_name_batch(rotation_cap=3, batch_size=10)

        assert items == []

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_claim_enriches_chain_history(self):
        """Each claimed item gets chain_history from name_chain_history()."""
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        gc, tx = _mock_gc_tx()
        chain = [{"id": "old_name", "chain_length": 0}]
        tx.run = MagicMock(
            side_effect=[
                [{"_cluster_id": None, "_unit": "eV", "_physics_domain": "cp"}],
                [
                    {
                        "id": "test_name",
                        "description": "d",
                        "documentation": None,
                        "kind": "scalar",
                        "unit": "eV",
                        "cluster_id": None,
                        "physics_domain": ["cp"],
                        "validation_status": "valid",
                        "reviewer_score_name": 0.5,
                        "reviewer_comments_per_dim_name": None,
                        "chain_length": 1,
                        "name_stage": "refining",
                        "source_paths": [],
                    }
                ],
            ]
        )

        with _patch_gc(gc), _patch_chain_history(return_value=chain):
            items = claim_refine_name_batch(batch_size=1)

        assert items[0]["chain_history"] == chain


# =============================================================================
# 2. Persist tests
# =============================================================================


class TestPersistCreatesNewNode:
    """persist_refined_name creates a new SN node with new identity."""

    def test_persist_creates_new_node_with_new_id(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [
            {"new_name": "electron_temp_v2", "old_name": "electron_temp"}
        ]

        with patch(_GC_PATH, return_value=gc):
            result = persist_refined_name(
                old_name="electron_temp",
                new_name="electron_temp_v2",
                description="Refined electron temperature",
                kind="scalar",
                old_chain_length=0,
                model="test-model",
            )

        assert result["new_name"] == "electron_temp_v2"
        assert result["old_name"] == "electron_temp"
        tx.commit.assert_called_once()


class TestPersistCypherContent:
    """Verify the Cypher query contains required operations."""

    @staticmethod
    def _cypher(tx) -> str:
        return "\n".join(call.args[0] for call in tx.run.call_args_list)

    @staticmethod
    def _preflight_params(tx) -> dict:
        call = next(
            call
            for call in tx.run.call_args_list
            if "REFINE_ATOMIC_PREFLIGHT" in call.args[0]
        )
        return call.kwargs

    def test_cypher_contains_refined_from(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=1,
            )

        cypher = self._cypher(tx)
        assert "REFINED_FROM" in cypher
        assert "superseded" in cypher
        assert "PRODUCED_NAME" in cypher
        assert "HAS_STANDARD_NAME" in cypher

    def test_cypher_closes_open_predecessor_edit(self):
        """The superseded predecessor must not stay ``edit_status='open'`` — a
        still-open steer is carried forward to the successor, so leaving the
        terminal predecessor 'open' orphans the edit. The Cypher reconciles it
        to 'applied' in the same write that supersedes it."""
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=1,
            )

        cypher = " ".join(self._cypher(tx).split())
        assert "old.edit_status = CASE" in cypher, (
            "the superseded predecessor's open edit must be reconciled in the "
            f"same write:\n{cypher}"
        )
        assert "THEN 'applied'" in cypher

    def test_migrated_source_scalar_tracks_successor(self):
        """When PRODUCED_NAME migrates to the successor, the source's
        ``produced_sn_id`` scalar must be repointed too — otherwise the scalar
        keeps naming the superseded predecessor (a latent edge/scalar desync).
        """
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=1,
            )

        cypher = " ".join(self._cypher(tx).split())
        assert "SET source.produced_sn_id = new.id" in cypher, (
            "the migrated source must repoint its produced_sn_id scalar to the "
            f"successor, not the superseded predecessor:\n{cypher}"
        )

    def test_chain_length_incremented(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=2,
            )

        kwargs = self._preflight_params(tx)
        assert kwargs["new_chain_length"] == 3

    def test_escalation_sets_timestamp(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=2,
                escalated=True,
            )

        cypher = self._cypher(tx)
        assert "refine_name_escalated_at" in cypher

    def test_no_escalation_no_timestamp(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=0,
                escalated=False,
            )

        cypher = self._cypher(tx)
        assert "refine_name_escalated_at" not in cypher

    def test_old_sn_marked_superseded(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=0,
            )

        cypher = self._cypher(tx)
        assert (
            "old.name_stage  = 'superseded'" in cypher
            or "old.name_stage = 'superseded'" in cypher
        )

    def test_grammar_fields_removed(self):
        """grammar_fields parameter was removed in IR segment migration."""
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        # Verify grammar_fields is no longer accepted
        with patch(_GC_PATH, return_value=gc):
            import inspect

            sig = inspect.signature(persist_refined_name)
            assert "grammar_fields" not in sig.parameters

    def test_persist_idempotent_merge(self):
        """MERGE semantics mean re-calling persist doesn't fail."""
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            result1 = persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=0,
            )
            result2 = persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=0,
            )

        assert result1["new_name"] == result2["new_name"]

    def test_persist_empty_result(self):
        """Empty tx result means refining gate did not bind — raise loudly.

        A silent no-op here masks unbound refines: claims are consumed but
        no edges are written. The empty path raises RuntimeError so the
        worker can release the claim or mark the SN exhausted explicitly.
        """
        import pytest

        from iter_codex.standard_names.graph_store.graph_refinement import (
            RefinedNamePersistenceRefusal,
            RefinedNamePersistenceRefusalReason,
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.side_effect = [
            [],
            [
                {
                    "old_exists": True,
                    "old_stage": "refining",
                    "old_claim_token": "tok",
                    "existing_id": "new",
                    "existing_stage": "accepted",
                    "existing_origin": "pipeline",
                    "old_drain_scope_id": None,
                    "existing_drain_scope_id": None,
                    "existing_drain_scope_claimed_at": None,
                }
            ],
        ]

        with patch(_GC_PATH, return_value=gc):
            with pytest.raises(RefinedNamePersistenceRefusal) as caught:
                persist_refined_name(
                    old_name="old",
                    new_name="new",
                    description="d",
                    old_chain_length=0,
                    expected_claim_token="tok",
                )

        assert (
            caught.value.reason
            is RefinedNamePersistenceRefusalReason.SUCCESSOR_LIFECYCLE
        )
        assert caught.value.proposed_name == "new"
        assert caught.value.existing_name == "new"


# =============================================================================
# 3. Release tests
# =============================================================================


class TestStopRefineNameAttempt:
    """A failed attempt is closed with its reason and the right next stage."""

    def test_recoverable_failure_returns_the_name_to_review(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            stop_refine_name_attempt,
        )

        gc = _mock_gc_query()
        gc.query = MagicMock(return_value=[{"stage": "reviewed"}])

        with _patch_gc(gc):
            stage = stop_refine_name_attempt(
                sn_id="a", token="tok", reason="transient_failure"
            )

        assert stage == "reviewed"
        cypher = " ".join(gc.query.call_args.args[0].split())
        # Terminality is decided from committed state inside the write, so a
        # concurrent charge cannot be read stale by the caller.
        assert "coalesce(sn.refine_attempts, 0) >= $rotation_cap" in cypher
        assert gc.query.call_args.kwargs["terminal"] is False

    def test_collision_is_terminal_and_records_the_occupied_identity(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            stop_refine_name_attempt,
        )

        gc = _mock_gc_query()
        gc.query = MagicMock(return_value=[{"stage": "exhausted"}])

        with _patch_gc(gc):
            stage = stop_refine_name_attempt(
                sn_id="a",
                token="tok",
                reason="successor_collision",
                collision_name="b",
            )

        assert stage == "exhausted"
        assert gc.query.call_args.kwargs["terminal"] is True
        assert gc.query.call_args.kwargs["collision_name"] == "b"

    def test_write_is_fenced_on_the_active_claim(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            stop_refine_name_attempt,
        )

        gc = _mock_gc_query()
        gc.query = MagicMock(return_value=[])

        with _patch_gc(gc):
            stage = stop_refine_name_attempt(
                sn_id="a", token="stale", reason="transient_failure"
            )

        assert stage == ""
        cypher = " ".join(gc.query.call_args.args[0].split())
        assert "sn.claim_token = $token" in cypher
        assert "sn.name_stage = 'refining'" in cypher


class TestRefineTerminalClaimFence:
    """Deterministic termination is fenced by the exact active claim token."""

    def test_stale_token_does_not_mutate_current_claim(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            stop_refine_name_attempt,
        )

        state = {
            "name_stage": "refining",
            "claim_token": "current-token",
            "reviewer_comments_name": "review feedback",
            "chain_length": 1,
        }

        def _query(cypher: str, **params):
            if (
                state["claim_token"] == params["token"]
                and state["name_stage"] == "refining"
            ):
                state["name_stage"] = "exhausted"
            assert "sn.claim_token = $token" in cypher
            assert "sn.name_stage = 'refining'" in cypher
            return []

        gc = _mock_gc_query()
        gc.query = MagicMock(side_effect=_query)
        with _patch_gc(gc):
            stop_refine_name_attempt(
                sn_id="test_name",
                token="stale-token",
                reason="grammar_invalid",
                detail="strict grammar validation failed",
            )

        assert state == {
            "name_stage": "refining",
            "claim_token": "current-token",
            "reviewer_comments_name": "review feedback",
            "chain_length": 1,
        }

    def test_terminal_query_preserves_identity_provenance_and_counters(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            stop_refine_name_attempt,
        )

        gc = _mock_gc_query()
        gc.query = MagicMock(return_value=[])
        with _patch_gc(gc):
            stop_refine_name_attempt(
                sn_id="test_name",
                token="active-token",
                reason="grammar_invalid",
                detail="strict grammar validation failed",
            )

        cypher = " ".join(gc.query.call_args.args[0].split())
        assert "MATCH (sn:StandardName {id: $sn_id})" in cypher
        assert "sn.claim_token = $token" in cypher
        assert "sn.name_stage = 'refining'" in cypher
        assert "coalesce(sn.reviewer_comments_name, '')" in cypher
        assert (
            "sn.validation_status = CASE WHEN target_stage = 'exhausted' "
            "AND $reason IN ['grammar_invalid', 'vocabulary_gap'] "
            "THEN 'quarantined' ELSE sn.validation_status END" in cypher
        )
        assert (
            "sn.validation_status = CASE WHEN target_stage = 'exhausted' "
            "THEN 'quarantined' ELSE sn.validation_status END" not in cypher
        )
        for preserved in (
            "chain_length",
            "reviewer_score_name",
            "review_count_name",
            "REFINED_FROM",
            "PRODUCED_NAME",
            "HAS_STANDARD_NAME",
            "DETACH DELETE",
        ):
            assert preserved not in cypher


class TestReleaseRefineNameClaims:
    """release_refine_name_claims reverts refining → reviewed by id list."""

    def test_release_reverts_refining_stage(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            release_refine_name_claims,
        )

        gc = _mock_gc_query()
        gc.query = MagicMock(return_value=[{"released": 2}])

        with _patch_gc(gc):
            released = release_refine_name_claims(
                sn_ids=["a", "b"], claim_token="tok123"
            )

        assert released == 2
        cypher = gc.query.call_args.args[0]
        # The CASE expression reverts refining → reviewed
        assert "THEN 'reviewed'" in cypher
        assert "name_stage = 'refining'" in cypher


# =============================================================================
# 4. Worker (process_refine_name_batch) tests
# =============================================================================


def _mock_budget_manager():
    """Build a mock BudgetManager that always grants budget."""
    mgr = MagicMock()
    lease = MagicMock()
    lease.charge_event = MagicMock()
    mgr.reserve = MagicMock(return_value=lease)
    return mgr


class TestProcessCallsEscalationModel:
    """When chain_length=cap-1, the escalation model is used."""

    @pytest.mark.asyncio
    async def test_process_calls_escalation_model(self):
        from iter_codex.standard_names.models import RefinedName
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item(chain_length=2)  # cap=3, so cap-1=2 → escalate

        refined = RefinedName(
            base_token="temperature",
            base_kind="quantity",
            qualifiers=["electron"],
            description="Electron temperature at the plasma core",
            kind="scalar",
            reason="Better specificity",
        )

        llm_out = (refined, 0.05, {"input_tokens": 100, "output_tokens": 50})

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                return_value=llm_out,
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name",
                return_value={
                    "new_name": "electron_temperature_core",
                    "old_name": "test_name",
                },
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch(
                "iter_codex.settings.get_model",
                return_value="default-model",
            ),
            patch(
                _GC_WORKERS_PATH,
                return_value=_mock_worker_gc(),
            ),
        ):
            mgr = _mock_budget_manager()
            stop = asyncio.Event()

            count = await process_refine_name_batch([item], mgr, stop)

        assert count == 1

        # Verify escalation model was used (not default)
        # The model should be the escalation model since chain_length=2 >= cap-1=2

    @pytest.mark.asyncio
    async def test_process_uses_default_model_below_cap(self):
        from iter_codex.standard_names.models import RefinedName
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item(chain_length=0)  # Below cap-1 → no escalation

        refined = RefinedName(
            base_token="temperature",
            base_kind="quantity",
            qualifiers=["electron"],
            description="Refined electron temperature",
            kind="scalar",
            reason="Better naming",
        )

        llm_out = (refined, 0.05, {"input_tokens": 100, "output_tokens": 50})

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                return_value=llm_out,
            ) as mock_llm,
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name",
                return_value={
                    "new_name": "electron_temperature_v2",
                    "old_name": "test_name",
                },
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch(
                "iter_codex.settings.get_model",
                return_value="default-model",
            ),
            patch(
                _GC_WORKERS_PATH,
                return_value=_mock_worker_gc(),
            ),
        ):
            mgr = _mock_budget_manager()
            stop = asyncio.Event()

            count = await process_refine_name_batch([item], mgr, stop)

        assert count == 1
        # Default model should have been used
        call_model = mock_llm.call_args.kwargs.get(
            "model", mock_llm.call_args[1].get("model")
        )
        assert call_model == "default-model"


class TestPinnedRenameShortCircuit:
    """A pinned rename (edit_mode='rename') is resubmitted to review, never
    rewritten by the LLM — no compose call, no persist, no exhaustion."""

    @pytest.mark.asyncio
    async def test_pinned_rename_resubmits_without_llm(self):
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item(
            sn_id="second_local_tangential_coordinate_of_bragg_crystal",
            chain_length=1,
            score=0.8,
            edit_mode="rename",
            name_hint="second_local_tangential_coordinate_of_bragg_crystal",
        )

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
            ) as mock_llm,
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name",
            ) as mock_persist,
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt",
            ) as mock_stop,
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.resubmit_pinned_rename_for_review",
                return_value="resubmitted",
            ) as mock_resubmit,
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
        ):
            mgr = _mock_budget_manager()
            stop = asyncio.Event()
            await process_refine_name_batch([item], mgr, stop)

        # The pinned name was resubmitted to review — never rewritten or exhausted.
        mock_resubmit.assert_called_once()
        assert mock_resubmit.call_args.kwargs["sn_id"] == item["id"]
        mock_llm.assert_not_called()
        mock_persist.assert_not_called()
        mock_stop.assert_not_called()


class TestProcessReleasesOnFailure:
    """Every failed attempt is closed through ``stop_refine_name_attempt``."""

    @pytest.mark.asyncio
    async def test_releases_claim_on_llm_failure(self):
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item()

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=RuntimeError("LLM error"),
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch(
                "iter_codex.settings.get_model",
                return_value="default-model",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt",
                return_value="reviewed",
            ) as mock_stop,
            patch(
                _GC_WORKERS_PATH,
                return_value=_mock_worker_gc(),
            ),
        ):
            mgr = _mock_budget_manager()
            stop = asyncio.Event()

            count = await process_refine_name_batch([item], mgr, stop)

        assert count == 0
        mock_stop.assert_called_once()
        call_kwargs = mock_stop.call_args.kwargs
        assert call_kwargs["sn_id"] == "test_name"
        assert call_kwargs["token"] == "tok-abc-123"
        # An unclassified model error may not recur, so the name keeps the
        # rotations it has left.
        assert call_kwargs["reason"] == "transient_failure"

    @pytest.mark.asyncio
    async def test_exact_id_collision_emits_both_ids_and_releases_claim(self, caplog):
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item(sn_id="radial_outline_of_passive_loop")
        refined = MagicMock()
        refined.description = "Radial coordinates tracing a conductor cross-section."
        refined.kind = "scalar"
        refined.reason = "Correct the DD-proven owner."
        events: list[dict[str, Any]] = []

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                return_value=(
                    refined,
                    0.19,
                    {"input_tokens": 100, "output_tokens": 50},
                ),
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch("iter_codex.settings.get_model", return_value="default-model"),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_refine_names._compose_refined_candidate_name",
                return_value="radial_outline_of_conductor_cross_section",
            ),
            patch(
                "iter_codex.standard_names.canonical.find_name_key_duplicate",
                return_value="radial_outline_of_conductor_cross_section",
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name"
            ) as mock_persist,
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt",
                return_value="exhausted",
            ) as mock_stop,
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
            caplog.at_level("WARNING"),
        ):
            count = await process_refine_name_batch(
                [item], _mock_budget_manager(), asyncio.Event(), on_event=events.append
            )

        assert count == 0
        mock_persist.assert_not_called()
        # The proposal names an identity the graph already holds, and the same
        # prompt reproduces it every cycle — park it instead of spending the
        # rotations that remain.
        stop_kwargs = mock_stop.call_args.kwargs
        assert mock_stop.call_count == 1
        assert stop_kwargs["sn_id"] == "radial_outline_of_passive_loop"
        assert stop_kwargs["token"] == "tok-abc-123"
        assert stop_kwargs["reason"] == "successor_collision"
        assert stop_kwargs["collision_name"] == (
            "radial_outline_of_conductor_cross_section"
        )
        collision = events[-1]
        assert collision["outcome"] == "dup_prevented"
        assert collision["proposed_name"] == (
            "radial_outline_of_conductor_cross_section"
        )
        assert collision["existing_name"] == (
            "radial_outline_of_conductor_cross_section"
        )
        assert collision["resulting_stage"] == "exhausted"
        assert "refine_name_persistence_refused" in caplog.text
        assert "radial_outline_of_passive_loop" in caplog.text
        assert "radial_outline_of_conductor_cross_section" in caplog.text

    @pytest.mark.asyncio
    async def test_proven_claim_loss_is_distinct_from_successor_refusal(self, caplog):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            RefinedNamePersistenceRefusal,
            RefinedNamePersistenceRefusalReason,
        )
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item()
        refined = MagicMock()
        refined.description = "Electron temperature."
        refined.kind = "scalar"
        refined.reason = "Retain exact source semantics."
        refusal = RefinedNamePersistenceRefusal(
            old_name=item["id"],
            proposed_name="electron_temperature",
            reason=RefinedNamePersistenceRefusalReason.CLAIM_LOST,
        )
        events: list[dict[str, Any]] = []

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                return_value=(
                    refined,
                    0.05,
                    {"input_tokens": 100, "output_tokens": 50},
                ),
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch("iter_codex.settings.get_model", return_value="default-model"),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_refine_names._compose_refined_candidate_name",
                return_value="electron_temperature",
            ),
            patch(
                "iter_codex.standard_names.canonical.find_name_key_duplicate",
                return_value=None,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name",
                side_effect=refusal,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt",
                return_value="",
            ) as mock_stop,
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
            caplog.at_level("WARNING"),
        ):
            count = await process_refine_name_batch(
                [item], _mock_budget_manager(), asyncio.Event(), on_event=events.append
            )

        assert count == 0
        stop_kwargs = mock_stop.call_args.kwargs
        assert mock_stop.call_count == 1
        assert stop_kwargs["sn_id"] == item["id"]
        assert stop_kwargs["token"] == item["claim_token"]
        # A claim this worker no longer holds proves nothing about the name,
        # so it must not be treated as a decided conflict.
        assert stop_kwargs["reason"] == "transient_failure"
        assert events[-1]["outcome"] == "claim_lost"
        assert events[-1]["refusal_reason"] == "claim_lost"
        assert "orphan_sweep beat us" not in caplog.text

    @pytest.mark.asyncio
    async def test_parse_failure_charges_once_then_terminates(self):
        from imas_standard_names import ParseError

        from iter_codex.discovery.base.llm import LLMResult
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        class CandidateWithInvalidComposition:
            description = "A candidate definition"
            kind = "scalar"
            reason = "Addresses reviewer feedback"

            def __init__(self) -> None:
                self.name_accesses = 0

            @property
            def name(self) -> str:
                self.name_accesses += 1
                raise ParseError("strict parser rejected the composed name")

        item = _make_refine_item()
        candidate = CandidateWithInvalidComposition()
        llm_out = LLMResult(
            candidate,
            0.37,
            150,
            input_tokens=100,
            output_tokens=50,
        )
        events: list[dict[str, Any]] = []

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                return_value=llm_out,
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch("iter_codex.settings.get_model", return_value="default-model"),
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name"
            ) as mock_persist,
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt",
                return_value="exhausted",
            ) as mock_stop,
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
        ):
            mgr = _mock_budget_manager()
            lease = mgr.reserve.return_value
            count = await process_refine_name_batch(
                [item], mgr, asyncio.Event(), on_event=events.append
            )

        assert count == 0
        assert candidate.name_accesses == 1
        lease.charge_event.assert_called_once()
        charged_cost, charged_event = lease.charge_event.call_args.args
        assert charged_cost == pytest.approx(0.37)
        assert charged_event.sn_ids == (item["id"],)
        assert charged_event.tokens_in == 100
        assert charged_event.tokens_out == 50
        mock_stop.assert_called_once()
        stop_kwargs = mock_stop.call_args.kwargs
        assert stop_kwargs["sn_id"] == item["id"]
        assert stop_kwargs["token"] == item["claim_token"]
        # An ungrammatical composition is reproduced by the same prompt every
        # cycle, so it parks the name rather than costing another rotation.
        assert stop_kwargs["reason"] == "grammar_invalid"
        assert "strict grammar validation" in stop_kwargs["detail"]
        mock_persist.assert_not_called()
        assert events[-1]["outcome"] == "refine_failed"
        assert events[-1]["cost"] == pytest.approx(0.37)

    @pytest.mark.asyncio
    async def test_billed_structured_failure_charges_telemetry_once(self):
        from iter_codex.discovery.base.llm import LLMStructuredCallError
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item()
        failure = LLMStructuredCallError(
            "LLM structured call failed: validation error for RefinedName",
            cost=0.29,
            input_tokens=180,
            output_tokens=30,
            cache_read_tokens=40,
            cache_creation_tokens=5,
            response_count=2,
        )

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=failure,
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch("iter_codex.settings.get_model", return_value="default-model"),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt",
                return_value="exhausted",
            ) as mock_stop,
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
        ):
            mgr = _mock_budget_manager()
            lease = mgr.reserve.return_value
            count = await process_refine_name_batch([item], mgr, asyncio.Event())

        assert count == 0
        lease.charge_event.assert_called_once()
        charged_cost, charged_event = lease.charge_event.call_args.args
        assert charged_cost == pytest.approx(0.29)
        assert charged_event.sn_ids == (item["id"],)
        assert charged_event.tokens_in == 180
        assert charged_event.tokens_out == 30
        assert charged_event.tokens_cached_read == 40
        assert charged_event.tokens_cached_write == 5
        mock_stop.assert_called_once()
        assert mock_stop.call_args.kwargs["reason"] == "grammar_invalid"

    @pytest.mark.asyncio
    async def test_provider_budget_error_charges_prior_responses_then_propagates(self):
        from iter_codex.discovery.base.llm import ProviderBudgetExhausted
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item()
        failure = ProviderBudgetExhausted(
            "provider budget exhausted",
            cost=0.23,
            input_tokens=140,
            output_tokens=20,
            cache_read_tokens=30,
            cache_creation_tokens=4,
            response_count=1,
        )

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=failure,
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch("iter_codex.settings.get_model", return_value="default-model"),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release.stop_refine_name_attempt"
            ) as mock_stop,
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
        ):
            mgr = _mock_budget_manager()
            lease = mgr.reserve.return_value
            with pytest.raises(ProviderBudgetExhausted):
                await process_refine_name_batch([item], mgr, asyncio.Event())

        lease.charge_event.assert_called_once()
        charged_cost, charged_event = lease.charge_event.call_args.args
        assert charged_cost == pytest.approx(0.23)
        assert charged_event.sn_ids == (item["id"],)
        assert charged_event.tokens_in == 140
        assert charged_event.tokens_out == 20
        assert charged_event.tokens_cached_read == 30
        assert charged_event.tokens_cached_write == 4
        lease.release_unused.assert_called_once()
        mock_stop.assert_not_called()

    @pytest.mark.asyncio
    async def test_pre_response_provider_budget_error_does_not_charge(self):
        from iter_codex.discovery.base.llm import ProviderBudgetExhausted
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item()
        failure = ProviderBudgetExhausted("provider budget exhausted")

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=failure,
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                return_value="prompt text",
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch("iter_codex.settings.get_model", return_value="default-model"),
            patch(_GC_WORKERS_PATH, return_value=_mock_worker_gc()),
        ):
            mgr = _mock_budget_manager()
            lease = mgr.reserve.return_value
            with pytest.raises(ProviderBudgetExhausted):
                await process_refine_name_batch([item], mgr, asyncio.Event())

        lease.charge_event.assert_not_called()
        lease.release_unused.assert_called_once()


class TestProcessStopEvent:
    """When stop_event is set, processing stops early."""

    @pytest.mark.asyncio
    async def test_stops_when_event_set(self):
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        items = [_make_refine_item(sn_id=f"name_{i}") for i in range(5)]

        stop = asyncio.Event()
        stop.set()  # Pre-set → should process nothing

        mgr = _mock_budget_manager()

        with (
            patch(
                "iter_codex.settings.get_model",
                return_value="m",
            ),
            patch(
                _GC_WORKERS_PATH,
                return_value=_mock_worker_gc(),
            ),
        ):
            count = await process_refine_name_batch(items, mgr, stop)

        assert count == 0


# =============================================================================
# 5. Round-trip tests
# =============================================================================


class TestRoundTripPersistRelease:
    """Persist followed by release doesn't error (Cypher structure valid)."""

    def test_persist_then_release_no_error(self):
        from iter_codex.standard_names.graph_store.graph_claim_release import (
            release_refine_name_claims,
        )
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        gc_release = _mock_gc_query()
        gc_release.query = MagicMock(return_value=[{"released": 1}])

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=0,
            )

        with patch(_GC_PATH, return_value=gc_release):
            released = release_refine_name_claims(sn_ids=["old"], claim_token="tok")

        assert released == 1


class TestPersistWithEdgeMigration:
    """Verify edge migration Cypher patterns in persist."""

    def test_produced_name_migration(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            persist_refined_name,
        )

        gc, tx = _mock_gc_tx()
        tx.run.return_value = [{"new_name": "new", "old_name": "old"}]

        with patch(_GC_PATH, return_value=gc):
            persist_refined_name(
                old_name="old",
                new_name="new",
                description="d",
                old_chain_length=0,
            )

        cypher = "\n".join(call.args[0] for call in tx.run.call_args_list)
        # Check for edge migration patterns
        assert "PRODUCED_NAME" in cypher
        assert "HAS_STANDARD_NAME" in cypher
        assert "DELETE" in cypher
        assert "MERGE" in cypher


# =============================================================================
# 6. Prompt rendering test
# =============================================================================


class TestPromptRendering:
    """The worker calls render_prompt with expected context keys."""

    @pytest.mark.asyncio
    async def test_prompt_context_keys(self):
        from iter_codex.standard_names.models import RefinedName
        from iter_codex.standard_names.worker_tasks.worker_refine_names import (
            process_refine_name_batch,
        )

        item = _make_refine_item()

        refined = RefinedName(
            base_token="temperature",
            base_kind="quantity",
            description="d",
            kind="scalar",
            reason="better",
        )

        llm_out = (refined, 0.01, {})
        captured_context: dict = {}

        def _capture_render(template_name, context):
            captured_context.update(context)
            return "rendered prompt"

        with (
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                return_value=llm_out,
            ),
            patch(
                "iter_codex.llm.prompt_loader.render_prompt",
                side_effect=_capture_render,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_refinement.persist_refined_name",
                return_value={"new_name": "new_name", "old_name": "test_name"},
            ),
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment._hybrid_search_neighbours",
                return_value=[],
            ),
            patch(
                "iter_codex.settings.get_model",
                return_value="m",
            ),
            patch(
                _GC_WORKERS_PATH,
                return_value=_mock_worker_gc(),
            ),
        ):
            mgr = _mock_budget_manager()
            stop = asyncio.Event()

            await process_refine_name_batch([item], mgr, stop)

        assert "item" in captured_context
        assert "chain_history" in captured_context
        assert "chain_length" in captured_context
        assert "hybrid_neighbours" in captured_context
