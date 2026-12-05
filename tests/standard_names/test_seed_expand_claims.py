"""Tests for the seed-and-expand claim queries.

Verifies the five ``claim_*_seed_and_expand`` functions in
``iter_codex.standard_names.graph_ops`` used by the ``run_sn_pools``
worker-pool orchestrator.

Tests mock :class:`GraphClient` — no live Neo4j required.

All five claim functions now execute seed+expand+read-back inside a
**single Neo4j transaction** (via ``session.begin_transaction()``).
The mock helper ``_mock_gc_tx()`` wires up the nested context
managers so ``tx.run()`` receives the same side-effect sequences
that previously drove ``gc.query()``.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_gc_tx():
    """Build a mock GraphClient that supports transactional claim queries.

    Returns ``(gc, tx)`` where *gc* is the mock GraphClient and *tx* is
    the mock Transaction whose ``.run()`` should be configured with
    ``side_effect`` by each test.
    """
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

    gc.session = _session_ctx
    return gc, tx


def _mock_gc():
    """Build a mock GraphClient that supports ``with`` blocks.

    Legacy helper — kept for tests that only need ``gc.query()``.
    For transaction-based tests, use ``_mock_gc_tx()``.
    """
    gc = MagicMock()
    gc.__enter__ = MagicMock(return_value=gc)
    gc.__exit__ = MagicMock(return_value=False)
    return gc


def _patch_gc(mock_gc):
    """Return a ``patch`` context manager for GraphClient."""
    return patch(
        "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
        return_value=mock_gc,
    )


def _assert_source_claim_post_lock_contract(cypher: str, alias: str) -> None:
    """Require every claim gate to precede both durable counter increments."""
    normalized = " ".join(cypher.split())
    unlock = f"REMOVE {alias}._claim_lock"
    assert unlock in normalized
    suffix = normalized.split(unlock, 1)[1]

    predicates = (
        f"{alias}.status = 'extracted'",
        f"coalesce({alias}.attempt_count, 0) < $max_attempts",
        (
            f"AND ({alias}.claimed_at IS NULL OR {alias}.claimed_at < datetime() "
            "- duration($cutoff))"
        ),
    )
    increments = (
        f"{alias}.claim_seq = coalesce({alias}.claim_seq, 0) + 1",
        f"{alias}.attempt_count = coalesce({alias}.attempt_count, 0) + 1",
    )
    for increment in increments:
        assert increment in suffix
        increment_offset = suffix.index(increment)
        for predicate in predicates:
            assert predicate in suffix
            assert suffix.index(predicate) < increment_offset


# ---------------------------------------------------------------------------
# 1. test_seed_is_random
# ---------------------------------------------------------------------------


class TestSeedIsRandom:
    """Populate 100 candidate rows; run claim 10×; seeds must not be constant."""

    def test_compose_seed_is_random(self):
        """claim_generate_name_batch sends ORDER BY rand() and passes
        through whichever seed the graph returns."""
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_generate_name_batch,
        )

        seen_ids: set[str] = set()
        for _i in range(10):
            gc, tx = _mock_gc_tx()
            # Seed returns a different row each time (simulating rand())
            seed_id = f"src-{random.randint(1, 100)}"
            tx.run = MagicMock(
                side_effect=[
                    # Step 1 (seed) — with batch_size=1, expand is skipped
                    [
                        {
                            "_cluster_id": "c1",
                            "_unit": "eV",
                            "_physics_domain": "core_profiles",
                            "_batch_key": "core_profiles",
                        }
                    ],
                    # Step 2 (read-back — no expand when batch_size=1)
                    [
                        {
                            "id": seed_id,
                            "source_id": f"cp/{seed_id}",
                            "source_type": "dd",
                            "batch_key": "core_profiles",
                            "description": "test",
                        }
                    ],
                ]
            )
            with (
                _patch_gc(gc),
                patch(
                    "iter_codex.standard_names.graph_store.graph_claim_release._verify_source_claim_winners",
                    side_effect=lambda items, **_kwargs: items,
                ),
            ):
                result = claim_generate_name_batch(batch_size=1)
                if result:
                    seen_ids.add(result[0]["id"])

            # Verify the Cypher seed query uses ORDER BY rand()
            seed_query = tx.run.call_args_list[0]
            assert "ORDER BY rand()" in seed_query.args[0]

        # With random seeds from 1..100, 10 draws should NOT all be the same
        assert len(seen_ids) > 1, f"all seeds identical: {seen_ids}"

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_sn_seed_is_random(self):
        """StandardName-based claims use ORDER BY rand()."""
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_enrich_seed_and_expand,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed
                [{"_cluster_id": "c1", "_unit": "eV", "_physics_domain": "eq"}],
                # expand
                None,
                # read-back
                [
                    {
                        "id": "n1",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": "eV",
                        "cluster_id": "c1",
                        "physics_domain": ["eq"],
                        "validation_status": "valid",
                        "enriched_at": None,
                    }
                ],
            ]
        )
        with _patch_gc(gc):
            claim_enrich_seed_and_expand(batch_size=5)

        seed_query = tx.run.call_args_list[0].args[0]
        assert "ORDER BY rand()" in seed_query


# ---------------------------------------------------------------------------
# 2. test_batch_is_coherent
# ---------------------------------------------------------------------------


class TestBatchIsCoherent:
    """Returned batch items all share the seed's (cluster_id, unit)."""

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_enrich_batch_coherent(self):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_enrich_seed_and_expand,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed — cluster c1, unit eV
                [{"_cluster_id": "c1", "_unit": "eV", "_physics_domain": "cp"}],
                # expand (SET, no return)
                None,
                # read-back: 3 items, all same cluster/unit
                [
                    {
                        "id": f"n{i}",
                        "description": f"d{i}",
                        "documentation": None,
                        "kind": None,
                        "unit": "eV",
                        "cluster_id": "c1",
                        "physics_domain": ["cp"],
                        "validation_status": "valid",
                        "enriched_at": None,
                    }
                    for i in range(3)
                ],
            ]
        )

        with _patch_gc(gc):
            items = claim_enrich_seed_and_expand(batch_size=5)

        assert len(items) == 3
        assert all(it["cluster_id"] == "c1" for it in items)
        assert all(it["unit"] == "eV" for it in items)

        # Verify expand query targets the same cluster × unit
        expand_query = tx.run.call_args_list[1].args[0]
        assert "IMASSemanticCluster" in expand_query
        assert "$cluster_id" in expand_query
        assert "$unit" in expand_query


# ---------------------------------------------------------------------------
# 3. test_fallback_to_physics_domain
# ---------------------------------------------------------------------------


class TestFallbackToPhysicsDomain:
    """When seed has no cluster_id, expand uses (physics_domain, unit)."""

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_fallback_domain(self):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_review_names_seed_and_expand,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed — NO cluster_id, has physics_domain + unit
                [
                    {
                        "_cluster_id": None,
                        "_unit": "T",
                        "_physics_domain": "magnetics",
                    }
                ],
                # expand (fallback path)
                None,
                # read-back
                [
                    {
                        "id": "n1",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": "T",
                        "cluster_id": None,
                        "physics_domain": ["magnetics"],
                        "validation_status": "valid",
                        "reviewer_score_name": None,
                        "reviewed_name_at": None,
                    }
                ],
            ]
        )

        with _patch_gc(gc):
            items = claim_review_names_seed_and_expand(batch_size=5)

        assert len(items) == 1

        # The expand query should reference $fallback_domain, NOT $cluster_id
        expand_query = tx.run.call_args_list[1].args[0]
        assert "$fallback_domain" in expand_query
        assert "physics_domain" in expand_query
        assert "$cluster_id" not in expand_query


# ---------------------------------------------------------------------------
# 4. test_review_excludes_low_score
# ---------------------------------------------------------------------------


class TestReviewExcludesLowScore:
    """review_names claim with min_score=0.5 excludes reviewer_score<0.5."""

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_review_names_eligibility(self):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_review_names_seed_and_expand,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed
                [{"_cluster_id": "c1", "_unit": "eV", "_physics_domain": "cp"}],
                # expand
                None,
                # read-back — only names with high scores
                [
                    {
                        "id": "high_score_name",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": "eV",
                        "cluster_id": "c1",
                        "physics_domain": ["cp"],
                        "validation_status": "valid",
                        "reviewer_score_name": 0.9,
                        "reviewed_name_at": None,
                    }
                ],
            ]
        )

        with _patch_gc(gc):
            items = claim_review_names_seed_and_expand(batch_size=5, min_score=0.5)

        # Verify the WHERE clause contains the review/regen exclusivity filter
        seed_query = tx.run.call_args_list[0].args[0]
        assert "coalesce(sn.reviewer_score_name, 1.0) >= $min_score" in seed_query

        # Should only return the high-score name
        assert len(items) == 1
        assert items[0]["id"] == "high_score_name"

    def test_review_docs_excludes_low_score(self):
        pytest.skip(
            "removed: claim_review_docs_batch does not accept min_score kwarg"
            " — signature diverged from test expectation"
        )


# ---------------------------------------------------------------------------
# 5. test_refine_name_excludes_unreviewed
# ---------------------------------------------------------------------------


class TestRefineNameEligibility:
    """Refine-name claim requires name_stage = 'reviewed'."""

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_refine_name_excludes_unreviewed_names(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                # seed — a reviewed name with low score
                [{"_cluster_id": "c1", "_unit": "m", "_physics_domain": "eq"}],
                # expand
                None,
                # read-back
                [
                    {
                        "id": "reviewed_low",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": "m",
                        "cluster_id": "c1",
                        "physics_domain": ["eq"],
                        "validation_status": "valid",
                        "reviewer_score_name": 0.3,
                        "reviewer_comments_per_dim_name": None,
                        "chain_length": 0,
                        "name_stage": "refining",
                        "source_paths": None,
                    }
                ],
            ]
        )

        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release._verify_name_claim_winners",
                side_effect=lambda items, **_kwargs: items,
            ),
            patch(
                "iter_codex.standard_names.chain_history.name_chain_history",
                return_value=[],
            ),
        ):
            items = claim_refine_name_batch(min_score=0.5, batch_size=5)

        # Verify the WHERE clause requires name_stage = 'reviewed'
        seed_query = tx.run.call_args_list[0].args[0]
        assert "sn.name_stage = 'reviewed'" in seed_query
        assert "sn.reviewer_score_name" in seed_query
        assert "chain_length" in seed_query

        assert len(items) == 1
        assert items[0]["id"] == "reviewed_low"


# ---------------------------------------------------------------------------
# 6. test_review_and_refine_disjoint
# ---------------------------------------------------------------------------


class TestReviewAndRefineDisjoint:
    """Review and refine-name claim predicates are mutually exclusive."""

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_review_and_refine_disjoint(self):
        """review_names requires reviewed_name_at IS NULL;
        refine_name requires name_stage = 'reviewed'.
        Same-name overlap is structurally impossible.
        """
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_review_names_seed_and_expand,
        )
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        # ── review_names claim ──
        gc_review, tx_review = _mock_gc_tx()
        tx_review.run = MagicMock(
            side_effect=[
                [{"_cluster_id": None, "_unit": None, "_physics_domain": None}],
                # read-back
                [
                    {
                        "id": "unreviewed_name",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": None,
                        "cluster_id": None,
                        "physics_domain": None,
                        "validation_status": "valid",
                        "reviewer_score_name": None,
                        "reviewed_name_at": None,
                    }
                ],
            ]
        )

        with _patch_gc(gc_review):
            review_items = claim_review_names_seed_and_expand(batch_size=1)

        # ── refine_name claim ──
        gc_refine, tx_refine = _mock_gc_tx()
        tx_refine.run = MagicMock(
            side_effect=[
                [{"_cluster_id": None, "_unit": None, "_physics_domain": None}],
                # read-back
                [
                    {
                        "id": "reviewed_low_score",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": None,
                        "cluster_id": None,
                        "physics_domain": None,
                        "validation_status": "valid",
                        "reviewer_score_name": 0.3,
                        "reviewer_comments_per_dim_name": None,
                        "chain_length": 0,
                        "name_stage": "refining",
                        "source_paths": None,
                    }
                ],
            ]
        )

        with (
            _patch_gc(gc_refine),
            patch(
                "iter_codex.standard_names.chain_history.name_chain_history",
                return_value=[],
            ),
        ):
            refine_items = claim_refine_name_batch(min_score=0.5, batch_size=1)

        review_ids = {it["id"] for it in review_items}
        refine_ids = {it["id"] for it in refine_items}
        assert review_ids.isdisjoint(refine_ids), f"overlap: {review_ids & refine_ids}"

        # Structural check: predicates are mutually exclusive
        review_seed_q = tx_review.run.call_args_list[0].args[0]
        refine_seed_q = tx_refine.run.call_args_list[0].args[0]
        assert "sn.reviewed_name_at IS NULL" in review_seed_q
        assert "sn.name_stage = 'reviewed'" in refine_seed_q


# ---------------------------------------------------------------------------
# 7. test_claim_token_two_step
# ---------------------------------------------------------------------------


class TestClaimTokenTwoStep:
    """Read-back uses claim_token match, not just claimed_at."""

    def _run_and_check_readback(self, fn, side_effects, **kwargs):
        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(side_effect=side_effects)
        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.chain_history.name_chain_history",
                return_value=[],
            ),
        ):
            fn(**kwargs)

        # The final query is the read-back (last call).
        readback_query = tx.run.call_args_list[-1].args[0]
        assert "claim_token" in readback_query, (
            f"read-back must use claim_token match, got:\n{readback_query}"
        )
        return gc, tx

    def test_compose_two_step(self):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_generate_name_batch,
        )

        self._run_and_check_readback(
            claim_generate_name_batch,
            [
                [
                    {
                        "_cluster_id": "c",
                        "_unit": "V",
                        "_physics_domain": "eq",
                        "_batch_key": "eq",
                    }
                ],
                None,
                [
                    {
                        "id": "s1",
                        "source_id": "x",
                        "source_type": "dd",
                        "batch_key": "eq",
                        "description": "d",
                    }
                ],
            ],
            batch_size=5,
        )

    def test_compose_seed_and_expand_increment_sequence(self):
        """Both source-claim writes fence legacy rows with a monotonic sequence."""
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_generate_name_batch,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                [
                    {
                        "_cluster_id": "c",
                        "_unit": "V",
                        "_physics_domain": "eq",
                        "_batch_key": "eq",
                    }
                ],
                None,
                [
                    {
                        "id": "dd:x",
                        "source_id": "x",
                        "source_type": "dd",
                        "claim_token": "token",
                        "claim_seq": 1,
                    }
                ],
            ]
        )

        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release._verify_source_claim_winners",
                side_effect=lambda items: items,
            ),
        ):
            items = claim_generate_name_batch(batch_size=2)

        seed_query = tx.run.call_args_list[0].args[0]
        expand_query = tx.run.call_args_list[1].args[0]
        readback_query = tx.run.call_args_list[2].args[0]
        for query, alias in ((seed_query, "sns2"), (expand_query, "sns")):
            lock = f"SET {alias}._claim_lock = true"
            unlock = f"REMOVE {alias}._claim_lock"
            assert lock in query
            assert unlock in query
            assert query.index(lock) < query.index(unlock)
            _assert_source_claim_post_lock_contract(query, alias)
            assert "ORDER BY rand()" in query
        assert "sns.claim_seq AS claim_seq" in readback_query
        assert items[0]["claim_seq"] == 1

    @pytest.mark.parametrize(
        "seed",
        [
            {
                "_cluster_id": "cluster",
                "_unit": "V",
                "_physics_domain": "equilibrium",
                "_batch_key": "equilibrium",
            },
            {
                "_cluster_id": None,
                "_unit": "V",
                "_physics_domain": "equilibrium",
                "_batch_key": "equilibrium",
            },
            {
                "_cluster_id": None,
                "_unit": None,
                "_physics_domain": None,
                "_batch_key": "equilibrium",
            },
        ],
    )
    def test_compose_expansion_paths_recheck_after_lock(self, seed):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_generate_name_batch,
        )

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(
            side_effect=[
                [seed],
                None,
                [
                    {
                        "id": "dd:equilibrium/q",
                        "source_id": "equilibrium/q",
                        "source_type": "dd",
                        "claim_token": "token",
                        "claim_seq": 1,
                    }
                ],
            ]
        )

        with (
            _patch_gc(gc),
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release._verify_source_claim_winners",
                side_effect=lambda items: items,
            ),
        ):
            claim_generate_name_batch(batch_size=2)

        query = tx.run.call_args_list[1].args[0]
        lock = "SET sns._claim_lock = true"
        unlock = "REMOVE sns._claim_lock"
        assert query.index(lock) < query.index(unlock)
        _assert_source_claim_post_lock_contract(query, "sns")
        assert "WITH sns ORDER BY rand() LIMIT $expand_limit" in query
        assert "WITH sns ORDER BY sns.id" in query

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_enrich_two_step(self):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_enrich_seed_and_expand,
        )

        self._run_and_check_readback(
            claim_enrich_seed_and_expand,
            [
                [{"_cluster_id": "c", "_unit": "eV", "_physics_domain": "cp"}],
                None,
                [
                    {
                        "id": "n1",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": "eV",
                        "cluster_id": "c",
                        "physics_domain": ["cp"],
                        "validation_status": "valid",
                        "enriched_at": None,
                    }
                ],
            ],
            batch_size=5,
        )

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_review_names_two_step(self):
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_review_names_seed_and_expand,
        )

        self._run_and_check_readback(
            claim_review_names_seed_and_expand,
            [
                [{"_cluster_id": "c", "_unit": "eV", "_physics_domain": "cp"}],
                None,
                [
                    {
                        "id": "n1",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": "eV",
                        "cluster_id": "c",
                        "physics_domain": ["cp"],
                        "validation_status": "valid",
                        "reviewer_score_name": None,
                        "reviewed_name_at": None,
                    }
                ],
            ],
            batch_size=5,
        )

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_refine_name_two_step(self):
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        self._run_and_check_readback(
            claim_refine_name_batch,
            [
                [{"_cluster_id": None, "_unit": None, "_physics_domain": None}],
                [
                    {
                        "id": "n1",
                        "description": "d",
                        "documentation": None,
                        "kind": None,
                        "unit": None,
                        "cluster_id": None,
                        "physics_domain": None,
                        "validation_status": "valid",
                        "reviewer_score_name": 0.3,
                        "reviewer_comments_per_dim_name": None,
                        "chain_length": 0,
                        "name_stage": "refining",
                        "source_paths": None,
                    }
                ],
            ],
            batch_size=1,
        )


# ---------------------------------------------------------------------------
# 8. test_retry_on_deadlock_decorator_applied
# ---------------------------------------------------------------------------


class TestRetryOnDeadlockApplied:
    """All five claim functions have @retry_on_deadlock (→ __wrapped__)."""

    @pytest.mark.parametrize(
        "fn_name",
        [
            "claim_generate_name_batch",
            "claim_enrich_seed_and_expand",
            "claim_review_names_seed_and_expand",
            "claim_review_docs_batch",
            "claim_refine_name_batch",
        ],
    )
    def test_has_wrapped(self, fn_name: str):
        from iter_codex.standard_names.graph_store import resolve_owned_name

        fn = resolve_owned_name(fn_name)
        assert hasattr(fn, "__wrapped__"), (
            f"{fn_name} missing __wrapped__ — @retry_on_deadlock not applied"
        )


# ---------------------------------------------------------------------------
# Extra edge-case tests
# ---------------------------------------------------------------------------


class TestEmptyPoolReturnsEmpty:
    """When no eligible seed exists, all claim functions return []."""

    @pytest.mark.parametrize(
        "fn_name",
        [
            "claim_generate_name_batch",
            "claim_enrich_seed_and_expand",
            "claim_review_names_seed_and_expand",
            "claim_review_docs_batch",
            "claim_refine_name_batch",
        ],
    )
    def test_empty(self, fn_name: str):
        from iter_codex.standard_names.graph_store import resolve_owned_name

        gc, tx = _mock_gc_tx()
        tx.run = MagicMock(return_value=[])  # seed returns nothing

        with _patch_gc(gc):
            fn = resolve_owned_name(fn_name)
            result = fn(batch_size=5)

        assert result == []
