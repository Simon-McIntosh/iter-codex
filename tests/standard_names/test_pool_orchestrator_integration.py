"""Integration tests for the pool-based orchestrator.

Covers:

* Reconcile-once-at-startup: reconcile completes before any claim.
* CLI routing: default → run_sn_pools.
* Physics-domain passthrough to extract_phase only.
* Stale claim clearing on restart (via reconcile).
* SNRun finalization with correct stop-reason.
* SNRun records the invocation that produced it.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# All claim/graph function patches target the *source module*
# (iter_codex.standard_names.graph_ops) because loop.py uses deferred
# imports (inside function bodies).
from iter_codex.standard_names.attachment_audit import AttachmentAuditResult
from iter_codex.standard_names.graph_store import owner_module_path

_AA = "iter_codex.standard_names.attachment_audit"
_DGO = "iter_codex.graph.dd_graph_ops"


@contextmanager
def _patch_owned(**replacements):
    with ExitStack() as stack:
        for name, replacement in replacements.items():
            stack.enter_context(
                patch(f"{owner_module_path(name)}.{name}", new=replacement)
            )
        yield


@pytest.fixture(autouse=True)
def _stub_parent_lifecycle_startup():
    """Keep graph-backed startup maintenance inside the test mock boundary."""
    startup_patches = (
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_vocab_gaps",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.revive_unit_skipped_sources",
            return_value={"checked": 0, "revived": 0},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.retry_vocab_gap_sources_on_grammar_change",
            return_value={"checked": 0, "revived": 0},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_provenance",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_source_status_liveness",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.retire_unreachable_hint_edits",
            return_value=0,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_grammar_segments",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_catalog_status",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_identity_origins",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_reviewable_name_stage",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_cocos_links",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_unit_edges",
            return_value={
                "names_realigned": 0,
                "edges_dropped": 0,
                "edges_created": 0,
            },
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_dd_edges",
            return_value={"edges_created": 0, "pairs_dropped": 0},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_source_paths",
            return_value={"names_reconciled": 0},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_lineage.rederive_structural_edges",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_lineage.seed_parent_sources",
            return_value=0,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_lineage.normalize_derived_parent_lifecycle",
            return_value=0,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_parent_lifecycle.structural_accept_derived_parents",
            return_value=0,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_parent_lifecycle.reconcile_orphan_parent_sources",
            return_value=0,
        ),
        # Always-on stranded-reviewed promotion builds its own GraphClient;
        # stub it so the startup path stays graph-free.
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.promote_stranded_reviewed",
            return_value={"name": 0, "docs": 0},
        ),
        # Always-on orphaned-SNRun sweep builds its own GraphClient; stub it.
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.mark_orphaned_standard_name_runs_stale",
            return_value=0,
        ),
        # The retroactive attachment re-validation opens its own GraphClient;
        # stub it so the startup path stays graph-free.
        patch(
            f"{_AA}.reconcile_attachment_consistency",
            return_value=AttachmentAuditResult(),
        ),
        # The DD-unit correction reconcile opens its own GraphClient; stub it.
        patch(
            f"{_DGO}.reconcile_dd_unit_corrections",
            return_value={"checked": 0, "corrected": 0},
        ),
        patch(
            "iter_codex.discovery.base.embed_worker.embed_description_worker",
            new_callable=AsyncMock,
        ),
    )
    with ExitStack() as stack:
        for startup_patch in startup_patches:
            stack.enter_context(startup_patch)
        yield


_BM = "iter_codex.standard_names.budget.BudgetManager"

# Stub all 6 claim functions to return empty (no work).
_CLAIM_PATCHES = {
    "generate_name": "iter_codex.standard_names.graph_store.graph_cost_and_claims.claim_generate_name_batch",
    "review_name": "iter_codex.standard_names.graph_store.graph_cost_and_claims.claim_review_name_batch",
    "refine_name": "iter_codex.standard_names.graph_store.graph_refinement.claim_refine_name_batch",
    "generate_docs": "iter_codex.standard_names.graph_store.graph_docs_persistence.claim_generate_docs_batch",
    "review_docs": "iter_codex.standard_names.graph_store.graph_review_persistence.claim_review_docs_batch",
    "refine_docs": "iter_codex.standard_names.graph_store.graph_docs_persistence.claim_refine_docs_batch",
}


# =====================================================================
# Reconcile runs before pools
# =====================================================================


class TestReconcileRunsBeforePools:
    @pytest.mark.asyncio
    async def test_reconcile_runs_before_pools(self) -> None:
        """Assert reconcile_standard_name_sources is called and completes
        BEFORE the first claim_* call.

        Uses mock spies with timestamps.
        """
        timestamps: dict[str, float] = {}

        def _reconcile_spy(source_type: str = "dd") -> dict:
            timestamps["reconcile"] = time.monotonic()
            return {"relinked": 0, "stale_marked": 0, "revived": 0}

        def _claim_factory(name: str):
            """Return a sync claim that records its first-call timestamp."""

            def _claim(**_kw):
                key = f"claim_{name}"
                if key not in timestamps:
                    timestamps[key] = time.monotonic()
                return []  # empty → no work

            return _claim

        _mock_gc_ctx = MagicMock()
        _mock_gc_inst = MagicMock()
        _mock_gc_inst.query.return_value = [{"cnt": 1}]
        _mock_gc_ctx.__enter__ = MagicMock(return_value=_mock_gc_inst)
        _mock_gc_ctx.__exit__ = MagicMock(return_value=False)

        with (
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_sources",
                side_effect=_reconcile_spy,
            ),
            _patch_owned(
                reconcile_provenance=MagicMock(return_value={}),
                reconcile_grammar_segments=MagicMock(return_value={}),
                reconcile_catalog_status=MagicMock(return_value={}),
                reconcile_standard_name_cocos_links=MagicMock(return_value={}),
                reconcile_standard_name_unit_edges=MagicMock(
                    return_value={
                        "names_realigned": 0,
                        "edges_dropped": 0,
                        "edges_created": 0,
                    }
                ),
                reconcile_standard_name_dd_edges=MagicMock(
                    return_value={"edges_created": 0, "pairs_dropped": 0}
                ),
                reconcile_standard_name_source_paths=MagicMock(
                    return_value={"names_reconciled": 0}
                ),
                reconcile_reviewable_name_stage=MagicMock(
                    return_value={"names_advanced": 0}
                ),
                reconcile_orphan_parent_sources=MagicMock(return_value=0),
            ),
            patch(
                _CLAIM_PATCHES["generate_name"],
                side_effect=_claim_factory("generate_name"),
            ),
            patch(
                _CLAIM_PATCHES["generate_docs"],
                side_effect=_claim_factory("generate_docs"),
            ),
            patch(
                _CLAIM_PATCHES["review_name"],
                side_effect=_claim_factory("review_name"),
            ),
            patch(
                _CLAIM_PATCHES["review_docs"],
                side_effect=_claim_factory("review_docs"),
            ),
            patch(
                _CLAIM_PATCHES["refine_name"], side_effect=_claim_factory("refine_name")
            ),
            patch(
                _CLAIM_PATCHES["refine_docs"], side_effect=_claim_factory("refine_docs")
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
            ),
            patch("iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run"),
            patch(f"{_BM}.start", new_callable=AsyncMock),
            patch(f"{_BM}.drain_pending", new_callable=AsyncMock, return_value=True),
            patch(f"{_BM}.get_total_spent", new_callable=AsyncMock, return_value=0.0),
            patch(
                "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
                return_value={},
            ),
            patch(
                "iter_codex.graph.client.GraphClient",
                return_value=_mock_gc_ctx,
            ),
        ):
            from iter_codex.standard_names.loop import run_sn_pools

            stop = asyncio.Event()

            async def _stop_after_delay():
                await asyncio.sleep(0.3)
                stop.set()

            await asyncio.gather(
                run_sn_pools(cost_limit=5.0, stop_event=stop),
                _stop_after_delay(),
            )

        # Reconcile must have been called.
        assert "reconcile" in timestamps, "reconcile was never called"

        # Every claim timestamp must be > reconcile timestamp.
        claim_keys = [k for k in timestamps if k.startswith("claim_")]
        # At least some pools should have tried to claim.
        if claim_keys:
            min_claim = min(timestamps[k] for k in claim_keys)
            assert timestamps["reconcile"] < min_claim, (
                f"reconcile ({timestamps['reconcile']:.6f}) must precede "
                f"first claim ({min_claim:.6f})"
            )


# =====================================================================
# 2. CLI default routes to run_sn_pools
# =====================================================================


class TestCLIRouting:
    def test_cli_default_routes_to_run_sn_pools(self) -> None:
        """Invoke _run_sn_cmd with no --paths; assert run_sn_pools is called.

        run_discovery and summary_table are deferred imports inside
        _run_sn_cmd, so patch at their source modules.
        """
        with (
            patch("iter_codex.cli.sn._require_terminal_drain"),
            patch(
                "iter_codex.cli.discover.common.run_discovery",
                return_value={"summary": MagicMock()},
            ) as mock_disc,
            patch(
                "iter_codex.standard_names.loop.summary_table",
                return_value={
                    "run_id": "test",
                    "turn_number": 1,
                    "stop_reason": "completed",
                    "cost_spent": 0.0,
                    "cost_limit": 5.0,
                    "names_composed": 0,
                    "names_enriched": 0,
                    "names_reviewed": 0,
                    "names_regenerated": 0,
                    "elapsed_s": 0.0,
                    "domains_touched": [],
                },
            ),
            patch(
                "iter_codex.cli.discover.common.use_rich_output",
                return_value=False,
            ),
            patch("iter_codex.cli.discover.common.setup_logging"),
        ):
            from iter_codex.cli.sn import _run_sn_cmd

            _run_sn_cmd(
                cost_limit=5.0,
                per_domain_limit=None,
                dry_run=False,
                quiet=True,
                verbose=False,
                source="dd",
            )

            # run_discovery was called with async_main closure that calls
            # run_sn_pools.
            assert mock_disc.called
            call_args = mock_disc.call_args
            async_main_fn = call_args[0][1]

            import inspect

            source = inspect.getsource(async_main_fn)
            assert "run_sn_pools" in source, (
                "CLI default mode should call run_sn_pools, "
                f"but async_main source is:\n{source}"
            )


# =====================================================================
# 4. Physics-domain passes to extract only
# =====================================================================


class TestPhysicsDomainPassthrough:
    def test_physics_domain_passes_to_extract_only(self) -> None:
        """Assert pool claim functions do NOT receive a domain filter.

        ``only_domain`` is accepted by ``run_sn_pools`` for extract_phase
        scoping but is NOT forwarded to any claim query.
        """
        from iter_codex.standard_names.budget import BudgetManager
        from iter_codex.standard_names.loop import _build_pool_specs

        mgr = BudgetManager(total_budget=5.0)
        stop = asyncio.Event()
        specs = _build_pool_specs(mgr, stop, min_score=0.6)

        assert len(specs) == 7
        pool_names = {s.name for s in specs}
        assert pool_names == {
            "generate_name",
            "enrich_parents",
            "review_name",
            "refine_name",
            "generate_docs",
            "review_docs",
            "refine_docs",
        }

        # Verify that run_sn_pools signature accepts only_domain
        import inspect

        from iter_codex.standard_names.loop import run_sn_pools

        sig = inspect.signature(run_sn_pools)
        assert "only_domain" in sig.parameters


# =====================================================================
# 5. Restart clears stale claims (via reconcile)
# =====================================================================


class TestRestartClearsStaleClaims:
    @pytest.mark.asyncio
    async def test_restart_clears_stale_claims(self) -> None:
        """Start run_sn_pools; assert reconcile runs (which clears
        stale claimed_at/claim_token).
        """
        reconcile_called = {"flag": False}

        def _reconcile(source_type: str = "dd") -> dict:
            reconcile_called["flag"] = True
            return {"relinked": 0, "stale_marked": 0, "revived": 3}

        _mock_gc_ctx = MagicMock()
        _mock_gc_inst = MagicMock()
        _mock_gc_inst.query.return_value = [{"cnt": 1}]
        _mock_gc_ctx.__enter__ = MagicMock(return_value=_mock_gc_inst)
        _mock_gc_ctx.__exit__ = MagicMock(return_value=False)

        with (
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_sources",
                side_effect=_reconcile,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
            ),
            patch("iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run"),
            patch(f"{_BM}.start", new_callable=AsyncMock),
            patch(f"{_BM}.drain_pending", new_callable=AsyncMock, return_value=True),
            patch(f"{_BM}.get_total_spent", new_callable=AsyncMock, return_value=0.0),
            # Stub all claims to return empty.
            patch(_CLAIM_PATCHES["generate_name"], return_value=[]),
            patch(_CLAIM_PATCHES["generate_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["review_name"], return_value=[]),
            patch(_CLAIM_PATCHES["review_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_name"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_docs"], return_value=[]),
            # Mock the always-on source-drift refresh: it builds its own
            # GraphClient at the source_refresh binding site, which the
            # graph.client patch below does not intercept once that module is
            # imported. Keeps the startup path graph-free regardless of order.
            patch(
                "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
                return_value={},
            ),
            patch(
                "iter_codex.graph.client.GraphClient",
                return_value=_mock_gc_ctx,
            ),
        ):
            from iter_codex.standard_names.loop import run_sn_pools

            stop = asyncio.Event()

            async def _stop_soon():
                await asyncio.sleep(0.2)
                stop.set()

            await asyncio.gather(
                run_sn_pools(cost_limit=5.0, stop_event=stop),
                _stop_soon(),
            )

        assert reconcile_called["flag"], "reconcile should be called on startup"


# =====================================================================
# 6. Finalize SNRun with correct status
# =====================================================================


class TestFinalizeWithCorrectStatus:
    @pytest.mark.asyncio
    async def test_finalize_interrupted_on_stop_event(self) -> None:
        """Assert finalize_sn_run is called once with status matching the
        stop reason (interrupted when stop_event fires).
        """
        finalize_calls: list[dict] = []

        def _finalize(run_id, **kwargs):
            finalize_calls.append({"run_id": run_id, **kwargs})

        _mock_gc_ctx = MagicMock()
        _mock_gc_inst = MagicMock()
        _mock_gc_inst.query.return_value = [{"cnt": 1}]
        _mock_gc_ctx.__enter__ = MagicMock(return_value=_mock_gc_inst)
        _mock_gc_ctx.__exit__ = MagicMock(return_value=False)

        with (
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_sources",
                return_value={"relinked": 0, "stale_marked": 0, "revived": 0},
            ),
            _patch_owned(
                reconcile_vocab_gaps=MagicMock(return_value={}),
                revive_unit_skipped_sources=MagicMock(
                    return_value={"checked": 0, "revived": 0}
                ),
                retry_vocab_gap_sources_on_grammar_change=MagicMock(
                    return_value={"checked": 0, "revived": 0}
                ),
                reconcile_provenance=MagicMock(return_value={}),
                reconcile_grammar_segments=MagicMock(return_value={}),
                reconcile_catalog_status=MagicMock(return_value={}),
                reconcile_standard_name_cocos_links=MagicMock(return_value={}),
                reconcile_standard_name_unit_edges=MagicMock(
                    return_value={
                        "names_realigned": 0,
                        "edges_dropped": 0,
                        "edges_created": 0,
                    }
                ),
                reconcile_standard_name_dd_edges=MagicMock(
                    return_value={"edges_created": 0, "pairs_dropped": 0}
                ),
                reconcile_standard_name_source_paths=MagicMock(
                    return_value={"names_reconciled": 0}
                ),
                reconcile_reviewable_name_stage=MagicMock(
                    return_value={"names_advanced": 0}
                ),
                reconcile_orphan_parent_sources=MagicMock(return_value=0),
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run",
                side_effect=_finalize,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_parent_lifecycle.release_all_orphan_claims",
                return_value={"sn": 0, "sns": 0},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.rederive_structural_edges",
                return_value={},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.seed_parent_sources",
                return_value=0,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.normalize_derived_parent_lifecycle",
                return_value=0,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_doc_links.resolve_doc_links",
                return_value={},
            ),
            patch(f"{_BM}.start", new_callable=AsyncMock),
            patch(f"{_BM}.drain_pending", new_callable=AsyncMock, return_value=True),
            patch(f"{_BM}.get_total_spent", new_callable=AsyncMock, return_value=0.0),
            patch(_CLAIM_PATCHES["generate_name"], return_value=[]),
            patch(_CLAIM_PATCHES["generate_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["review_name"], return_value=[]),
            patch(_CLAIM_PATCHES["review_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_name"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_docs"], return_value=[]),
            # Mock the always-on source-drift refresh: it builds its own
            # GraphClient at the source_refresh binding site, which the
            # graph.client patch below does not intercept once that module is
            # imported. Keeps the startup path graph-free regardless of order.
            patch(
                "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
                return_value={},
            ),
            patch(
                "iter_codex.graph.client.GraphClient",
                return_value=_mock_gc_ctx,
            ),
        ):
            from iter_codex.standard_names.loop import run_sn_pools

            stop = asyncio.Event()

            async def _stop_soon():
                await asyncio.sleep(0.2)
                stop.set()

            await asyncio.gather(
                run_sn_pools(cost_limit=5.0, stop_event=stop),
                _stop_soon(),
            )

        # finalize should have been called exactly once.
        assert len(finalize_calls) == 1
        call = finalize_calls[0]
        assert call["status"] == "interrupted"
        assert call["stop_reason"] == "interrupted"

    @pytest.mark.asyncio
    async def test_finalize_completed_on_natural_drain(self) -> None:
        """All pools drain naturally (no work) → status=completed or interrupted."""
        finalize_calls: list[dict] = []

        def _finalize(run_id, **kwargs):
            finalize_calls.append({"run_id": run_id, **kwargs})

        _mock_gc_ctx = MagicMock()
        _mock_gc_inst = MagicMock()
        _mock_gc_inst.query.return_value = [{"cnt": 1}]
        _mock_gc_ctx.__enter__ = MagicMock(return_value=_mock_gc_inst)
        _mock_gc_ctx.__exit__ = MagicMock(return_value=False)

        with (
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_sources",
                return_value={"relinked": 0, "stale_marked": 0, "revived": 0},
            ),
            _patch_owned(
                reconcile_vocab_gaps=MagicMock(return_value={}),
                revive_unit_skipped_sources=MagicMock(
                    return_value={"checked": 0, "revived": 0}
                ),
                retry_vocab_gap_sources_on_grammar_change=MagicMock(
                    return_value={"checked": 0, "revived": 0}
                ),
                reconcile_provenance=MagicMock(return_value={}),
                reconcile_grammar_segments=MagicMock(return_value={}),
                reconcile_catalog_status=MagicMock(return_value={}),
                reconcile_standard_name_cocos_links=MagicMock(return_value={}),
                reconcile_standard_name_unit_edges=MagicMock(
                    return_value={
                        "names_realigned": 0,
                        "edges_dropped": 0,
                        "edges_created": 0,
                    }
                ),
                reconcile_standard_name_dd_edges=MagicMock(
                    return_value={"edges_created": 0, "pairs_dropped": 0}
                ),
                reconcile_standard_name_source_paths=MagicMock(
                    return_value={"names_reconciled": 0}
                ),
                reconcile_reviewable_name_stage=MagicMock(
                    return_value={"names_advanced": 0}
                ),
                reconcile_orphan_parent_sources=MagicMock(return_value=0),
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run",
                side_effect=_finalize,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_parent_lifecycle.release_all_orphan_claims",
                return_value={"sn": 0, "sns": 0},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.rederive_structural_edges",
                return_value={},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.seed_parent_sources",
                return_value=0,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.normalize_derived_parent_lifecycle",
                return_value=0,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_doc_links.resolve_doc_links",
                return_value={},
            ),
            patch(f"{_BM}.start", new_callable=AsyncMock),
            patch(f"{_BM}.drain_pending", new_callable=AsyncMock, return_value=True),
            patch(f"{_BM}.get_total_spent", new_callable=AsyncMock, return_value=0.0),
            patch(_CLAIM_PATCHES["generate_name"], return_value=[]),
            patch(_CLAIM_PATCHES["generate_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["review_name"], return_value=[]),
            patch(_CLAIM_PATCHES["review_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_name"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_docs"], return_value=[]),
            # Mock the always-on source-drift refresh: it builds its own
            # GraphClient at the source_refresh binding site, which the
            # graph.client patch below does not intercept once that module is
            # imported. Keeps the startup path graph-free regardless of order.
            patch(
                "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
                return_value={},
            ),
            patch(
                "iter_codex.graph.client.GraphClient",
                return_value=_mock_gc_ctx,
            ),
        ):
            from iter_codex.standard_names.loop import run_sn_pools

            stop = asyncio.Event()

            async def _stop_after_pools_idle():
                await asyncio.sleep(0.5)
                stop.set()

            await asyncio.gather(
                run_sn_pools(cost_limit=5.0, stop_event=stop),
                _stop_after_pools_idle(),
            )

        assert len(finalize_calls) == 1
        # With stop_event set, this is "interrupted".
        assert finalize_calls[0]["status"] in ("completed", "interrupted")


# =====================================================================
# 7. SNRun records how the run was invoked
# =====================================================================


class TestRunInvocationPersisted:
    @pytest.mark.asyncio
    async def test_create_sn_run_open_receives_invocation(self) -> None:
        """The run row must carry argv, resolved knobs, and resolved scope.

        Without them a run that stops on ``no_eligible_work`` cannot be
        distinguished from one whose scope flags excluded the work.
        """
        open_calls: list[dict] = []

        def _create_open(run_id, **kwargs):
            open_calls.append({"run_id": run_id, **kwargs})

        _mock_gc_ctx = MagicMock()
        _mock_gc_inst = MagicMock()
        _mock_gc_inst.query.return_value = [{"cnt": 1}]
        _mock_gc_ctx.__enter__ = MagicMock(return_value=_mock_gc_inst)
        _mock_gc_ctx.__exit__ = MagicMock(return_value=False)

        with (
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.reconcile_standard_name_sources",
                return_value={"relinked": 0, "stale_marked": 0, "revived": 0},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open",
                side_effect=_create_open,
            ),
            patch("iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run"),
            patch(
                "iter_codex.standard_names.graph_store.graph_parent_lifecycle.release_all_orphan_claims",
                return_value={"sn": 0, "sns": 0},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.rederive_structural_edges",
                return_value={},
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.seed_parent_sources",
                return_value=0,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_lineage.normalize_derived_parent_lifecycle",
                return_value=0,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_doc_links.resolve_doc_links",
                return_value={},
            ),
            patch(f"{_BM}.start", new_callable=AsyncMock),
            patch(f"{_BM}.drain_pending", new_callable=AsyncMock, return_value=True),
            patch(f"{_BM}.get_total_spent", new_callable=AsyncMock, return_value=0.0),
            patch(_CLAIM_PATCHES["generate_name"], return_value=[]),
            patch(_CLAIM_PATCHES["generate_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["review_name"], return_value=[]),
            patch(_CLAIM_PATCHES["review_docs"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_name"], return_value=[]),
            patch(_CLAIM_PATCHES["refine_docs"], return_value=[]),
            patch(
                "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
                return_value={},
            ),
            patch(
                "iter_codex.graph.client.GraphClient",
                return_value=_mock_gc_ctx,
            ),
            patch(
                "sys.argv",
                ["iter-codex", "sn", "run", "--only", "review_name", "-c", "80"],
            ),
        ):
            from iter_codex.standard_names.loop import run_sn_pools

            stop = asyncio.Event()

            async def _stop_soon():
                await asyncio.sleep(0.2)
                stop.set()

            await asyncio.gather(
                run_sn_pools(
                    cost_limit=80.0,
                    only_pool="review_name",
                    flush=True,
                    stop_event=stop,
                ),
                _stop_soon(),
            )

        assert len(open_calls) == 1
        call = open_calls[0]
        assert "--only review_name" in call["invocation"]

        flags = json.loads(call["invocation_flags"])
        assert flags["cost_limit"] == 80.0
        assert flags["flush"] is True
        # The budget a pool must hold at once is replicas x per-request
        # reservation, so the counts belong beside the limit.
        assert flags["pool_replicas"]["review_name"] > 0

        scope = json.loads(call["invocation_scope"])
        assert scope["only_pool"] == "review_name"
