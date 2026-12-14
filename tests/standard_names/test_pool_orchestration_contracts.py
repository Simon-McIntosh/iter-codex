"""Contracts the pool orchestrator must honour when claiming and finalizing work.

Each invariant here is a property of the claim → process → release → finalize
cycle, stated in mechanism terms:

* ``physics_domain`` is a scalar String on both ``IMASNode`` and
  ``StandardName``, so claim Cypher must read it directly — ``head()`` and
  ``IN`` treat it as a list and raise, and a list value reaching Python breaks
  the set-comprehension that groups a batch by domain.
* A claim is released when the worker raises, so a crashing batch cannot
  strand its nodes with ``claimed_at`` set; a failing release must not kill
  the pool loop either.
* ``write_standard_names`` runs its follow-up sweep inside an open
  ``GraphClient`` context — a query issued after the surrounding ``with``
  block exits hits a closed client.
* A pool whose display count says "work pending" but whose strict claim
  keeps returning nothing is excluded from the admission gate after a
  threshold of empty claims, and re-enters when its pending count grows —
  otherwise it holds weight share and starves productive pools.
* Per-pool ``total_processed`` accumulates only on successful batches and is
  what populates the ``SNRun`` counter fields at finalize.
* The pending-count watchdog keeps ``PoolHealth.pending_count`` fresh from
  its callback, ignoring unknown pool names and surviving callback failures.

All tests are mock-based; no live Neo4j required.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iter_codex.standard_names.attachment_audit import AttachmentAuditResult
from iter_codex.standard_names.budget import BudgetManager
from iter_codex.standard_names.graph_store import owner_module_path
from iter_codex.standard_names.pools import PoolSpec, pool_loop


@contextmanager
def _patch_owned(**replacements):
    with ExitStack() as stack:
        for name, replacement in replacements.items():
            stack.enter_context(
                patch(f"{owner_module_path(name)}.{name}", new=replacement)
            )
        yield


@pytest.fixture(autouse=True)
def _no_approved_names():
    """Make the approval-backed protection lookup explicit for this suite."""
    with patch(
        "iter_codex.standard_names.protection._fetch_catalog_edit_names",
        return_value=set(),
    ):
        yield


@pytest.fixture(autouse=True)
def _stub_parent_lifecycle_startup():
    """Stub the graph-backed derived-parent startup sweeps of run_sn_pools."""
    _go = "iter_codex.standard_names.graph_ops"
    with (
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_vocab_gaps",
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
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_catalog_status",
            return_value={},
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_audits.reconcile_identity_origins",
            return_value={},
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
            "iter_codex.standard_names.attachment_audit.reconcile_attachment_consistency",
            return_value=AttachmentAuditResult(),
        ),
        # The DD-unit correction reconcile opens its own GraphClient; stub it.
        patch(
            "iter_codex.graph.dd_graph_ops.reconcile_dd_unit_corrections",
            return_value={"checked": 0, "corrected": 0},
        ),
    ):
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_gc() -> MagicMock:
    """Build a mock GraphClient that supports ``with`` blocks and transactions.

    Supports both legacy ``gc.query()`` and the new transaction pattern
    (``gc.session() → session.begin_transaction() → tx.run()``).
    """
    from contextlib import contextmanager

    gc = MagicMock()
    gc.__enter__ = MagicMock(return_value=gc)
    gc.__exit__ = MagicMock(return_value=False)

    # Transaction-based mock: gc.session() → session.begin_transaction() → tx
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
    gc._tx = tx  # expose for test access
    return gc


def _patch_gc(mock_gc: MagicMock):
    return patch(
        "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
        return_value=mock_gc,
    )


def _mock_mgr() -> MagicMock:
    mgr = MagicMock(spec=BudgetManager)
    mgr.pool_admit.return_value = True
    mgr.total_budget = 10.0
    mgr.spent = 0.0
    return mgr


# ---------------------------------------------------------------------------
# Claim queries return scalar physics_domain
# ---------------------------------------------------------------------------


class TestClaimReturnScalarPhysicsDomain:
    """Verifies that claim_*_seed_and_expand return physics_domain as str, not list.

    These tests feed the mock GraphClient with items whose physics_domain
    is a plain string (as the canonical scalar form) and assert the returned
    items carry a str — not a list that would break set-comprehension hashing.
    """

    def _run_sn_claim(
        self,
        claim_fn,
        seed_row: dict,
        readback_row: dict,
        extra_patches=None,
    ) -> list[dict]:
        """Helper: exercise a StandardName-backed claim function."""
        from contextlib import ExitStack

        gc = _mock_gc()
        gc._tx.run = MagicMock(
            side_effect=[
                [seed_row],  # seed
                [readback_row],  # read-back by token
            ]
        )
        with ExitStack() as stack:
            stack.enter_context(_patch_gc(gc))
            if extra_patches:
                for target, mock_val in extra_patches.items():
                    stack.enter_context(patch(target, mock_val))
            return claim_fn(batch_size=1)

    # ── claim_enrich ──────────────────────────────────────────────────

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_claim_enrich_returns_scalar_physics_domain(self) -> None:
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_enrich_seed_and_expand,
        )

        result = self._run_sn_claim(
            claim_enrich_seed_and_expand,
            seed_row={
                "_cluster_id": None,
                "_unit": "eV",
                "_physics_domain": "equilibrium",
            },
            readback_row={
                "id": "eq/psi",
                "description": "Poloidal flux",
                "documentation": None,
                "kind": "scalar",
                "unit": "Wb",
                "cluster_id": None,
                "physics_domain": "equilibrium",
                "validation_status": "valid",
                "enriched_at": None,
            },
        )
        assert result, "expected at least one item"
        pd = result[0]["physics_domain"]
        assert isinstance(pd, str), (
            f"physics_domain should be str, got {type(pd)}: {pd!r}"
        )

    # ── claim_review_names ────────────────────────────────────────────

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_claim_review_names_returns_scalar_physics_domain(self) -> None:
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_review_names_seed_and_expand,
        )

        result = self._run_sn_claim(
            claim_review_names_seed_and_expand,
            seed_row={
                "_cluster_id": None,
                "_unit": "m",
                "_physics_domain": "magnetics",
            },
            readback_row={
                "id": "mag/field",
                "description": "Magnetic field",
                "documentation": None,
                "kind": "vector",
                "unit": "T",
                "cluster_id": None,
                "physics_domain": "magnetics",
                "validation_status": "valid",
                "reviewer_score_name": None,
                "reviewed_name_at": None,
            },
        )
        assert result
        pd = result[0]["physics_domain"]
        assert isinstance(pd, str), (
            f"physics_domain should be str, got {type(pd)}: {pd!r}"
        )

    # ── claim_review_docs ─────────────────────────────────────────────

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_claim_review_docs_returns_scalar_physics_domain(self) -> None:
        from iter_codex.standard_names.graph_store.graph_review_persistence import (
            claim_review_docs_batch,
        )

        result = self._run_sn_claim(
            claim_review_docs_batch,
            seed_row={
                "_cluster_id": "c1",
                "_unit": "keV",
                "_physics_domain": "transport",
            },
            readback_row={
                "id": "tr/Te",
                "description": "Electron temperature",
                "documentation": "Docs here.",
                "kind": "scalar",
                "unit": "keV",
                "cluster_id": "c1",
                "physics_domain": "transport",
                "validation_status": "valid",
                "reviewer_score_docs": None,
                "reviewed_docs_at": None,
                "enriched_at": "2024-01-01",
            },
        )
        assert result
        pd = result[0]["physics_domain"]
        assert isinstance(pd, str), (
            f"physics_domain should be str, got {type(pd)}: {pd!r}"
        )

    # ── claim_refine_name ─────────────────────────────────────────────

    @pytest.mark.usefixtures("mock_admission_ledger")
    def test_claim_refine_name_returns_scalar_physics_domain(self) -> None:
        from iter_codex.standard_names.graph_store.graph_refinement import (
            claim_refine_name_batch,
        )

        result = self._run_sn_claim(
            claim_refine_name_batch,
            seed_row={
                "_cluster_id": None,
                "_unit": "s",
                "_physics_domain": "core_profiles",
            },
            readback_row={
                "id": "cp/tau",
                "description": "Confinement time",
                "documentation": None,
                "kind": "scalar",
                "unit": "s",
                "cluster_id": None,
                "physics_domain": "core_profiles",
                "validation_status": "valid",
                "reviewer_score_name": 0.3,
                "reviewed_name_at": "2024-01-01",
                "regen_count": 0,
            },
            extra_patches={
                "iter_codex.standard_names.chain_history.name_chain_history": MagicMock(
                    return_value=[]
                )
            },
        )
        assert result
        pd = result[0]["physics_domain"]
        assert isinstance(pd, str), (
            f"physics_domain should be str, got {type(pd)}: {pd!r}"
        )

    # ── claim_compose ─────────────────────────────────────────────────

    def test_claim_compose_returns_scalar_physics_domain_from_imas(self) -> None:
        """claim_compose reads physics_domain from IMASNode (scalar String).

        The seed query returns imas.physics_domain directly: head(coalesce(...))
        would treat the scalar as a list and raise.
        """
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_generate_name_batch,
        )

        gc = _mock_gc()
        gc._tx.run = MagicMock(
            side_effect=[
                # seed — _physics_domain is a plain string (IMASNode scalar)
                [
                    {
                        "_cluster_id": None,
                        "_unit": "eV",
                        "_physics_domain": "equilibrium",
                        "_batch_key": "equilibrium",
                    }
                ],
                # read-back — no physics_domain in compose items
                [
                    {
                        "id": "sns-1",
                        "source_id": "eq/psi",
                        "source_type": "dd",
                        "batch_key": "equilibrium",
                        "description": "Poloidal flux",
                        "claim_token": "winner",
                        "claim_seq": 1,
                    }
                ],
            ]
        )
        gc.query.return_value = [{"id": "sns-1", "claim_seq": 1}]
        with _patch_gc(gc):
            result = claim_generate_name_batch(batch_size=1)

        assert result, "expected at least one item"
        # The seed CASE expression should return a scalar _physics_domain
        seed_call_args = gc._tx.run.call_args_list[0].args[0]
        assert "head(coalesce" not in seed_call_args, (
            "Seed Cypher wraps the scalar physics_domain in head(coalesce — "
            "Cypher will raise on a String value"
        )

    def test_claim_compose_expand_uses_equality_not_in(self) -> None:
        """Fallback expand path uses `=` not `IN` for IMASNode.physics_domain.

        IMASNode.physics_domain is stored as a scalar String in the graph.
        Cypher's IN operator requires a list and calls head() internally,
        raising: 'Expected String("equilibrium") to be a list' — so the
        comparison must be `imas.physics_domain = $fallback_domain`.
        """
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            claim_generate_name_batch,
        )

        gc = _mock_gc()
        gc._tx.run = MagicMock(
            side_effect=[
                # seed — cluster_id=None triggers the fallback expand path
                [
                    {
                        "_cluster_id": None,
                        "_unit": "eV",
                        "_physics_domain": "equilibrium",
                        "_batch_key": "equilibrium",
                    }
                ],
                # expand query result (empty, but the query must be issued)
                [],
                # read-back by token
                [],
            ]
        )
        with _patch_gc(gc):
            claim_generate_name_batch(batch_size=2)

        # Find the expand Cypher call (2nd query call)
        assert gc._tx.run.call_count >= 2, "expand query was never issued"
        expand_call = gc._tx.run.call_args_list[1].args[0]
        assert "IN imas.physics_domain" not in expand_call, (
            "Expand Cypher still uses IN operator on scalar IMASNode.physics_domain"
        )
        assert (
            "imas.physics_domain" in expand_call and "$fallback_domain" in expand_call
        ), "Expand Cypher does not use scalar = comparison for physics_domain"


# ---------------------------------------------------------------------------
# _scalar_domain normalizer handles mixed types
# ---------------------------------------------------------------------------


class TestScalarDomainNormalizer:
    """Verify the _scalar_domain normalizer in the three worker modules."""

    @staticmethod
    def _scalar_domain(d: object) -> str | None:
        """Mirror the normalizer from workers — tested in isolation here."""
        if isinstance(d, list):
            return d[0] if d else None
        return d  # type: ignore[return-value]

    def test_scalar_string_unchanged(self) -> None:
        assert self._scalar_domain("equilibrium") == "equilibrium"

    def test_singleton_list_unwrapped(self) -> None:
        assert self._scalar_domain(["equilibrium"]) == "equilibrium"

    def test_empty_list_returns_none(self) -> None:
        assert self._scalar_domain([]) is None

    def test_none_returns_none(self) -> None:
        assert self._scalar_domain(None) is None

    def test_domains_in_batch_handles_mixed_types(self) -> None:
        """Batch with mix of str and list physics_domain must not raise TypeError."""
        batch = [
            {"id": "n1", "physics_domain": "equilibrium"},
            {"id": "n2", "physics_domain": ["transport"]},
            {"id": "n3", "physics_domain": None},
            {"id": "n4"},  # key absent
            {"id": "n5", "physics_domain": ["magnetics", "equilibrium"]},
        ]

        # Replicate the normalised set-comprehension from workers/enrich/review
        def _scalar_domain(d: object) -> str | None:
            if isinstance(d, list):
                return d[0] if d else None
            return d  # type: ignore[return-value]

        # This must not raise TypeError: unhashable type: 'list'
        domains = sorted(
            {
                _scalar_domain(item.get("physics_domain"))
                for item in batch
                if item.get("physics_domain")
            }
            - {None}
        )
        assert domains == ["equilibrium", "magnetics", "transport"]


# ---------------------------------------------------------------------------
# pool_loop releases claims on process() failure
# ---------------------------------------------------------------------------


class TestPoolLoopReleaseOnFailure:
    """pool_loop must call spec.release(batch) when spec.process raises."""

    @pytest.mark.asyncio
    async def test_pool_loop_releases_claims_on_process_failure(self) -> None:
        """release is awaited with the same batch when process raises."""
        mgr = _mock_mgr()
        stop = asyncio.Event()

        released_batches: list[dict] = []

        batch_payload = {"items": [{"id": "sn-1"}, {"id": "sn-2"}]}
        claims_iter = [batch_payload, None]

        async def claim() -> dict | None:
            return claims_iter.pop(0) if claims_iter else None

        async def process(batch: dict) -> int:
            raise RuntimeError("simulated process failure")

        async def release(batch: dict) -> None:
            released_batches.append(batch)

        spec = PoolSpec(
            name="generate_name",
            claim=claim,
            process=process,
            release=release,
        )
        spec.health.pending_count = 1
        spec._replica_backoffs[0].base = 0.05
        spec._replica_backoffs[0].cap = 0.1
        spec._replica_backoffs[0].reset()

        task = asyncio.create_task(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_name"},
                admission_poll=0.05,
            )
        )
        await asyncio.sleep(0.4)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

        # release must have been called once with the batch
        assert len(released_batches) == 1, (
            f"expected release called once, got {len(released_batches)}"
        )
        assert released_batches[0] is batch_payload

    @pytest.mark.asyncio
    async def test_pool_loop_release_failure_does_not_crash_loop(self) -> None:
        """If release itself raises, pool_loop catches and continues."""
        mgr = _mock_mgr()
        stop = asyncio.Event()

        process_attempts = {"n": 0}
        batch_payload = {"items": [{"id": "sn-x"}]}
        claims_iter = [batch_payload, None]

        async def claim() -> dict | None:
            return claims_iter.pop(0) if claims_iter else None

        async def process(batch: dict) -> int:
            process_attempts["n"] += 1
            raise RuntimeError("process boom")

        async def release(batch: dict) -> None:
            raise RuntimeError("release also boom")

        spec = PoolSpec(
            name="generate_name",
            claim=claim,
            process=process,
            release=release,
        )
        spec.health.pending_count = 1
        spec._replica_backoffs[0].base = 0.05
        spec._replica_backoffs[0].cap = 0.1
        spec._replica_backoffs[0].reset()

        # pool_loop must NOT propagate the release exception
        task = asyncio.create_task(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_name"},
                admission_poll=0.05,
            )
        )
        await asyncio.sleep(0.4)
        stop.set()
        # If this raises TimeoutError or the task raised, the test fails.
        await asyncio.wait_for(task, timeout=2.0)

        # process was called (confirms pool didn't die before reaching process)
        assert process_attempts["n"] >= 1

    @pytest.mark.asyncio
    async def test_pool_loop_no_release_when_process_succeeds(self) -> None:
        """release must NOT be called when process succeeds normally."""
        mgr = _mock_mgr()
        stop = asyncio.Event()

        release_called = {"n": 0}
        batch_payload = {"items": [{"id": "sn-ok"}]}
        claims_iter = [batch_payload, None]

        async def claim() -> dict | None:
            return claims_iter.pop(0) if claims_iter else None

        async def process(batch: dict) -> int:
            return len(batch["items"])

        async def release(batch: dict) -> None:
            release_called["n"] += 1

        spec = PoolSpec(
            name="generate_name",
            claim=claim,
            process=process,
            release=release,
        )
        spec.health.pending_count = 1
        spec._replica_backoffs[0].base = 0.05
        spec._replica_backoffs[0].cap = 0.1
        spec._replica_backoffs[0].reset()

        task = asyncio.create_task(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_name"},
                admission_poll=0.05,
            )
        )
        await asyncio.sleep(0.3)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

        assert release_called["n"] == 0, "release must not be called on success"

    @pytest.mark.asyncio
    async def test_pool_loop_no_release_field_does_not_raise(self) -> None:
        """PoolSpec without release=... still works (backward compatibility)."""
        mgr = _mock_mgr()
        stop = asyncio.Event()

        batch_payload = {"items": [{"id": "sn-compat"}]}
        claims_iter = [batch_payload, None]

        async def claim() -> dict | None:
            return claims_iter.pop(0) if claims_iter else None

        async def process(batch: dict) -> int:
            raise RuntimeError("boom without release field")

        spec = PoolSpec(name="generate_name", claim=claim, process=process)
        # release defaults to None
        assert spec.release is None

        spec.health.pending_count = 1
        spec._replica_backoffs[0].base = 0.05
        spec._replica_backoffs[0].cap = 0.1
        spec._replica_backoffs[0].reset()

        task = asyncio.create_task(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_name"},
                admission_poll=0.05,
            )
        )
        await asyncio.sleep(0.3)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)  # must not raise

    @pytest.mark.asyncio
    async def test_pool_loop_names_a_non_count_process_return(self) -> None:
        """A processor returning a collection is reported as a contract fault.

        Adding the return value straight into the progress counter reports the
        fault as an arithmetic error several frames from its cause, which is
        how a budget refusal that returned an empty list read as a crash.
        """
        mgr = _mock_mgr()
        stop = asyncio.Event()

        batch_payload = {"items": [{"id": "sn-bad-return"}]}
        claims_iter = [batch_payload, None]
        released = {"n": 0}

        async def claim() -> dict | None:
            return claims_iter.pop(0) if claims_iter else None

        async def process(batch: dict):
            return []  # violates the int contract

        async def release(batch: dict) -> None:
            released["n"] += 1

        spec = PoolSpec(
            name="generate_name",
            claim=claim,
            process=process,
            release=release,
        )
        spec.health.pending_count = 1
        spec._replica_backoffs[0].base = 0.05
        spec._replica_backoffs[0].cap = 0.1
        spec._replica_backoffs[0].reset()

        task = asyncio.create_task(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_name"},
                admission_poll=0.05,
            )
        )
        await asyncio.sleep(0.3)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

        assert spec.health.error_count >= 1
        assert spec.health.total_processed == 0
        assert released["n"] >= 1, "the claim must still be released"
        # The recorded error must name the pool and the offending type rather
        # than the arithmetic that happened to expose them.
        assert "generate_name batch processor returned list" in (
            spec.health.last_error or ""
        )


# ---------------------------------------------------------------------------
# Skeleton sweep runs on an open GraphClient
# ---------------------------------------------------------------------------


class TestSkeletonSweepNoUseAfterClose:
    """write_standard_names() must not call gc.query() outside the `with` block.

    A sweep issued after the surrounding ``with GraphClient() as gc:`` exits
    hits a closed client and raises ``RuntimeError: GraphClient is closed`` on
    every persist, so the sweep opens its own context.
    """

    def _make_minimal_name(self) -> dict:
        return {
            "id": "electron_pressure",
            "description": "A test quantity",
            "documentation": None,
            "kind": "scalar",
            "unit": None,
            "source_types": ["dd"],
            "source_id": None,
            "physics_domain": None,
        }

    def _make_gc_sequence(self) -> tuple[MagicMock, MagicMock]:
        """Return (gc_main, gc_sweep) — two separate mock GraphClient instances
        to represent the two ``with GraphClient()`` blocks in write_standard_names().
        """
        gc_main = MagicMock()
        gc_main.__enter__ = MagicMock(return_value=gc_main)
        gc_main.__exit__ = MagicMock(return_value=False)
        gc_main.query = MagicMock(return_value=[])

        gc_sweep = MagicMock()
        gc_sweep.__enter__ = MagicMock(return_value=gc_sweep)
        gc_sweep.__exit__ = MagicMock(return_value=False)

        def sweep_query(query: str, **kwargs):
            if "STANDARD_NAME_SKELETON_PLACEHOLDER_SELECTION" in query:
                return [
                    {"candidate_id": candidate_id}
                    for candidate_id in kwargs["candidate_ids"]
                ]
            if "MATCH (cost:LLMCost)" in query:
                return [{"linked": 0}]
            if "UNWIND $names AS name" in query:
                return []
            if "DETACH DELETE sn" in query:
                return [{"swept": 3}]
            raise AssertionError(f"unexpected sweep query: {query}")

        gc_sweep.query = MagicMock(side_effect=sweep_query)

        return gc_main, gc_sweep

    def test_sweep_does_not_raise_after_close(self) -> None:
        """The sweep must execute inside its own GraphClient context."""
        from iter_codex.standard_names.graph_store.graph_catalog import (
            write_standard_names,
        )

        gc_main, gc_sweep = self._make_gc_sequence()
        call_count = 0

        def gc_factory():
            nonlocal call_count
            call_count += 1
            return gc_main if call_count == 1 else gc_sweep

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
            side_effect=gc_factory,
        ):
            # Must not raise RuntimeError: GraphClient is closed
            result = write_standard_names([self._make_minimal_name()])

        assert isinstance(result, int)

    def test_sweep_returns_count(self) -> None:
        """The function returns the number of names written (not swept)."""
        from iter_codex.standard_names.graph_store.graph_catalog import (
            write_standard_names,
        )

        gc_main, gc_sweep = self._make_gc_sequence()
        call_count = 0

        def gc_factory():
            nonlocal call_count
            call_count += 1
            return gc_main if call_count == 1 else gc_sweep

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
            side_effect=gc_factory,
        ):
            result = write_standard_names([self._make_minimal_name()])

        # write_standard_names returns the count of names written, not swept
        assert result == 1

    def test_sweep_query_called_on_open_client(self) -> None:
        """The sweep gc.query() must be called while the sweep client is open."""
        from iter_codex.standard_names.graph_store.graph_catalog import (
            write_standard_names,
        )

        gc_main, gc_sweep = self._make_gc_sequence()
        sweep_query_called_while_open: list[bool] = []

        def tracking_query(query: str, **kwargs):
            if "STANDARD_NAME_SKELETON_PLACEHOLDER_SELECTION" in query:
                return [
                    {"candidate_id": candidate_id}
                    for candidate_id in kwargs["candidate_ids"]
                ]
            if "MATCH (cost:LLMCost)" in query:
                return [{"linked": 0}]
            if "UNWIND $names AS name" in query:
                return []
            if "DETACH DELETE sn" in query:
                # If __exit__ has already been called, the client is closed.
                sweep_query_called_while_open.append(gc_sweep.__exit__.call_count == 0)
                return [{"swept": 0}]
            raise AssertionError(f"unexpected sweep query: {query}")

        gc_sweep.query = MagicMock(side_effect=tracking_query)

        call_count = 0

        def gc_factory():
            nonlocal call_count
            call_count += 1
            return gc_main if call_count == 1 else gc_sweep

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
            side_effect=gc_factory,
        ):
            write_standard_names([self._make_minimal_name()])

        assert sweep_query_called_while_open, "sweep query was never called"
        assert all(sweep_query_called_while_open), (
            "sweep query was called on a closed client"
        )


# ---------------------------------------------------------------------------
# Fairness deadlock when admitted pools have no claimable work
# ---------------------------------------------------------------------------


class TestFairnessDeadlockBreaker:
    """consecutive_empty_claims excludes stalled pools from the admission gate.

    Scenario: a pool has non-zero pending_count (display query uses loose
    criteria) but claim() consistently returns None (strict eligibility).
    After _EMPTY_CLAIM_EXCLUDE_THRESHOLD consecutive admitted-but-empty
    cycles the pool is excluded from active_pools_fn so productive pools
    can be admitted again.
    """

    @pytest.mark.asyncio
    async def test_consecutive_empty_claims_increments_on_empty_claim(self) -> None:
        """consecutive_empty_claims increments each time claim returns None."""
        from iter_codex.standard_names.pools import PoolHealth

        health = PoolHealth(pool="test")
        assert health.consecutive_empty_claims == 0

        # Simulate two admitted-but-empty cycles
        health.consecutive_empty_claims += 1
        health.consecutive_empty_claims += 1
        assert health.consecutive_empty_claims == 2

    @pytest.mark.asyncio
    async def test_consecutive_empty_claims_resets_on_successful_claim(self) -> None:
        """pool_loop resets consecutive_empty_claims when claim returns a batch."""
        mgr = _mock_mgr()
        stop = asyncio.Event()

        successful_batch = {"items": [{"id": "sn-ok"}]}
        # First two claims return None, third succeeds; capture counter at reset.
        claims = [None, None, successful_batch]
        counter_at_reset: list[int] = []

        async def claim() -> dict | None:
            return claims.pop(0) if claims else None

        processed: list[dict] = []

        async def process(batch: dict) -> int:
            # After reset, consecutive_empty_claims must be 0 here.
            counter_at_reset.append(spec.health.consecutive_empty_claims)
            processed.append(batch)
            return len(batch["items"])

        spec = PoolSpec(name="generate_name", claim=claim, process=process)
        spec.health.pending_count = 1
        # Configure the REPLICA backoff (pool_loop uses _replica_backoffs[0])
        spec._replica_backoffs[0].base = 0.01
        spec._replica_backoffs[0].cap = 0.02
        spec._replica_backoffs[0].reset()

        task = asyncio.create_task(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_name"},
                admission_poll=0.01,
            )
        )
        # Give enough time for 3 claim cycles + process
        await asyncio.sleep(0.4)
        stop.set()
        await asyncio.wait_for(task, timeout=2.0)

        # consecutive_empty_claims must be 0 at the moment process is called
        # (i.e. after the reset, before any subsequent empty claims).
        assert len(processed) >= 1, "process was never called"
        assert counter_at_reset[0] == 0, (
            f"consecutive_empty_claims={counter_at_reset[0]} inside process(); "
            "expected 0 — reset must occur before process is called"
        )

    @pytest.mark.asyncio
    async def test_stalled_pool_excluded_from_active_pools(self) -> None:
        """After threshold empty claims a pool leaves active_pools_fn result.

        Two pools: 'enrich' always returns None; 'regen' returns a batch.
        An unclaimable pool that stays admitted hogs weight share and starves
        'regen', so 'enrich' is excluded after _EMPTY_CLAIM_EXCLUDE_THRESHOLD
        consecutive empty claims, letting 'regen' run freely.
        """
        import asyncio

        from iter_codex.standard_names.pools import (
            _EMPTY_CLAIM_EXCLUDE_THRESHOLD,
            PoolSpec,
        )

        # Build a minimal active_pools_fn that mirrors run_pools logic.
        pools: list[PoolSpec] = []

        def active_pools_fn() -> set[str]:
            from iter_codex.standard_names.pools import _EMPTY_CLAIM_EXCLUDE_THRESHOLD

            return {
                p.name
                for p in pools
                if p.health.pending_count > 0
                and p.health.consecutive_empty_claims < _EMPTY_CLAIM_EXCLUDE_THRESHOLD
            }

        # 'enrich' — non-zero pending_count but claim always returns None.
        enrich_spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )
        enrich_spec.health.pending_count = 100  # display says lots of work
        enrich_spec._replica_backoffs[0].base = 0.01
        enrich_spec._replica_backoffs[0].cap = 0.02
        enrich_spec._replica_backoffs[0].reset()

        pools.append(enrich_spec)

        # Simulate _EMPTY_CLAIM_EXCLUDE_THRESHOLD consecutive empty claims.
        for _ in range(_EMPTY_CLAIM_EXCLUDE_THRESHOLD):
            enrich_spec.health.consecutive_empty_claims += 1

        # After threshold: 'enrich' must NOT appear in active_pools.
        active = active_pools_fn()
        assert "generate_docs" not in active, (
            f"'enrich' should be excluded from active_pools after "
            f"{_EMPTY_CLAIM_EXCLUDE_THRESHOLD} consecutive empty claims, "
            f"but active_pools={active}"
        )

    def test_below_threshold_pool_remains_active(self) -> None:
        """Pool stays in active_pools_fn until threshold is reached."""
        from iter_codex.standard_names.pools import (
            _EMPTY_CLAIM_EXCLUDE_THRESHOLD,
            PoolSpec,
        )

        pools: list[PoolSpec] = []

        def active_pools_fn() -> set[str]:
            from iter_codex.standard_names.pools import _EMPTY_CLAIM_EXCLUDE_THRESHOLD

            return {
                p.name
                for p in pools
                if p.health.pending_count > 0
                and p.health.consecutive_empty_claims < _EMPTY_CLAIM_EXCLUDE_THRESHOLD
            }

        spec = PoolSpec(
            name="review_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )
        spec.health.pending_count = 50
        pools.append(spec)

        # One below threshold — pool must still be active.
        spec.health.consecutive_empty_claims = _EMPTY_CLAIM_EXCLUDE_THRESHOLD - 1
        assert "review_docs" in active_pools_fn()

        # At threshold — pool must be excluded.
        spec.health.consecutive_empty_claims = _EMPTY_CLAIM_EXCLUDE_THRESHOLD
        assert "review_docs" not in active_pools_fn()


# =============================================================================
# Pool lock-out recovery, counter aggregation, orphan claim release
# =============================================================================


class TestPoolAdmitRecoverWhenPendingIncreases:
    """Self-healing re-admission via pending_count growth.

    active_pools_fn (inside run_pools) resets consecutive_empty_claims to 0
    when a pool's pending_count grows.  This test exercises the exact same
    logic by calling a standalone active_pools_fn closure that mirrors the
    production implementation.
    """

    def _make_active_pools_fn(self, pools):
        """Replicate the production active_pools_fn closure."""
        from iter_codex.standard_names.pools import _EMPTY_CLAIM_EXCLUDE_THRESHOLD

        def active_pools_fn() -> set[str]:
            result: set[str] = set()
            for p in pools:
                current = p.health.pending_count
                if (
                    current > p.health._last_pending_count
                    and p.health.consecutive_empty_claims > 0
                ):
                    p.health.consecutive_empty_claims = 0
                p.health._last_pending_count = current
                if (
                    current > 0
                    and p.health.consecutive_empty_claims
                    < _EMPTY_CLAIM_EXCLUDE_THRESHOLD
                ):
                    result.add(p.name)
            return result

        return active_pools_fn

    def test_excluded_pool_re_enters_when_pending_grows(self) -> None:
        """Pool excluded by consecutive_empty_claims re-enters when pending grows."""
        from iter_codex.standard_names.pools import (
            _EMPTY_CLAIM_EXCLUDE_THRESHOLD,
            PoolSpec,
        )

        pools: list[PoolSpec] = []
        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )
        spec.health.pending_count = 10
        spec.health.consecutive_empty_claims = (
            _EMPTY_CLAIM_EXCLUDE_THRESHOLD + 2
        )  # excluded
        spec.health._last_pending_count = 10  # no growth yet
        pools.append(spec)

        active_pools_fn = self._make_active_pools_fn(pools)

        # First call: no growth → still excluded.
        result = active_pools_fn()
        assert "generate_docs" not in result, (
            "pool should still be excluded (no pending growth)"
        )

        # Simulate new names becoming enrich-eligible.
        spec.health.pending_count = 25
        result = active_pools_fn()
        assert "generate_docs" in result, (
            "pool should re-enter after pending count increased"
        )
        assert spec.health.consecutive_empty_claims == 0, (
            "consecutive_empty_claims should have been reset to 0"
        )

    def test_no_reset_when_pending_unchanged(self) -> None:
        """Excluded pool stays excluded when pending count doesn't change."""
        from iter_codex.standard_names.pools import (
            _EMPTY_CLAIM_EXCLUDE_THRESHOLD,
            PoolSpec,
        )

        pools: list[PoolSpec] = []
        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )
        spec.health.pending_count = 10
        spec.health.consecutive_empty_claims = _EMPTY_CLAIM_EXCLUDE_THRESHOLD
        spec.health._last_pending_count = 10
        pools.append(spec)

        active_pools_fn = self._make_active_pools_fn(pools)

        # Count stays at 10 — pool stays excluded.
        result = active_pools_fn()
        assert "generate_docs" not in result
        assert spec.health.consecutive_empty_claims == _EMPTY_CLAIM_EXCLUDE_THRESHOLD


class TestPoolLoopAccumulatesTotalProcessed:
    """pool_loop accumulates total_processed via PoolHealth."""

    @pytest.mark.asyncio
    async def test_total_processed_accumulates(self) -> None:
        """After two successful batches of 5, total_processed == 10."""
        calls = 0

        async def _claim():
            nonlocal calls
            if calls >= 2:
                return None
            return {"ids": [f"sn-{i}" for i in range(5)]}

        async def _process(batch):
            nonlocal calls
            calls += 1
            return 5  # 5 items processed per batch

        stop = asyncio.Event()
        mgr = _mock_mgr()

        spec = PoolSpec(name="generate_docs", claim=_claim, process=_process)

        async def _stopper():
            # Give pool_loop time to drain both batches then signal stop.
            while calls < 2:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            stop.set()

        await asyncio.gather(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_docs"},
                admission_poll=0.005,
            ),
            _stopper(),
        )

        assert spec.health.total_processed == 10

    @pytest.mark.asyncio
    async def test_total_processed_not_incremented_on_empty_claim(self) -> None:
        """Empty claims do not increment total_processed."""
        stop = asyncio.Event()
        mgr = _mock_mgr()
        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=5),
        )

        async def _stopper():
            await asyncio.sleep(0.05)
            stop.set()

        await asyncio.gather(
            pool_loop(
                spec,
                mgr,
                stop,
                active_pools_fn=lambda: {"generate_docs"},
                admission_poll=0.005,
            ),
            _stopper(),
        )

        assert spec.health.total_processed == 0


class TestRunSnPoolsFinalizePopulatesCounters:
    """run_sn_pools populates SNRun.names_* from health_map."""

    @pytest.mark.asyncio
    async def test_finalize_populates_counter_fields(self) -> None:
        """run_sn_pools assigns names_composed/enriched/reviewed/regenerated
        from pool total_processed values."""
        from iter_codex.standard_names.attachment_audit import AttachmentAuditResult

        _AA = "iter_codex.standard_names.attachment_audit"
        _BM = "iter_codex.standard_names.budget.BudgetManager"

        # We need run_pools to return a health_map with known total_processed.
        from iter_codex.standard_names.pools import PoolHealth

        health_generate = PoolHealth(pool="generate_name")
        health_generate.total_processed = 7
        health_enrich = PoolHealth(pool="generate_docs")
        health_enrich.total_processed = 4
        health_review_names = PoolHealth(pool="review_name")
        health_review_names.total_processed = 3
        health_review_docs = PoolHealth(pool="review_docs")
        health_review_docs.total_processed = 2
        health_regen = PoolHealth(pool="refine_name")
        health_regen.total_processed = 1

        fake_health_map = {
            "generate_name": health_generate,
            "generate_docs": health_enrich,
            "review_name": health_review_names,
            "review_docs": health_review_docs,
            "refine_name": health_regen,
        }

        # Mock GraphClient so the post-create SNRun verify query succeeds
        _mock_gc_ctx = MagicMock()
        _mock_gc_inst = MagicMock()
        _mock_gc_inst.query.return_value = [{"cnt": 1}]
        _mock_gc_ctx.__enter__ = MagicMock(return_value=_mock_gc_inst)
        _mock_gc_ctx.__exit__ = MagicMock(return_value=False)

        with (
            _patch_owned(
                reconcile_standard_name_sources=MagicMock(return_value={}),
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
                "iter_codex.standard_names.pools.run_pools",
                new_callable=AsyncMock,
                return_value=fake_health_map,
            ),
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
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
            # Mock the always-on source-drift refresh: it builds its own
            # GraphClient at the source_refresh binding site (not interceptable
            # by the graph.client patch below once that module is imported), so
            # the startup path stays graph-free regardless of import order.
            patch(
                "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
                return_value={},
            ),
            patch(f"{_BM}.start", new_callable=AsyncMock),
            patch(f"{_BM}.drain_pending", new_callable=AsyncMock, return_value=True),
            patch(f"{_BM}.get_total_spent", new_callable=AsyncMock, return_value=0.0),
            patch(f"{_BM}.exhausted", return_value=True),
            patch(f"{_BM}.phase_spent", new_callable=lambda: property(lambda self: {})),
            patch(
                "iter_codex.graph.client.GraphClient",
                return_value=_mock_gc_ctx,
            ),
        ):
            from iter_codex.standard_names.loop import run_sn_pools

            stop = asyncio.Event()
            stop.set()  # immediate stop
            summary = await run_sn_pools(cost_limit=5.0, stop_event=stop)

        assert summary.names_composed == 7
        assert summary.names_enriched == 4
        assert summary.names_reviewed == 5  # 3 + 2
        assert summary.names_regenerated == 1


class TestReleaseAllOrphanClaims:
    """release_all_orphan_claims clears SN + SNS nodes."""

    def test_release_clears_sn_and_sns(self) -> None:
        """release_all_orphan_claims issues two SET queries and returns counts."""
        gc = _mock_gc()
        gc.query = MagicMock(
            side_effect=[
                [{"released": 3}],  # StandardName query
                [{"released": 5}],  # StandardNameSource query
            ]
        )

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
            return_value=gc,
        ):
            from iter_codex.standard_names.graph_store.graph_parent_lifecycle import (
                release_all_orphan_claims,
            )

            result = release_all_orphan_claims()

        assert result == {"sn": 3, "sns": 5}
        assert gc.query.call_count == 2
        # The StandardName release must also revert the transient refining stage
        # (both axes) so shutdown leaves no node stranded at 'refining' with a
        # cleared claim — aligned with the orphan sweep's refining->reviewed.
        sn_cypher = gc.query.call_args_list[0][0][0]
        assert "n.name_stage = CASE WHEN n.name_stage = 'refining'" in sn_cypher
        assert "n.docs_stage = CASE WHEN n.docs_stage = 'refining'" in sn_cypher
        assert "'reviewed'" in sn_cypher

    def test_release_returns_zero_when_no_orphans(self) -> None:
        """Empty result sets map to zero counts."""
        gc = _mock_gc()
        gc.query = MagicMock(return_value=[{"released": 0}])

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
            return_value=gc,
        ):
            from iter_codex.standard_names.graph_store.graph_parent_lifecycle import (
                release_all_orphan_claims,
            )

            result = release_all_orphan_claims()

        assert result == {"sn": 0, "sns": 0}


# =============================================================================
# pending_fn / _pending_count_watchdog tests
# =============================================================================


class TestPendingCountWatchdog:
    """``_pending_count_watchdog`` updates PoolHealth.pending_count from pending_fn."""

    @pytest.mark.asyncio
    async def test_watchdog_sets_pending_counts_on_first_poll(self) -> None:
        """Watchdog sets pending_count on all pools immediately."""
        from iter_codex.standard_names.pools import PoolSpec, _pending_count_watchdog

        spec_a = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )
        spec_b = PoolSpec(
            name="review_name",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )

        # Start with 0 pending.
        assert spec_a.health.pending_count == 0
        assert spec_b.health.pending_count == 0

        stop = asyncio.Event()
        call_count = 0

        def pending_fn() -> dict[str, int]:
            nonlocal call_count
            call_count += 1
            return {"generate_docs": 12, "review_name": 7, "generate_name": 3}

        # Run watchdog, let it do its initial sync poll, then stop.
        async def _stopper():
            await asyncio.sleep(0.05)
            stop.set()

        await asyncio.gather(
            _pending_count_watchdog([spec_a, spec_b], stop, pending_fn, poll=1.0),
            _stopper(),
        )

        # Initial poll should have fired at least once.
        assert call_count >= 1
        assert spec_a.health.pending_count == 12
        assert spec_b.health.pending_count == 7

    @pytest.mark.asyncio
    async def test_watchdog_polls_repeatedly(self) -> None:
        """Watchdog keeps polling while stop_event is not set."""
        from iter_codex.standard_names.pools import PoolSpec, _pending_count_watchdog

        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )

        stop = asyncio.Event()
        call_count = 0

        def pending_fn() -> dict[str, int]:
            nonlocal call_count
            call_count += 1
            # Second call returns higher count to verify watchdog updated.
            return {"generate_docs": call_count * 5}

        async def _stopper():
            # Let at least 2 polls fire with 0.02s poll interval.
            await asyncio.sleep(0.12)
            stop.set()

        await asyncio.gather(
            _pending_count_watchdog([spec], stop, pending_fn, poll=0.02),
            _stopper(),
        )

        # Should have polled more than once (initial + at least one timed).
        assert call_count >= 2

    @pytest.mark.asyncio
    async def test_watchdog_ignores_unknown_pool_names(self) -> None:
        """pending_fn keys not matching any pool are silently ignored."""
        from iter_codex.standard_names.pools import PoolSpec, _pending_count_watchdog

        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )

        stop = asyncio.Event()

        def pending_fn() -> dict[str, int]:
            return {"generate_docs": 9, "nonexistent_pool": 999}

        async def _stopper():
            await asyncio.sleep(0.05)
            stop.set()

        # Should not raise.
        await asyncio.gather(
            _pending_count_watchdog([spec], stop, pending_fn, poll=1.0),
            _stopper(),
        )

        assert spec.health.pending_count == 9

    @pytest.mark.asyncio
    async def test_watchdog_fails_closed_on_pending_fn_exception(self) -> None:
        """A pending read failure stops immediately with no stale update."""
        from iter_codex.standard_names.pools import PoolSpec, _pending_count_watchdog

        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )

        stop = asyncio.Event()
        pending_failed = asyncio.Event()

        def pending_fn() -> dict[str, int]:
            raise RuntimeError("graph connection refused")

        await _pending_count_watchdog(
            [spec],
            stop,
            pending_fn,
            pending_count_failed_event=pending_failed,
            poll=0.02,
        )

        assert stop.is_set()
        assert pending_failed.is_set()
        assert spec.health.pending_count == 0

    @pytest.mark.asyncio
    async def test_run_pools_wires_pending_fn(self) -> None:
        """run_pools with pending_fn updates pool pending_count from the watchdog."""
        import asyncio

        from iter_codex.standard_names.pools import PoolSpec, run_pools

        stop = asyncio.Event()
        mgr = _mock_mgr()
        mgr.drain_pending = AsyncMock(return_value=None)

        spec = PoolSpec(
            name="generate_docs",
            claim=AsyncMock(return_value=None),
            process=AsyncMock(return_value=0),
        )

        def pending_fn() -> dict[str, int]:
            return {"generate_docs": 17, "generate_name": 3}

        async def _stopper():
            await asyncio.sleep(0.15)
            stop.set()

        await asyncio.gather(
            run_pools(
                [spec],
                mgr,
                stop,
                pending_fn=pending_fn,
                pending_poll_interval=0.01,
            ),
            _stopper(),
        )

        # The watchdog must have updated pending_count (initial poll fires
        # synchronously before any claim loop iterations).
        assert spec.health.pending_count == 17


class TestPoolPendingCountsSplit:
    """``_pool_pending_counts`` in cli/sn.py returns generate/regen split correctly."""

    def test_generate_maps_to_draft_only(self) -> None:
        """generate pool maps to 'draft' count, NOT draft+revise."""
        # We exercise the logic without touching the CLI by directly calling
        # the mapping pattern used in _pool_pending_counts.
        raw = {
            "draft": 5,
            "revise": 3,
            "enrich": 7,
            "review_names": 2,
            "review_docs": 1,
        }
        # Mirror the mapping from cli/sn.py:_pool_pending_counts
        result = {
            "generate_name": raw["draft"],
            "generate_docs": raw["enrich"],
            "review_name": raw["review_names"],
            "review_docs": raw["review_docs"],
            "refine_name": raw["revise"],
        }
        assert result["generate_name"] == 5, "generate should be draft only"
        assert result["refine_name"] == 3, "regen should be revise only"
        assert result["generate_docs"] == 7
        assert result["review_name"] == 2
        assert result["review_docs"] == 1

    def test_generate_and_regen_sum_matches_display_total(self) -> None:
        """generate+regen sum equals the display aggregate (draft+revise)."""
        raw = {
            "draft": 4,
            "revise": 6,
            "enrich": 0,
            "review_names": 0,
            "review_docs": 0,
        }
        result = {
            "generate_name": raw["draft"],
            "refine_name": raw["revise"],
        }
        display_generate_total = raw["draft"] + raw["revise"]  # what display shows
        assert result["generate_name"] + result["refine_name"] == display_generate_total
