"""Scoped pool runs can bypass every graph-wide maintenance writer."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from iter_codex.cli.sn import sn
from iter_codex.standard_names.attachment_audit import AttachmentAuditResult
from iter_codex.standard_names.graph_store import (
    owner_module_path as _owner_module_path,
)

_GO = "iter_codex.standard_names.graph_ops"
_LOOP = "iter_codex.standard_names.loop"


def _graph_context(
    scope_rows: list[dict[str, Any]] | None = None,
    scope_error: Exception | None = None,
) -> tuple[MagicMock, MagicMock]:
    """A graph double, with the scope query answering *scope_rows*.

    The drift refresh resolves the run's own names first, so its answer is
    the one a caller can vary: an id row is a readable scope, no rows is an
    empty one, and a row without an id is an answer the selector cannot use.
    """
    graph = MagicMock()
    rows = [{"id": "scoped_name"}] if scope_rows is None else scope_rows

    def _answer(cypher: str, **kwargs: Any) -> list[dict[str, Any]]:
        if "RETURN DISTINCT sn.id AS id" not in cypher:
            return [{"cnt": 1}]
        if scope_error is not None:
            raise scope_error
        return rows

    graph.query.side_effect = _answer
    context = MagicMock()
    context.__enter__.return_value = graph
    context.__exit__.return_value = False
    return context, graph


def _maintenance_mocks(stack: ExitStack) -> dict[str, MagicMock]:
    """Patch the complete graph-wide maintenance call set used by the loop."""
    specs: dict[str, object] = {
        "mark_orphaned_standard_name_runs_stale": 0,
        "reconcile_standard_name_sources": {},
        "reconcile_vocab_gaps": {},
        "revive_unit_skipped_sources": {},
        "retry_vocab_gap_sources_on_grammar_change": {},
        "reconcile_provenance": {},
        "reconcile_source_status_liveness": {},
        "retire_unreachable_hint_edits": 0,
        "reconcile_grammar_segments": {},
        "reconcile_catalog_status": {},
        "reconcile_identity_origins": {},
        "reconcile_reviewable_name_stage": {},
        "reconcile_standard_name_cocos_links": {},
        "reconcile_standard_name_unit_edges": {},
        "reconcile_standard_name_dd_edges": {},
        "reconcile_standard_name_source_paths": {},
        "promote_stranded_reviewed": {},
        "rederive_structural_edges": {},
        "seed_parent_sources": 0,
        "normalize_derived_parent_lifecycle": 0,
        "structural_accept_derived_parents": 0,
        "reconcile_orphan_parent_sources": 0,
        "release_all_orphan_claims": {},
        "resolve_doc_links": {},
    }
    mocks = {
        name: stack.enter_context(
            patch(f"{_owner_module_path(name)}.{name}", return_value=result)
        )
        for name, result in specs.items()
    }
    mocks["reconcile_dd_unit_corrections"] = stack.enter_context(
        patch(
            "iter_codex.graph.dd_graph_ops.reconcile_dd_unit_corrections",
            return_value={},
        )
    )
    mocks["reconcile_attachment_consistency"] = stack.enter_context(
        patch(
            "iter_codex.standard_names.attachment_audit."
            "reconcile_attachment_consistency",
            return_value=AttachmentAuditResult(),
        )
    )
    mocks["refresh_drifted_sources"] = stack.enter_context(
        patch(
            "iter_codex.standard_names.source_refresh.refresh_drifted_sources",
            return_value={},
        )
    )
    mocks["restamp_harmonized_families"] = stack.enter_context(
        patch(
            "iter_codex.standard_names.harmonize.restamp_harmonized_families",
            return_value={},
        )
    )
    mocks["run_orphan_sweep_loop"] = stack.enter_context(
        patch(
            "iter_codex.standard_names.orphan_sweep.run_orphan_sweep_loop",
            new_callable=AsyncMock,
        )
    )
    mocks["embed_description_worker"] = stack.enter_context(
        patch(
            "iter_codex.discovery.base.embed_worker.embed_description_worker",
            new_callable=AsyncMock,
        )
    )
    return mocks


def _bypassed_maintenance_writers(
    maintenance: dict[str, MagicMock],
) -> dict[str, MagicMock]:
    """The mutating graph-wide writers a scoped run must bypass.

    Excludes the orphan sweep. The sweep is the run's claim reaper, not a
    maintenance writer: it only releases claims abandoned by dead workers, so
    the loop starts it unconditionally even when ``skip_global_maintenance``
    silences the mutating reconcile set. Asserting it absent would encode the
    older contract that left stale claims wedging scoped drains.
    """
    return {
        name: writer
        for name, writer in maintenance.items()
        if name != "run_orphan_sweep_loop"
    }


async def _run_loop(
    *,
    skip_global_maintenance: bool,
    terminal_residue: dict | None = None,
    catalog_status: dict[str, int] | None = None,
    scope_run_id: str | None = "bounded-run",
    scope_rows: list[dict[str, Any]] | None = None,
    graph_error: Exception | None = None,
):
    """Run the orchestrator with graph and worker boundaries mocked.

    *scope_run_id* of ``None`` runs unscoped. *scope_rows* and *graph_error*
    drive what the drift refresh's scope read answers, or how it fails.
    """
    graph_context, _ = _graph_context(scope_rows, graph_error)
    with ExitStack() as stack:
        maintenance = _maintenance_mocks(stack)
        if catalog_status is not None:
            maintenance["reconcile_catalog_status"].return_value = catalog_status
        create_run = stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
            )
        )
        finalize_run = stack.enter_context(
            patch("iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run")
        )
        terminal_probe = stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_parent_lifecycle.scoped_terminal_residue",
                return_value=terminal_residue
                or {"total": 0, "names": [], "sources": []},
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.ledger.find_provenance_orphans",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.audits."
                "find_flux_surface_reduction_violations",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.audits.find_removed_dd_sources",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_source_bindings.persist_outcome_snapshot",
                return_value={},
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_source_bindings.reset_persist_outcomes"
            )
        )
        build_specs = stack.enter_context(
            patch(f"{_LOOP}._build_pool_specs", return_value=[])
        )
        run_pools = stack.enter_context(
            patch(
                "iter_codex.standard_names.pools.run_pools",
                new_callable=AsyncMock,
                return_value={},
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.budget.BudgetManager.start",
                new_callable=AsyncMock,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.budget.BudgetManager.drain_pending",
                new_callable=AsyncMock,
                return_value=True,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.budget.BudgetManager._get_total_spent_sync",
                return_value=0.0,
            )
        )
        stack.enter_context(
            patch("iter_codex.graph.client.GraphClient", return_value=graph_context)
        )

        from iter_codex.standard_names.loop import run_sn_pools

        stop = asyncio.Event()
        stop.set()
        summary = await run_sn_pools(
            cost_limit=5.0,
            scope_run_id=scope_run_id,
            stop_event=stop,
            skip_global_maintenance=skip_global_maintenance,
        )

    return (
        summary,
        maintenance,
        create_run,
        finalize_run,
        build_specs,
        run_pools,
        terminal_probe,
    )


@pytest.mark.asyncio
async def test_scoped_run_bypasses_complete_global_maintenance_set() -> None:
    result = await _run_loop(skip_global_maintenance=True)
    summary, maintenance, create_run, finalize_run, build_specs, run_pools, _ = result

    # Every mutating graph-wide writer is bypassed under
    # --skip-global-maintenance — and, positively, the orphan sweep is NOT:
    # the claim reaper starts unconditionally, so a scoped run still releases
    # claims abandoned by dead workers while the mutating set stays silent.
    for writer in _bypassed_maintenance_writers(maintenance).values():
        writer.assert_not_called()
    maintenance["run_orphan_sweep_loop"].assert_called()
    create_run.assert_called_once()
    finalize_run.assert_called_once()
    build_specs.assert_called_once()
    assert build_specs.call_args.kwargs["scope_run_id"] == "bounded-run"
    run_pools.assert_awaited_once()
    assert summary.run_id


@pytest.mark.asyncio
async def test_ordinary_scoped_run_keeps_global_maintenance() -> None:
    result = await _run_loop(skip_global_maintenance=False)
    _, maintenance, create_run, finalize_run, build_specs, run_pools, _ = result

    for writer in maintenance.values():
        writer.assert_called()
    create_run.assert_called_once()
    finalize_run.assert_called_once()
    build_specs.assert_called_once()
    run_pools.assert_awaited_once()


@pytest.mark.asyncio
async def test_catalog_status_summary_reports_quarantined_count(caplog) -> None:
    caplog.set_level("INFO", logger=_LOOP)

    await _run_loop(
        skip_global_maintenance=False,
        catalog_status={
            "drafted": 2,
            "superseded": 3,
            "quarantined": 5,
            "deprecated": 0,
            "total_changed": 10,
        },
    )

    summary = next(
        record.getMessage()
        for record in caplog.records
        if "catalog-status reconcile" in record.getMessage()
    )
    assert summary.endswith("2 draft, 3 superseded, 5 quarantined")
    assert "deprecated" not in summary


@pytest.mark.asyncio
async def test_scoped_idle_completion_refuses_transient_claim_residue() -> None:
    residue = {
        "total": 1,
        "names": [
            {
                "id": "radial_outline_of_conductor_cross_section",
                "name_stage": "refining",
                "docs_stage": "pending",
                "claim_token": "token",
            }
        ],
        "sources": [],
    }
    graph_context, _ = _graph_context()
    with ExitStack() as stack:
        maintenance = _maintenance_mocks(stack)
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_audits.create_sn_run_open"
            )
        )
        finalize_run = stack.enter_context(
            patch("iter_codex.standard_names.graph_store.graph_audits.finalize_sn_run")
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_parent_lifecycle.scoped_terminal_residue",
                return_value=residue,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.ledger.find_provenance_orphans",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.audits.find_flux_surface_reduction_violations",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.audits.find_removed_dd_sources",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_source_bindings.persist_outcome_snapshot",
                return_value={},
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_source_bindings.reset_persist_outcomes"
            )
        )
        stack.enter_context(patch(f"{_LOOP}._build_pool_specs", return_value=[]))

        async def idle_run(*args, **kwargs):
            kwargs["idle_exhausted_event"].set()
            return {}

        stack.enter_context(
            patch("iter_codex.standard_names.pools.run_pools", side_effect=idle_run)
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.budget.BudgetManager.start",
                new_callable=AsyncMock,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.budget.BudgetManager.drain_pending",
                new_callable=AsyncMock,
                return_value=True,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.budget.BudgetManager._get_total_spent_sync",
                return_value=0.0,
            )
        )
        stack.enter_context(
            patch("iter_codex.graph.client.GraphClient", return_value=graph_context)
        )

        from iter_codex.standard_names.loop import run_sn_pools

        summary = await run_sn_pools(
            cost_limit=5.0,
            scope_run_id="bounded-run",
            skip_global_maintenance=True,
        )

    # Same contract as the bypass test: the mutating writers must stay
    # absent, but the orphan sweep (the claim reaper) starts unconditionally
    # even on this scoped idle path.
    for writer in _bypassed_maintenance_writers(maintenance).values():
        writer.assert_not_called()
    maintenance["run_orphan_sweep_loop"].assert_called()
    assert summary.stop_reason == "transient_scope_residue"
    finalize_kwargs = finalize_run.call_args.kwargs
    assert finalize_kwargs["status"] == "degraded"
    assert finalize_kwargs["stop_reason"] == "transient_scope_residue"


@pytest.mark.asyncio
async def test_orchestrator_rejects_unbounded_maintenance_bypass() -> None:
    from iter_codex.standard_names.loop import run_sn_pools

    with pytest.raises(ValueError, match="requires scope_run_id"):
        await run_sn_pools(cost_limit=1.0, skip_global_maintenance=True)


def test_cli_help_documents_scoped_maintenance_bypass() -> None:
    result = CliRunner().invoke(sn, ["run", "--help"])
    normalized_help = " ".join(result.output.split())

    assert result.exit_code == 0
    assert "--skip-global-maintenance" in result.output
    assert "--focus/--batch, --name, or --scope-run-id" in normalized_help


@pytest.mark.parametrize(
    "args, message",
    [
        (["--skip-global-maintenance"], "requires --focus/--batch"),
        (
            ["--scope-run-id", "bounded", "--reseed", "--skip-global-maintenance"],
            "cannot be combined with --reseed",
        ),
        (
            [
                "--focus",
                "equilibrium/time_slice/profiles_1d/psi",
                "--reset-to",
                "drafted",
                "--skip-global-maintenance",
            ],
            "cannot be combined with --reset-to/--reset-only",
        ),
        (
            [
                "--scope-run-id",
                "bounded",
                "--only",
                "reconcile",
                "--skip-global-maintenance",
            ],
            "cannot be combined with --only reconcile",
        ),
        (
            [
                "--focus",
                "equilibrium/time_slice/profiles_1d/psi",
                "--revalidate",
                "--skip-global-maintenance",
            ],
            "cannot be combined with --revalidate",
        ),
        (
            [
                "--scope-run-id",
                "bounded",
                "--revalidate",
                "--skip-global-maintenance",
            ],
            "cannot be combined with --revalidate",
        ),
        (
            [
                "--source",
                "signals",
                "--scope-run-id",
                "bounded",
                "--skip-global-maintenance",
            ],
            "requires the DD pool orchestrator",
        ),
    ],
)
def test_cli_rejects_unsafe_maintenance_bypass_combinations(
    args: list[str], message: str
) -> None:
    result = CliRunner().invoke(sn, ["run", *args])

    assert result.exit_code == 2
    assert message in result.output


def test_cli_dry_run_previews_scope_without_graph_writes() -> None:
    with (
        patch(
            "iter_codex.graph.client.GraphClient",
            side_effect=AssertionError("graph opened"),
        ),
        patch("iter_codex.cli.sn._run_sn_cmd") as run_cmd,
    ):
        result = CliRunner().invoke(
            sn,
            [
                "run",
                "--focus",
                "equilibrium/time_slice/profiles_1d/psi",
                "--skip-global-maintenance",
                "--dry-run",
            ],
        )

    assert result.exit_code == 0
    assert "no graph writes performed" in result.output
    run_cmd.assert_not_called()


def test_cli_wires_bypass_to_existing_pool_orchestrator() -> None:
    with (
        patch("iter_codex.cli.sn._require_embed_ready"),
        patch("iter_codex.cli.sn._auto_sync_grammar") as grammar_sync,
        patch("iter_codex.cli.sn._note_pipeline_version_drift") as drift_note,
        patch("iter_codex.cli.sn._run_sn_cmd", return_value={}) as run_cmd,
    ):
        result = CliRunner().invoke(
            sn,
            [
                "run",
                "--scope-run-id",
                "bounded",
                "--skip-global-maintenance",
                "--quiet",
            ],
        )

    assert result.exit_code == 0
    grammar_sync.assert_not_called()
    drift_note.assert_not_called()
    run_cmd.assert_called_once()
    assert run_cmd.call_args.kwargs["scope_run_id"] == "bounded"
    assert run_cmd.call_args.kwargs["skip_global_maintenance"] is True


def test_focused_bypass_seeds_exact_scope_without_global_run_id_clear() -> None:
    graph_context, graph = _graph_context()
    focus_path = "equilibrium/time_slice/profiles_1d/psi"
    with (
        patch("iter_codex.cli.sn._require_embed_ready"),
        patch("iter_codex.cli.sn._auto_sync_grammar") as grammar_sync,
        patch("iter_codex.cli.sn._note_pipeline_version_drift") as drift_note,
        patch("iter_codex.cli.sn._run_sn_cmd", return_value={}) as run_cmd,
        patch("iter_codex.graph.client.GraphClient", return_value=graph_context),
        patch(
            "iter_codex.standard_names.graph_store.graph_claim_scope.partition_focus_by_accepted",
            return_value=([focus_path], []),
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.merge_standard_name_sources",
            return_value=1,
        ) as merge_sources,
        patch(
            "iter_codex.standard_names.graph_store.graph_claim_scope.scope_focus_names"
        ) as scope_names,
        patch("iter_codex.settings.get_dd_version", return_value="4.0.0"),
    ):
        result = CliRunner().invoke(
            sn,
            [
                "run",
                "--focus",
                focus_path,
                "--skip-global-maintenance",
                "--quiet",
            ],
        )

    assert result.exit_code == 0
    grammar_sync.assert_not_called()
    drift_note.assert_not_called()
    merge_sources.assert_called_once()
    scope_names.assert_called_once()
    run_cmd.assert_called_once()
    assert run_cmd.call_args.kwargs["skip_global_maintenance"] is True
    queries = [call.args[0] for call in graph.query.call_args_list if call.args]
    assert not any("WHERE sn.run_id IS NOT NULL" in query for query in queries)


def test_ordinary_cli_run_keeps_global_startup() -> None:
    with (
        patch("iter_codex.cli.sn._require_embed_ready"),
        patch("iter_codex.cli.sn._auto_sync_grammar") as grammar_sync,
        patch("iter_codex.cli.sn._note_pipeline_version_drift") as drift_note,
        patch("iter_codex.cli.sn._run_sn_cmd", return_value={}) as run_cmd,
    ):
        result = CliRunner().invoke(
            sn,
            ["run", "--scope-run-id", "bounded", "--quiet"],
        )

    assert result.exit_code == 0
    grammar_sync.assert_called_once()
    drift_note.assert_called_once()
    assert run_cmd.call_args.kwargs["skip_global_maintenance"] is False
