"""IMAS commands: Data Dictionary, mappings, and IDS assembly."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from iter_codex.core.node_categories import SEARCHABLE_CATEGORIES

logger = logging.getLogger(__name__)
console = Console()


@click.group()
def imas() -> None:
    """IMAS data dictionary, mappings, and IDS assembly.

    \b
    Data Dictionary:
      iter-codex imas dd build          Build/update DD graph
      iter-codex imas dd status         Show DD graph statistics
      iter-codex imas dd search         Semantic search for paths

    \b
    Mapping:
      iter-codex imas map <facility>                          Map all achievable IDS
      iter-codex imas map <f> -d magnetic_field_systems       Map by physics domain
      iter-codex imas map <f> -i pf_active                    Map specific IDS
      iter-codex imas map status <f>                          Show mapping status

    \b
    Assembly:
      iter-codex imas list [facility]   List IDS with mappings
      iter-codex imas show <f> <i>      Show IDS details + epochs
      iter-codex imas export <f> <i>    Export IDS to file
      iter-codex imas epochs <f>        List structural epochs
    """
    pass


@click.group("dd")
def dd() -> None:
    """IMAS Data Dictionary graph management."""
    pass


imas.add_command(dd)

# Register map subgroup under imas
from iter_codex.cli.map import map_cmd  # noqa: E402

imas.add_command(map_cmd, "map")


@dd.command("build")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
@click.option("-q", "--quiet", is_flag=True, help="Suppress all logging except errors")
@click.option(
    "--from-version",
    type=str,
    help="Start from a specific version (for incremental updates)",
)
@click.option(
    "--reset-to",
    type=click.Choice(
        ["built", "enriched", "refined", "embedded"], case_sensitive=False
    ),
    default=None,
    help=(
        "Re-run an LLM/embed stage on existing nodes (never deletes). "
        "built: clear enrichments and re-enrich all nodes. "
        "enriched: clear refinements and re-refine all nodes. "
        "refined: clear embeddings and re-embed all nodes. "
        "embedded: clear domain classifications and re-classify. "
        "Needed when a prompt/model change is invisible to the content hash."
    ),
)
@click.option(
    "--ids",
    "--ids-filter",
    "ids_filter",
    type=str,
    help="Filter to specific IDS (space-separated, for testing). "
    "(--ids-filter is a backward-compatible alias.)",
)
@click.option(
    "--dry-run", is_flag=True, help="Preview changes without writing to graph"
)
@click.option(
    "--model",
    type=str,
    default=None,
    help=(
        "Override the LLM model for enrichment and refinement "
        "(e.g., 'openrouter/anthropic/claude-sonnet-5.5'). "
        "Default: uses [tool.iter-codex.dd-enrichment] model from pyproject.toml."
    ),
)
@click.option(
    "--enrich-workers",
    type=int,
    default=1,
    show_default=True,
    help=(
        "Parallel LLM enrich/refine worker instances. Each claims disjoint "
        "batches atomically, so higher values raise throughput against the "
        "OpenRouter concurrency limit. Try 4-8 for a full re-enrich."
    ),
)
def imas_build(
    verbose: bool,
    quiet: bool,
    from_version: str | None,
    reset_to: str | None,
    ids_filter: str | None,
    dry_run: bool,
    model: str | None,
    enrich_workers: int,
) -> None:
    """Build the IMAS Data Dictionary Knowledge Graph.

    Populates Neo4j with complete IMAS DD structure including:

    \b
    - DDVersion nodes with version tracking (PREDECESSOR relationships)
    - IDS nodes for top-level structures (core_profiles, equilibrium, etc.)
    - IMASNode nodes with hierarchical relationships (PARENT, IDS)
    - Unit nodes with HAS_UNIT relationships
    - IMASCoordinateSpec nodes with HAS_COORDINATE relationships
    - IMASNodeChange nodes for metadata evolution between versions
    - RENAMED_TO relationships for path migrations
    - HAS_ERROR relationships linking data paths to error fields
    - LLM-enriched descriptions for semantic understanding (ON by default)
    - Vector embeddings for semantic search (current version only)
    - IMASSemanticCluster nodes with centroids for cluster-based search

    \b
    Examples:
        iter-codex imas dd build                  # Build/update all DD versions (default)
        iter-codex imas dd build --from-version 4.0.0  # Incremental from 4.0.0
        iter-codex imas dd build --reset-to built      # Re-enrich (prompt/model change)
        iter-codex imas dd build --reset-to enriched   # Re-refine only
        iter-codex imas dd build --reset-to refined    # Re-embed (embedding model change)
        iter-codex imas dd build --reset-to embedded   # Re-classify domains (cheapest fix)
        iter-codex imas dd build --model openrouter/anthropic/claude-sonnet-5.5  # Override model
        iter-codex imas dd build --dry-run -v     # Preview without writing
        iter-codex imas dd build --ids-filter "core_profiles equilibrium"  # Test subset

    To roll the version horizon forward to the latest DD release, use
    ``iter-codex imas dd update`` — it bumps the config, builds every missing
    version, and verifies StandardName provenance links survive.
    """
    # On air-gapped nodes, prevent LiteLLM import-time remote fetches
    from iter_codex.discovery.base.llm import set_litellm_offline_env

    set_litellm_offline_env()

    from iter_codex.cli.discover.common import (
        DiscoveryConfig,
        make_log_print,
        run_discovery,
        setup_logging,
        use_rich_output,
    )
    from iter_codex.graph.build_dd import get_all_dd_versions

    use_rich = use_rich_output()
    console_obj = setup_logging("imas_dd", "dd", use_rich, verbose=verbose)
    log_print = make_log_print("imas_dd", console_obj)

    # Suppress imas library's verbose logging
    logging.getLogger("imas").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    try:
        # Determine versions to process
        available_versions = get_all_dd_versions()

        if from_version:
            try:
                start_idx = available_versions.index(from_version)
                versions = available_versions[start_idx:]
            except ValueError as e:
                click.echo(f"Error: Unknown version {from_version}", err=True)
                click.echo(
                    f"Available: {', '.join(available_versions[:5])}...", err=True
                )
                raise SystemExit(1) from e
        else:
            versions = available_versions

        # Parse IDS filter
        ids_set: set[str] | None = None
        if ids_filter:
            ids_set = set(ids_filter.split())

        log_print("\n[bold]IMAS DD Build[/bold]")
        log_print(f"  Versions: {len(versions)} ({versions[0]} → {versions[-1]})")
        if ids_set:
            log_print(f"  IDS filter: {sorted(ids_set)}")
        if model:
            log_print(f"  Model: {model}")
        if dry_run:
            log_print("  Mode: dry run")
        if reset_to:
            log_print(f"  Reset: nodes → {reset_to}")
        log_print("")

        # Execute reset before building
        if reset_to and not dry_run:
            from iter_codex.graph.dd_graph_ops import reset_imas_nodes

            reset_count = reset_imas_nodes(reset_to, ids_filter=ids_set)
            if reset_count > 0:
                log_print(
                    f"  [yellow]Reset {reset_count:,} nodes to '{reset_to}'[/yellow]"
                )
            else:
                log_print(f"  [dim]No nodes to reset to '{reset_to}'[/dim]")

        # Build state
        from iter_codex.graph.dd_workers import DDBuildState, run_dd_build_engine

        state = DDBuildState(
            facility="imas",
            cost_limit=100.0,  # DD enrichment is bounded by path count, not budget
            versions=versions,
            ids_filter=ids_set,
            dry_run=dry_run,
            reset_to=reset_to,
            model=model,
            enrich_workers=enrich_workers,
        )

        # Build display for rich mode
        display = None
        if use_rich:
            from iter_codex.graph.dd_progress import create_dd_build_display

            display = create_dd_build_display(
                state,
                console=console_obj,
                mode_label="DRY RUN" if dry_run else None,
            )
            display.set_engine_state(state)

        disc_config = DiscoveryConfig(
            domain="imas_dd",
            facility="imas",
            facility_config={},
            model_section="dd-enrichment",
            display=display,
            check_graph=True,
            check_embed=True,
            check_ssh=False,
            check_auth=False,
            check_model=True,
            suppress_loggers=[
                "iter_codex.embeddings",
                "iter_codex.graph.build_dd",
                "iter_codex.graph.dd_enrichment",
                "imas",
            ],
            verbose=verbose,
            force_exit_on_complete=use_rich and "PYTEST_CURRENT_TEST" not in os.environ,
        )

        async def async_main(stop_event, service_monitor):
            if service_monitor:
                state.service_monitor = service_monitor
            await run_dd_build_engine(
                state,
                stop_event=stop_event,
                on_worker_status=(display.update_worker_status if display else None),
            )
            return state.stats

        def _on_complete(results):
            if not results:
                return
            stats = results
            if stats.get("skipped"):
                log_print("\n[yellow]Build skipped (graph already up-to-date)[/yellow]")
                return

        result = run_discovery(disc_config, async_main, on_complete=_on_complete)

        # Plain-mode summary (rich mode shows via display)
        if not use_rich and result:
            _print_build_summary(result)

    except SystemExit:
        raise
    except TypeError as e:
        if "unexpected keyword argument" in str(e):
            click.echo(
                f"Error: {e}\n\n"
                "This usually means the installed package is out of sync "
                "with the source code.\n"
                "Run 'uv sync' to update, then retry.",
                err=True,
            )
        else:
            click.echo(f"Error: {e}", err=True)
        if verbose:
            logger.exception("Full traceback:")
        raise SystemExit(1) from e
    except Exception as e:
        logger.error(f"Error building DD graph: {e}")
        if verbose:
            logger.exception("Full traceback:")
        click.echo(f"Error: {e}", err=True)
        raise SystemExit(1) from e


def _latest_installed_dd_version() -> str:
    """Return the highest DD version the installed package can build."""
    from iter_codex import _get_max_available_dd_version
    from iter_codex.graph.build_dd import get_all_dd_versions

    pkg_max = _get_max_available_dd_version()
    if pkg_max:
        return pkg_max
    # Fall back to the sorted list of XML-available versions.
    return get_all_dd_versions()[-1]


def _graph_current_version() -> str | None:
    """Return the DD version currently marked ``is_current`` in the graph."""
    from iter_codex.graph import GraphClient

    with GraphClient() as gc:
        rows = gc.query(
            "MATCH (v:DDVersion {is_current: true}) RETURN v.id AS id LIMIT 1"
        )
    return rows[0]["id"] if rows else None


def _set_dd_version_in_pyproject(target: str) -> None:
    """Rewrite ``[tool.iter-codex.data-dictionary].version`` to *target*.

    Section-scoped so only the DD horizon version line is touched. No TOML
    library dependency — the edit preserves surrounding formatting.
    """
    import re
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    text = pyproject.read_text()

    # Find the [tool.iter-codex.data-dictionary] section body (up to the next
    # top-level table header) and replace its version = "..." line.
    section_re = re.compile(
        r"(\[tool\.iter-codex\.data-dictionary\][^\[]*?)"
        r'(^\s*version\s*=\s*)"[^"]*"',
        re.MULTILINE | re.DOTALL,
    )
    new_text, n = section_re.subn(rf'\g<1>\g<2>"{target}"', text)
    if n != 1:
        raise RuntimeError(
            "Could not locate [tool.iter-codex.data-dictionary].version in "
            f"pyproject.toml (matched {n} times)"
        )
    pyproject.write_text(new_text)


@dd.command("update")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
@click.option(
    "--to-version",
    type=str,
    default=None,
    help="Target DD version (default: latest installed). Refuses to lower the horizon.",
)
@click.option(
    "--enrich-workers",
    type=int,
    default=4,
    show_default=True,
    help="Parallel LLM enrich/refine workers for the new/changed paths.",
)
@click.option(
    "--model",
    type=str,
    default=None,
    help="Override the enrichment/refinement model (see 'dd build --help').",
)
def imas_update(
    verbose: bool,
    to_version: str | None,
    enrich_workers: int,
    model: str | None,
) -> None:
    """Roll the DD graph's version horizon forward — incrementally, SN-link-safe.

    Auto-detects the graph's current horizon and the latest installed DD
    release, bumps the pyproject horizon so ``is_current`` re-keys, then builds
    every missing version forward (no manual ``--from-version``). Unchanged
    paths are a content-hash no-op, so only genuinely new/changed paths incur
    LLM/embed cost. Clustering is a full recompute.

    IMASNodes are never deleted — a path removed in a newer DD version is
    marked ``lifecycle_status='removed'``, so StandardName provenance links
    survive. The command captures the SN provenance-link counts before and
    after the build and FAILS if any count decreased or any link dangles.

    \b
    Examples:
        iter-codex imas dd update                    # Roll to latest installed
        iter-codex imas dd update --to-version 4.1.1 # Pin an explicit target
        iter-codex imas dd update --enrich-workers 8 # Faster re-enrich
    """
    import subprocess
    import sys

    from packaging.version import Version

    from iter_codex import dd_version as config_version
    from iter_codex.graph.sn_link_guardrail import (
        capture_sn_link_counts,
        check_sn_links_safe,
    )

    latest = _latest_installed_dd_version()
    target = to_version or latest

    # Refuse to lower the horizon below the config or the graph's current mark.
    graph_current = _graph_current_version()
    floor_candidates = [config_version]
    if graph_current:
        floor_candidates.append(graph_current)
    horizon_floor = max(floor_candidates, key=Version)

    try:
        if Version(target) < Version(horizon_floor):
            click.echo(
                f"Error: target {target} would LOWER the horizon "
                f"(current floor {horizon_floor}). The horizon only moves "
                "forward. Use 'imas dd build --reset-to ...' to reprocess in "
                "place, or start a fresh graph instance for a rebuild.",
                err=True,
            )
            raise SystemExit(1)
        if Version(target) > Version(latest):
            click.echo(
                f"Error: target {target} exceeds the latest installed DD "
                f"version {latest}. Update the imas-data-dictionary dependency "
                "first.",
                err=True,
            )
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as e:
        click.echo(f"Error: could not compare versions: {e}", err=True)
        raise SystemExit(1) from e

    click.echo(f"DD horizon: {horizon_floor} → {target}")
    if graph_current and graph_current != target:
        click.echo(f"  Graph current: {graph_current}")

    # Snapshot SN provenance links before the build.
    try:
        before = capture_sn_link_counts()
        click.echo(
            f"  SN links before: {before.from_dd_path} FROM_DD_PATH, "
            f"{before.has_standard_name} HAS_STANDARD_NAME, "
            f"{before.vocab_gap} VOCAB_GAP, {before.dangling} dangling"
        )
    except Exception as e:
        click.echo(f"Error: could not read SN link counts: {e}", err=True)
        raise SystemExit(1) from e

    # Bump the config so is_current + the lifecycle reconciler re-key.
    if config_version != target:
        _set_dd_version_in_pyproject(target)
        click.echo(f"  Bumped pyproject horizon → {target}")
    else:
        click.echo(f"  Config already at {target}")

    # Run the build in a FRESH subprocess so the bumped horizon is re-imported
    # (iter_codex.dd_version is resolved at import time). Use the venv's
    # console script next to the running interpreter to stay in the same env.
    from pathlib import Path

    script = Path(sys.executable).parent / "iter-codex"
    entry = str(script) if script.exists() else "iter-codex"
    build_cmd = [
        entry,
        "imas",
        "dd",
        "build",
        "--enrich-workers",
        str(enrich_workers),
    ]
    if verbose:
        build_cmd.append("-v")
    if model:
        build_cmd.extend(["--model", model])

    click.echo("  Building missing versions forward…")
    result = subprocess.run(build_cmd)
    if result.returncode != 0:
        click.echo(
            f"Error: build failed (exit {result.returncode}). The horizon "
            "config was bumped; recover the graph with 'iter-codex graph load' "
            "if needed, then retry.",
            err=True,
        )
        raise SystemExit(result.returncode)

    # Verify the invariant held.
    try:
        after = capture_sn_link_counts()
    except Exception as e:
        click.echo(f"Error: could not read SN link counts after build: {e}", err=True)
        raise SystemExit(1) from e

    click.echo(
        f"  SN links after:  {after.from_dd_path} FROM_DD_PATH, "
        f"{after.has_standard_name} HAS_STANDARD_NAME, "
        f"{after.vocab_gap} VOCAB_GAP, {after.dangling} dangling"
    )

    violations = check_sn_links_safe(before, after)
    if violations:
        click.echo(
            "\n[GUARDRAIL FAILED] StandardName provenance links changed:", err=True
        )
        for v in violations:
            click.echo(f"  - {v}", err=True)
        click.echo(
            "Recover the graph with 'iter-codex graph load' and investigate.",
            err=True,
        )
        raise SystemExit(1)

    click.echo(f"\nHorizon rolled to {target}. SN provenance links intact.")


def _print_build_summary(stats: dict) -> None:
    """Print plain-text build summary to stdout."""
    if stats.get("skipped"):
        click.echo("\n=== Build Skipped (graph already up-to-date) ===")
        click.echo(f"Versions verified: {stats['versions_processed']}")
        return

    click.echo("\n=== Build Complete ===")
    click.echo(f"Versions processed: {stats.get('versions_processed', 0)}")
    click.echo(f"IDS types: {stats.get('ids_created', 0)}")
    click.echo(f"IMASNode nodes (across all versions): {stats.get('paths_created', 0)}")
    click.echo(f"Unit nodes: {stats.get('units_created', 0)}")
    click.echo(f"IMASNodeChange nodes: {stats.get('path_changes_created', 0)}")
    click.echo(
        f"Definitions changed (documentation): {stats.get('definitions_changed', 0)}"
    )
    click.echo(f"Paths enriched (LLM): {stats.get('enriched_llm', 0)}")
    click.echo(f"Paths enriched (template): {stats.get('enriched_template', 0)}")
    click.echo(f"Enrichment cached: {stats.get('enrichment_cached', 0)}")
    if stats.get("identifier_schemas_total", 0):
        click.echo(
            "Identifier schemas enriched: "
            f"{stats.get('identifier_schemas_enriched', 0)} "
            f"(cached: {stats.get('identifier_schemas_cached', 0)})"
        )
    if stats.get("ids_total", 0):
        click.echo(
            f"IDS enriched: {stats.get('ids_enriched', 0)} "
            f"(cached: {stats.get('ids_cached', 0)})"
        )
    if stats.get("enrichment_cost", 0) > 0:
        click.echo(f"Enrichment cost: ${stats['enrichment_cost']:.4f}")
    if stats.get("paths_filtered"):
        click.echo(
            f"Paths excluded from embedding (error/metadata): {stats['paths_filtered']}"
        )
    click.echo(f"HAS_ERROR relationships: {stats.get('error_relationships', 0)}")
    click.echo(f"Embeddings updated: {stats.get('embeddings_updated', 0)}")
    click.echo(f"Embeddings cached: {stats.get('embeddings_cached', 0)}")
    if stats.get("identifier_schemas_total", 0):
        click.echo(
            "Identifier schema embeddings: "
            f"{stats.get('identifier_embeddings_updated', 0)} "
            f"(cached: {stats.get('identifier_embeddings_cached', 0)})"
        )
    if stats.get("ids_total", 0):
        click.echo(
            f"IDS embeddings: {stats.get('ids_embeddings_updated', 0)} "
            f"(cached: {stats.get('ids_embeddings_cached', 0)})"
        )
    click.echo(f"Cluster nodes: {stats.get('clusters_created', 0)}")
    if stats.get("elapsed_seconds", 0) > 0:
        click.echo(f"Elapsed: {stats['elapsed_seconds']:.1f}s")


@dd.command("refresh-domains")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report what would change without writing to the graph.",
)
@click.option(
    "--rerun-path-domains",
    is_flag=True,
    help=(
        "Rerun the domain step over the ruled rerun set read from the live "
        "graph: paths carrying no mechanism, or a domain outside the ruled "
        "vocabulary."
    ),
)
def imas_refresh_domains(
    verbose: bool, dry_run: bool, rerun_path_domains: bool
) -> None:
    """Re-apply the IDS-to-domain map to the graph.

    Reads the map the DD build uses and moves only what differs: each IDS
    node's ``physics_domain``, and on those IDSs' paths the IDS default where a
    path carries no classification. A full ``dd build`` rebuilds every version;
    this refreshes the domains alone, and every changed row's before and after
    value is printed so the write can be reversed.

    \b
    Examples:
        iter-codex imas dd refresh-domains --dry-run   # Report only
        iter-codex imas dd refresh-domains             # Apply
        iter-codex imas dd refresh-domains --rerun-path-domains --dry-run
    """
    from iter_codex.cli.discover.common import (
        make_log_print,
        setup_logging,
        use_rich_output,
    )
    from iter_codex.graph import GraphClient
    from iter_codex.graph.build_dd import (
        refresh_physics_domains,
        rerun_path_domains as rerun_domains,
    )

    use_rich = use_rich_output()
    console_obj = setup_logging("imas_dd", "dd", use_rich, verbose=verbose)
    log_print = make_log_print("imas_dd", console_obj)

    if rerun_path_domains:
        from iter_codex.cli.utils import run_async

        with GraphClient() as gc:
            summary = run_async(rerun_domains(gc, dry_run=dry_run))
        mode = "dry run" if dry_run else "apply"
        log_print(f"\n[bold]Path domain rerun ({mode})[/bold]")
        log_print(
            f"  Rerun set (live): {summary['set_size']} paths"
            f"  (removed value: {summary['removed_count']},"
            f" no mechanism: {summary['unrecorded_count']})"
        )
        classify = summary.get("classify")
        if classify:
            table = Table(title="Classifier tier counts")
            table.add_column("tier")
            table.add_column("paths", justify="right")
            for tier, value in classify.items():
                if tier in {"total_cost", "model"}:
                    continue
                table.add_row(tier, str(value))
            console.print(table)
        settle = summary.get("settle")
        if settle:
            log_print(
                f"  Settled on an IDS default: {settle['path_changed_count']} paths"
                f" (written: {settle['applied']})"
            )
        if not dry_run:
            log_print(
                f"  After: moved {len(summary['moved'])},"
                f" still outside the vocabulary: {summary['still_removed']},"
                f" still without a mechanism: {summary['still_unrecorded']},"
                f" marked as rerun: {summary['marked']}"
            )
        else:
            log_print("  [dim]dry run: no graph writes[/dim]")
        return

    with GraphClient() as gc:
        result = refresh_physics_domains(gc, dry_run=dry_run)

    mode = "dry run" if dry_run else "apply"
    log_print(f"\n[bold]IDS domain refresh ({mode})[/bold]")
    log_print(f"  IDS nodes: {result['ids_total']}")
    log_print(f"  IDS domains changed: {len(result['ids_changed'])}")
    log_print(f"  Unclassified paths changed: {result['path_changed_count']}")
    if not dry_run:
        log_print(f"  Paths written: {result['applied_path_count']}")

    if result["ids_changed"]:
        table = Table(title="Changed IDS domains")
        table.add_column("IDS", style="cyan")
        table.add_column("before")
        table.add_column("after")
        for row in result["ids_changed"]:
            table.add_row(row["id"], row["before"] or "—", row["after"])
        console.print(table)

    if dry_run and (result["ids_changed"] or result["path_changed_count"]):
        log_print("  [dim]dry run: no graph writes[/dim]")


@dd.command("status")
@click.option(
    "--version", "-v", "version_filter", help="Show details for specific version"
)
def imas_status(version_filter: str | None) -> None:
    """Show IMAS DD graph statistics.

    Displays summary of DD graph content including version coverage,
    path counts, relationship statistics, and embedding status.

    \b
    Examples:
        iter-codex imas dd status             # Overall summary
        iter-codex imas dd status -v 4.1.0    # Details for specific version
    """
    from iter_codex.graph import GraphClient

    with GraphClient() as gc:
        # Get version summary
        versions = gc.query("""
            MATCH (v:DDVersion)
            OPTIONAL MATCH (v)-[:HAS_PREDECESSOR]->(prev:DDVersion)
            RETURN v.id AS version, v.is_current AS is_current, prev.id AS predecessor
            ORDER BY v.id
        """)

        if not versions:
            console.print("[yellow]No DD versions in graph.[/yellow]")
            console.print("Build with: iter-codex imas dd build")
            return

        # Version table
        version_table = Table(title="DD Versions in Graph")
        version_table.add_column("Version", style="cyan")
        version_table.add_column("Current", justify="center")
        version_table.add_column("Predecessor")

        for v in versions:
            current = "✓" if v["is_current"] else ""
            version_table.add_row(v["version"], current, v["predecessor"] or "—")

        console.print(version_table)

        # Get detailed stats for specific version or overall
        if version_filter:
            stats = gc.query(
                """
                MATCH (p:IMASNode)-[:INTRODUCED_IN]->(v:DDVersion {id: $version})
                WITH count(p) AS paths
                OPTIONAL MATCH (p2:IMASNode)-[:INTRODUCED_IN]->(:DDVersion {id: $version})
                WHERE p2.embedding IS NOT NULL
                RETURN paths, count(p2) AS with_embeddings
            """,
                version=version_filter,
            )

            if stats:
                console.print(f"\n[bold]Version {version_filter}:[/bold]")
                console.print(f"  Paths introduced: {stats[0]['paths']}")
                console.print(f"  With embeddings: {stats[0]['with_embeddings']}")
        else:
            # Overall stats
            overall = gc.query("""
                MATCH (p:IMASNode) WITH count(p) AS total_paths
                MATCH (i:IDS) WITH total_paths, count(i) AS ids_count
                MATCH (u:Unit) WITH total_paths, ids_count, count(u) AS unit_count
                MATCH (c:IMASCoordinateSpec) WITH total_paths, ids_count, unit_count, count(c) AS coord_count
                MATCH (p2:IMASNode) WHERE p2.embedding IS NOT NULL
                WITH total_paths, ids_count, unit_count, coord_count, count(p2) AS with_embeddings
                OPTIONAL MATCH (:IMASNode)-[r:HAS_UNIT]->(:Unit)
                WITH total_paths, ids_count, unit_count, coord_count, with_embeddings, count(r) AS unit_rels
                OPTIONAL MATCH (:IMASNode)-[r2:HAS_COORDINATE]->()
                RETURN total_paths, ids_count, unit_count, coord_count, with_embeddings, unit_rels, count(r2) AS coord_rels
            """)

            if overall:
                s = overall[0]
                stats_table = Table(title="Graph Statistics")
                stats_table.add_column("Metric", style="cyan")
                stats_table.add_column("Count", justify="right")

                stats_table.add_row("IMASNode nodes", str(s["total_paths"]))
                stats_table.add_row("IDS nodes", str(s["ids_count"]))
                stats_table.add_row("Unit nodes", str(s["unit_count"]))
                stats_table.add_row("IMASCoordinateSpec nodes", str(s["coord_count"]))
                stats_table.add_row("Paths with embeddings", str(s["with_embeddings"]))
                stats_table.add_row("HAS_UNIT relationships", str(s["unit_rels"]))
                stats_table.add_row(
                    "HAS_COORDINATE relationships", str(s["coord_rels"])
                )

                console.print()
                console.print(stats_table)

            # Cluster stats
            cluster_stats = gc.query("""
                MATCH (c:IMASSemanticCluster)
                WITH count(c) AS total
                OPTIONAL MATCH (c2:IMASSemanticCluster)
                WHERE c2.label IS NOT NULL
                WITH total, count(c2) AS with_labels
                OPTIONAL MATCH (c3:IMASSemanticCluster)
                WHERE c3.embedding IS NOT NULL
                RETURN total, with_labels, count(c3) AS with_embeddings
            """)
            if cluster_stats and cluster_stats[0]["total"] > 0:
                cs = cluster_stats[0]
                console.print(
                    f"\nIMASSemanticCluster nodes: {cs['total']} "
                    f"({cs['with_labels']} labeled, "
                    f"{cs['with_embeddings']} with embeddings)"
                )

            # IMASNodeChange stats
            change_stats = gc.query("""
                MATCH (pc:IMASNodeChange)
                WITH count(pc) AS total
                OPTIONAL MATCH (pc2:IMASNodeChange {change_type: 'documentation'})
                RETURN total, count(pc2) AS definitions_changed
            """)
            if change_stats and change_stats[0]["total"] > 0:
                cs = change_stats[0]
                console.print(
                    f"IMASNodeChange nodes: {cs['total']} "
                    f"({cs['definitions_changed']} definition changes)"
                )


@dd.command("search")
@click.argument("query")
@click.option("-n", "--limit", default=10, help="Max results (default: 10)")
@click.option("--ids", help="Filter to specific IDS")
@click.option("--version", "-v", "version_filter", help="Filter to DD version")
@click.option(
    "--include-deprecated",
    is_flag=True,
    help="Include deprecated paths in search results (default: active only)",
)
def imas_search(
    query: str,
    limit: int,
    ids: str | None,
    version_filter: str | None,
    include_deprecated: bool,
) -> None:
    """Semantic search for IMAS paths.

    Uses vector embeddings to find paths matching natural language queries.
    By default, only active (non-deprecated) paths are returned.

    \b
    Examples:
        iter-codex imas dd search "electron temperature"
        iter-codex imas dd search "magnetic field boundary" --ids equilibrium
        iter-codex imas dd search "plasma current" -n 20
        iter-codex imas dd search "plasma current" --include-deprecated
    """
    from iter_codex.embeddings.config import EncoderConfig
    from iter_codex.embeddings.encoder import Encoder
    from iter_codex.graph import GraphClient

    config = EncoderConfig(normalize_embeddings=True, use_rich=False)
    encoder = Encoder(config=config)
    embedding = encoder.embed_texts([query])[0].tolist()

    # Build all WHERE conditions as post-filters after SCORE AS score
    all_where: list[str] = ["node.node_category IN $searchable_categories"]
    if ids:
        all_where.append(f"node.id STARTS WITH '{ids}/'")
    if not include_deprecated:
        all_where.append("NOT (node)-[:DEPRECATED_IN]->(:DDVersion)")

    # Build version filter using relationship-based INTRODUCED_IN
    dd_version_join = ""
    extra_params: dict[str, Any] = {}
    if version_filter:
        dd_major = int(version_filter.split(".")[0])
        dd_version_join = (
            "WITH node, score "
            "MATCH (node)-[:INTRODUCED_IN]->(iv:DDVersion) "
            "WHERE toInteger(split(iv.id, '.')[0]) <= $dd_version "
        )
        extra_params["dd_version"] = dd_major

    search_block = (
        "CYPHER 25\n"
        "MATCH (node:IMASNode)\n"
        "SEARCH node IN (\n"
        "  VECTOR INDEX imas_node_embedding\n"
        "  FOR $embedding\n"
        "  LIMIT $search_k\n"
        f") SCORE AS score\n"
        f"WHERE {' AND '.join(all_where)}"
    )

    with GraphClient() as gc:
        results = gc.query(
            f"""
            {search_block}
            {dd_version_join}
            RETURN node.id AS path, score, node.unit AS unit, node.documentation AS doc
            LIMIT $limit
        """,
            embedding=embedding,
            limit=limit,
            search_k=limit * 2,
            searchable_categories=list(SEARCHABLE_CATEGORIES),
            **extra_params,
        )

    if not results:
        console.print(f"[yellow]No results for '{query}'[/yellow]")
        return

    table = Table(title=f"Search: '{query}'")
    table.add_column("Score", style="dim", width=6)
    table.add_column("Path", style="cyan")
    table.add_column("Units", width=8)

    for r in results:
        units = r["unit"] or ""
        table.add_row(f"{r['score']:.3f}", r["path"], units)

    console.print(table)


def _resolve_version(version_spec: str) -> str:
    """Resolve incomplete version specification to a full version."""
    from iter_codex.graph.build_dd import get_all_dd_versions

    all_versions = get_all_dd_versions()

    # If exact match, return it
    if version_spec in all_versions:
        return version_spec

    # Parse the version spec
    parts = version_spec.split(".")
    if len(parts) == 1:
        # Major only (e.g., "4") - find latest in that major
        major = parts[0]
        matching = [v for v in all_versions if v.startswith(f"{major}.")]
        if matching:
            return matching[-1]  # sorted, so last is highest
    elif len(parts) == 2:
        # Major.minor (e.g., "4.1") - find latest patch in that minor
        prefix = f"{parts[0]}.{parts[1]}."
        matching = [v for v in all_versions if v.startswith(prefix)]
        if matching:
            return matching[-1]

    raise ValueError(f"No DD version matching '{version_spec}'")


@dd.command("version")
@click.argument("version", required=False)
@click.option(
    "--available",
    "-a",
    is_flag=True,
    help="Show all available versions from imas-python",
)
@click.option(
    "--list",
    "-l",
    "list_versions",
    is_flag=True,
    help="List all versions in the graph",
)
def imas_version(version: str | None, available: bool, list_versions: bool) -> None:
    """Show DD version info (defaults to latest/current version).

    Without arguments, shows details for the current (latest) DD version.
    Incomplete version numbers are resolved to the latest matching version.

    \b
    Examples:
        iter-codex imas dd version              # Show current version details
        iter-codex imas dd version 4            # Show latest 4.x version
        iter-codex imas dd version 4.0.0        # Show specific version
        iter-codex imas dd version --list       # List all versions in graph
        iter-codex imas dd version --available  # All available versions
    """
    if available:
        from iter_codex.graph.build_dd import get_all_dd_versions

        versions_list = get_all_dd_versions()
        console.print(f"[bold]Available DD versions ({len(versions_list)}):[/bold]")
        # Group by major version
        major_groups: dict[str, list[str]] = {}
        for v in versions_list:
            major = v.split(".")[0]
            major_groups.setdefault(major, []).append(v)

        for major, vers in sorted(major_groups.items()):
            console.print(f"  {major}.x: {', '.join(vers)}")
        return

    from iter_codex.graph import GraphClient

    with GraphClient() as gc:
        if list_versions:
            _show_versions_summary(gc)
        elif version:
            # Resolve incomplete version and show details
            try:
                resolved = _resolve_version(version)
                if resolved != version:
                    console.print(f"[dim]Resolved '{version}' → {resolved}[/dim]")
                _show_version_details(gc, resolved)
            except ValueError as e:
                console.print(f"[red]{e}[/red]")
        else:
            # Default: show details for current version
            current = gc.query(
                "MATCH (v:DDVersion {is_current: true}) RETURN v.id AS version"
            )
            if current:
                _show_version_details(gc, current[0]["version"])
            else:
                console.print("[yellow]No current version set in graph.[/yellow]")
                console.print("Build with: iter-codex imas dd build")


def _show_version_details(gc, version: str) -> None:
    """Show detailed statistics for a specific DD version."""
    # Check version exists
    check = gc.query(
        "MATCH (v:DDVersion {id: $version}) RETURN v",
        version=version,
    )
    if not check:
        console.print(f"[red]Version {version} not found in graph.[/red]")
        return

    # Get version metadata
    meta = gc.query(
        """
        MATCH (v:DDVersion {id: $version})
        RETURN v.is_current AS is_current,
               v.embeddings_built_at AS embeddings_built_at,
               v.embeddings_model AS embeddings_model,
               v.embeddings_count AS embeddings_count
        """,
        version=version,
    )[0]

    # Get path statistics
    stats = gc.query(
        """
        MATCH (v:DDVersion {id: $version})
        OPTIONAL MATCH (introduced:IMASNode)-[:INTRODUCED_IN]->(v)
        WITH v, count(introduced) AS paths_introduced
        OPTIONAL MATCH (deprecated:IMASNode)-[:DEPRECATED_IN]->(v)
        WITH v, paths_introduced, count(deprecated) AS paths_deprecated
        OPTIONAL MATCH (embedded:IMASNode)-[:INTRODUCED_IN]->(v)
        WHERE embedded.embedding IS NOT NULL
        RETURN paths_introduced, paths_deprecated, count(embedded) AS paths_embedded
        """,
        version=version,
    )[0]

    # Get IMASNodeChange statistics
    path_changes = gc.query(
        """
        MATCH (pc:IMASNodeChange)-[:IN_VERSION]->(v:DDVersion {id: $version})
        RETURN pc.change_type AS change_type, count(*) AS count
        ORDER BY count DESC
        LIMIT 10
        """,
        version=version,
    )

    # Display version header
    current_marker = " [green](current)[/green]" if meta["is_current"] else ""
    console.print(f"\n[bold]DD Version {version}{current_marker}[/bold]\n")

    # Path statistics table
    table = Table(title="Path Statistics", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right")

    table.add_row("Paths introduced", str(stats["paths_introduced"]))
    table.add_row("Paths deprecated", str(stats["paths_deprecated"]))
    table.add_row("Paths embedded", str(stats["paths_embedded"]))

    console.print(table)

    # IMASNodeChange statistics if any
    if path_changes:
        pc_table = Table(title="Metadata Changes", show_header=True)
        pc_table.add_column("Change Type", style="magenta")
        pc_table.add_column("Count", justify="right")

        for pc in path_changes:
            pc_table.add_row(pc["change_type"], str(pc["count"]))

        console.print(pc_table)

    # Embeddings metadata
    if meta["embeddings_built_at"]:
        console.print(
            f"\n[dim]Embeddings: {meta['embeddings_count']} paths, "
            f"model: {meta['embeddings_model']}, "
            f"built: {meta['embeddings_built_at']}[/dim]"
        )


def _show_versions_summary(gc) -> None:
    """Show summary of all DD versions in graph."""
    # Count paths INTRODUCED_IN each version
    versions = gc.query("""
        MATCH (v:DDVersion)
        OPTIONAL MATCH (p:IMASNode)-[:INTRODUCED_IN]->(v)
        WITH v, count(p) AS introduced
        OPTIONAL MATCH (p2:IMASNode)-[:INTRODUCED_IN]->(v) WHERE p2.embedding IS NOT NULL
        RETURN v.id AS version, v.is_current AS is_current, introduced, count(p2) AS embedded
        ORDER BY v.id
    """)

    if not versions:
        console.print("[yellow]No versions in graph.[/yellow]")
        console.print("Build with: iter-codex imas dd build")
        return

    console.print("[bold]DD versions in graph:[/bold]")
    for v in versions:
        current = " [green](current)[/green]" if v["is_current"] else ""
        embedded = f", {v['embedded']} embedded" if v["embedded"] else ""
        console.print(
            f"  {v['version']}: {v['introduced']} paths introduced{embedded}{current}"
        )


@dd.command("path-history")
@click.argument("path")
@click.option(
    "--type",
    "-t",
    "change_type",
    help="Filter by change type (documentation, units, data_type, node_type)",
)
def imas_path_history(path: str, change_type: str | None) -> None:
    """Show all definition changes for a specific IMAS path.

    Displays the version-by-version history of metadata changes including
    documentation, units, data_type, and node_type modifications.

    \b
    Examples:
        iter-codex imas dd path-history core_profiles/profiles_1d/electrons/temperature
        iter-codex imas dd path-history equilibrium/time_slice/boundary/psi -t documentation
    """
    from iter_codex.graph import GraphClient

    with GraphClient() as gc:
        # Check the path exists
        exists = gc.query(
            "MATCH (p:IMASNode {id: $path}) RETURN p.id AS id",
            path=path,
        )
        if not exists:
            console.print(f"[red]Path not found: {path}[/red]")
            # Suggest similar paths
            suggestions = gc.query(
                """
                MATCH (p:IMASNode)
                WHERE p.id CONTAINS $fragment
                RETURN p.id AS id
                LIMIT 5
                """,
                fragment=path.split("/")[-1],
            )
            if suggestions:
                console.print("[dim]Did you mean:[/dim]")
                for s in suggestions:
                    console.print(f"  {s['id']}")
            return

        # Build query with optional type filter
        where = "WHERE pc.change_type = $change_type" if change_type else ""
        params = {"path": path}
        if change_type:
            params["change_type"] = change_type

        changes = gc.query(
            f"""
            MATCH (pc:IMASNodeChange)-[:FOR_IMAS_PATH]->(p:IMASNode {{id: $path}})
            MATCH (pc)-[:IN_VERSION]->(v:DDVersion)
            {where}
            RETURN v.id AS version, pc.change_type AS change_type,
                   pc.old_value AS old_value, pc.new_value AS new_value,
                   pc.semantic_type AS semantic_type,
                   pc.keywords_detected AS keywords_detected
            ORDER BY v.id
            """,
            **params,
        )

        # Get introduction version
        intro = gc.query(
            """
            MATCH (p:IMASNode {id: $path})-[:INTRODUCED_IN]->(v:DDVersion)
            RETURN v.id AS version
            """,
            path=path,
        )

        # Get deprecation version if any
        depr = gc.query(
            """
            MATCH (p:IMASNode {id: $path})-[:DEPRECATED_IN]->(v:DDVersion)
            RETURN v.id AS version
            """,
            path=path,
        )

        console.print(f"\n[bold]History for [cyan]{path}[/cyan][/bold]\n")

        if intro:
            console.print(f"Introduced in: [green]{intro[0]['version']}[/green]")
        if depr:
            console.print(f"Deprecated in: [red]{depr[0]['version']}[/red]")

        if not changes:
            console.print("\n[dim]No metadata changes recorded.[/dim]")
            return

        console.print(f"\n[bold]{len(changes)} change(s):[/bold]\n")

        table = Table(show_header=True)
        table.add_column("Version", style="cyan", width=8)
        table.add_column("Field", style="magenta", width=15)
        table.add_column("Old Value", style="red", max_width=40, overflow="fold")
        table.add_column("New Value", style="green", max_width=40, overflow="fold")
        table.add_column("Semantic", style="yellow", width=25)

        for c in changes:
            semantic = c["semantic_type"] or ""
            if c["keywords_detected"]:
                try:
                    kw = json.loads(c["keywords_detected"])
                    if kw:
                        semantic += f" ({', '.join(kw)})"
                except (json.JSONDecodeError, TypeError):
                    pass

            # Truncate long values for display
            old = (c["old_value"] or "")[:120]
            new = (c["new_value"] or "")[:120]
            table.add_row(c["version"], c["change_type"], old, new, semantic)

        console.print(table)


# --- IDS Assembly commands (registered directly on imas group) ---


@imas.command("list")
@click.argument("facility", required=False)
def ids_list(facility: str | None) -> None:
    """List available IDS recipes."""
    from iter_codex.cli.logging import configure_cli_logging
    from iter_codex.ids.assembler import list_recipes

    configure_cli_logging("ids", facility=facility or "all")

    recipes = list_recipes(facility)
    if not recipes:
        click.echo("No recipes found.")
        return

    click.echo(f"{'Facility':<12} {'IDS':<20} {'DD Version':<12} {'Source':<8}")
    click.echo("-" * 52)
    for r in recipes:
        click.echo(
            f"{r['facility']:<12} {r['ids_name']:<20} "
            f"{r['dd_version']:<12} {r.get('source', 'yaml'):<8}"
        )


@imas.command("show")
@click.argument("facility")
@click.argument("ids_name")
@click.option("--epoch", "-e", help="Epoch to show summary for (e.g., p68613).")
def ids_show(facility: str, ids_name: str, epoch: str | None) -> None:
    """Show IDS mapping details and available epochs."""
    from iter_codex.cli.logging import configure_cli_logging
    from iter_codex.ids.assembler import IDSAssembler

    configure_cli_logging("ids", facility=facility)

    assembler = IDSAssembler(facility, ids_name)

    click.echo(f"IDS: {ids_name}")
    click.echo(f"Facility: {facility}")
    click.echo(f"DD version: {assembler.recipe['dd_version']}")
    if provider := assembler.recipe.get("provider"):
        click.echo(f"Provider: {provider}")
    click.echo()

    # List epochs
    epochs = assembler.list_epochs()
    if epochs:
        click.echo(f"Available epochs ({len(epochs)}):")
        for ep in epochs:
            shot_range = f"shots {ep['first_shot']}"
            if ep.get("last_shot"):
                shot_range += f"-{ep['last_shot']}"
            else:
                shot_range += "+"
            desc = ep.get("description", "")
            epoch_short = ep["id"].split(":")[-1]
            click.echo(f"  {epoch_short:<12} {shot_range:<20} {desc}")
    else:
        click.echo("No epochs found in graph.")

    # Show summary for specific epoch
    if epoch:
        click.echo()
        summary = assembler.summary(epoch)
        click.echo(f"Assembly summary for epoch {epoch}:")
        for array_name, stats in summary.get("arrays", {}).items():
            line = f"  {array_name}: {stats['count']} entries"
            if elements := stats.get("total_elements"):
                line += f" ({elements} total elements)"
            click.echo(line)


@imas.command("export")
@click.argument("facility")
@click.argument("ids_name")
@click.option("--epoch", "-e", required=True, help="Epoch version (e.g., p68613).")
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Output path (without extension). Default: {facility}_{ids_name}_{epoch}.",
)
@click.option(
    "--backend",
    "-b",
    type=click.Choice(["hdf5", "netcdf"]),
    default="hdf5",
    help="Storage backend.",
)
def ids_export(
    facility: str,
    ids_name: str,
    epoch: str,
    output: str | None,
    backend: str,
) -> None:
    """Assemble and export an IDS to file."""
    from pathlib import Path

    from iter_codex.cli.logging import configure_cli_logging
    from iter_codex.ids.assembler import IDSAssembler

    configure_cli_logging("ids", facility=facility)

    if output is None:
        output = f"{facility}_{ids_name}_{epoch}"

    assembler = IDSAssembler(facility, ids_name)

    # Show summary first
    summary = assembler.summary(epoch)
    for array_name, stats in summary.get("arrays", {}).items():
        line = f"  {array_name}: {stats['count']} entries"
        if elements := stats.get("total_elements"):
            line += f" ({elements} total elements)"
        click.echo(line)

    # Export
    out_path = assembler.export(Path(output), epoch, backend=backend)
    click.echo(f"Exported {ids_name} to {out_path}")


@imas.command("epochs")
@click.argument("facility")
def ids_epochs(facility: str) -> None:
    """List structural epochs for a facility."""
    from iter_codex.cli.logging import configure_cli_logging
    from iter_codex.graph.client import GraphClient

    configure_cli_logging("ids", facility=facility)

    with GraphClient() as gc:
        epochs = list(
            gc.query(
                """
                MATCH (se:SignalEpoch {facility_id: $facility})
                OPTIONAL MATCH (se)<-[:INTRODUCED_IN]-(dn:SignalNode)
                WITH se, count(dn) AS node_count
                RETURN se.id AS id,
                       se.first_shot AS first_shot,
                       se.last_shot AS last_shot,
                       se.description AS description,
                       se.data_source_name AS source,
                       node_count
                ORDER BY se.first_shot
                """,
                facility=facility,
            )
        )

    if not epochs:
        click.echo(f"No epochs found for {facility}.")
        return

    click.echo(f"{'Epoch':<35} {'Shots':<20} {'Nodes':>6}  {'Description'}")
    click.echo("-" * 90)
    for ep in epochs:
        epoch_id = ep["id"]
        shot_range = str(ep.get("first_shot", "?"))
        if ep.get("last_shot"):
            shot_range += f"-{ep['last_shot']}"
        else:
            shot_range += "+"
        desc = ep.get("description", "")[:40]
        click.echo(f"{epoch_id:<35} {shot_range:<20} {ep['node_count']:>6}  {desc}")
