This file governs the `iter_codex/cli/` subtree — the `iter-codex` CLI commands, the
software release workflow, the MCP serve interface, and the REPL/search tooling it serves.



### Release Workflow

**Standard Names catalog releases are a separate workflow.** The sole
operational recipe—including the live-help flag contract, additive baseline,
reviewer/preview surfaces, fail-closed approval routes, contested resolution,
receipts, and undo—is the scoped
[`standard_names/AGENTS.md`](iter_codex/standard_names/AGENTS.md#release-recipe).
Do not duplicate that runbook here or substitute the software-release commands
below for the catalog flow.

The release CLI is state-machine driven from the latest git tag. **Stable** = `vX.Y.Z`, **RC** = `vX.Y.Z-rcN`. RCs target `origin` (fork); finals target `upstream` (iterorganization) — override with `--remote`. RC releases tolerate dirty worktrees; `--final` requires clean.

```bash
uv run iter-codex release status                     # current state + permitted bumps

# From stable: bump major/minor/patch → vN.Y.Z-rc1 (origin); add --final for direct upstream
uv run iter-codex release --bump minor -m '<msg>'
# From RC mode: re-run iterates rc → rc2/rc3...; --final cuts the stable to upstream
uv run iter-codex release -m '<msg>'
uv run iter-codex release --final -m '<msg>'
# Options: --remote, --skip-git, --dry-run, --version
```

**The CLI does it all:** computes the next version, validates no private fields in the graph, tags DDVersion, pushes graph variants to GHCR (dd-only + full for RC; + per-facility for final), pushes the git tag → triggers CI. CI runs `graph-quality`, `smoke-test`, `build-and-push` to ACR. Azure Web App continuously deploys from ACR (5–15 min lag).

**Workflow:** RC on fork → verify on Azure test (`https://app-imas-mcp-server-test-frc.azurewebsites.net/health`) → PR fork/main → upstream/main → `release --final` from upstream. **Never** push the same tag to both remotes (causes ACR race conditions). RC tags on fork are disposable.

## Command Reference

Every `iter-codex` command, generated from the CLI's own `--help` on 2026-12-07
(122 commands). Each line is the command's first help paragraph. Read the
command's full `--help` before using it, and regenerate this list when you add,
rename or remove a command. Which `sn` command repairs which defect is mapped in
the root [`AGENTS.md`](../../AGENTS.md).

Known defect: `gen-physics-domains` is still declared in `pyproject.toml` but
its module `scripts/gen_physics_domains.py` was deleted, so the script fails
with `ModuleNotFoundError`.

### `(top level)`

| Command | What it does |
|---|---|
| `release` | State-machine release: semantic version bumps, graph publishing, tagging. |
| `serve` | Start the ITER Codex MCP server. |

### `config` — Manage private facility configs, secrets, and local-host settings

| Command | What it does |
|---|---|
| `config local-hosts` | Show which hosts are treated as local on this machine. |
| `config private pull` | Pull private YAML files from GitHub Gist. |
| `config private push` | Push private YAML files to a secret GitHub Gist. |
| `config private status` | Show private YAML file status and gist configuration. |
| `config secrets pull` | Pull .env from remote project directory. |
| `config secrets push` | Push .env to remote project directory. |
| `config secrets status` | Show local .env status. |

### `credentials` — Manage service credentials

| Command | What it does |
|---|---|
| `credentials delete` | Delete stored credentials for a service. |
| `credentials get` | Retrieve credentials for a service. |
| `credentials list` | List known credential services. |
| `credentials set` | Store credentials for a service. |
| `credentials status` | Show keyring status and troubleshooting info. |

### `discover` — Discover facility resources with graph-led exploration

| Command | What it does |
|---|---|
| `discover clear` | Clear discovered data for a facility. |
| `discover group-enrich` | Describe archive component groups and compose their member descriptions. |
| `discover inspect` | Inspect scanned and scored paths from the graph. |
| `discover run` *(hidden)* | Run the selected discovery domains for a facility. |
| `discover seed` | Seed facility root paths without scanning. |
| `discover status` | Show discovery statistics for a facility. |

### `embed` — Manage GPU embedding server

| Command | What it does |
|---|---|
| `embed logs` | View embedding server logs. |
| `embed restart` | Restart the embedding server (stop + start). |
| `embed service` | Manage embedding server as systemd user service. |
| `embed start` | Start the embedding server. |
| `embed status` | Check embedding server status. |
| `embed stop` | Stop the embedding server. |

### `facilities` — Manage facility configurations

| Command | What it does |
|---|---|
| `facilities list` | List all registered facilities. |
| `facilities show` | Show detailed configuration for a facility. |

### `graph` — Manage graph database lifecycle

| Command | What it does |
|---|---|
| `graph clear` | Clear all data from the graph database. |
| `graph export` | Export graph database to archive. |
| `graph facility add` | Add a facility to the graph identity. |
| `graph facility list` | List facilities in the graph identity. |
| `graph facility remove` | Remove a facility from the graph identity. |
| `graph fetch` | Fetch graph archive from GHCR without loading. |
| `graph init` | Initialize a new graph instance. |
| `graph list` | List graph instances. |
| `graph load` | Load graph database from archive. |
| `graph profiles` | List Neo4j location profiles and their port assignments. |
| `graph prune` | Prune old graph versions from GHCR. |
| `graph pull` | Pull graph from GHCR and load it (convenience for fetch + load). |
| `graph push` | Push graph archive to GHCR. |
| `graph secure` | Rotate the Neo4j server password. |
| `graph shell` | Open Cypher shell to Neo4j. |
| `graph start` | Start Neo4j server. |
| `graph status` | Show Neo4j graph status with color-coded SLURM resource usage. |
| `graph stop` | Stop Neo4j server. |
| `graph switch` | Switch the active graph. |
| `graph tags` | List available graph versions in GHCR. |

### `host` — Node load monitoring and SSH target management

| Command | What it does |
|---|---|
| `host add` | Add a new SSH host entry to ~/.ssh/config. |
| `host kill` | Kill iter-codex processes on remote facility nodes. |
| `host status` | Check SSH connectivity to configured facilities. |
| `host survey` *(hidden)* | Survey login nodes on a facility with load and process info. |

### `hpc` — Manage SLURM HPC jobs for heavy workloads

| Command | What it does |
|---|---|
| `hpc attach` | Attach to a running interactive SLURM job. |
| `hpc cancel` | Cancel SLURM HPC jobs. |
| `hpc info` | Show SLURM cluster information relevant to iter-codex. |
| `hpc run` | Run a command on a SLURM compute node. |
| `hpc shell` | Start an interactive shell on a SLURM compute node. |
| `hpc status` | Show active SLURM HPC jobs. |
| `hpc submit` | Submit a background batch job to SLURM. |

### `imas` — IMAS data dictionary, mappings, and IDS assembly

| Command | What it does |
|---|---|
| `imas dd build` | Build the IMAS Data Dictionary Knowledge Graph. |
| `imas dd path-history` | Show all definition changes for a specific IMAS path. |
| `imas dd refresh-domains` | Re-apply the IDS-to-domain map to the graph. |
| `imas dd search` | Semantic search for IMAS paths. |
| `imas dd status` | Show IMAS DD graph statistics. |
| `imas dd update` | Roll the DD graph's version horizon forward — incrementally, SN-link-safe. |
| `imas dd version` | Show DD version info (defaults to latest/current version). |
| `imas epochs` | List structural epochs for a facility. |
| `imas export` | Assemble and export an IDS to file. |
| `imas list` | List available IDS recipes. |
| `imas map activate` | Promote a mapping to active status for use by the assembler. |
| `imas map clear` | Remove a mapping and its relationships from the graph. |
| `imas map export` | Export existing mappings with their facility signal members. |
| `imas map run` | Run the IMAS signal mapping pipeline. |
| `imas map show` | Show detailed mapping for a facility/IDS pair. |
| `imas map status` | Show mapping status for a facility. |
| `imas map validate` | Validate existing mapping paths, transforms, units, and coverage. |
| `imas show` | Show IDS mapping details and available epochs. |

### `sn` — Standard name generation and management

| Command | What it does |
|---|---|
| `sn approve` | Fold a reviewed catalog PR back into the graph ledger (id-matched, review-only). |
| `sn attach` | Attach one unbound DD path to the standard name it realizes. |
| `sn bench` | Benchmark LLM models on standard name generation. |
| `sn clear` | Wipe every Standard Name the pipeline has produced. |
| `sn coverage` | Pre-run coverage report: how many names do we expect to mint? |
| `sn ddgap` | Report, inspect, and disposition Data Dictionary defect evidence. |
| `sn ddres list` | List every active graph resolution. |
| `sn ddres show` | Show one exact graph resolution and its durable provenance. |
| `sn detach` | Detach one DD path from a standard name it does not realize. |
| `sn edit` | Attach a steered edit proposal to STANDARD_NAME and review it inline. |
| `sn harmonize` | Pattern-family harmonization: report by default, apply with `--apply`. |
| `sn preview` | Preview standard names via ISN catalog-site. |
| `sn provenance-cleanup` | Manifest or compact unapproved superseded candidate history. |
| `sn prune` | Delete a subset of StandardName nodes (scoped by filters). |
| `sn realign-segments` | Realign STANDARD_NAME's grammar segment columns with its own id. |
| `sn reclassify` | Reassign STANDARD_NAME's physics domain with recorded provenance. |
| `sn recover-terminal-attachments` | Plan or recover one exact terminal-binding cohort with full CAS fencing. |
| `sn release` | Release standard names to the ISNC catalog. |
| `sn release-refine-claim` | Release one stranded refine claim without changing lifecycle authority. |
| `sn release-unproduced-attempts` | Give back the documentation admissions an attempt spent while its generation produced nothing. |
| `sn remove-lineage` | Remove one incorrect successor-to-predecessor lineage relationship. |
| `sn remove-source-backing` | Remove one incorrect source-to-DD-path backing relationship. |
| `sn rescore` | Re-score a stranded non-accepted name with a fresh review quorum. |
| `sn resolve` | Apply a contested proposal and approve it over the rubric, on the record. |
| `sn restage-accepted` | Restage an exact accepted-unscored cohort for ordinary name review. |
| `sn restore apply` | Preview or apply one signed archive reconstruction. |
| `sn restore compose` | Sign one archive extraction into an authority the adapter accepts. |
| `sn retry` | Return explicitly selected blocked sources to the composition queue. |
| `sn revert` | Drop a contested name back to 'accepted', re-opening it for a later batch. |
| `sn review` | Review standard names with 3-layer pipeline. |
| `sn run` | Generate standard names from a source. |
| `sn source-hint` | Steer composition of one exact DD source without overriding DD authority. |
| `sn sourceless` | Count live names that no source produces, under one rule and no exemption. |
| `sn status` | Show standard name statistics. |
| `sn supersede` | Fold OLD_NAME into an already-existing accepted name. |
| `sn vocab-adjudicate` | Validate and apply reviewed vocabulary-gap actions atomically. |

### `tools` — Manage development tools and Python environment

| Command | What it does |
|---|---|
| `tools install` | Install development environment on a target. |
| `tools list` | List all available development tools. |
| `tools status` | Show complete environment status on a target. |
| `tools update` | Update outdated tools on a target. |

### `tunnel` — Manage SSH tunnels to remote services

| Command | What it does |
|---|---|
| `tunnel reclaim` | Free reverse-forward ports a dropped tunnel session holds on this host. |
| `tunnel service` | Manage persistent SSH tunnels via systemd + autossh. |
| `tunnel service-run` *(hidden)* | Run the persistent systemd tunnel supervisor in the foreground. |
| `tunnel start` | Start SSH tunnels to remote services. |
| `tunnel status` | Show active SSH tunnels across all services. |
| `tunnel stop` | Stop SSH tunnels. |

## CLI Logs

All discovery and DD CLI commands write DEBUG-level rotating logs to disk. The rich progress display suppresses most log output to keep the TUI clean, but full details are always available in the log files.

**Log directory:** `~/.local/share/iter-codex/logs/`

**Log naming:** `{command}_{facility}.log` (e.g. `paths_tcv.log`, `wiki_jet.log`, `imas_dd.log`). Logs rotate at 10 MB with 3 backups.

```bash
tail -f ~/.local/share/iter-codex/logs/paths_tcv.log  # Follow live
rg "ERROR|WARNING" ~/.local/share/iter-codex/logs/     # Find errors
```

(The no-pipe rule from [Command Execution](../AGENTS.md#command-execution) applies here too — logs are already on disk; never redirect CLI output.)

## Python REPL

`repl()` is a persistent MCP REPL for custom queries not covered by the search tools. **Prefer `search_signals`/`search_docs`/`search_code`/`search_dd_paths` first** — they handle embeddings, multi-index fan-out, enrichment, and formatting in one call.

Use `repl()` for: signal→IMAS mapping, facility overviews, flexible `graph_search()`, raw Cypher, or chaining domain functions. Chain operations in a single call — each call has overhead. Before raw Cypher, call `schema_for(task='wiki')` to get node labels/properties/relationships/enums from the LinkML schemas (`get_schema()` for the full object; `repl_help()` for the API reference). **Never guess property names.** Format structured results with `as_table(pick(results, 'col1', 'col2'))`.

## Quick Reference

**Primary MCP tools** — use these first, they return formatted reports:

| Task | MCP Tool |
|------|----------|
| Signal lookup | `search_signals("plasma current", facility="tcv")` |
| Documentation | `search_docs("fishbone instabilities", facility="jet")` |
| Code examples | `search_code("equilibrium reconstruction", facility="tcv")` |
| IMAS DD paths | `search_dd_paths("electron temperature", facility="tcv")` — results include semantic cluster labels and "See Also" cross-IDS siblings for top hits |
| Full content | `fetch_content("jet:Fishbone_proposal_2018.ppt")` — use IDs/URLs from search results |

**repl() REPL** — for custom queries not covered by the search tools:

| Task | Command |
|------|---------|
| Wiki keyword | `repl("print(find_wiki(text_contains='fishbone'))")` |
| Page chunks | `repl("print(wiki_page_chunks('equilibrium', facility='tcv'))")` |
| Signal→IMAS map | `repl("print(map_signals_to_imas(facility='tcv', physics_domain='magnetics'))")` |
| Graph search | `repl("print(graph_search('WikiChunk', where={'text__contains': 'IMAS'}))")` |
| Format table | `repl("print(as_table(find_signals('ip', facility='tcv')))")` |
| Facility info | `repl("print(get_facility('tcv'))")` |
| Raw Cypher | `repl("print(query('MATCH (n) RETURN n.id LIMIT 5'))")` |
| Add to graph | `add_to_graph('SourceFile', [...])` |
| Remote command | `ssh facility "rg pattern /path"` |

Chain multiple operations in a single `repl()` call to minimize round-trips.

## MCP Server Deployment

Add `--transport streamable-http` (containers/HTTP) or `--transport stdio`
(VS Code, Claude Desktop) to any mode below.

| Deployment | Command | Tools available |
|------------|---------|-----------------|
| Development | `iter-codex serve` | All (REPL, search, write, infrastructure) |
| Public / read-only | `iter-codex serve --read-only` | Search and read only |
| DD-only container | `iter-codex serve --dd-only` | DD search and read only (implies read-only) |

## Fallback: MCP Server Not Running

```bash
uv run iter-codex graph status          # Graph operations
uv run iter-codex graph shell           # Interactive Cypher
uv run pytest                           # Testing
```

Discovery health checks probe the local model router or provider key-info endpoint without generating model tokens. Model endpoints are configured per seat; their serving lifecycle belongs to the service that hosts them.
