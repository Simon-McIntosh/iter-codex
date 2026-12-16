# Agent Guidelines

> **Shared guardrails** (git safety, parallel-agent rules, model selection,
> compute infrastructure, commit discipline) live in `~/.agents/AGENTS.md`.
> This file covers **repo-specific** domain knowledge only.

Use terminal for direct ops (`rg`, `fd`, `git`), MCP `repl()` for chained processing + graph queries, `uv run` for tests/CLI. Conventional commits. **Always commit and push after every file modification — no confirmation, no asking.** Never use `vscode_askQuestions` or other interactive VS Code dialogs — put questions inline in the chat response.

**Git sync (fork-based):** All work on the fork's `main` branch. Merge on pull — never rebase, never use feature branches (the release CLI requires `main`). Pull before work and before push: `git pull origin main && git push origin main`. Push to `origin`, **never directly to `upstream`** — final releases go via the release CLI. Commit your own files before pulling a dirty worktree. See `~/.agents/AGENTS.md` for clone setup, banned commands, and stash ban. Release workflow detail in [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md) (Release Workflow) for the package itself, and in [`iter_codex/standard_names/AGENTS.md`](iter_codex/standard_names/AGENTS.md) (Release recipe) for every standard-name catalog release.

## Scoped References

Reference material now lives in the subtree that owns the code; this root file
keeps only what a worker editing any file needs, plus these pointers.

- **Model & Tool Configuration** — [`iter_codex/config/AGENTS.md`](iter_codex/config/AGENTS.md) (pyproject model seats, `get_model` accessors)
- **Schema System** + design guidelines + schema-driven testing — [`iter_codex/graph/AGENTS.md`](iter_codex/graph/AGENTS.md)
- **Facility Configuration** — [`iter_codex/config/AGENTS.md`](iter_codex/config/AGENTS.md) (facility YAML, `get_facility`)
- **Graph State Machine** (claim patterns, FacilityPath lifecycle) — [`iter_codex/discovery/AGENTS.md`](iter_codex/discovery/AGENTS.md)
- **SourceFile Lifecycle** — [`iter_codex/ingestion/AGENTS.md`](iter_codex/ingestion/AGENTS.md)
- **LLM Access** — [`iter_codex/llm/AGENTS.md`](iter_codex/llm/AGENTS.md) (call layer, prompts, routing, service tagging)
- **Exploration** (persistence, data classification) — [`iter_codex/discovery/AGENTS.md`](iter_codex/discovery/AGENTS.md)
- **Graph Operations** (zero-row rule, Cypher, Neo4j mgmt, lock files, vector/semantic search) **+ how to dispatch graph work, and checkpointing** — [`iter_codex/graph/AGENTS.md`](iter_codex/graph/AGENTS.md)
- **Services** — Neo4j connection in [`iter_codex/graph/AGENTS.md`](iter_codex/graph/AGENTS.md); **Embedding server** in [`iter_codex/embeddings/AGENTS.md`](iter_codex/embeddings/AGENTS.md)
- **Standard Name releases — every catalog cut, tag, and review PR** — [`iter_codex/standard_names/AGENTS.md`](iter_codex/standard_names/AGENTS.md) (Release recipe). This is the authoritative runbook for releasing names to the catalog; read it before any release activity that touches standard names.
- **Software Release Workflow** (the `iter-codex` package itself, not the catalog) — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md)
- **Standard Names** (pipeline, family harmonization, lifecycle, naming) — [`iter_codex/core/AGENTS.md`](iter_codex/core/AGENTS.md)
- **Remote Tools** — [`iter_codex/config/AGENTS.md`](iter_codex/config/AGENTS.md) (rg/fd/eza/tokei/uv, remote Python)
- **CLI Logs** — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md)
- **Python REPL** — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md)
- **Quick Reference** (MCP tool table) — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md)
- **Feature Plan Documentation** — [`docs/AGENTS.md`](docs/AGENTS.md)
- **MCP Server Deployment** — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md)
- **Fallback: MCP Server Not Running** — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md)
- **Full `iter-codex` command reference** (every command, one line each) — [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md) (Command Reference)

## The `iter-codex` CLI — Read Its Help Before Calling A Path Missing

**A blocker that says "no sanctioned command does X" must name the `--help`
pages it read.** Run `uv run iter-codex <group> --help`, then `--help` on each
candidate subcommand, before you report that a repair has no path. Measured
2026-12-07: an equilibrium release run stopped on five names, reporting that no
command could rewrite an accepted name's definition or correct a unit. Every one
of those repairs already had a command (`sn edit --axis docs`, `sn supersede`,
`sn detach`/`sn attach`, `sn reclassify`), all present before that run began on
2026-11-29. The
claim passed through the coordinator to the lead unchecked and held the release
for a day.

The CLI has 122 commands: 12 groups and two top-level commands (`serve`, `release`). The full list, one line per command, is
the Command Reference in [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md).
The groups:

| Group | Purpose |
|---|---|
| `sn` | Standard names: generate (`run`), review, edit and repair, release to the catalog |
| `imas dd` | Build, update and search the Data Dictionary graph |
| `imas map` / `imas export` | Map facility signals to IDS paths; assemble and export an IDS |
| `discover` | Graph-led discovery of facility files, signals, wikis and code |
| `graph` | Neo4j lifecycle: start/stop/status, export/load, push/pull to GHCR, shell |
| `embed` | The GPU embedding server: start/stop/status/logs/service |
| `serve` | Start the MCP server (`--read-only`, `--dd-only`) |
| `release` | Release the `iter-codex` package itself (not the catalog; that is `sn release`) |
| `hpc` | SLURM jobs: run, submit, shell, status, cancel |
| `host` / `tunnel` | SSH targets, node load, persistent tunnels |
| `facilities` / `config` / `credentials` | Facility configs, private YAML, `.env` sync, keyring |
| `tools` | Install and update the remote development toolchain |

Other console scripts from `pyproject.toml`: `build-models` (Pydantic models
from LinkML), `build-schemas`, `build-path-map`, `build-clusters`,
`build-embeddings`, `build-database`, `map-ids-domains`, `ingest-mdsplus`, and
`dd-version` (list, switch and build DD versions).

### Which `sn` command repairs which defect

Every change to a standard name goes through one of these commands, never
through hand-written Cypher. Each writes a recorded change and, where the
content changes, re-enters review. Most take `--reason` (mandatory) and
`--dry-run`; read the command's `--help` for its refusals before applying.

| Defect | Command |
|---|---|
| Wrong spelling; the right one is free | `sn edit NAME --rename NEW --reason …`. Use `--scope family` or `--scope subtree` to carry descendants, plus `--include-accepted` / `--override-edits` when they block. |
| The right spelling already exists as another live name (a duplicate, or a reciprocal held by another name) | `sn supersede OLD --into EXISTING` |
| A fold that should not stand | `sn reverse-fold OLD --into SURVIVOR --reason …` restores the retired name from the text the fold recorded, moves its sources back, and closes the lineage edge with a recorded reversal. `--dry-run` prints every change. It refuses a pair whose names have been written since the fold, naming what moved. |
| Wrong description or documentation, at any stage including accepted | `sn edit NAME --hint "…" --axis docs --reason …`. It resets the documentation stage and regenerates the description and documentation, then reviews them. Or use `--docs "<full text>"` to supply the replacement documentation. |
| Name needs redesign, but no exact spelling is known | `sn edit NAME --hint "…" --axis name`. Only for a name that can re-enter generation: an accepted or exhausted name refuses a name hint, so propose a `--rename`. |
| Wrong unit | There is no unit command: the unit comes from the DD source. If the name means a different quantity than its source, rename or supersede the name, or move the source (`sn detach` then `sn attach`). If the source's own unit is wrong, record it with `sn ddgap PATH --kind unit_defect`. |
| A DD path is bound to the wrong name | `sn detach PATH NAME`, then `sn attach PATH RIGHT_NAME`. `detach` refuses to orphan a name; that case is a rename. |
| An unbound DD path | `sn attach PATH NAME` |
| Wrong physics domain | `sn reclassify NAME --domain D --reason …` (a domain is not an edit axis) |
| Wrong structural kind | `sn edit NAME --kind K` previews; add `--apply` |
| Grammar segment columns disagree with the id | `sn realign-segments NAME` |
| Stuck at exhausted, or reviewed but below threshold | `sn rescore NAME` |
| Accepted but never name-scored | `sn restage-accepted NAMES… --include-accepted --apply` |
| A reviewer's catalog-PR edit failed re-review (contested) | `sn resolve NAME --override --reason …` keeps the human wording; `sn revert NAME` discards it |
| A merged catalog PR to fold back into the graph | `sn approve --pr <url>` |
| A blocked or skipped source | `sn retry --failed/--skipped PATH… --reason …` |
| Steer how one DD source is composed | `sn source-hint PATH --hint …` |
| A wrong lineage edge, or a wrong source-to-path backing | `sn remove-lineage SUCC PRED`, `sn remove-source-backing SOURCE PATH` |
| A lost archived identity | `sn restore compose`, then `sn restore apply` |
| A pattern family that drifts | `sn harmonize --family F` (report), then add `--apply` |
| Reviewed vocabulary-gap actions | `sn vocab-adjudicate FILE` (dry run), then add `--apply` |
| A stranded refine claim | `sn release-refine-claim NAME …` |
| Names closed by documentation attempts that produced nothing | `sn release-unproduced-attempts` (dry run), then the same with `--apply` and the printed `--manifest-sha256`; `--undo <record>` reverses it |
| Live names that no source produces | `sn sourceless` counts them |

How `sn edit` modes behave in detail is in the `sn-edit` skill
(`.claude/skills/sn-edit/SKILL.md`). Catalog releases are in
[`iter_codex/standard_names/AGENTS.md`](iter_codex/standard_names/AGENTS.md).

## Graph Work Is The Repository's Critical Path

Almost every capability here resolves through the knowledge graph, so a node that
reaches Neo4j wrongly fails in ways that look like something else. **Read
[Dispatching graph work](iter_codex/graph/AGENTS.md) before dispatching or
writing any node that touches the graph.** The five that cost the most when
missed:

1. **`review` and `investigate` can never reach Neo4j.** They resolve to a
   read-only sandbox and are not execution-capable, so a live query routed there
   fails before it starts and reads as a credential fault. Live graph work goes
   to `test` or `implement`.
2. **A worktree without the `.env` symlink fails auth before doing any work.**
   That is a provisioning fault, never evidence the credential is wrong.
3. **Derive a gate from what the change can reach, not from where its code
   lives.** `iter_codex/standard_names/graph_ops.py` is Cypher in the
   standard-names package: gate it with `tests/standard_names`. Gating two such
   commits on `tests/graph` alone hid 22 added failures for hours (2026-09-05).
4. **The default markers exclude `graph`, so Cypher you edit is never
   executed.** Proving a modified statement parses needs `-m graph` against a
   live database, or an `EXPLAIN` per statement. A green default run says nothing
   about validity.
5. **A missing property returns zero rows, not an error** — so a query can be
   confidently wrong and completely silent. The binding rule and its detector are
   in the graph file.

**Provisioning, in one line:** link what must be shared (`.env`, `.venv`), copy
what must diverge (the gitignored generated models). Symlinking a generated model
lets a worktree's `build-models --force` write through into the main checkout and
replace every peer's models — the `uv sync`-from-a-worktree hazard in a new
costume.

**Dispatch places the two links and none of the copies, so place them yourself
right after every dispatch.** Measured 2026-09-08 across four worktrees: `.venv`
and `.env` resolved correctly and all five generated files were absent, which
fails as an import error inside the worker rather than as a provisioning
message. They are `iter_codex/graph/models.py`, `iter_codex/graph/dd_models.py`,
`iter_codex/config/models.py`, `iter_codex/graph/schema_context_data.py` and
`agents/schema-reference.md` — the same set the never-stage rule below names.
Copy each one (`cp -n`), never symlink, for the write-through reason above.

**A fenced worker cannot run bare `ssh`, so every brief that reaches a facility
host carries the wrapper below before its first remote call.** Inside the
bwrap user namespace reckon's fence creates, the root-owned system include
`/etc/ssh/ssh_config.d/50-redhat.conf` appears owned by `nobody` and OpenSSH
refuses to parse its configuration at all: `Bad owner or permissions on
/etc/ssh/ssh_config.d/50-redhat.conf`. Every subprocess that resolves `ssh` from
`PATH` then fails — `iter_codex/remote/executor.py`, the wiki scraper's document
fetch (which surfaces as `curl failed: Bad owner …`) and a plain `ssh <host>` —
and the symptom reads like a remote outage. Measured 2026-10-05 by three
independent nodes on `98dci4-clu-2018`. The wrapper loads only the user's own
config, so hosts, ports, jump hops and identities are exactly the ones
`~/.ssh/config` already defines; it changes nothing about how a facility sees
the connection:

```bash
mkdir -p /tmp/sshwrap && printf '#!/bin/sh\nexec /usr/bin/ssh -F "$HOME/.ssh/config" "$@"\n' > /tmp/sshwrap/ssh \
  && chmod +x /tmp/sshwrap/ssh && export PATH=/tmp/sshwrap:$PATH
ssh -o BatchMode=yes <host> hostname     # positive control before any remote work
```

The executor must not drop the system config to suit one sandbox, so the
durable fix is reckon's fence (plan `a-worker-cannot-write-your-home`); until
it lands, a worker reporting "the tunnel is down" is checked from the
coordinator's own shell first, because a genuine hop outage looks identical
from inside the worker (both happened on 2026-10-05).

**When the graph goes away, read `squeue -u $USER -n codex-neo4j` before the
error.** A job a few minutes old is a restart, usually the daily offsite-push
check (`iter-codex-graph-push.timer` on `98dci4-srv-1006`, 00:00 Europe/Paris),
which stops the graph for about three minutes when a weekly push is due and the
graph is idle. No job means it is down; start it from a login node. After any
restart, an `ERROR` in `~/.local/share/iter-codex/services/codex-neo4j.log` means
stop every writer and run the offline consistency check before anyone writes
again. Never stop the graph with a bare `scancel` or touch its store files while
the job is listed. The steps for each case are in "When the graph goes away" in
[`iter_codex/graph/AGENTS.md`](iter_codex/graph/AGENTS.md).

**Checkpointing:** one verified checkpoint protects a body of work, taken from the
main checkout; there is no recurring backup discipline. It stops the database, so
every graph-touching worker must be at rest. A bare export lands in `EXPORTS_DIR`;
`-o` can place it in `BACKUPS_DIR`, and the currency instrument scans both. Detail
in the graph file.

## Project Philosophy

Greenfield project, no backwards compatibility. Remove deprecated code decisively, update all usages when patterns change, prefer explicit over clever, prefer good names over "enhanced/new/refactored". Exploration notes belong in facility YAML; `docs/` is for mature infrastructure only.

- **Stale context kills.** If your session is more than a few hours old, your memory of file contents may be wrong. Re-read every file from disk before modifying — never write code from memory.
- **Build on common infrastructure.** Search for existing utilities (remote SSH execution, graph queries, file parsing, LLM calls all have canonical patterns) before implementing. Extract shared patterns to `iter_codex/remote/` or `iter_codex/graph/`. Never inline SSH subprocess calls — use `run_python_script()` / `async_run_python_script()` from `iter_codex.remote.executor` with scripts in `iter_codex/remote/scripts/`.
- **One source of truth.** When a feature applies across domains (e.g. `files` and `wiki` discovery share `discovery/base/`), implement it once. If data is already in the graph (public repos via `SoftwareRepo` nodes, etc.), query the graph — don't re-derive locally.

## Compute Infrastructure

Compute-node discipline follows `~/.agents/AGENTS.md`. Repo-specific: check `~/.agents/skills/` for site-specific SLURM partition names, modules, and resource templates. Use `-march=x86-64-v3` for portable binaries.

### Live graph work runs on a compute partition like any other heavy job

**There is no longer a graph exception to the login-node ban.** `GraphClient()`
resolves a SLURM-scheduled service by discovery rather than by hostname, so it
connects from inside a SLURM step exactly as it does on a login node. Measured
2026-09-18 through the same environment, one probe on each:

| Host | Resolved URI | `count(StandardName)` |
|---|---|---|
| login `98dci4-srv-1006` | `bolt://98dci4-gpu-0002:7687` | 5130 |
| compute `98dci4-clu-3141` | `bolt://98dci4-gpu-0002:7687` | 5130 |

Before that repair the client took its remote auto-tunnel branch inside a SLURM
step — `ssh iter` is refused on port 22 there — and returned a loopback address it
had never established. Every live-graph command failed before doing any work, and
the failure read as a credential or connection fault rather than as a placement
error. **That is fixed, so a graph failure inside a SLURM step is now a real
failure**: investigate it, rather than working around it by moving to the login
node. `NEO4J_URI`, when set, still overrides resolution everywhere.

**An exception still exists for a genuinely login-local endpoint** — one with no
discovery path from inside the cluster. It is no longer a standing category with a
known member, and the graph is the reason to be sceptical of any new claim to it:
it looked unreachable for months while the cause was a resolution bug. Measure a
dependency from a compute node before admitting work under this exception, and say
in the manifest that you used it and why. Work admitted under it carries the burden
the ban protects against:

- **Bound it before you run it.** Name the row set. An indexed read over a named
  cohort is in scope; a whole-graph scan, an unbounded traversal, or a cartesian
  product over a large label is not, regardless of where it runs.
- **Ten seconds per query is the ceiling.** If a single query exceeds it, stop and
  report rather than pressing on. Splitting a scan into a hundred fast queries is not
  a way around this — the ceiling is on the work, not the statement.
- **Never pair it with heavy local compute.** Read the endpoint on the login node,
  then do the analysis wherever it belongs. The exception buys connectivity, not CPU.

**A `repl()` or Cypher result must also be bounded at the caller.** An unbounded
result killed the MCP transport on 2026-09-08: the client disconnects a stdio server
that writes more than 16 MB without a JSON-RPC message boundary, and one query's
output was enough. That 16 MB is the *client's* guard, not a server-side limit — do
not look for a server check that does not exist.

**Bounding a result is not about placement.** The two paragraphs above apply
wherever the query runs — a login node, a debug partition, or a worker. `-m graph`
runs and live-graph CLI commands are ordinary heavy jobs and belong on a partition.

## Command Execution

**CRITICAL: Always use `uv run` for project Python code.** This project manages dependencies (including `imas`) via `uv`. Running `python` or `python -m pytest` directly will miss project dependencies and fail with `ModuleNotFoundError`. Always use `uv run python`, `uv run pytest`, `uv run iter-codex`, etc.

**CRITICAL: Never pipe, tee, or redirect CLI output.** All `iter-codex` CLI commands auto-log full DEBUG output to `~/.local/share/iter-codex/logs/<command>_<facility>.log`. Piping (`|`), teeing (`tee`), or redirecting (`>`, `2>&1`) to files prevents auto-approval of terminal commands, stalling agentic workflows. Run commands directly and read the log file afterwards.

**Decision tree:**
1. Single command, local → Terminal directly (`rg`, `fd`, `tokei`, `uv run`)
2. Single command, remote → SSH (`ssh facility "command"`)
3. Chained processing → `repl()` with `run()` (auto-detects local/remote)
4. Graph queries / MCP → `repl()` with `query()`, `add_to_graph()`, etc.

**MCP tool routing:**
- Dedicated MCP tools for single operations: `add_to_graph()`, `get_graph_schema()`, `update_facility_config()`
- `repl()` REPL for chained processing, Cypher queries, IMAS/COCOS operations
- Terminal for `rg`, `fd`, `git`, `uv run`; SSH for remote single commands

**Serve modes:** `iter-codex serve` exposes all tools; `--read-only` suppresses write tools (`repl()`, `add_to_graph()`, `update_facility_config()`), leaving search/read only; `--dd-only` hides facility tools and **implies `--read-only`** (auto-detected from a DD-only graph). Full topology + transports in [`iter_codex/cli/AGENTS.md`](iter_codex/cli/AGENTS.md) (MCP Server Deployment).

## Commit Workflow

Follow the Pre-Commit Hook Policy in `~/.agents/AGENTS.md` (ruff `--fix` + `format` before staging, conventional commits, no `git add -A`). Breaking changes use `BREAKING CHANGE:` footer, not `type!:` suffix.

**The local pre-commit git hook is uninstalled in this repo (2026-06-11, user mandate).** The pre-commit framework stashes unstaged files around every commit — unsafe when parallel agents hold in-flight edits in the same worktree. Do NOT re-install it (`pre-commit install` is banned). Run the equivalent checks manually before staging: `uv run ruff check --fix` + `uv run ruff format` on touched files, and never commit secrets (gitleaks runs in CI).

**Never stage in this repo:** auto-generated files (`models.py`, `dd_models.py`, `config/models.py`, `agents/schema-reference.md`, `schema_context_data.py`), `*_private.yaml`, anything in `.gitignore`.

### Worktrees

Commits in worktrees are NOT on `main` until merged. Always merge immediately:

```bash
WORKTREE_HEAD=$(git rev-parse HEAD)
cd /home/ITER/mcintos/Code/imas-codex
git merge --no-ff $WORKTREE_HEAD -m "merge: worktree changes for <description>"
git push origin main
```

### Sub-Agent Runtime Routing

The current user prompt and coordinator own agent model, effort, and
concurrency choices. Every worker dispatch states those runtime choices
explicitly; this repository defines no fixed provider family, named-model
preference, ban, or relative model hierarchy.

Task prompts still describe physics risk, coupling, verification, and file
scope so the coordinator can route work appropriately. LLM-pipeline model
seats for Standard Names and DD enrichment remain application configuration in
`pyproject.toml`; they are independent of agent and sub-agent routing.

### Parallel Agents

Multiple agents may edit this repo simultaneously on `main`. Assume another agent is doing so right now.

**Verify before modifying:** re-read files from disk (your in-memory view may be hours old); check `git log --oneline -5 -- <file>` for unfamiliar commits. If you see unfamiliar names/imports, assume they are correct — don't revert.

**Banned destructive commands:** see `~/.agents/AGENTS.md` for the table and stash ban. Auto-generated files (`models.py`, `dd_models.py`, `schema_context_data.py`) are gitignored but make the worktree look dirty — never stage and never `git restore` them (which is also why merge, not rebase, is the pull policy).

**Pre-existing test failures:** stash-free verification via `git log --since="1 day ago" -- <test>` and `git show HEAD:<test>`; trust the failure timestamp. File a blocker todo and scope your work around it.

**Dispatch preamble:** use the one in `~/.agents/AGENTS.md` with `{BRANCH}=main`.

**Session hygiene:** close sessions when done (`ctrl+d`/`/exit`); audit `ps aux | grep copilot` and kill stale processes — idle agents with old context are the #1 cause of regressions.

**Session completion is mandatory:** every response that modifies files MUST end with `git add` → `git commit` → `git push` plus a brief summary of the commit.

**Concurrent-staging race (binding):** `git commit` commits the ENTIRE index, not just the paths you `git add`ed — so if a background agent stages its files in the window between your `git add` and your `git commit`, its files are swept into YOUR commit (incident 2026-06-14: a dep-bump commit absorbed a parallel agent's 6 prompt files; no loss, but a misdescribed commit). When committing while background agents may be staging in the same worktree, use **`git commit -- <explicit paths>`** (pathspec-scoped commit — commits ONLY those paths regardless of index state), never a bare `git commit`. The orchestrator should also avoid committing during a window when a dispatched agent is known to be mid-edit; prefer waiting for the agent to commit its own scoped set first.

**The mitigation above does not exist for a MERGE commit, and the race runs in both directions (binding).** `git commit -- <paths>` is rejected outright while concluding a merge — *cannot do a partial commit during a merge* — so a merge always takes the whole index. The documented guard therefore protects every ordinary commit and none of the merges, which is where a coordinator spends most of its commits and where peers are most likely to have work staged. The rule above protects the *committer*. It does nothing for a session whose own commit fails while its paths sit staged, because the next commit in that checkout — anyone's — takes them. Measured 2026-09-21: a peer session was mid-merge when this session ran `git pull` immediately before staging. The pull refused on their unresolved conflict, `git commit -- <path>` then refused with *cannot do a partial commit during a merge*, and the staged file was swept into the peer's subsequent merge commit, whose subject describes unrelated work. No content was lost; the commit is misdescribed and the change is attributed to another node's landing.

So before staging in the shared checkout, **check that the tree is not mid-merge, and stage only immediately before a commit you expect to succeed**:

```bash
git pull --no-rebase origin main
test -f .git/MERGE_HEAD && { echo "mid-merge — do not stage"; exit 1; }
git add <paths> && git commit -m "..." -- <paths>      # message BEFORE the pathspec
```

**Verify a merge by both parents, not by `git show --stat`.** For a merge, the combined diff shows lines differing from *either* parent, so a swept path looks identical to a legitimately-merged one. Content present in neither parent can only have come from the index at commit time:

```bash
for p in $(git rev-parse HEAD^1 HEAD^2); do git show $p:<path> | grep -c '<marker>'; done  # 0 and 0
git show HEAD:<path> | grep -c '<marker>'                                                  # 1
```

Before concluding a merge, read `git diff --cached --name-only` and confirm every path belongs to it; a path you did not expect is a peer's.

If a commit fails with paths already staged, `git restore --staged <your paths>` unstages them without touching content — that is the one safe recovery, and it is limited to paths this session staged. When a sweep has already happened, the commit belongs to another session and is likely pushed, so **annotate it with `git notes` rather than amending it** — and push the note, because notes do not travel with an ordinary push unless this clone carries the refspecs in the New Clone Setup block.

## Code Style

- Python ≥3.12: `list[str]`, `X | Y`, `isinstance(e, ValueError | TypeError)`
- Exception chaining: `raise Error("msg") from e`
- `pydantic` for schemas, `dataclasses` for other data classes
- `anyio` for async
- `uv run` for all Python commands (never activate venv manually)
- Never use `git add -A`
- The `.env` file contains secrets — never expose or commit it

### Naming

**Never name files after implementation plans.** File names (tests, modules, scripts) must be understandable without knowledge of any plan document. Once a plan is deleted (per project rules), names like `test_capability_gaps` become meaningless. Instead, name files after what they test or implement: `test_dd_tool_features`, `test_lifecycle_filtering`, `test_migration_guide`.

## Testing

```bash
uv run pytest                 # Default markers: excludes slow, graph
uv run pytest tests/standard_names/  # SN tests (~3300 tests, ~90s)
uv run pytest tests/path/to/test.py::test_function  # Specific test
uv run pytest --cov=iter_codex  # With coverage
```

Project `addopts` intentionally leaves quiet mode unset so every test run emits
its completion totals. Do not add `-q` to documented commands: quiet flags
accumulate across configuration, wrappers, and command lines, and a second level
suppresses the final totals line that proves the result is complete.

### Use the repo's one `.venv` — sync it, never duplicate it

Environment policy is user-global and binding: see **Development Environment**
in `~/.agents/AGENTS.md`. The repo-specific facts:

- `/home/ITER/mcintos/Code/imas-codex/.venv` is the project environment. Use it
  and keep it current: **`uv sync --extra test`**, which is the sync this repo
  means by "up to date". A bare `uv sync` leaves out `torch` and
  `sentence-transformers`, and `pytest tests/` then **aborts at collection** with
  a usage error naming the missing extra — exit code 4, before a single test
  runs. That reads in a log like a finished selection, so a whole-tree run
  without the extra has measured nothing. `uv run <cmd>` in the main checkout is
  otherwise normal workflow.

  The extra cannot be made to sync by default in uv 0.11.7: `default-extras` is
  not a recognised key (and setting it makes uv discard the whole `[tool.uv]`
  table, silently dropping the pinned torch indexes), while routing it through a
  default dependency group resolves `torch` from the CPU and CUDA indexes in one
  split and breaks the `gpu` extra the embedding server needs. So the flag is the
  interface; name it in every sync. The hatch build hook runs on sync, so syncing is also how
  the generated models and `agents/schema-reference.md` get rebuilt. Declare
  dependency changes with `uv add` / `uv remove` and commit `pyproject.toml`
  together with `uv.lock`; never `pip install` into `.venv`.
- In a detached worktree, reuse the main checkout's environment rather than
  materializing one locally, and leave it unsynced there — that environment is
  shared with the main checkout and any concurrent workers, so an incidental
  sync mutates a resource under peers who did not ask for it:

  ```bash
  UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv \
    PYTHONPATH="$PWD" uv run --no-sync pytest tests/standard_names/
  ```

- A detached worktree also needs the main checkout's gitignored `.env` before
  it can access the live graph or other authenticated services. Link the file;
  never copy, print, stage, or commit its contents:

  ```bash
  ln -sfn /home/ITER/mcintos/Code/imas-codex/.env "$PWD/.env"
  ```

  If an authenticated command reports `Unauthorized` in a worktree, first
  verify that this link exists and resolves to the main checkout's `.env`.
  A missing link is a worktree setup fault, not evidence that the credential
  itself is invalid.

  A local copy costs **69,826 filesystem entries and 1.76 GiB** on GPFS; a
  worker fleet building its own produced a 180,186-file storage alert on
  2026-08-17, 98% of it from three copies. The SN pipeline was not involved.
- Generated-model freshness is checkout-specific. In a worktree,
  `PYTHONPATH="$PWD"` ensures the worktree source shadows the package installed
  in the shared `.venv`, and `build-models` regenerates models from that
  worktree's current schemas. The main checkout keeps whatever generated files
  it last built. If a worktree disagrees with the main checkout, the main
  checkout is stale and behind; the worktree is not wrong. After integration,
  refresh the main checkout with `uv run build-models --force`.
- When a worktree genuinely changes dependencies, land them in
  `pyproject.toml` first, then drop `--no-sync` deliberately and say so, so an
  orchestrator can serialize it against the other workers.
- One-shot worker checks should disable incremental caches (`ruff --no-cache`,
  `pytest -p no:cacheprovider`, `mypy --no-incremental`) rather than write
  `.mypy_cache` / `.ruff_cache` trees into a throwaway worktree.
- If `.venv` is absent, stale, or broken, run `uv sync` in the main checkout to
  bring it up to date — that is the fix, not a blocker to hand back. Report only
  if the sync itself fails, with what it printed.

Two retention chores this also surfaced: `~/.local/share/iter-codex/logs` has no
directory-wide age cleanup (per-stem rotation only), and reckon run envelopes need
a scheduled `crew gc --retention-days 30 --apply`.

### Test Tiers and Markers

Tests are tiered by runtime cost. Default `addopts` excludes expensive markers:

| Marker | Tests | Requires | Default |
|--------|-------|----------|---------|
| *(none)* | ~3300 | Nothing (mocks) | ✅ Included |
| `@pytest.mark.graph` | ~445 | Live Neo4j | ❌ Excluded |
| `@pytest.mark.slow` | ~31 | GPU/live endpoints | ❌ Excluded |

SN graph quality tests (`tests/graph/test_sn_graph.py`) are included in the `graph` marker — they auto-skip if <10 accepted StandardName nodes exist.

```bash
uv run pytest -m graph               # Run all graph tests (including SN quality)
uv run pytest tests/graph/test_sn_graph.py -v  # SN quality tests only
uv run pytest -m "slow or graph"     # Run slow + graph tests
```

### Repo-specific notes

Test execution follows `~/.agents/AGENTS.md` Test Execution Protocol (no piping pytest, decision tree for direct/file/task-agent). Repo-specific facts:

- Default `addopts`: `--tb=short --no-header --durations=10` — tracebacks and
  headers stay compact while every run retains its final totals line.
- Per-test timeout: 30s default (`@pytest.mark.timeout(60)` to override). `faulthandler_timeout = 60` dumps thread stacks on hangs.
- `_start_exit_watchdog()` in `iter_codex/cli/shutdown.py` is only used in the signal-handler path (second Ctrl-C), not during normal `safe_asyncio_run()` completion — so `CliRunner.invoke()` test environments are safe.

## Domain Workflows

Extended examples and edge cases for each domain: [agents/](agents/)

| Agent | Purpose |
|-------|---------|
| `explore.md` | Remote facility discovery (read-only + MCP) |
| `develop.md` | Code development (standard + MCP) |
| `graph.md` | Knowledge graph operations (core + MCP) |
| `ingest.md` | Discovery ingestion pipelines |
| `onboard.md` | New-agent onboarding guide |
| `schema-reference.md` | Auto-generated schema reference (rebuilt on `uv sync`) |

## AI Tooling Configuration

Multiple tools (Claude Code, VS Code Copilot) share canonical sources — no instruction duplication.

| Canonical file(s) | Purpose | Consumers |
|---|---|---|
| `AGENTS.md` | Project instructions (single source of truth) | Claude Code via `CLAUDE.md` → `@AGENTS.md`; VS Code Copilot (native) |
| `.mcp.json` (Claude Code, `mcpServers` key) + `.vscode/mcp.json` (VS Code, `servers` key) | MCP server configs | Both must be updated together when adding a server |
| `.claude/agents/*.md`, `.claude/skills/*.md` | Custom agents and skills | Claude Code (native) |
| `.claude/settings.json`, `.vscode/settings.json` | Tool-specific permissions/env | Their respective tools (never shared) |
