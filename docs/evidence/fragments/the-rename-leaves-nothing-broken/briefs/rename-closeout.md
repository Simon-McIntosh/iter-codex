# Brief: the rename leaves nothing broken

The authority is `docs/plans/the-rename-leaves-nothing-broken.html` at your base revision. The plan
states each section's endpoint. This brief gives the reuse map from the plan's design review and the
must-nots, and it never overrides the plan.

## Reuse map

### Section 1: the nightly check

- The defect is one reader. `iter_codex/graph/ghcr.py` `list_package_versions` (around line 606)
  raises on any non-200 status, so a registry with no package under the new name reaches
  `iter_codex/graph/neo4j_ops.py` `get_offsite_currency` (around line 635) as an exception instead
  of an empty version list. Once absence reads as an empty list, the existing `no_offsite` status and
  the existing push-due branches already decide a push. Read absence the way
  `get_package_visibility` in the same module already does on not-found (around line 720), so the
  module has one rule for registry absence rather than two.
- Receipts have one owner: `iter_codex/graph/offsite.py` (`_receipt_payload`, `_write_receipt`,
  `OFFSITE_RECEIPTS_DIR`). Every outcome, including a failed currency read, must be written by that
  owner. Today the currency is read in `iter_codex/cli/graph/registry.py` `_run_offsite_cycle`
  before `run_offsite_push_cycle` is called, outside any receipt path. Move the read inside the
  owner: have `run_offsite_push_cycle` take a currency reader rather than a measured currency, so it
  owns the read, the decision, the receipt and the failure in one call. Use the existing outcome
  vocabulary (`failed` already exists); add no new outcome name.
- The push-due decision exists twice already (`_push_cycle_decision` in `cli/graph/registry.py` and
  the status branches in `run_offsite_push_cycle`). Do not add a third. If the dry run needs the
  decision text, take it from the owner.
- For the receipt gap of 2026-11-12 to 2026-11-21: the receipts are under
  `~/.local/share/iter-codex/offsite-push/receipts/`. Before the rename the timer was named
  `imas-codex-graph-push` and ran on `98dci4-srv-1006`. Read what records survive there (unit
  files, the moved share root, the CLI logs under `~/.local/share/iter-codex/logs/`). The journal
  is not readable by this account. Say what you looked at.

### Section 2: the rename check

- The planted-reference negative control already exists: `tests/scripts/test_rename.py` drives
  `scripts.rename.check.check_tree` over a tree with a planted hit (around line 187). What is
  missing is a default-tier test that runs the check over the real repository tree. Extend that
  file. `check_tree` already carries the empty-scan and kept-search-blind instrument controls
  (`scripts/rename/check.py` around line 140); keep them in force.
- The five hits are in `iter_codex/graph/plant_ontology_migration.py`,
  `docs/evidence/fragments/sn-audited-group-release/physics-domain-review.py` and
  `docs/evidence/fragments/sn-audited-group-release/sagr-transport-parts-write.py`. An entry in
  `scripts/rename/kept_names.json` is right only where the old name is a kept identity (the reckon
  project key `imas-codex`, the checkout path, the `/imas-codex/` page mount); otherwise use the new
  name.

### Section 3: the first new copy

- The pushed receipt with `live_census`, `archive_census` and `counts_match` is already written by
  `offsite.py` (around line 410). Read it; do not add a second census.
- Restoring a dump into a scratch store on a partition already has an owner:
  `iter_codex/graph/temp_neo4j.py` (`start_temp_neo4j`, the SLURM script builder
  `_build_filter_script`, `_run_filter_via_slurm`, `_should_use_slurm`). The offline consistency
  check (`neo4j-admin database check`) is new to the tree: add it as a step of that existing script
  builder so load and check run in one SLURM job. Do not write a third launcher;
  `iter_codex/graph/remote.py` already holds a second.
- This section starts only after the nightly timer has pushed under the new name. If no pushed
  receipt exists when you start, write the manifest with status `blocked` and say so.

## Must not

- Stop, restart or write the live graph. The push cycle stops it only through its own idle-wait path,
  run by the timer, not by you.
- Run a push cycle yourself, other than `--cycle --dry-run`.
- Widen a `try/except` to turn the failure into a pass.
- Run whole-directory suites on the fleet node. Heavy gates go to `all_debug` or `rigel` with
  `SLURM_JOB_ID` unset, one log per arm.
