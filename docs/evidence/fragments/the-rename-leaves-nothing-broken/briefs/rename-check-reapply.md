# Brief: re-apply the rename check without the oversized log

The authority is `docs/plans/the-rename-leaves-nothing-broken.html` section 2 at your base revision.
This brief never overrides it.

A first run built this section correctly, but its history commits a 14 MB log
(`docs/evidence/fragments/the-rename-leaves-nothing-broken/default-tier-head.log`, 190,805 lines of
collection errors from a skew in the shared environment), so it cannot be merged. Its worktree is the
reference for this node; read it, never write there:

`/home/ITER/mcintos/Code/.reckon-worktrees/imas-codex-c994bf55fb01/8e101d1f-e306-47cb-a56a-48cba5e5c742/trlnb-rename-check`
(head `3fb6a9e8a`, base `c7e0f4b4f`).

## What to carry over

- The code and test changes from that run: `scripts/rename/tree.py`, `tests/scripts/test_rename.py`,
  `iter_codex/graph/plant_ontology_migration.py`, and the two evidence scripts under
  `docs/evidence/fragments/sn-audited-group-release/` (`physics-domain-review.py`,
  `sagr-transport-parts-write.py`). Compare each against current `main` before copying: main has
  moved, so apply the change, not the whole old file.
- The small evidence logs: `rename-check-negative-control.log`, `rename-check-archive-arm.log`,
  `nested-extraction-negative-control.log`, re-run at your own head so their headers name it.

## Must not

- Commit any default-tier or whole-suite log into the repository. A log above about 200 KB stays in
  the run directory and is cited from the manifest.
- Copy a file from the old worktree wholesale where main has changed it.

## Gate

`tests/scripts/test_rename.py` at base and at head, each as its own `all_debug` job with
`SLURM_JOB_ID` unset, `UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv` and
`--no-sync`, one log per arm in the run directory. `python -m scripts.rename check` exits 0 at head.
