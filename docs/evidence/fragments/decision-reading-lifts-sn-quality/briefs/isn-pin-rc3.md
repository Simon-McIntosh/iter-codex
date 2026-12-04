# imas-codex runs on imas-standard-names 0.12.0rc3

## Why

imas-standard-names 0.12.0rc3 is tagged on the fork. RC releases are not published to PyPI; imas-codex resolves the package from the sibling editable checkout `../imas-standard-names`, which now reports 0.12.0rc3, so the `0.12.0rc2` pin no longer matches it. It carries the species
charge-class reading and the positional species roles. The repair of the names
flagged by decision-reading-lifts-sn-quality's catalog reading needs that
grammar, and §20's repair run waits on it. imas-codex pins `0.12.0rc2`.

## Done when

- `pyproject.toml` pins `imas-standard-names==0.12.0rc3` in every place it
  pins the package, and `uv.lock` resolves it from the sibling editable source as
  declared.
- `uv.lock` changes no other package's version, or the manifest lists each
  change with the reason the resolver gave.
- `tests/standard_names` adds no failure against base on `all_debug`. Each arm
  runs from a git archive with the shared environment, synced to that arm's
  lock. Any added failure is repaired in this node or listed with its cause.
- The grammar snapshot the graph holds is reported with the version it records.
  A mismatch with rc3 is named as a follow-up, not repaired here.

**Negative control:** an import check that asserts
`importlib.metadata.version("imas-standard-names") == "0.12.0rc3"` fails at
base. It is logged, ending in `EXIT=1`.

## Scope

- Writes `pyproject.toml` and `uv.lock`, plus any `iter_codex/` or `tests/`
  file an added failure needs, each named in the manifest with its reason.
- This node changes dependencies, so it syncs the root environment deliberately
  and says so in the manifest.
- No graph write and no seat change.
- The suite runs on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
