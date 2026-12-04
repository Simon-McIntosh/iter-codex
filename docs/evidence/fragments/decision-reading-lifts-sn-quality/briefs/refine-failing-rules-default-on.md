# Refine gets the failing rules by default

## Why

decision-reading-lifts-sn-quality §18 measured that a refused name repaired
with its failing naming rules breaks less often than one repaired after a bare
refusal: 0.170 against 0.247 on 77 paired names, a paired difference of 0.065
[0.013, 0.130]. That result is recorded in
`docs/evidence/fragments/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s18-repair-score.json`,
marked adopted.

The setting `[sn-review].name-refine-failing-rules` still falls back to
`bare` in `iter_codex/settings.py`. So no pipeline run uses the measured form
unless an operator sets it.

## Done when

- With neither the environment variable nor the pyproject key set,
  `get_sn_name_refine_failing_rules()` returns `named`. Setting either one to
  `bare` still restores the bare refusal.
- A test pins that default. It fails if the fallback returns to `bare`.
- `tests/standard_names` adds no failure against base on `all_debug`. Run it
  from a git archive with the shared environment and the five generated files.

**Negative control:** the same test, run against the unchanged
`settings.py`, fails. That run is logged, ending in `EXIT=1`.

## Scope

- Writes `iter_codex/settings.py` and
  `tests/standard_names/test_refine_failing_rules_default.py`.
- No graph write.
- The suite runs on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
