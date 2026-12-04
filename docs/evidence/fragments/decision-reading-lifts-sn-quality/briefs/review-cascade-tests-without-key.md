# The review cascade tests pass without a provider key

## Why

`tests/standard_names/test_review_cascade.py` passes in a checkout that has the
`.env` file and fails in one that does not. The landing gate builds its tree
from a git archive with no `.env`, and there nine tests fail:

- `test_shadow_records_route_and_keeps_incumbent_result`: a test stub `store()`
  receives an unexpected keyword argument `reason` when the unjudged path runs.
- `test_unjudged_review_keeps_full_incumbent` (4 cases) and
  `test_unjudged_shadow_row_preserves_incumbent_and_aggregate` (4 cases): the
  stored reason reads `OPENROUTER_API_KEY_ITER_CODEX not set. Add to .env or
  export.` instead of the lease or Jev-unavailable failure the test plants.

So the outcome of these tests depends on the environment rather than on the
code. Every landing of a change near the review cascade is refused for added
failures that the change did not cause.

The failing log is at
`/home/ITER/mcintos/.config/reckon/crew/runs/r-20261203T205307748242-decision-reading-lifts-sn-quality-s12/landing-measure/armed/armed-after.log`.

## Done when

- `tests/standard_names/test_review_cascade.py` passes both with
  `OPENROUTER_API_KEY_ITER_CODEX` unset and with it set. Each run is logged with
  its exit status. No test reaches a real provider.
- Each test still fails when the behaviour it guards is broken.
- `tests/standard_names` adds no failure against base on `all_debug`. Run it
  with the key unset
  (`env -u OPENROUTER_API_KEY_ITER_CODEX`, from a git archive with no `.env`).

**Negative control:** the unchanged base, run the same way with the key unset,
shows the nine failures above. That run is logged, ending in `EXIT=1`.

## Scope

- Writes `tests/standard_names/test_review_cascade.py`. It may also write
  `iter_codex/standard_names/review/cascade.py`, only if a test cannot be
  isolated without it, and the manifest must say why.
- Logs go under the run directory.
- Calls and the suite run on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- No graph write and no seat change.
- Write the manifest before waiting on any job.
