# Composition keeps the candidate the reader reads as conforming, by default

## Why

decision-reading-lifts-sn-quality §17 measured composition on 147 paths. Each
was composed in four forms, by four compose passes per path, and the names were
read blind at rules 3.7. The share of names that break a rule:

| Form | Names that break a rule |
|---|---|
| Keep the candidate the measured reader gives the lowest break probability | 46.9% |
| The current single composition | 55.8% (paired −8.8 points [−13.6, −4.1]) |
| A seeded pick from the same candidates | 51.0% (−4.1 [−8.8, +0.7]) |

The plan's adoption rule was not met against the seeded pick. The lead ruled on
2026-12-04 to adopt the selection anyway, because it clearly beats the current
form.

§17's measurement script and its selection record are read-only at
`/home/ITER/mcintos/.cache/imas-codex-s17-evidence/decision-reading-lifts-sn-quality-s17.py`
and `-s17-selection.json`. They show the selection the production path must
reproduce.

## Done when

- The compose stage makes the number of candidates §17 measured for each path.
  It keeps the one the measured reader, at its adopted seat, threshold and
  rules version, gives the lowest break probability. Ties are broken by
  candidate order.
- This is the default. The single composition stays selectable in one
  setting, and the candidate count is a setting that defaults to §17's count.
- The selection records, on the produced name, the candidate count and the
  chosen candidate's probability, so a later reading can audit it.
- On at least 20 paths composed without graph writes, the default form makes
  that many candidates and keeps the lowest-probability one. The single form
  makes one.
- `tests/standard_names` adds no failure against base on `all_debug`.

**Negative control:** a test that hands the selector candidates with known
probabilities fails if it keeps any candidate other than the lowest.

## Scope

- Writes the compose worker and its settings:
  - `iter_codex/standard_names/worker_tasks/worker_compose_and_validate.py`
  - `iter_codex/settings.py`
  - one test file, `tests/standard_names/test_compose_candidate_selection.py`

  The manifest names any other file a change needs, with its reason.
- Calls and the suite run on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- No graph write.
- Write the manifest before waiting on any job.
