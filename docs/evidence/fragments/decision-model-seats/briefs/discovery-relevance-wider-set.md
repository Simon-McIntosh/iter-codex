# The discovery-relevance seat is measured on a set wide enough to separate models

## Why

On 136 labelled JT-60SA paths the arms scored:

| Arm | Area | 95% interval |
|---|---|---|
| `typesafe/jev-1.14` | 0.80 | [0.67, 0.91] |
| `perplexity/pplx-decider-v1.2` | 0.845 | [0.76, 0.91] |
| `microsoft/microsoft-decision-1.1` | 0.80 | — |

The intervals overlap, so the set cannot separate the models. Of the 158
labelled paths, 22 had no recorded state and were not replayed.

## Done when

1. **Missing states rebuilt.** The 22 labelled paths without a recorded state
   get one, built by the seat's own state builder, so all 158 are scored.
2. **Set widened.** The set is widened with labels no arm under test produced.
   Outcome labels come first: paths whose relevance was later settled by what
   discovery or ingestion actually found there, such as signals or data
   recorded under the path, or a path an operator ruled out.
   - Each added path's label source is stated.
   - Facilities are stratified, and no facility gives more than half the
     added paths.
   - If outcome labels cannot reach 400 scored paths in total, draw the
     shortfall as a blind sample, unlabelled. Commit it at
     `docs/evidence/fragments/decision-model-seats/discovery-relevance-to-label.json`
     for the coordinator to label by hand, and score only what is labelled.
3. **Arms scored.** `discovery-relevance.json` and its HTML page give the
   facet-gate area for each arm with a 95% interval, over the whole scored
   set and per facility. The arms are:
   - `typesafe/jev-1.14`
   - `perplexity/pplx-decider-v1.3:free`
   - `perplexity/pplx-decider-v1.2`
   - `nace-ai/drex-max`
   - `microsoft/microsoft-decision-1.1`
4. **Recommendation.** It names the arm and the paired difference with its
   interval, or "no change" where the interval spans zero.

**Controls.** On the original 136 paths, Jev reproduces the seat
measurement's 0.80 within its interval.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report where one label source is one of the arms. The log is
`docs/evidence/fragments/decision-model-seats/discovery-relevance-negative-control.log`,
ending in `EXIT=1`.

Spend is at most USD 5.

## Scope

- Writes only:
  - `docs/evidence/fragments/decision-model-seats/discovery-relevance.py`
  - `docs/evidence/fragments/decision-model-seats/discovery-relevance.json`
  - `docs/evidence/fragments/decision-model-seats/discovery-relevance.html`
  - `docs/evidence/fragments/decision-model-seats/discovery-relevance-to-label.json`
  - `docs/evidence/fragments/decision-model-seats/discovery-relevance-negative-control.log`
- No seat, source or plan change, and no graph write. Bounded, indexed graph
  reads are allowed.
- Calls run as one job on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.

## Reuse

Use the seat's own state and question builders in
`iter_codex/discovery/paths/scorer.py`, `decide_batch`, and the seat
measurement's script.

## May not settle

Any seat change.
