# A compose batch whose skip list holds objects keeps its candidates

## Why

`StandardNameComposeBatch.skipped` accepts only source-id strings. The local
composer sometimes returns skip entries as objects, for example
`{"source_id": ..., "reason": ...}`. When it does, the whole batch fails
validation, and every candidate in it is discarded along with the skips.

decision-reading-lifts-sn-quality §17 measured this on its draw. Its worker
had to flatten object skips inside its own measurement before the composer
yielded names. Its run directory holds the raw entries:
`/home/ITER/mcintos/.config/reckon/crew/runs/r-20261204T023222790159-decision-reading-lifts-sn-quality-s17/`.

## Done when

- A compose response whose `skipped` list holds objects that carry a source
  id validates. Its candidates, attachments and gaps are kept, and each object
  skip is recorded under its source id. A skip reason, where present, is kept
  wherever the pipeline already records skip reasons.
- A skip entry that carries no source id is dropped and logged by name. It does
  not discard the batch.
- The count of live compose batches lost this way is reported from the
  pipeline's own logs over the last 30 days, or stated as not recoverable.
- `tests/standard_names` adds no failure against base on `all_debug`.

**Negative control:** the unchanged model rejects a response whose skip list
holds one object. That run is logged, ending in `EXIT=1`.

## Scope

- Writes the compose batch model and its tests:
  - `iter_codex/standard_names/models.py`
  - `tests/standard_names/test_compose_batch_skips.py`
- Logs and the count go in the run directory.
- The suite runs on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- No graph write and no seat change.
- Write the manifest before waiting on any job.
