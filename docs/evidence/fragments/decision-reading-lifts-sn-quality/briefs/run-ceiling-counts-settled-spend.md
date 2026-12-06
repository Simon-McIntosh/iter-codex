# The run-level ceiling counts settled spend, and the graph test matches

## Why

The per-name provider ceiling now counts settled spend plus the call in flight (merged 2026-12-06). Its review found two defects the default gate could not see:

- `tests/standard_names/test_provider_limits_graph.py:57` still expects the old refusal text, `reserved USD 0.60000000`. The change renamed it to settled plus in-flight, so a `-m graph` run fails. The default markers deselect this test.
- The run-level `SNRun.provider_reserved_cost` still accumulates every reservation and never replaces one with its settled cost. A run can therefore still be refused for stacked reservations that the per-name rule no longer counts.

## Done when

- The run-level ceiling refuses a call only when the run's settled spend plus that call's reservation would pass the run limit. A reservation is replaced by its settled cost once the call returns, retries included. Concurrent in-flight reservations still all count.
- A test plants a run whose sequential reservations sum past the run limit while their settled costs stay well under it. Every call proceeds.
- A test plants a run whose settled spend sits near the limit. The next call is refused.
- The graph test matches the current refusal text, and `-m graph` on `tests/standard_names/test_provider_limits_graph.py` passes against the live graph on all_debug.
- `tests/standard_names` adds no failure against base on all_debug, and both arms reach pytest's summary line.

**Negative control:** restoring the accumulate-only run total makes the first test refuse a call.

## Scope

- Writes the provider limits module and its tests. The worker names the files in the manifest.
- No graph writes beyond what the graph test already does, and no paid calls.
- Heavy work runs on all_debug (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch`).
- Write the manifest before waiting on a job.
