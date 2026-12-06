# A name's spend ceiling counts what it spent, not stacked reservations

## Why

decision-reading-lifts-sn-quality §23 caps each standard name at 64 provider calls or USD 1. The cap reserves before each call, so it cannot be exceeded. On 2026-12-06 the family-description rerender (sn-definitions-by-construction §10) could not rewrite any description. A description write reserves USD 0.6823 for generation and USD 0.3922 for the name-against-definition read. Together those make USD 1.0745, over the USD 1 ceiling, so every write was refused. Settled description writes typically cost a few cents. The bound refuses work whose actual spend is far below it, because reservations made for consecutive calls are summed.

## Done when

- A name's admission to a provider call is refused only when its settled spend plus the reservation of that one call would pass the ceiling. A reservation is released or replaced by its settled cost once the call returns, retries included. The 64-call bound is unchanged.
- A test plants one name with two sequential calls reserving USD 0.6823 and USD 0.3922, which settle at USD 0.05 and USD 0.03. Both calls proceed, and the name's recorded spend is USD 0.08.
- A test plants a name whose settled spend is USD 0.95 and whose next call reserves USD 0.10. That call is refused, with a terminal reason.
- Calls in flight at the same time for one name still count every outstanding reservation, so concurrency cannot pass the ceiling.
- `tests/standard_names` adds no failure against base on all_debug, and both arms reach pytest's summary line.

**Negative control:** restoring the summed-reservation rule makes the first test refuse its second call.

## Scope

- Writes the provider attempt account and the per-name ceiling it feeds, plus their tests. The worker names the files in the manifest.
- No graph writes and no paid calls.
- The suite runs on all_debug (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on the job.
