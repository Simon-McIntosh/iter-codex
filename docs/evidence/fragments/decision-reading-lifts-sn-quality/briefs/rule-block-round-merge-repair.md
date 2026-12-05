# The merged rule-block repair round adds no failure against main

## Why

The rule-block repair round (`0132d1798..f1f2a73d2`) was reviewed and judged
fit to land as is. Merged onto current main (merge commit `62ef75164`), the
full `tests/standard_names` suite on all_debug gives 9,310 passed and 1
failed. The failure is
`tests/standard_names/test_review_cascade.py::test_name_judgment_reads_the_configured_reader_and_keeps_check_verdicts`:
its local fake `read_rule_probabilities(row)` rejects the `omit_examples`
keyword that the cascade's named path now passes. Main added that test after
the round was written. The two later fakes in the same file already accept
the keyword.

## Done when

- At base `62ef75164`, `tests/standard_names` on all_debug reports no failure
  absent from main. The named test passes.
- Under the named setting, the cascade still passes the scored name as an
  omitted example. The existing assertion `asked[0][1] == ("temperature",)`
  still passes.

**Negative control:** removing `omit_examples` from the cascade's named-path
call makes that assertion fail.

## Scope

- Writes `tests/standard_names/test_review_cascade.py` only.
- The suite runs on all_debug
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on the job.
