# The mapping-candidates seat is measured on its labelled set

## Why

The seat measurement found no committed label rows for `mapping-candidates`.

`docs/evidence/fragments/mapping-candidate-selection/candidate-labels.html`
describes a frozen set of 163 signal sources, split 87 for development and 75
for test. A scripted DD walk labelled 82 of them with IMASNode ids and 81 as
`none`. The label rows themselves were written to a run directory and never
committed.

`candidate-label-adjudication.html` in the same directory records an
adjudication of those labels. A second model agreed with the walk exactly on
0.633 of a 30-source subsample, so how far the labels can be trusted has to
be stated alongside any result.

## Done when

1. **Labels committed.** The 163 label rows are found in the run or report
   directories the mapping-candidate-selection pages name, and committed at
   `docs/evidence/fragments/decision-model-seats/mapping-candidate-labels.json`.
   - Each row holds the source, its split, its node label or `none` with its
     reason, and its adjudicated value where one exists.
   - The digest and source path are recorded.
   - If the rows cannot be found, the report says where it looked and stops
     there.
2. **Seat measured.** `mapping-candidates.json` and its HTML page give, on the
   test split, the seat's own candidate measure for each arm with a 95%
   interval:
   - `typesafe/jev-1.14`
   - `perplexity/pplx-decider-v1.3:free`
   - `perplexity/pplx-decider-v1.2`
   - `nace-ai/drex-max`
   - `microsoft/microsoft-decision-1.1`

   Every arm gets the states and questions built by the seat's own candidate
   code.
3. **Reliability stated.** Results are given on adjudicated labels where they
   exist, and on raw labels.
4. **Recommendation.** It names the arm and the measured difference with its
   interval, or "no change" where intervals overlap.

**Controls.** Jev's result must be compared with the Jev figure recorded in
the mapping-candidate-selection evidence. A gap outside its interval is
reported as a replay defect.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report whose label digest does not match the committed rows. The log
is `docs/evidence/fragments/decision-model-seats/mapping-candidates-negative-control.log`,
ending in `EXIT=1`.

Spend is at most USD 5.

## Scope

- Writes only:
  - `docs/evidence/fragments/decision-model-seats/mapping-candidate-labels.json`
  - `docs/evidence/fragments/decision-model-seats/mapping-candidates.py`
  - `docs/evidence/fragments/decision-model-seats/mapping-candidates.json`
  - `docs/evidence/fragments/decision-model-seats/mapping-candidates.html`
  - `docs/evidence/fragments/decision-model-seats/mapping-candidates-negative-control.log`
- No seat, source or plan change, and no graph write. Bounded, indexed graph
  reads are allowed.
- Calls run as one job on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.

## Reuse

Build states and questions with the seat's own code in
`iter_codex/ids/candidates.py`. Call through `decide_batch`. Extend the seat
measurement's script.

## May not settle

Any seat change, and any relabelling. Labels are never made by an arm under
test.
