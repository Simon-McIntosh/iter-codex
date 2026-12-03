# Description rules lift description detection

## Why

§3 of decision-reading-lifts-sn-quality measured description readers on 995
committed two-reader blind labels (`docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading*`):

- The existing documentation gates are at chance (area 0.493) and fail the
  name-swap control.
- The best decision reader, `liquid/d1.3-ultra`, reaches area 0.733, with
  recall 35.6% at specificity 91.3%.

For names, the same reader form rose from 0.72 to 0.95 on a development
holdout once the rules stated the distinctions the readers disagreed on. The
rules got precise, not the model. Descriptions have no comparable rules text:
the question named the defect kinds only loosely.

## Done when

**1. Defect taxonomy.** From §3's out-of-sample misses and false alarms on the
995 labels, every disagreement is read and classified:

- label error;
- defect kind the rules do not state;
- reader error.

The classification is committed at
`docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two-disagreements.json`,
with the record and reason for each. Only labels whose labelled text still
matches the live text are used. The 314 items whose text has since changed are
excluded and counted.

**2. Description rules.** The defect kinds are stated as description rules in
one versioned file that the docs stage and the description reader both load.
Extend the existing versioned rules or house-style file rather than adding a
parallel one.

- Each rule has a counterexample and a conforming form.
- No rule quotes a name or description in the 995 scored items, in either name
  holdout, or in the final name holdout. Constructed examples are marked as
  constructed.
- The docs stage and the reader render the version.
- Their tests pass, and `tests/standard_names` adds no failure against base
  on `all_debug`.

**3. Re-measure.** `description-reading-round-two.json` and its HTML page
report `liquid/d1.3-ultra`, `perplexity/pplx-decider-v1.2` and
`microsoft/microsoft-decision-1.1` through the shared measurement harness,
each with the rules text in its single question:

- area with a bootstrap interval;
- out-of-sample recall and specificity in seed rotations, with Wilson
  intervals;
- paired gain over §3's figures for the same model.

**Negative control.** The harness refuses a question that quotes a scored
item, and that refusal is logged at
`docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two-negative-control.log`,
ending in `EXIT=1`.

Spend is at most USD 10.

## Scope

- Writes:
  - the rules or house-style file you extend, and its tests;
  - `docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two.py`
  - `docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two.json`
  - `docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two.html`
  - `docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two-disagreements.json`
  - `docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two-negative-control.log`
- No graph write and no seat change.
- Calls and the suite run on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.

## May not settle

Rule meaning beyond what the classified disagreements support. List contested
kinds with their items for the coordinator.
