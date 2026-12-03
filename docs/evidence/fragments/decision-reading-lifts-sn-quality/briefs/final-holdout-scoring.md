# The adopted name reader is scored once on the final holdout

## Why

decision-reading-lifts-sn-quality §1 asks for the adopted name reader to be
scored on a holdout that no reader and no rule round has seen. Everything
before the score is now committed:

- **The holdout.** 300 live names, excluding every name read before:
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/holdout-packet.json`.
- **Two blind readings.**
  - The coordinating session: `final-holdout/coordinator-reading.json`.
  - An independent worker: `final-holdout/second-reading.json`, landing
    separately.
- **The reference labels.** `final-holdout/reference-labels.json` holds:
  - agreement of 272/300, kappa 0.760;
  - 28 disagreements, each adjudicated with its reason;
  - 87 names that break a rule and 213 that conform;
  - both readers' decoy repeats, stable at 25/25.

Both readers read rules 3.6. That is the text now in
`iter_codex/llm/config/sn_composition_rules.yaml`, sha256
`d0d3d394a25ec79332afcc544a547c971cd735747a136844a816a97b948cf961`.

No reader verdict on these names has been computed. This node computes the
only one. The holdout is single-use: after this score, any further rule repair
needs a fresh holdout.

## Done when

**1. Score.** `final-holdout/final-holdout-score.json` and its HTML page report
the adopted reader, `perplexity/pplx-decider-v1.2`, scored once on the 300
names against the reference labels.

- The question is the single whole-rule question the earlier §1 measure and the
  names-follow-the-rules rounds use, carrying the rules text whose sha256 is
  above. The report records that sha.
- The threshold is fixed beforehand on the 292 corrected earlier-labelled
  names, from this reader's own probabilities at that same rules text. Record
  the threshold before the holdout is read.
- The report gives:
  - recall and specificity at that threshold, against targets of 0.90 and
    0.95, each with a Wilson 95% interval;
  - detection-curve area with a bootstrap interval;
  - spend.
- `perplexity/pplx-decider-v1.3:free` is scored in the same pass as a
  secondary arm, with the same figures. Its threshold is fixed the same way.

**2. Disagreements.** Every miss and every false alarm of the adopted reader is
listed with the name, its definition, the reference label and reason, and the
reader probability. Each one is classified with a one-line reason as:

- a label error;
- a rule gap;
- a reader error.

**3. Agreement.** The report restates the inter-reader agreement and the
adjudication counts from `reference-labels.json`, and reports the reader's
recall and specificity against each reader's own labels as well as against the
reference.

**Negative control.** The reader's holdout probabilities, scored against the
reference labels shuffled across names, give a detection-curve area between
0.40 and 0.60. Use a fixed seed, and report the area over 1,000 shuffles with
its 2.5 and 97.5 percentiles. A separate check exits 1, naming the check, on a
planted report whose shuffled-label area is 0.75. That run is logged at
`final-holdout/final-holdout-score-negative-control.log`, ending in `EXIT=1`.

Spend is at most USD 5.

## Scope

- Writes, all in
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/`:
  - `final-holdout-score.py`
  - `final-holdout-score.json`
  - `final-holdout-score.html`
  - `final-holdout-score-negative-control.log`
- Reuse the shared measurement harness and the earlier §1 script
  (`decision-reading-lifts-sn-quality-s1.py`) for:
  - the question;
  - the threshold fixing;
  - the intervals.

  Do not write a parallel implementation.
- Read the holdout once. Never refit the threshold on the holdout, never re-run
  it with a changed question, and never edit the rules file.
- No graph write and no seat change.
- Calls run on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
- Any figure goes through the repository's shared matplotlib save function.

## May not settle

- Rule meaning.
- Whether a target is met by any means other than this one score.

A missed target is recorded as measured, and the coordinator decides what
follows.
