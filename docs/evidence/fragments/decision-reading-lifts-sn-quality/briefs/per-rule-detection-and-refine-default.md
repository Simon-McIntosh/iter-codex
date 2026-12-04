# Per-rule detection is measured, and refine gets the measured failing rules by default

## Why

decision-reading-lifts-sn-quality §18 landed one part of its done-when. Its
record is `decision-reading-lifts-sn-quality-s18-*.json` in
`docs/evidence/fragments/decision-reading-lifts-sn-quality/`. The part that
landed:

- When a name is refused, refine receives the failing rules with a reason for
  each.
- On 77 paired names, that cut the break rate after one refine from 0.247 to
  0.170: paired difference 0.065 [0.013, 0.130].
- It is adopted behind `sn-review.name-refine-failing-rules`, but the setting
  still defaults to `bare`, so the measured gain never reaches the pipeline.

The section's current text (`docs/plans/decision-reading-lifts-sn-quality.html`
§18) also asks for things the node did not deliver:

- rule labels on the development names, with their agreement floor;
- the out-of-sample detection comparison of the per-rule form against the
  whole-rule reader;
- the stored-attribution repair form.

The stored-attribution form uses §2's catalog reading, which names a rule and
quoted word for 373 of its 820 flagged names. It is weighed against the
per-rule and bare forms.

The review of §18 also found three defects:

- The shipped per-rule call omits `omit_examples`, which the measurement used.
- `rendered_rules` duplicates `reading_rules_text` in `name_reading.py`.
- The agreement reading was made inline by the worker, not by a separate
  reader.

An in-session prototype of 40 rule-level questions found:

- area 0.810 by maximum, 0.864 fitted, and 0.873 fitted together with the
  whole-rule probability, against the whole-rule reader's 0.871;
- the top three rules contain the labelled rule for 67% of breaks.

Its script and probabilities are at `~/.cache/imas-codex-per-rule-prototype/`.

## Done when

- **Default.** `sn-review.name-refine-failing-rules` defaults to the form the
  repair measure below adopts. That is the failing-rules form unless the
  stored-attribution form beats it. The bare form stays selectable in one
  setting.
- **Shipped equals measured.** The production per-rule call scores a name
  under the same example exclusion the measurement used. A test fails when the
  two differ.
- **One renderer.** The per-rule question renders each rule through the
  rendering the whole-rule reader uses. A test fails when the two render a rule
  differently.
- **Rule labels and detection.** Every development name labelled as breaking
  gets its rule or rules. The development names are the 292 corrected names
  and the first, final and fresh holdouts.
  - An independent reader assigns them from the record and the label's reason,
    blind to reader probabilities. The coordinating session adjudicates a
    second reading of at least 100.
  - Agreement is reported as a count and kappa. Per-rule figures count only
    when the two readings disagree on at most 15% of names.
  - Out of sample in seed rotations, the per-rule form is compared with the
    whole-rule reader on the same names. It is compared alone and fitted
    together with the whole-rule probability, by area and by recall at the
    whole-rule reader's specificity, with paired 95% intervals.
  - The whole-rule reader is replaced in the cascade only if a paired area
    gain's interval excludes zero.
- **Stored attribution.** At least 100 flagged names are refined once in three
  forms without graph writes:
  - the failing rules;
  - §2's stored rule and quoted word where it names one, and the bare veto
    otherwise;
  - the bare veto.

  The outputs are pooled, de-duplicated, shuffled and read blind by a reader
  that is neither form and is dispatched separately from this node. The record
  reports the paired differences. The default follows the adoption rule in
  §18.
- All records are committed at
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/per-rule-reading.json`.
  Spend is at most USD 20.
- `tests/standard_names` adds no failure against base on `all_debug`.

**Negative controls:**

- a conforming name with one planted break of a stated rule ranks that rule
  first;
- the per-rule form against shuffled labels gives an area between 0.40 and
  0.60;
- refine given each name's lowest-probability rules breaks no less than the
  failing-rules form.

## Scope

- Writes:
  - `iter_codex/standard_names/name_rule_attribution.py`
  - `iter_codex/standard_names/name_reading.py`
  - `iter_codex/settings.py`
  - `pyproject.toml`, the one setting only
  - `iter_codex/standard_names/review/cascade.py`
  - `tests/standard_names/test_name_rule_attribution.py`
  - `tests/standard_names/test_review_cascade.py`
  - the evidence files above, and
    `docs/figures/decision-reading-lifts-sn-quality/per-rule-detection`
- Calls and the suite run on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- No graph write.
- Write the manifest before waiting on any job.
