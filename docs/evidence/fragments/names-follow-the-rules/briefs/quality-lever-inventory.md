# Where decision reading can lift standard-name quality: an inventory

## Why

Reading each name against its definition with one decision-model question
carrying the whole rule set is a measured quality lever. Evidence is in
`docs/evidence/fragments/names-follow-the-rules/`:

- `decision-model-bakeoff.json`
- `name-reading-question-shape.json`
- `name-reading-round-two.json`

On 292 hand-labelled names, `perplexity/pplx-decider-v1.2` reaches a
detection-curve area of 0.955 and finds about 81% of broken names out of
sample, at about 6% false alarms. The local reader finds 64%.

What the iteration has established:

| Practice | Evidence |
|---|---|
| One question carrying the whole rule set beats per-rule questions, worked examples, sibling context and trimmed state | Round one, on all three models |
| Rule-text gaps found from misses, then ruled, raise detection on the hard cases | Round two |
| Rule examples must never quote evaluated names | Round two inflated by doing so |
| Labels come from blind hand reads, never from an arm under test, and decoys measure the reader's own stability | Round-three blind re-read |
| Thresholds are fixed on one seed and tested on the others | All rounds |

The lead wants this lever carried into the rest of the standard-names
pipeline, covering descriptions as well as names.

## Deliverable

A research document at
`docs/research/sn-quality-decision-reading-inventory.html` (`reckon-type`
research, `plan-informs` `names-follow-the-rules`). It contains three tables
and a ranked list.

**1. Labelled sets.** Every committed labelled set that judges a standard
name, its description or documentation, or the name-definition agreement. For
each set:

- its path;
- its size;
- what each label judges;
- who or what produced the labels;
- any inter-reader agreement recorded;
- whether any label came from a model, and which.

Cover at least:

- `docs/evidence/fragments/sn-name-definition-*`
- `docs/evidence/fragments/sn-review-through-jev` (docs disagreement labels,
  planted documentation golden)
- `docs/evidence/fragments/sn-judgment-evaluation`
- `docs/evidence/fragments/sn-selection-over-generation`
- `docs/evidence/fragments/sn-audited-group-release`
- `docs/evidence/fragments/sn-catalog-consistency`
- the names-follow-the-rules hand reads

**2. Judgment points.** Every place in the standard-names pipeline where a
model or a rule judges a name or a description. Include the compose
validation, the review cascade for names and docs, refine, the docs review,
family consistency, segment selection and harmonize. For each point:

- the module and function (file:line);
- the seat and model it uses;
- the question form it asks;
- what it decides (accept, reject, regenerate, score);
- the measured accuracy recorded for it, with the evidence path, or "none
  recorded".

**3. Fit.** For each judgment point, which established practices it already
follows and which it lacks, as a cell table.

**4. Ranked candidates.** Integration candidates ranked by expected quality
gain per cost. Each names:

- the judgment point;
- the change to measure;
- the labelled set to measure it on, or that a new blind hand read is needed
  and of what size.

## Scope

Read-only investigation. Write only the research document, and run no model
calls.

## May not settle

Which candidates are built. The coordinator decides from the ranking.
