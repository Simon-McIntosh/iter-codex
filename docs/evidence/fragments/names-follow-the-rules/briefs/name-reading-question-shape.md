# The name-reading question is shaped for detection

## Why

The decision-model bake-off (`decision-model-bakeoff.json` at commit
`bdeb935e2`) put one yes/no question to every model: does the name break any
of the rules? The question carried the whole of rules 3.3 in its instructions,
and the state held the name record.

The best model, `perplexity/pplx-decider-v1.3:free`, found 105 of 130 broken
names out of sample, at 7% false alarms. Decision models do best on one narrow
judgment per question, over only the state that judgment needs.

The misses fall into three kinds:

- a bare name whose definition is one specific thing;
- a word that changes the number is missing from the name;
- a unit or sign contradicts the name.

Some of these may also need context the record lacks, such as a sibling's
definition: `pressure_bessel_1` is a normalised moment "as its sibling
defines".

This node measures whether the question's shape, worked examples or added
context raise detection.

## Arms

Every arm runs on `perplexity/pplx-decider-v1.3:free`, `nace-ai/drex-max` and
`microsoft/microsoft-decision-1.1`. The worker settles the wording.

| Arm | What changes |
|---|---|
| A, the reference | the bake-off's single question, unchanged |
| B | one question per rule, combined into one break probability |
| C | B, with conforming and breaking examples in each rule's criteria |
| D | C, with each name's family siblings (names and definitions) in the state |
| E | the best of B–D with the state trimmed to name, unit, definition and source descriptions |

Arm C's examples come only from outside the 292 scored names: the rules
file's ruled verdicts, the reader's controls, and string-reader breaks with no
hand label. Examples are never drawn from a scored name.

## Done when

`docs/evidence/fragments/names-follow-the-rules/name-reading-question-shape.json`
gives, for every arm and model, on the bake-off's 292 scored names:

- the area under the detection curve, with a bootstrap 95% interval;
- held-out detection and false alarms in the same three seed rotations as the
  bake-off, each with Wilson intervals;
- which of the eight named misses each arm catches.

The report also states each arm's gain over arm A as a paired bootstrap
interval on the area, so a gain whose interval spans zero reads as none.

**Negative control.** Arm D with each name's siblings replaced by another
family's must lose most of D's gain over C. The report states the measured
loss.

**Planted check.** The check mode exits non-zero, naming the check, on a
planted report whose example set overlaps the scored names. That run is the
log at
`docs/evidence/fragments/names-follow-the-rules/name-reading-question-shape-negative-control.log`,
ending in `EXIT=1`.

**Figure.** One SVG of the area per arm and model, with intervals. Render it
to PNG and inspect it before committing.

Spend is at most USD 10.

## Scope

- Writes only:
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-question-shape.py`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-question-shape.json`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-question-shape.html`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-question-shape-negative-control.log`
  - the figure directory
    `docs/figures/names-follow-the-rules/name-reading-question-shape/`
- Inputs:
  - the bake-off's script and labels;
  - the live-name snapshot at
    `/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl`
    (sha256
    `4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428`),
    which is also where sibling names and definitions come from.
- No product source, seat, rules file or graph change.
- Run as one job on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch
  --partition=all_debug --time=00:59:00`), with the same fallback as the
  bake-off.

## May not settle

Rule wording. Where an arm's misses point at a rule the text does not state,
list the name and the gap for the lead. Do not edit the rules.
