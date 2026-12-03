# Rules 3.6 settle the constructs two readers disagreed on

## Why

The first unseen holdout tested the adopted reader against two independent
blind readings:

- the coordinating session's reading;
- the decision-reading-lifts-sn-quality §1 worker's reading.

The coordinating session's reading is committed on main and kept read-only at
`/home/ITER/mcintos/.cache/imas-codex-name-reading/round-three/coordinator-holdout-reading.json`.

**The two readings agree on only 80 of 99 names**, and no reader can be
measured past that agreement. The disagreements fall on constructs the rules
leave open. The coordinating session rules them here, under the lead's
standing direction of 2026-12-03 to add missing rules.

## Rulings to state in the rules file (version 3.6)

Each ruling is worded with a counterexample and a conforming form. Neither may
be a name in:

- the 292 scored names;
- the §1 holdout (`docs/evidence/fragments/decision-reading-lifts-sn-quality/holdout-packet.json`
  on the §1 run);
- the round-three holdout (`docs/evidence/fragments/names-follow-the-rules/round-three/holdout-packet.json`).

Use constructed names, marked as constructed, when no other live name shows
the distinction.

**1. NR-1, ownership of a part.** A quantity of one part of an object is named
for that part, not for the whole object. A part here is one element, segment,
conductor cross-section, aperture or reference point. A dimension, area,
resistance or coordinate of one conductor element is not the coil's. The
coordinate of a line of sight's first point is not the line of sight's. A
launching position names what it launches from.

**2. NR-1, transported quantity.** A transport coefficient names what it
transports: `particle`, `energy` or `momentum`. This covers convection
velocities, diffusivities, flux-limiter coefficients and the like. A bare
`convection_velocity` or `diffusivity` breaks NR-1.

**3. NR-6, transfer.**

- A passing-class or population qualifier names the receiving population.
- When the definition names one specific donor population, the name states it
  in its `due_to` clause.
- Collisions with the background plasma in general need no donor.
- When a specific donor exists and the grammar has no form for it, the name
  breaks NR-6, and its repair waits for that grammar form. The names-follow-the-rules
  followup f-nftr-002 carries that list.

**4. Scope of name reading.** A name that agrees with its own definition
conforms, even where the definition or unit disagrees with the source
descriptions. That defect belongs to the description reader. The 3.4 exception
stands: a unit that contradicts the name's own head quantity breaks NR-5.

## Done when

**1. Rules file.** `iter_codex/llm/config/sn_composition_rules.yaml` is at
version 3.6 and states the four rulings.

- The reader, the composition prompts and the review prompts render 3.6.
- The rules-file tests pass, with one per ruling showing the rendered text
  contains it.
- `tests/standard_names` adds no failure against base on `all_debug`.

**2. Re-measure.** `docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.json`
reports `perplexity/pplx-decider-v1.2` and `perplexity/pplx-decider-v1.3:free`
at 3.6:

- **On the 292 corrected names:** area with a bootstrap interval, and the
  paired gain over 3.5.
- **On the §1 holdout, against the coordinating session's labels:**
  - recall and specificity at the threshold fixed on the 292, with Wilson
    intervals;
  - area;
  - the paired change against 3.4.

  This holdout shaped 3.6, so the report labels it as a development figure,
  not a final one.

**3. Round-three holdout.** The round-three holdout is neither read nor
scored, and nothing is computed on it.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report whose rules text quotes a name from either holdout. The log is
`docs/evidence/fragments/names-follow-the-rules/name-reading-round-four-negative-control.log`,
ending in `EXIT=1`.

Spend is at most USD 5.

## Scope

- Writes:
  - `iter_codex/llm/config/sn_composition_rules.yaml`
  - `tests/standard_names/test_naming_rules_file.py`
  - `tests/standard_names/test_naming_rule_reading.py`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.py`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.json`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-four.html`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-four-negative-control.log`
- Extend round three's script.
- No graph write and no seat change.
- Calls and the suite run on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
- Any figure goes through the repository's shared matplotlib save function,
  never hand-written SVG text.

## May not settle

Rule meaning beyond these four rulings. List further gaps with their names.
