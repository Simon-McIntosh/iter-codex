# The fresh name holdout gets an independent second reading

## Why

decision-reading-lifts-sn-quality §14 scored the forward name reader once on a
sealed fresh holdout of 300 live names. Its reference labels came from one
session reading the holdout twice, so they carry one reader's style, and the
review blocked the measure on it. You are the independent second reader. The
coordinating session adjudicates your reading against the first and re-scores
the reader's stored probabilities, which are never recomputed.

You are not an arm under test. You make no model or decision-endpoint call of
any kind, and you read every record yourself.

## Inputs

**Your reading packet**, read-only, at this absolute path:

`/home/ITER/mcintos/.cache/imas-codex-name-reading/fresh-holdout/reading-packet-second-reader.json`

- It holds 325 rows, numbered 1 to 325, under the key `rows`.
- Each row carries name, unit, definition, documentation and source
  descriptions.
- The naming rules and rulings at version 3.7 are in the packet's `rules_text`
  field. Read the rules from there.
- `packet_sha256` is `fe827763cde728fda4faaf48bb9527945df84e326d22a8d359f74768be955b75`.
- Several names appear more than once. Read each one as it comes.

**What you must not open:**

- Any other reading of these names. That includes `reading-a.json`,
  `reading-b.json`, `reference-labels.json`, `decision.json`,
  `disagreements.json` and `score.json`.
- Any file under
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/`,
  other than the three files you write.
- Any model probability or score for these names.
- Any earlier holdout's labels, readings or packets.

## Done when

`docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/second-reading.json`
holds one row per packet item. Each row gives:

- the item number;
- the name;
- the reading, `breaks_a_rule` or `conforms`;
- the rule broken, or null when the name conforms;
- a one-line reason.

The reading meets these conditions:

- It is made from the record alone, against rules 3.7.
- The counts of breaks and conforms are stated.
- A repeated name's reading is recorded as made. Do not reconcile repeats.
- Rows are written at least every 50 items.

`.../fresh-holdout/second-reading-check.py` exits non-zero, naming the item,
when any of these holds:

- a packet item lacks a row;
- a row names an item the packet does not hold;
- a row lacks a reason.

On the delivered file it exits zero. On a planted copy with one row removed it
exits 1. That run is logged at
`.../fresh-holdout/second-reading-negative-control.log`, ending in `EXIT=1`.

## Scope

- Writes only these three files, all in
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/`:
  - `second-reading.json`
  - `second-reading-check.py`
  - `second-reading-negative-control.log`
- No model, decision or graph calls. No product source change.
