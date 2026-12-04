# The cascade switch's held-out batch gets an independent reading

## Why

decision-reading-lifts-sn-quality §12 switched the name review cascade's
semantic judgment to the measured reader. It drew 64 fresh live names and
reviewed them in the previous form and in the changed form. It then read the
names each form accepted with that same reader, so the changed form's break
rate among its accepted names is zero by construction.

The comparison needs a reading by someone who is neither form. You are that
reader. The coordinating session joins your reading to the forms' accept
decisions afterwards.

You are not an arm under test. You make no model or decision-endpoint call of
any kind, and you read every record yourself.

## Inputs

**Your reading packet**, read-only, at this absolute path:

`/home/ITER/mcintos/.cache/imas-codex-name-reading/cascade-heldout/reading-packet.json`

- It holds 64 rows, numbered 1 to 64, under `rows`.
- Each row carries name, unit, definition, documentation and source
  descriptions.
- The naming rules, version 3.6, are in `rules_text`. Read the rules from
  there.

**What you must not open:**

- `cascade-reader-heldout.json`, or anything else recording either form's
  accept decision or the reader's probability for these names;
- any other reading of these names.

## Done when

`docs/evidence/fragments/decision-reading-lifts-sn-quality/cascade-heldout-reading.json`
holds one row per packet item. Each row gives:

- the item number;
- the name;
- the reading, `breaks_a_rule` or `conforms`;
- the rule broken, or null;
- a one-line reason.

The reading meets these conditions:

- It is made from the record alone, against rules 3.6.
- The counts of breaks and conforms are stated.

`.../cascade-heldout-reading-check.py` exits non-zero, naming the item, when
any of these holds:

- a packet item lacks a row;
- a row names an item the packet does not hold;
- a row lacks a reason.

It exits zero on the delivered file. On a planted copy with one row removed it
exits 1, logged at `.../cascade-heldout-reading-negative-control.log`, ending
in `EXIT=1`.

## Scope

- Writes only these three files, in
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/`:
  - `cascade-heldout-reading.json`
  - `cascade-heldout-reading-check.py`
  - `cascade-heldout-reading-negative-control.log`
- No model, decision or graph calls. No product source change.
