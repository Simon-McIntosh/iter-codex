# The final holdout gets an independent second reading

## Why

The final name-reading measure (decision-reading-lifts-sn-quality §1) needs
labels from two independent readers, agreement between them, and adjudication
of every disagreement. The coordinating session has already read the holdout
blind. You are the second reader.

You are not an arm under test. You make no model or decision-endpoint call of
any kind, and you read every record yourself.

## Inputs

**Your reading packet:**
`docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/reading-packet-second-reader.json`

It holds 325 items: the 300 holdout names plus 25 unmarked repeats, in your own
order. Each item carries name, unit, definition, documentation and source
descriptions.

**The rules:** version 3.6, read-only at
`/home/ITER/mcintos/.cache/imas-codex-name-reading/final-holdout/rules-3.6.yaml`
(sha256 `d0d3d394a25ec79332afcc544a547c971cd735747a136844a816a97b948cf961`).
It holds the seven naming rules and every ruling through 3.6.

**What you must not open:**

- any other reader's reading of these names;
- any file under `docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/`
  other than your packet;
- any model probability.

Your base revision contains only the packet.

## Done when

`docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/second-reading.json`
holds one row per packet item: item number, name, reading
(`breaks_a_rule` or `conforms`), the rule broken, and a one-line reason.

- The reading is made from the record alone, against rules 3.6.
- The counts of breaks and conforms are stated.
- Your reading of the repeated names is recorded as you made it. Do not go back
  and reconcile repeats.
- A check script exits non-zero, naming the item, when any packet item lacks a
  row or a row lacks a reason. On the delivered file it exits zero. Its planted
  copy, with one row removed, exits 1. That run is logged at
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/second-reading-negative-control.log`.

Write your rows incrementally, at least every 50 items, so an interrupted turn
loses nothing.

## Scope

- Writes only:
  - `second-reading.json`
  - `second-reading-check.py`
  - `second-reading-negative-control.log`

  all three in
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/final-holdout/`.
- No model, decision or graph calls. No product source change.
