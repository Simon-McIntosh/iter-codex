# The fresh holdout gets an independent second reading

## Why

The fresh name-reading measure (decision-reading-lifts-sn-quality §14) needs
labels from two independent readers, agreement between them, and adjudication
of every disagreement. The coordinating session has already read the holdout
blind. You are the second reader.

You are not an arm under test. You make no model or decision-endpoint call of
any kind, and you read every record yourself.

## Inputs

**Your reading packet** (read-only, absolute path):

`/home/ITER/mcintos/.config/reckon/crew/runs/r-20261203T221845262431-decision-reading-lifts-sn-quality-s14/state/fresh-holdout/second-reader/reading-packet.json`

It holds 325 items, numbered 1 to 325, in the sealed packet's order. Each item
carries name, unit, definition, documentation and source descriptions. The
packet also carries the naming rules and rulings at version 3.7 in its
`rules_text` field, together with `packet_sha256`
`fe827763cde728fda4faaf48bb9527945df84e326d22a8d359f74768be955b75`, which
seals it. Read the rules from that field.

Several names appear more than once. Read each presentation as it comes.

**What you must not open:**

- any other reader's reading of these names, including
  `reading-a.json`, `breaks-a.json`, `breaks-b.json`,
  `reading-b.json` and any file under
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/`
  other than the three files this brief names as your writes;
- `probabilities.json`, or any model probability or score for these names;
- any earlier holdout's labels, readings or packets.

## Done when

`docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/second-reading.json`
holds one row per packet item: item number, name, reading
(`breaks_a_rule` or `conforms`), the rule broken (null when it conforms), and a
one-line reason.

- The reading is made from the record alone, against rules 3.7.
- The counts of breaks and conforms are stated.
- Your reading of a repeated name is recorded as you made it. Do not go back
  and reconcile repeats.
- The rows are written incrementally, at least every 50 items, so an
  interrupted turn loses nothing.

`docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/second-reading-check.py`
exits non-zero, naming the item, when any packet item lacks a row, when a row
names an item the packet does not hold, or when a row lacks a reason. On the
delivered file it exits zero. Its planted copy, with one row removed, exits 1.
That run is logged at
`docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/second-reading-negative-control.log`.

## Scope

- Writes only these three paths, all under
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/fresh-holdout/`:
  - `second-reading.json`
  - `second-reading-check.py`
  - `second-reading-negative-control.log`
- No model, decision or graph calls. No product source change.
- Commit your three files in your worktree with a conventional subject and a
  body. Do not push, merge or rebase.