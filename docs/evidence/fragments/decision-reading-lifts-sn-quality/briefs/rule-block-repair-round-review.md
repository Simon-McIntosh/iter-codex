# Review the unlanded repair round on the whole-rule refusal

## Why

The whole-rule refusal work landed at `0132d1798`. Three later commits answer
that landing's review and were never reviewed or merged:

- `ad7e3ee21` refactor(standard_names): render a rule block in one place
- `bdd43391c` docs(standard_names): record the repair round on the evidence page
- `f1f2a73d2` docs(standard_names): record the repair-round gate result

They touch `iter_codex/standard_names/name_reading.py`,
`name_rule_attribution.py`, `review/cascade.py` and two test files. One change
alters behaviour: the review cascade now passes the name being read as an
omitted example, which the commit message says is what the adoption
measurement did. The landed record's text already describes that behaviour,
so main and its record disagree until this lands or is refused.

## Done when

- A review record for the range `0132d1798..f1f2a73d2` states, with file and
  line, whether:
  - the one rule-block builder renders the heading, text, forms and rulings
    identically for both callers;
  - the cascade change is confined to the path behind the setting
    `sn-review.name-refine-failing-rules`, whose default stays bare, or else
    changes the default review path;
  - the added tests fail when the shared builder or the omitted example is
    reverted.
- The record says whether the range merges cleanly onto current `main`. It
  names any textual or semantic conflict with work on `main` since
  `0132d1798`, `review/cascade.py` above all.
- Verdict: land as is, land after named repairs, or do not land, with the
  reason.

## Scope

- Read-only review. No commits, and no graph or LLM calls.
- Write the manifest before anything else.
