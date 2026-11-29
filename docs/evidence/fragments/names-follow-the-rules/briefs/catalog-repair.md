# Brief: repair the names that break a rule (section 3 of names-follow-the-rules)

## Reuse
- Every repair goes through `sn edit`, the sanctioned path. Its rename already refuses an id collision (`_apply_rename` in `iter_codex/standard_names/edit.py`). Report that refusal as a duplicate; never work around it.
- The duplicate list is `near_duplicates.py`'s worklist, which delegates to `audits.synonym_matches`. The repair section keeps no duplicate ledger of its own.
- Documentation links follow a rename through the existing link-rewrite path that `sn edit --rename` uses.

## The question you may not settle
- Which of two duplicate names is retired is the lead's ruling. Edge cases are repaired only after the lead has ruled on them.

## Working conditions
As in `rules-file.md` in this directory. Take a verified graph checkpoint before the first write. Run no other graph writer at the same time. Spend stays within USD 90.
