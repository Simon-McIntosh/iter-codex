# Brief: read every live name against the rules (section 2 of names-follow-the-rules)

## Reuse
- Add the seven rules as checks in the existing audit family, `audits.run_audits` in `iter_codex/standard_names/audits.py`, over the live-name set `LIVE_NAME_STAGES` in `domain_audit.py`. Surface them through the whole-catalog audit. Do not build a separate reader layer.
- Take the per-name result shape and the counts from `domain_audit.audit_domains`' report.
- Reuse the seed and check pattern of `docs/evidence/fragments/sn-case-file-generation/benchmark-failure-read.py` for the coordinator's 100-name sample and for the controls.
- The controls' names come from `docs/evidence/fragments/sn-case-file-generation/incumbent-failures-under-codified-rules.json`: its 17 `real_defects` and 13 `not_defects_under_the_rules`.

## The question you may not settle
- An edge case the rules do not settle is listed for the lead, never decided by the reader.

## Working conditions
As in `rules-file.md` in this directory. Heavy reads and model calls run as jobs on `all_debug`. Spend stays within USD 10, stated beside the ceiling. No graph write.
