# Brief: a model reader reads each name against its definition

The authority is `docs/plans/names-follow-the-rules.html` section 5 at your base revision. The plan
states the endpoint; this brief gives the reuse map and never overrides it.

## Reuse map

- The string reader of section 4 is the pre-filter: `iter_codex/standard_names/audits.py`
  (`_read_one_name`, `_read_identity`, `_read_owner`, `_read_transfer`, `_read_settled_terms`), and
  its rules come from `iter_codex/llm/config/sn_composition_rules.yaml` at version 3.1. Extend that
  reader; do not write a second rules loader.
- A rule pre-filter plus a model pass on the local lane already exists for family consistency:
  `iter_codex/standard_names/family_consistency.py` (`model_messages`, `ask_model`,
  `read_family_with_model`, `_validate_model_flag`, and the structured `ModelAnswer`/`ModelFlag`
  shapes). Its model seat is configured in `iter_codex/settings.py` (`sn-family-consistency`,
  `local/deepseek-v4.1-flash`). Follow that pattern for a per-name read: a structured answer per
  name, validated against the rules file, with a model seat of its own registered the same way.
  Do not call a model by a path that bypasses the LLM call layer in `iter_codex/llm/`.
- The model reads the name, unit, definition, documentation and source descriptions, which
  `docs/evidence/fragments/names-follow-the-rules/catalog-rereading.py` already assembles per name.

## The measure

- The two earlier hand-read samples (seeds 20261129 and 20261130, committed under
  `docs/evidence/fragments/names-follow-the-rules/`) may be used to develop the reader. The measure
  is a fresh sample: draw it at a new recorded seed, commit the sample, write the manifest with
  status `waiting` and a `wait_condition` naming the hand-read file the coordinating session must
  commit, and do not open any verdict on those names until that file is committed.
- If agreement is below 90 of 100, do not tune against that sample: report and block.

## Must not

- Write to the graph.
- Commit a log or record above about 2 MB into the repository; per-test id lists stay in the run
  directory.
- Run the whole-directory suite on the fleet node.
