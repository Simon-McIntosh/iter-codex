# A second, independent reader checks the 20 sealed equilibrium verdicts

## Goal

Each of the 20 sealed sample verdicts for the equilibrium group carries a
second verdict, reached independently, and every disagreement between the two
is stated with its reason.

## Why

The equilibrium group cannot be cut until its 20-name sample is agreed. The
sample was drawn with seed 2026111707 from 221 names; 18 were sealed `sound`
and 2 `defective`. The lead delegated the check to an independent reader in
place of reading the 20 personally. You are that reader. Each member's frozen
packet (the name, its stored definition and documentation, its unit, and its
source paths) is already in
`docs/evidence/fragments/sn-audited-group-release/sample-verdicts.json`.

## Done when

- Read every packet before you look at its sealed `verdict` and `defects`
  fields. Give each name your own verdict, `sound` or `defective`. For each
  defect, name the rule broken or the contradiction, and quote the packet
  text that shows it. Judge against the naming and description rules in
  `iter_codex/llm/config/sn_composition_rules.yaml` at its current version,
  and against the DD documentation of each source path. Read that through
  the repository's DD tooling, not from memory. The catalog follows COCOS 17.
- `docs/evidence/fragments/sn-audited-group-release/sample-second-reading.json`
  records, for each of the 20 members:
  - your verdict, your defects and your evidence;
  - the sealed verdict;
  - whether the two agree;
  - the file's sha256 of the packet text you read, which must match the
    member's `text_sha256`.
- The record's top level holds the agreement count, and every disagreement
  in one or two plain sentences. Say which reading you think is right, and
  why.
- A short HTML page beside the record,
  `sample-second-reading.html`, presents the 20 rows as a table: name,
  sealed verdict, your verdict, and the reason where they differ.
- No graph writes. No catalog, rules-file or pipeline change.

## Scope

- Write paths are the two files above.
- A verdict that needs a ruling the rules file does not give is recorded as
  `unclear` with the question it raises. Do not invent a rule.
