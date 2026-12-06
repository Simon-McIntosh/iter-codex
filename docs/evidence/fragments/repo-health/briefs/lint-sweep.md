# Make the tree pass CI's ruff steps

## Goal

The primary branch passes the two lint steps CI runs before any test job:
`uv run ruff check .` and `uv run ruff format --check .`, with behaviour
unchanged.

## Why

CI's test workflow runs ruff first. At `ef0e76ec6` the check reports 215
findings and the format check would reformat 99 files, so every CI run on
`main` stops at the lint step and cancels the test matrix: the repository
has not been tested in CI while that holds. The findings accumulated because
landings gate on pytest only.

The 105 files the two steps name at `ef0e76ec6` are listed one per line in
`docs/evidence/fragments/repo-health/briefs/lint-sweep-files.txt`. Rule
counts at that revision: UP031 112, W292 34, I001 14, B905 11, E701 8,
F401 7, C402 6, C416 5, C420 4, E401 3, B007 2, UP035 2, and one each of
B023, B033, C401, F541, F841, UP017, UP037.

## Done when

- `ruff check --no-cache .` and `ruff format --check --no-cache .`, run from
  an archive of the node's head with the repository's configuration, report
  zero findings and zero files to reformat.
- `tests/standard_names`, `tests/graph`, `tests/plotting`, `tests/discovery`,
  `tests/llm` and `tests/cli` add no failure against the base revision. Both
  arms run on `all_debug` with `-n 8`, each captured whole to one log that
  carries its revision on the first line and `EXIT=` on the last.
- Every finding whose fix could change behaviour is fixed for its meaning and
  listed in the manifest with what it does now: each B905 (`zip` given
  `strict=` only where the iterables must be the same length, otherwise
  `strict=False` stated explicitly), the B023 late-binding closure, the B033
  duplicate set member, B007, and F841.
- Negative control: the same two ruff commands run on the base revision's
  archive report the 215 findings and 99 files recorded above, so the
  instrument is shown to detect what the node removed.

## Scope

- Write paths: exactly the files in `lint-sweep-files.txt`. A file a peer
  has changed on `main` since `ef0e76ec6` is re-checked at the head, and the
  manifest lists any file added to or dropped from the set with its reason.
- The commit is lint only. Its subject is `style(lint): ...` and its body
  states that behaviour is unchanged apart from the listed behaviour-relevant
  fixes. Mix no other change into it.
- Do not add `# noqa` to silence a finding unless the rule is wrong for that
  line, and say why in the manifest for each one.
- Do not edit the ruff configuration in `pyproject.toml`.

## Not this node's question

Whether landings should run ruff as part of their gate is a project-wide
gate change for the lead; do not add a lint test or change any gate.
