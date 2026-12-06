# A name's registry conventions are read once per process

## Goal

`tests/standard_names/test_family_sentences.py` runs green under the
repository's default per-test timeout, because selecting a name's registry
conventions no longer re-reads the imas-standard-names registry files on every
call.

## Why

At `f16917e2f` main is red. Under `pytest -n 8` on `all_debug`,
`test_every_family_member_renders_without_a_registry_finding` crashes its
xdist worker at the per-test timeout, and
`test_placement_and_refusal_agree_on_every_family` takes 117 s, crashing too
when the node is loaded. Every landing gate since the family rerender landed
reports these two as failures.

The thread dump at the timeout shows the time is spent in YAML parsing: the
test calls `conventions_context_for` in
`iter_codex/standard_names/context.py`, which calls
`imas_standard_names.grammar.terms.select_conventions`, whose
`load_conventions` → `load_notation` → `_known_grammar_tokens` →
`load_locus_registry` re-parses the registry YAML on every call. Nothing on
that path caches, in imas-standard-names v0.12.0rc3 or rc4. The composer
calls `conventions_context_for` once per name, so the same cost lands on
every SN run. Evidence: `/home/ITER/mcintos/.cache/imas-codex-gates/main-family-f16917e2f/gate.log`
(serial, thread dump) and `gate-xdist.log` beside it.

## Done when

- `tests/standard_names/test_family_sentences.py` under `pytest -n 8` on
  `all_debug` passes with no crashed worker and no test over 30 s, at the
  default per-test timeout. No test's timeout is raised, and no test is
  skipped, deselected or marked `slow`.
- A repeated call to `conventions_context_for` for the same name returns an
  equal result that a caller's mutation of the earlier result cannot change.
  A focused test asserts this, and asserts that the registry files are read
  at most once across repeated calls in one process.
- Negative control: the read-count assertion fails at the base revision.
- `tests/standard_names` adds no failure against base. Both arms run on
  `all_debug` with `-n 8`, each captured whole to one log with its revision
  on the first line and `EXIT=` on the last. Report the two tests' durations
  at base and head.
- `ruff check` and `ruff format --check` are clean on every Python path
  changed.

## Scope

- Write paths: `iter_codex/standard_names/context.py`,
  `tests/standard_names/test_family_sentences.py`, and one new focused test
  file under `tests/standard_names/`.
- Do not edit imas-standard-names or its pin; caching its loaders is separate
  work in that repository.
- The selection must stay correct for any name the grammar parses, including
  a name that fails to parse, which still yields `None`.
