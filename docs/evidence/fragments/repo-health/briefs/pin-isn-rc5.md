# Pin the imas-standard-names release that parses its registries once

## Goal

imas-codex pins imas-standard-names v0.12.0rc5, and
`tests/standard_names` passes in full under `pytest -n 8` on `all_debug`.

## Why

Main is red: two tests in `tests/standard_names/test_family_sentences.py`
crash their xdist workers at the per-test timeout, because every
conventions selection re-parses the registry YAML. A per-name cache in
imas-codex could not fix it: `conformance_findings` and
`shared_part_sentences` reach the same uncached loaders (evidence:
`/home/ITER/mcintos/.config/reckon/crew/runs/r-20261206T200452186473-conventions-context-reads-once/evidence.md`).
imas-standard-names v0.12.0rc5 parses each packaged registry once per
process. In that repository the same 200-name selection went from 132.4 s
to 3.5 s with identical output.

This node is built on the unlanded head of
`decision-reading-lifts-sn-quality` §25 (`fa22aee24`), which pins v0.12.0rc4
and adapts six test expectations to rc4's tokens. Landing this node carries
§25 with it.

## Done when

- `pyproject.toml` and `uv.lock` pin imas-standard-names v0.12.0rc5 the
  way the repository pins release candidates (a git ref on the fork), and
  both are committed together.
- `tests/standard_names` under `pytest -n 8` on `all_debug` reports
  0 failed, with no crashed worker. Each `test_family_sentences.py` test
  finishes within the default per-test timeout. No timeout is raised and no
  test is skipped, deselected or marked `slow`. Report the durations of the
  two family tests.
- Negative control: the same run at the base revision (`fa22aee24`, rc4)
  reports the two family-test crashes.
- The graph's active grammar snapshot is checked against the new pin
  through the sanctioned sync command. If the check reports drift, the
  snapshot is synced on `all_debug` and the active version is recorded.
- The run against the shared environment must not change it. Run both arms
  with `PYTHONPATH` pointing at a vendored copy of each release (as §25 did),
  and say in the manifest that the pin changed, so the coordinator can sync
  the main checkout after landing.

## Scope

- Write paths: `pyproject.toml`, `uv.lock`.
- If an rc5 behaviour change makes a test expectation stale, adapt it in
  that test file, list each one in the manifest with the token or behaviour
  that moved, and keep what the test asserts.
- Do not add a cache to `iter_codex/standard_names/context.py`; the loader
  cache lives in imas-standard-names.
