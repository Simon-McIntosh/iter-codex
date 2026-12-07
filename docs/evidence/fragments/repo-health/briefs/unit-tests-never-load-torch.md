# Two unit tests stop loading the real embedding encoder

## Goal

`tests/standard_names/test_house_style_checks.py::test_audit_report_carries_the_conformance_findings`
and
`tests/discovery/test_context_quality.py::TestMarkSignalsUnderspecified::test_calls_graph_with_underspecified_status`
pass under `pytest -n 8` on every run, and neither imports `torch`.

## Why

Both tests reach `iter_codex/embeddings/description.py::_get_encoder`, which
builds the real `Encoder` and imports `torch`. On a loaded `all_debug` node
that import outlasts the 30-second per-test timeout, so the two fail whenever
the test distribution puts them beside heavy neighbours. Both pass 3 of 3
when run alone. Evidence:
`/home/ITER/mcintos/.cache/imas-codex-gates/bakeoff-land-3/gate.log` (failing
arm) and
`/home/ITER/mcintos/.cache/imas-codex-gates/bakeoff-land-1/rerun-two.log`
(3 of 3 alone). main-suite-green reported the same pair as load-dependent.
The failure now blocks unrelated landings.

## Done when

- Neither test imports `torch`: run each in a fresh interpreter and assert
  that `'torch' not in sys.modules` afterwards. The assertion fails at the
  base revision.
- Each test still asserts what it asserts today. It isolates the embedding
  step the way the repository's other unit tests do, with no raised timeout
  and no skip or mark.
- `tests/standard_names` and `tests/discovery` under `pytest -n 8` on
  `all_debug` pass with 0 failed, three runs in a row, each captured to one
  log with its revision first and `EXIT=` last.
- `ruff check` and `ruff format --check` are clean on every changed path.

## Scope

- Write paths are the two test files, plus a shared fixture in the nearest
  `conftest.py` if the isolation belongs there.
- No product-code change. If a product module has to change so that the
  embedding step can be isolated, report that as a blocker naming the module.
