# The unit tier stays hermetic under parallel load

## Goal

`tests/standard_names`, `tests/graph`, `tests/plotting`, `tests/discovery`,
`tests/llm` and `tests/cli` pass under `pytest -n 8` on `all_debug` on three
consecutive runs. No unit test shells out to git on the main checkout, imports
`torch`, or depends on the caller's working directory.

## Why

Merged-head gates on 2026-12-07 failed a different handful of unit tests on
almost every run. These are not regressions. They come from tests reaching
slow external work under load:

- `iter_codex/standard_names/export.py:141` (`loaded_grammar_version`) runs
  `git -C /home/ITER/mcintos/Code/imas-codex describe --tags --always --dirty`
  with a 10 s timeout. On a loaded compute node reading GPFS, it times out.
  Example:
  `/home/ITER/mcintos/.cache/imas-codex-gates/s27-land-2/gate.log`
  (`test_manifest_has_no_codex_only_keys`, `test_export_accounting_still_closes`).
  Worker gate arms from worktrees fail about 60 tests on the same call.
- The real embedding encoder imported `torch`. That was stubbed suite-wide
  today, but the guard against it coming back samples only four files. The
  review of the stub asks for a whole-tier check.
- `hatch_build_hooks.py` now resolves the project root from its own location.
  No test pins that resolution.

## Done when

- **Version.** Unit tests get the grammar version without running git,
  through one autouse fixture in `tests/conftest.py`. A test that needs the
  real git call opts in with a registered marker. A test asserts that the
  version lookup used by export does not spawn `git` under the default
  fixtures; it fails at base.
- **Torch.** At the end of every test session, including each xdist worker's
  session, the run fails if `torch` is in `sys.modules` and no test that ran
  carried the `real_embedding` marker. A planted unit test that imports
  `torch` makes that check fail; record that run as the negative control.
- **Build hook.** A test fails if `hatch_build_hooks.py` resolves the project
  root from the caller's working directory instead of its own location.
- **Suite.** The six directories pass with 0 failed under `pytest -n 8` on
  `all_debug` on three consecutive runs. Run them from an archive of the
  head, not from the worktree, and capture each to one log with its revision
  first and `EXIT=` last.
- `ruff check` and `ruff format --check` are clean on the changed paths.

## Scope

- Write paths: `tests/conftest.py`, new or changed test files under `tests/`,
  and `pyproject.toml` only to register markers.
- No product-code change. If `export.py` must change so that the version
  lookup can be isolated, report that as a blocker naming the function.
