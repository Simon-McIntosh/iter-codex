# Main passes the test directories CI runs

## Goal

The 14 tests that fail on `main` outside `tests/standard_names` pass, each
because the code or the test now states the behaviour the repository intends.

## Why

At `ef0e76ec6` these 14 fail under `pytest -n 8` on `all_debug` (measured by
the lint-sweep node; base log
`/home/ITER/mcintos/.config/reckon/crew/runs/r-20261206T195201169116-repo-lint-sweep/base-suite.log`).
CI's test matrix is blocked first by ruff, which a lint-sweep node is fixing;
once that lands, these 14 keep CI red. None of their test files has a commit
in the last three days, and no live run claims them.

- `tests/graph/test_updated_at_coverage.py::test_standard_name_package_matches_updated_at_debt_baseline`
- `tests/plotting/test_figure_text.py::test_no_published_figure_names_a_machine_home_path`
- `tests/graph/test_cypher_property_check.py::test_repository_cypher_literals_have_declared_properties`
- `tests/discovery/test_judgment.py::test_judgment_imports_nothing_from_the_search_llm_package`
- `tests/llm/test_prompt_schema_coverage.py::test_walk_reaches_expected_prompts`
- `tests/llm/test_signal_vocabulary_filters.py` — four tests:
  `test_an_unknown_vocabulary_role_is_refused_with_the_member_list`,
  `test_a_vocabulary_role_filter_reaches_both_ranking_streams`,
  `test_a_quantity_and_a_role_combine_with_and`,
  `test_a_plant_listing_refuses_the_vocabulary_filters`
- `tests/cli/test_discover_sequence.py::test_discover_hides_the_run_command`
- `tests/cli/test_graph_offsite_push.py::test_cycle_writes_a_failed_receipt_when_the_registry_answers_an_error`
- `tests/cli/test_graph_push_private_package.py::test_cycle_push_records_the_push_when_the_package_is_private`
- `tests/cli/test_release.py::TestGitHubReadsUseTheSharedTransport::test_ci_check_reads_check_runs_for_head`
- `tests/cli/test_release.py::TestGitHubReadsUseTheSharedTransport::test_missing_token_skips_the_ci_check_instead_of_failing`

## Done when

- Each of the 14 passes at the head under `pytest -n 8` on `all_debug`.
- For each, the manifest says in one or two sentences what caused the failure
  and which side changed: the product code (a regression repaired) or the
  test (an intended change the test had not followed). Name the commit that
  introduced the failure where `git log` shows it; do not bisect.
- Where a test encodes a guard, such as the Cypher property check, the
  machine-home-path check, the import boundary or the updated-at debt
  baseline, the guard keeps its strength. Fix what it found; do not widen
  its allow-list or raise its baseline unless the finding is a false
  positive, and then say why for each entry.
- No test is skipped, deselected, marked `slow`, given a raised timeout, or
  deleted.
- `tests/standard_names`, `tests/graph`, `tests/plotting`, `tests/discovery`,
  `tests/llm` and `tests/cli` add no failure against base. Both arms run on
  `all_debug` with `-n 8`, each captured whole to one log with its revision
  on the first line and `EXIT=` on the last. The base arm's failures are the
  negative control.
- `ruff check` and `ruff format --check` are clean on every Python path
  changed.

## Scope

- Declared write paths are the failing test files. When the fix belongs in
  product code, widen your own scope with `reckon crew widen --run
  $RECKON_RUN_ID --write-path <path> --reason <why>` for each module, and
  list it in the manifest.
- The two `tests/standard_names/test_family_sentences.py` failures are owned
  by another node; do not touch them.
- A fix that needs a decision outside the code, such as a changed release
  policy or a different guard threshold, is reported as a blocker naming the
  test and the decision, while the rest land.
