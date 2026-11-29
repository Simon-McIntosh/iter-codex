# Brief: codex's domain definitions follow the ruled vocabulary

Authority: `docs/plans/domains-follow-the-physics.html` §1. This brief adds the reuse map and the questions you may not settle; the section's done-when is the endpoint.

## Reuse map
- Guidance file: `iter_codex/definitions/physics/domains.yaml`. Its `precedence` block is read by `load_domain_precedence` (`iter_codex/definitions/physics/__init__.py`), which refuses any order that is not an exact permutation of the ISN vocabulary; extend that file, do not add a second order. Band umbrellas are read by `band_umbrella` / the first-stage options in `iter_codex/standard_names/domain_decision.py` (around lines 116-137); that reader must accept a band with no umbrella.
- Other carriers of the removed values: `iter_codex/definitions/physics/path_domain_overrides.json`, `domain_gold_set.json`, `iter_codex/llm/prompts/imas/domain_classifier.md`, the docstring example in `iter_codex/cli/sn.py`, and the eval fixtures `tests/standard_names/eval_sets/benchmark.json` and `docs_holdout.json` (37 occurrences between them; treat them as fixtures). The full site list is in the design review's census notes: `~/.config/reckon/crew/reports/imas-codex/plan-review/domains-follow-the-physics/r-20261129T162549835134-plan-review-of-domains-follow-the-physics/report.md`.
- `iter_codex/definitions/physics/ids_domains.json` is §3's, not yours: leave its values alone. So are the tests that pin its entries or the graph's path domains (`tests/core/test_ids_domain_map.py`, `tests/graph/test_refresh_physics_domains.py`, `tests/graph/test_dd_path_domain_upsert.py`, and the path-domain fixtures in `tests/graph/test_dd_domain_classifier.py`); §1's search excludes them.
- `iter_codex/core/physics_domain.py` re-exports the enum from imas_standard_names; it is not a second owner.
- Pins: `pyproject.toml` (two `imas-standard-names==` lines) and `uv.lock`. The `[tool.uv.sources]` editable path entry (`../imas-standard-names`) stays as it is, and it is why an ordinary sync measures the sibling checkout rather than the pin. Build the measuring environment with path sources ignored (uv's `--no-sources`), in your run's scratch rather than the shared `.venv`, and log the version and import path it reports. The version to pin is the release candidate the coordinator tags under physics-domain-vocabulary §2; it is named on that plan when it exists.

## Questions you may not settle
- Which domain a quantity belongs to beyond the ruled scopes. Source and exchange terms stay in transport by ruling.
- Adding, renaming or retiring a vocabulary value.

## Gate
Focused tests on the login node only if they finish in about a minute. The `tests/standard_names` plus `tests/graph` arm runs as one job on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00 ...`), one log per arm on GPFS. The first line of each log names its revision, tree and command; the last line is `EXIT=<pytest status>`. Record each arm in the manifest as one line of JSON with revision, command, exit_status, completed, failure_count, failure_ids and log_path. About 99 tests in `tests/standard_names` fail at base under the worker fence with `OSError(30, 'Read-only file system')`, because the CLI writes logs to home; judge by delta.
