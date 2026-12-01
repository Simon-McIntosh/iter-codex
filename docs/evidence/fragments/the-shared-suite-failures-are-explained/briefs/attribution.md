# Brief: attribute the shared suite failures, then clear the artefacts

The authority is `docs/plans/the-shared-suite-failures-are-explained.html` at your base revision.
This brief gives the reuse map from the plan's design review and never overrides the plan.

## Reuse map

- **One arm record, not a new one.** The base-versus-head comparison already has an owner:
  `docs/evidence/fragments/names-follow-the-rules/catalog-reading.py` renders the verdict
  (`_suite_html`), computes the added/fixed delta, and validates each arm's log (revision on line 1,
  a bare `EXIT=` last line, FAILED ids equal to the record); `catalog-reading.json` holds the 99 ids
  at `e742ac33` and `1e851ee9e`. The landing gate reads `baseline_suite`/`after_suite` with
  `added_failure_ids`. Populate that shape and add only a per-id cause field; reuse the log validator.
- **One arm method, already measured.** `docs/evidence/fragments/sn-integrity-backlog/` holds the
  single-factor arms used before (`sib-red-suite-diagnosis.html`, `sib-red-sandbox.html`,
  `sib-red-residual-census.html`): read-only `/tmp`, archive without `.git`, real checkout, each a
  strict subset of the previous. Extend that method; the strict-subset property is your check on the
  attribution. Run every arm through one shared setup, with the arm's single factor as its parameter,
  so arms differ only in that factor. The same pages list nine measured instrument failures (exit
  97/98/96 preconditions, archive `.git` loss and the `SOURCE_DATE_EPOCH` remedy, log-header reading,
  `Failed: Timeout` versus assertion failures, cold-tree timeouts); handle each once in that setup.
- **Clearances that already exist.** `pinned_export_provenance` (`tests/standard_names/conftest.py`)
  supplies `SOURCE_DATE_EPOCH` for the archive class, and the per-test `staging` fixture in
  `tests/standard_names/test_cli_export.py` removes the shared `/tmp/stg` literal. Classify the
  failures against these first; section 2 repairs only classes they do not already cover.
  `iter_codex/standard_names/export.py` owns `SOURCE_DATE_EPOCH` resolution.

## Also measure

A run of the default tier from an extraction at `ce23df90c` on 2026-12-01 reported about 8,900
collection errors, attributed by that worker to a skew in the shared environment
(`/home/ITER/mcintos/Code/imas-codex/.venv`). Check whether the shared environment collects the
default tier cleanly from the main checkout and from a worktree, and report what you find. Do not
sync or change the shared environment; if it is skewed, say what is skewed and stop that line there.

## Must not

- Commit a whole-suite log into the repository. Logs above about 200 KB stay in the run directory.
- Change product code in section 1.
- Run any suite on the fleet node.
