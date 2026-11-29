# Brief: tests never write context receipts to the user's home

## Why
Section 8 of `sn-case-file-generation` made every model-calling standard-name stage write a context receipt by default to `~/.local/share/iter-codex/logs/context-receipts.jsonl` (`iter_codex/standard_names/context_receipt.py`, `DEFAULT_RECEIPT_SINK`). The test suite now writes there too. That pollutes the operator's real log. Wherever home is read-only, as it is under the worker fence, those tests fail. A run of the whole `tests/standard_names` directory in such a job measured 99 failures at the base `31e5fd71c` with `OSError` 30 (read-only file system), and none of them is a code fault.

## Done when
- No test in `tests/standard_names` writes to the default receipt sink or anywhere under the user's home.
- A guard test fails if any test's receipt write reaches the default sink path. It is shown to fail with the redirection removed, in a copy, and that log is kept.
- The production default is unchanged: outside the test suite, a stage with no sink configured still writes to the default sink. A test asserts this against a temporary home.
- The whole `tests/standard_names` directory, run as one job on `all_debug` with home read-only, has no failure that names the receipt sink. Report the base and head counts with the failing ids.
- Nothing else changes.

## Working conditions
- Run heavy work as a job: `env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`. Build each tree in the job's own `/tmp` from a git archive of the revision, and write logs under `~/.cache/imas-codex-live-rewrite/`.
- Copy the five gitignored generated files with `cp -n`, and never stage them. Set `UV_NO_SYNC=1` and `UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv`.
- Commit with a conventional subject and a body, and stage explicit paths only. Status is `complete`, `blocked` or `failed`.
