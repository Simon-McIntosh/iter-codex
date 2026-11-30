# Brief: command-line logging survives a read-only home

The authority is `docs/plans/cli-logs-survive-a-read-only-home.html` at your base revision. The
plan states the endpoint. This brief gives the reuse map from the plan's design review and never
overrides the plan.

## Reuse map

- One owner resolves the log directory: `iter_codex/cli/logging.py` (`LOG_DIR`, `get_log_dir`).
  Today `get_log_dir()` creates the directory unconditionally, and the three readers
  (`list_log_files`, `read_log`, `tail_log`) call it too. Separate resolving a writable directory
  from creating it, so writers fall back when home is unwritable and readers consult the same
  resolved location without creating anything under home.
- Four other places hardcode the same path and must route through that resolver, or the suite keeps
  failing through them:
  - `iter_codex/standard_names/cascade.py` `_audit_log_path` (around line 406), which creates it;
  - `iter_codex/standard_names/context_receipt.py` `DEFAULT_RECEIPT_SINK` (around line 826), which
    creates it and silently drops the receipt on failure. A dropped receipt is a lost record: on the
    fallback path the receipt is written to the fallback location, never dropped;
  - `iter_codex/cli/tunnel.py` (around lines 1140 and 1857), the autossh log target and its `mkdir`;
  - `iter_codex/llm/server.py` (around line 3811), a message naming the fixed path.
  Each either routes through the resolver or is shown in the manifest to be exempt, with the reason.
- Add no new settings key or environment variable unless the existing `[tool.iter-codex.logs]`
  configuration cannot express the fallback; if it cannot, say why in the manifest.

## Gate

The whole `tests/standard_names` directory, base and head, one job each on `all_debug`
(`SLURM_JOB_ID` unset), one log per arm, submitted the same way the recent landings submitted
theirs. The landing record of `names-follow-the-rules` §2
(`docs/evidence/fragments/names-follow-the-rules/catalog-reading.html`) names the 99 shared
failures. Before changing code, confirm your base arm reproduces them and find which environment
fact makes home unwritable in that job; a base arm without them measures nothing, so stop and say
so in the manifest if it does not reproduce.
