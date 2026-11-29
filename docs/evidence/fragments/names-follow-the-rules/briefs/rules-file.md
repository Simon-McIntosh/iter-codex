# Brief: the naming rules extend the existing composition-rules file (section 1 of names-follow-the-rules)

## Reuse
- The one versioned rules file already exists: `sn_composition_rules.yaml`, loaded by `load_prompt_config` (`iter_codex/llm/prompt_loader.py`). It is rendered through `iter_codex/llm/prompts/shared/sn/_nc_rules.md` into `generate_name_system.md` and `refine_name_system.md`. Five sites load it: `iter_codex/standard_names/context.py`, `worker_tasks/worker_compose_and_validate.py`, `worker_tasks/worker_refine_names.py`, `benchmark_roles.py` and `campaign_pricing.py`.
- Add the seven rules to that file, and put their worked examples in its existing `examples_good` and `examples_bad` structure. Take the examples from `docs/evidence/fragments/sn-case-file-generation/incumbent-failures-under-codified-rules.json`. Do not create a second rules file.
- The edge-case log and the version bump live in the same file.

## The question you may not settle
- The wording of each rule is the lead's ruling, recorded in the plan. Carry it faithfully, and raise any ambiguity in the manifest rather than resolving it.

## Working conditions
- Copy the five gitignored generated files with `cp -n`, and never stage them. Set `UV_NO_SYNC=1` and `UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv`.
- Suite runs are jobs on `all_debug`: `env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`. Build in the job's own `/tmp` from a git archive of the revision, and write logs under `~/.cache/imas-codex-live-rewrite/`.
- Record `baseline_suite` and `after_suite` each as a one-line JSON object with these keys: `revision`, `command`, `exit_status`, `completed`, `failure_count`, `failure_ids` (exact pytest node ids as the log prints them) and `log_path`.
- Commit with a conventional subject and a body, and stage explicit paths only. Status is `complete`, `blocked` or `failed`.
