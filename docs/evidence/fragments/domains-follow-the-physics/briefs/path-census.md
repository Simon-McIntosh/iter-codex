# Brief: the DD build's path domains are reviewed against the ruling

Authority: `docs/plans/domains-follow-the-physics.html` §2. This brief adds the reuse map; the section's done-when is the endpoint. No graph write.

## Reuse map
- The path census exists: extend `docs/evidence/fragments/sn-catalog-grouping/scg-dd-domain-diagnosis-run.py`, which reads `physics_domain` and `domain_source` per path, and `scg-domain-path-measure-run.py`, which measures paths per domain. Do not compose a third census.
- The mechanisms the build records are the classifier's tiers in `iter_codex/graph/dd_domain_classifier.py` (`classify_domains`; `domain_source` values such as llm_classified, deterministic_override, inherited_from_parent, jev_tree, none_metadata). Read them; do not hard-code a list that the code does not hold.
- The name-candidate arm uses `ids_domain_map`, `candidate_domains` and `path_counts` in `iter_codex/standard_names/domain_decision.py` (lines 162-190). Never write a second definition of "candidate".
- Commit the census statement as a script beside the evidence, so §3 and §4 re-run the same statement for their read-backs.
- Before counting, run the property checker on every Cypher statement you write. A missing property returns zero rows rather than an error. See "Dispatching graph work" in `iter_codex/graph/AGENTS.md`.

## Questions you may not settle
- Whether to rerun the domain step. You recommend it; the lead rules.

## Running
Graph reads run as a job on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug ...`), with the log and the JSON on GPFS. The worktree needs its `.env` link to reach the graph.
